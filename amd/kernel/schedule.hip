// schedule.hip: fixed-work schedule player for the MI300X power-limit study (the AMD port of kernel/schedule.cu). SYNTHETIC, kernel-level.
// Same MFMA loop, light loops and ruler as amd/kernel/burst.hip, but a phase ends when this CU has done its WORK QUOTA (or the
// shared pool is empty), not at a time edge. So two schedules of the same total work can be compared by total time and energy.
// One persistent launch, one block per CU (48 KB dynamic + ~10 KB static LDS > 32 KB), NT = 768 threads = 12 waves:
//   waves 0-3  MFMA (Hq / Hp): one wave per SIMD, a wave batch = 64 x v_mfma_f32_32x32x8_bf16 (fl_b FLOP). Wave 0 also times G phases.
//   wave 4     ruler: dependent v_fma_f32 chain on the 8 tracer CUs (slot 0 of each XCD) and, with hr=all, on every CU in H phases.
//              No ring: the per-phase clock comes from clock64 / wall clock at the phase edges.
//   waves 5-11 light work (7 waves): C copy over 2 x 8 GB (nontemporal, 16 x 1 KB per wave step), F FMA (4 chains x 256 per lane per unit),
//              P pointer chase (one dependent chain per wave over 2 GB, 8 hops per step), GEMV with one 8 KB bf16 row of W per wave step
//              (x in LDS, fp32 FMA, wave reduce): Y = 8 GB W (HBM), Z = 2 MB W (L2 of every XCD), X = 64 MB W (Infinity Cache).
// Quota mode (Hq, Cq, Fq, Pq, Yq, Zq, Xq): work per CU. Hq in wave batches per CU (split over the 4 MFMA waves), Cq / Yq / Zq / Xq in MB per CU
//   (copy counts read + write bytes, GEMV counts bytes of W), Fq in units, Pq in hops. GEMV rows in quota mode: global wave interleave, as burst.hip.
// Pool mode (Hp, Cp, Fp, Pp, Yp, Zp, Xp): every CU takes work from a shared pool until it is empty.
//   pool=<H wave batches>:<C MB>:<F units>:<P hops>:<Y MB>:<Z MB>:<X MB> (totals, trailing fields may be left out).
// Config lines on stdin, key=val: name= round= ev= data=urand|zero reset_s=2 hr=all|tracer|none
//   pat=<tokens>, comma-separated: the kinds above, G<ms> (idle), <k>x<A>:<B> (k pairs).
//   nh=<n> and patb=<tokens>: n CUs (spread evenly over the 8 XCDs) run pat, the others run patb. hx=<d>.<d>..: instead, every CU of the
//   listed XCDs runs pat, the others patb (split by XCD). With pools, both groups drain the same work, so the split balances itself.
// Output: one JSON row per launch: total_ms (last CU to finish), energy, and per group and phase: median and max end time over CUs,
//   median duration, total work, median per-CU clock (MHz), and the median clock per XCD.
#include <iostream>
#include "common_amd.h"
using namespace cap;

typedef short v4s __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));
constexpr int NT = 768, NMMA = 4, RULER = 4, W0 = 5, NWK = NT / 64 - W0;
constexpr int LDS_BYTES = 49152, MAXQ = 512, QREC = 3;   // rec per (CU, phase): t_end, clk_end, work
constexpr double FL_B = 64.0 * 2 * 32 * 32 * 8;
enum { Q_G = 0, Q_H = 1, Q_C = 2, Q_HP = 3, Q_CP = 4, Q_F = 5, Q_FP = 6, Q_P = 7, Q_PP = 8, Q_Y = 9, Q_Z = 10, Q_YP = 11, Q_ZP = 12, Q_X = 13, Q_XP = 14 };
constexpr u64 HGRAB = 64, CGRAB = 32, FGRAB = 16, PGRAB = 256, GGRAB = 16;   // pool grabs: wave batches, copy steps (32 x 32 KB = 1 MB), FMA units, hops, GEMV rows
constexpr size_t CBYTES = 8ull << 30, L2SET = 2ull << 20, MALLSET = 64ull << 20;
constexpr int GV_ROW = 8192;
constexpr u64 CSTEP = 16ull * 1024 * 2;    // copy step of one wave: 16 KB read + 16 KB written
constexpr u64 CH_LINES = 1ull << 24;

struct Params {
  int data, nph[2]; float sd; int hruler, noprobe;
  const int* kind; const u64* quota; const unsigned char* grp; u64* pool; u64 lim[7];
  const u4* csrc; u4* cdst; const uint32_t* chase;
  u64* t0; volatile u64* h_t0; volatile int* h_flag; u64* rec; u64* rec0; unsigned* cuout; float* sink;
};

DEVI void fma_chain(float& x, float a, float b) { asm volatile("v_fma_f32 %0, %0, %1, %2" : "+v"(x) : "v"(a), "v"(b)); }
DEVI v4s opnd(int lane, int k, int data, float sd, unsigned seed) {
  v4s r; for (int j = 0; j < 4; j++) r[j] = (short)bf16_bits((size_t)(k * 64 + lane) * 4 + j, data, sd, seed); return r;
}
DEVI u64 bcast(u64 v) { return ((u64)__shfl((unsigned)(v >> 32), 0, 64) << 32) | (unsigned)__shfl((unsigned)v, 0, 64); }
DEVI int light_pool(int k) { return k == Q_CP ? 1 : k == Q_FP ? 2 : k == Q_PP ? 3 : k == Q_YP ? 4 : k == Q_ZP ? 5 : k == Q_XP ? 6 : -1; }

__global__ void __launch_bounds__(NT, 1) schedule_kernel(Params p) {
  extern __shared__ uint8_t lds[];
  __shared__ volatile int s_ph; __shared__ unsigned long long s_cb[MAXQ], s_cw[MAXQ]; __shared__ int s_cdone[MAXQ];
  const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 6, lane = tid & 63;
  const unsigned xcc = xcc_id(), slot = b / 8;
  if (tid == 0) { p.cuout[2 * b] = cu_uid(); p.cuout[2 * b + 1] = xcc; }
  const int g = p.grp[b], NPH = p.nph[g]; const int* KIND = p.kind + g * MAXQ; const u64* QUOTA = p.quota + g * MAXQ;
  for (int i = tid; i < GV_ROW / 2; i += NT) ((unsigned short*)lds)[i] = bf16_bits(i, D_URAND, 0.f, 0x2c1b3c6du);   // GEMV x
  for (int i = tid; i < MAXQ; i += NT) { s_cb[i] = 0; s_cw[i] = 0; s_cdone[i] = 0; }
  if (tid == 0) {
    s_ph = 0; u64 tv = gt() + 400000ull; u64 old = atomicCAS(p.t0, 0ull, tv);
    if (old == 0ull) { *p.h_t0 = tv; __threadfence_system(); *p.h_flag = 1; __threadfence_system(); }
  }
  __syncthreads();
  const u64 t0 = __atomic_load_n(p.t0, __ATOMIC_RELAXED);
  while (gt() < t0) {}
  u64* rec = p.rec + (u64)b * MAXQ * QREC;
  if (tid == 0) { p.rec0[b * 2] = gt(); p.rec0[b * 2 + 1] = clock64(); }
  auto finish = [&](int ph, u64 work) {   // one lane: record the phase end, move the CU to the next phase
    u64* r = rec + (u64)ph * QREC; r[0] = gt(); r[1] = clock64(); r[2] = work; __threadfence_block(); s_ph = ph + 1; };
  auto wait_ph = [&](int ph) { while (s_ph == ph) __builtin_amdgcn_s_sleep(4); };
  if (w < NMMA) {
    const unsigned seed = hash32(b * 1000003u + 12345u + w * 7919u);
    const v4s A0 = opnd(lane, 0, p.data, p.sd, seed), B0 = opnd(lane, 1, p.data, p.sd, seed), A1 = opnd(lane, 2, p.data, p.sd, seed), B1 = opnd(lane, 3, p.data, p.sd, seed);
    const v4s A2 = opnd(lane, 4, p.data, p.sd, seed), B2 = opnd(lane, 5, p.data, p.sd, seed), A3 = opnd(lane, 6, p.data, p.sd, seed), B3 = opnd(lane, 7, p.data, p.sd, seed);
    v16f c0 = {}, c1 = {}, c2 = {}, c3 = {};
    auto batch = [&]() {
#pragma unroll
      for (int r = 0; r < 16; r++) {
        c0 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(A0, B0, c0, 0, 0, 0); c1 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(A1, B1, c1, 0, 0, 0);
        c2 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(A2, B2, c2, 0, 0, 0); c3 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(A3, B3, c3, 0, 0, 0);
      } };
    for (int ph = 0; ph < NPH; ph++) {
      const int k = KIND[ph]; const u64 qv = QUOTA[ph];
      if (k == Q_H || k == Q_HP) {
        u64 nb = 0;
        if (k == Q_H) { const u64 n = qv / NMMA + (w < (int)(qv % NMMA) ? 1 : 0); for (; nb < n; nb++) batch(); }
        else for (;;) {
          u64 old = 0; if (lane == 0) old = atomicAdd((unsigned long long*)&p.pool[0], (unsigned long long)HGRAB);
          old = bcast(old); if (old >= p.lim[0]) break;
          const u64 n = min(HGRAB, p.lim[0] - old); for (u64 i = 0; i < n; i++) batch(); nb += n;
        }
        if (lane == 0) { atomicAdd(&s_cw[ph], (unsigned long long)nb); if (atomicAdd(&s_cdone[ph], 1) == NMMA - 1) finish(ph, s_cw[ph]); }
        wait_ph(ph);
      } else if (k == Q_G && w == 0) { const u64 te = gt() + qv; while (gt() < te) __builtin_amdgcn_s_sleep(8); if (lane == 0) finish(ph, 0); wait_ph(ph); }
      else wait_ph(ph);
    }
    float acc = 0.f; for (int i = 0; i < 16; i++) acc += c0[i] + c1[i] + c2[i] + c3[i];
    if (acc == 12345.678f) p.sink[b] = acc;
  } else if (w == RULER) {
    float x = 1.0f + lane * 1e-3f; const float a = 0.999999f, bb = 1e-6f; const bool tr = slot == 0 && !p.noprobe;
    for (;;) {
      const int ph = s_ph; if (ph >= NPH) break;
      if (tr || ((KIND[ph] == Q_H || KIND[ph] == Q_HP) && p.hruler && !p.noprobe)) {
#pragma unroll
        for (int k = 0; k < 256; k++) fma_chain(x, a, bb);
      } else __builtin_amdgcn_s_sleep(8);
    }
    if (x == 12345.f) p.sink[b] = x;
  } else {   // light workers
    const int wk = w - W0; const u64 gw = (u64)b * NWK + wk, gnw = (u64)gridDim.x * NWK;
    float f0 = 1.f + tid * 1e-3f, f1 = f0 + .1f, f2 = f0 + .2f, f3 = f0 + .3f; const float fa = 0.999999f, fb = 1e-6f; float gy = 0.f;
    uint32_t chi = (uint32_t)(hash32((unsigned)gw * 2654435761u + 99u) & (CH_LINES - 1));
    const uint8_t* src = (const uint8_t*)p.csrc; uint8_t* dst = (uint8_t*)p.cdst; u64 it = 0;
    auto cstep = [&](u64 st) {   // copy step st: 16 x 1 KB blocks
      const u64 blk = st * 16; u4 v[16];
#pragma unroll
      for (int j = 0; j < 16; j++) v[j] = __builtin_nontemporal_load((const u4*)(src + (((blk + j) * 1024) & (CBYTES - 1)) + lane * 16));
#pragma unroll
      for (int j = 0; j < 16; j++) __builtin_nontemporal_store(v[j], (u4*)(dst + (((blk + j) * 1024) & (CBYTES - 1)) + lane * 16)); };
    auto fstep = [&]() {
#pragma unroll 1
      for (int s = 0; s < 4; s++) {
#pragma unroll
        for (int k = 0; k < 64; k++) { fma_chain(f0, fa, fb); fma_chain(f1, fa, fb); fma_chain(f2, fa, fb); fma_chain(f3, fa, fb); }
      } };
    auto pstep = [&]() {
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 8; j++) chi = __builtin_nontemporal_load(p.chase + (u64)chi * 32);
      }
      chi = __shfl(chi, 0, 64); };
    auto gstep = [&](u64 row) {   // one 8 KB row of W
      const uint8_t* wrow = src + row * GV_ROW + lane * 16; u4 v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = *(const u4*)(wrow + j * 1024);
      float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) { const u4 xq = *(const u4*)(lds + j * 1024 + lane * 16);
        g0 = fmaf(__uint_as_float(v[j].x << 16), __uint_as_float(xq.x << 16), g0); g0 = fmaf(__uint_as_float(v[j].x & 0xffff0000u), __uint_as_float(xq.x & 0xffff0000u), g0);
        g1 = fmaf(__uint_as_float(v[j].y << 16), __uint_as_float(xq.y << 16), g1); g1 = fmaf(__uint_as_float(v[j].y & 0xffff0000u), __uint_as_float(xq.y & 0xffff0000u), g1);
        g2 = fmaf(__uint_as_float(v[j].z << 16), __uint_as_float(xq.z << 16), g2); g2 = fmaf(__uint_as_float(v[j].z & 0xffff0000u), __uint_as_float(xq.z & 0xffff0000u), g2);
        g3 = fmaf(__uint_as_float(v[j].w << 16), __uint_as_float(xq.w << 16), g3); g3 = fmaf(__uint_as_float(v[j].w & 0xffff0000u), __uint_as_float(xq.w & 0xffff0000u), g3); }
      float y = (g0 + g1) + (g2 + g3);
#pragma unroll
      for (int o = 32; o; o >>= 1) y += __shfl_xor(y, o, 64);
      gy += y; };
    auto rows_of = [](int k) -> u64 { return (k == Q_Y || k == Q_YP ? CBYTES : k == Q_Z || k == Q_ZP ? L2SET : MALLSET) / GV_ROW; };
    for (;;) {
      const int ph = s_ph; if (ph >= NPH) break;
      const int kk = KIND[ph], pi = light_pool(kk);
      if (pi >= 0) {   // pooled: each wave reserves a grab at a time; the last wave out ends the CU's phase
        const u64 grab = pi == 1 ? CGRAB : pi == 2 ? FGRAB : pi == 3 ? PGRAB : GGRAB, lim = p.lim[pi], wr = pi >= 4 ? rows_of(kk) : 0;
        for (;;) {
          u64 old = 0; if (lane == 0) old = atomicAdd((unsigned long long*)&p.pool[pi], (unsigned long long)grab);
          old = bcast(old); if (old >= lim) break;
          const u64 n = min(grab, lim - old);
          if (pi == 1) { for (u64 t = 0; t < n; t++) cstep(old + t); }
          else if (pi == 2) { for (u64 t = 0; t < n; t++) fstep(); }
          else if (pi == 3) { for (u64 t = 0; t < n; t += 8) pstep(); }
          else { for (u64 t = 0; t < n; t++) gstep((old + t) % wr); }
          if (lane == 0) atomicAdd(&s_cw[ph], (unsigned long long)n);
        }
        if (lane == 0 && atomicAdd(&s_cdone[ph], 1) == NWK - 1) finish(ph, s_cw[ph]);
        wait_ph(ph); continue;
      }
      unsigned long long add;   // quota mode: the step that reaches the quota ends the CU's phase
      if (kk == Q_C) { cstep(gw + it * gnw); it++; add = CSTEP; }
      else if (kk == Q_F) { fstep(); add = 1; }
      else if (kk == Q_P) { pstep(); add = 8; }
      else if (kk == Q_Y || kk == Q_Z || kk == Q_X) { gstep((gw + it * gnw) % rows_of(kk)); it++; add = GV_ROW; }
      else { __builtin_amdgcn_s_sleep(8); continue; }
      if (lane == 0) { const unsigned long long old = atomicAdd(&s_cb[ph], add); if (old < QUOTA[ph] && old + add >= QUOTA[ph]) finish(ph, old + add); }
    }
    if (f0 + f1 + f2 + f3 + gy == 12345.f || chi == 0xffffffffu) p.sink[b] = f0 + gy;
  }
}

__global__ void fill_chase(uint32_t* c) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < CH_LINES; i += (u64)gridDim.x * blockDim.x)
    c[i * 32] = (uint32_t)((1664525ull * i + 1013904223ull) & (CH_LINES - 1));
}

// ---------------- host
static double now_s() { return Smi::now(); }
template <class T> static std::string jarr(const std::vector<T>& v, const char* f) { std::string s = "["; char b[64]; for (size_t i = 0; i < v.size(); i++) { snprintf(b, sizeof b, f, v[i]); s += (i ? "," : ""); s += b; } return s + "]"; }
static double medv(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static bool parse_q(const std::string& s, std::vector<int>& kinds, std::vector<u64>& quota) {
  kinds.clear(); quota.clear();
  auto add = [&](const std::string& t) -> bool {
    if (t.size() < 2) return false;
    const char c = t[0], m = t[1];
    if (c == 'G') { kinds.push_back(Q_G); quota.push_back((u64)(atof(t.c_str() + 1) * 1e6)); return true; }
    static const char* K = "HCFPYZX"; static const int QK[] = {Q_H, Q_C, Q_F, Q_P, Q_Y, Q_Z, Q_X}, PK[] = {Q_HP, Q_CP, Q_FP, Q_PP, Q_YP, Q_ZP, Q_XP};
    const char* f = strchr(K, c); if (!f) return false; const int i = (int)(f - K);
    if (m == 'p' && t.size() == 2) { kinds.push_back(PK[i]); quota.push_back(0); return true; }
    if (m != 'q') return false;
    const double v = atof(t.c_str() + 2);
    kinds.push_back(QK[i]); quota.push_back(c == 'C' || c == 'Y' || c == 'Z' || c == 'X' ? (u64)(v * 1048576.0) : (u64)v); return true; };
  std::stringstream ss(s); std::string tok;
  while (std::getline(ss, tok, ',')) {
    auto x = tok.find('x');
    if (x != std::string::npos && x > 0 && isdigit(tok[0])) {
      const int k = atoi(tok.substr(0, x).c_str()); const std::string body = tok.substr(x + 1); auto c = body.find(':');
      if (c == std::string::npos) return false;
      for (int i = 0; i < k; i++) if (!add(body.substr(0, c)) || !add(body.substr(c + 1))) return false;
    } else if (!add(tok)) return false;
  }
  return !kinds.empty() && (int)kinds.size() <= MAXQ;
}

int main() {
  Dev D = init_dev(); const int ncu = D.ncu, per = ncu / 8;
  if (ncu % 8) { fprintf(stderr, "CU count %d is not a multiple of 8 XCDs\n", ncu); return 1; }
  CK(hipFuncSetAttribute((const void*)schedule_kernel, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_BYTES));
  Params P0; memset(&P0, 0, sizeof P0);
  u64* d_t0; CK(hipMalloc(&d_t0, 8)); P0.t0 = d_t0;
  int* d_kind; CK(hipMalloc(&d_kind, 2 * MAXQ * 4)); u64* d_q; CK(hipMalloc(&d_q, 2 * MAXQ * 8)); u64* d_pool; CK(hipMalloc(&d_pool, 64));
  unsigned char* d_grp; CK(hipMalloc(&d_grp, ncu));
  u4 *d_cs, *d_cd; CK(hipMalloc(&d_cs, CBYTES)); CK(hipMalloc(&d_cd, CBYTES));
  fill_bf16<<<1216, 256>>>((unsigned short*)d_cs, CBYTES / 2, D_URAND, 0.f, 777u); CK(hipDeviceSynchronize()); CK(hipMemset(d_cd, 0, CBYTES));
  u64* d_rec; CK(hipMalloc(&d_rec, (size_t)ncu * MAXQ * QREC * 8)); u64* d_rec0; CK(hipMalloc(&d_rec0, ncu * 16));
  unsigned* d_cu; CK(hipMalloc(&d_cu, ncu * 8)); float* d_sink; CK(hipMalloc(&d_sink, ncu * 4));
  uint32_t* d_ch; CK(hipMalloc(&d_ch, CH_LINES * 128)); fill_chase<<<1216, 256>>>(d_ch); CK(hipDeviceSynchronize());
  P0.kind = d_kind; P0.quota = d_q; P0.pool = d_pool; P0.grp = d_grp; P0.csrc = d_cs; P0.cdst = d_cd; P0.chase = d_ch; P0.rec = d_rec; P0.rec0 = d_rec0; P0.cuout = d_cu; P0.sink = d_sink;
  volatile u64* h; CK(hipHostMalloc((void**)&h, 256, hipHostMallocMapped)); memset((void*)h, 0, 256);
  u64* hd; CK(hipHostGetDevicePointer((void**)&hd, (void*)h, 0));
  P0.h_t0 = hd; P0.h_flag = (volatile int*)(hd + 1); volatile int* h_flag = (volatile int*)(h + 1);
  Smi nv; nv.start(D.metrics);
  std::string line; int idx = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    Cfg c(line);
    const std::string hrs = c.s("hr", "all"), name = c.s("name", ""), dstr = c.s("data", "urand"), pat = c.s("pat", "Hq100000");
    const std::string patb = c.s("patb", ""), hx = c.s("hx", ""); const int nh = (int)c.d("nh", ncu);
    // groups: block b runs on XCD b % 8, slot b / 8. nh: the first nh / 8 slots of each XCD (remainder to the low XCDs) run pat. hx: whole XCDs.
    std::vector<unsigned char> grp(ncu, 0); int na = 0;
    if (!hx.empty()) { std::vector<int> on(8, 0); std::stringstream ss(hx); std::string t; while (std::getline(ss, t, '.')) on[atoi(t.c_str())] = 1;
      for (int b = 0; b < ncu; b++) grp[b] = on[b % 8] ? 0 : 1; }
    else if (nh < ncu) { std::vector<int> cnt(8, nh / 8); for (int d = 0; d < nh % 8; d++) cnt[d]++; for (int b = 0; b < ncu; b++) grp[b] = (b / 8) < cnt[b % 8] ? 0 : 1; }
    for (int b = 0; b < ncu; b++) na += grp[b] == 0;
    const int ng = na < ncu ? 2 : 1;
    std::vector<int> kinds[2]; std::vector<u64> quota[2];
    if (!parse_q(pat, kinds[0], quota[0]) || (ng == 2 && !parse_q(patb, kinds[1], quota[1]))) { fprintf(stderr, "bad pat %s / %s\n", pat.c_str(), patb.c_str()); return 1; }
    Params p = P0; p.data = data_kind(dstr); p.sd = (float)c.d("sd", 0.02); p.hruler = hrs == "all"; p.noprobe = hrs == "none";
    for (int g = 0; g < 2; g++) {
      p.nph[g] = g < ng ? (int)kinds[g].size() : 0;
      if (g < ng) { CK(hipMemcpy(d_kind + g * MAXQ, kinds[g].data(), kinds[g].size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(d_q + g * MAXQ, quota[g].data(), quota[g].size() * 8, hipMemcpyHostToDevice)); }
    }
    CK(hipMemcpy(d_grp, grp.data(), ncu, hipMemcpyHostToDevice));
    { std::vector<std::string> pv; std::stringstream ps(c.s("pool", "0")); std::string t; while (std::getline(ps, t, ':')) pv.push_back(t);
      while (pv.size() < 7) pv.push_back("0");
      p.lim[0] = (u64)atoll(pv[0].c_str()); p.lim[1] = (u64)(atof(pv[1].c_str()) * 1048576.0) / CSTEP; p.lim[2] = (u64)atoll(pv[2].c_str()); p.lim[3] = (u64)atoll(pv[3].c_str());
      for (int i = 4; i < 7; i++) p.lim[i] = (u64)(atof(pv[i].c_str()) * 1048576.0) / GV_ROW; }
    CK(hipMemset(d_pool, 0, 64)); CK(hipMemset(d_t0, 0, 8)); CK(hipMemset(d_rec, 0, (size_t)ncu * MAXQ * QREC * 8)); CK(hipMemset(d_cu, 0xff, ncu * 8)); CK(hipDeviceSynchronize());
    const double reset_s = c.d("reset_s", 2.0);
    std::this_thread::sleep_for(std::chrono::duration<double>(reset_s));
    const double hr = now_s(); auto rs = nv.summary(hr - 0.1, hr);
    *h_flag = 0; nv.clear();
    const u64 e0 = nv.energy_mj(); const double he0 = now_s();
    hipLaunchKernelGGL(schedule_kernel, dim3(ncu), dim3(NT), LDS_BYTES, 0, p); CK(hipGetLastError());
    const double tw = now_s();
    while (*h_flag == 0) if (now_s() - tw > 10) { fprintf(stderr, "kernel did not start\n"); return 1; }
    CK(hipDeviceSynchronize());
    const u64 e1 = nv.energy_mj(); const double he1 = now_s();
    const u64 t0g = *(volatile u64*)h;
    std::vector<u64> rec((size_t)ncu * MAXQ * QREC), rec0(ncu * 2), pool(8); std::vector<unsigned> cu(2 * ncu);
    CK(hipMemcpy(rec.data(), d_rec, rec.size() * 8, hipMemcpyDeviceToHost)); CK(hipMemcpy(rec0.data(), d_rec0, rec0.size() * 8, hipMemcpyDeviceToHost));
    CK(hipMemcpy(pool.data(), d_pool, 64, hipMemcpyDeviceToHost)); CK(hipMemcpy(cu.data(), d_cu, ncu * 8, hipMemcpyDeviceToHost));
    int bad = 0; { std::vector<unsigned> u; for (int b = 0; b < ncu; b++) { if ((int)cu[2 * b + 1] != b % 8) bad++; u.push_back(cu[2 * b]); }
      std::sort(u.begin(), u.end()); bad += (int)(u.end() - std::unique(u.begin(), u.end())) * 1000; }
    int unfinished = 0;
    double total_ms = 0; std::string garr[2];
    for (int g = 0; g < ng; g++) {
      std::vector<double> pend_med, pend_max, pdur_med, pclk_med, pwork; std::vector<std::vector<double>> pclk_x(8);
      for (int ph = 0; ph < (int)kinds[g].size(); ph++) {
        std::vector<double> e, d, ck; std::vector<std::vector<double>> ckx(8); double wsum = 0;
        for (int s = 0; s < ncu; s++) {
          if (grp[s] != g) continue;
          const u64* r = &rec[((size_t)s * MAXQ + ph) * QREC];
          if (!r[0]) { unfinished++; continue; }
          const u64 ts = ph ? rec[((size_t)s * MAXQ + ph - 1) * QREC] : rec0[s * 2], cs = ph ? rec[((size_t)s * MAXQ + ph - 1) * QREC + 1] : rec0[s * 2 + 1];
          const double te = (r[0] - (double)t0g) * 1e-6, dt = (r[0] - (double)ts) * 1e-6; e.push_back(te); d.push_back(dt);
          if (r[0] > ts) { const double mhz = (double)(r[1] - cs) / (double)(r[0] - ts) * 1e3; ck.push_back(mhz); ckx[s % 8].push_back(mhz); }
          wsum += (double)r[2];
        }
        pend_med.push_back(medv(e)); pend_max.push_back(e.empty() ? -1 : *std::max_element(e.begin(), e.end())); pdur_med.push_back(medv(d)); pclk_med.push_back(medv(ck)); pwork.push_back(wsum);
        for (int x = 0; x < 8; x++) pclk_x[x].push_back(medv(ckx[x]));
        total_ms = std::max(total_ms, pend_max.back());
      }
      const std::string pre = g ? ",\"g1_" : ",\"";
      garr[g] = pre + "ph_kind\":" + jarr(kinds[g], "%d") + pre + "ph_quota\":" + jarr(quota[g], "%llu") + pre + "ph_end_med_ms\":" + jarr(pend_med, "%.3f") + pre + "ph_end_max_ms\":" + jarr(pend_max, "%.3f")
         + pre + "ph_dur_med_ms\":" + jarr(pdur_med, "%.4f") + pre + "ph_clk_med\":" + jarr(pclk_med, "%.1f") + pre + "ph_work\":" + jarr(pwork, "%.0f");
      std::string xs = pre + "ph_clk_xcd\":["; for (int x = 0; x < 8; x++) xs += (x ? "," : "") + jarr(pclk_x[x], "%.1f"); garr[g] += xs + "]";
    }
    std::vector<int> xa(8, 0); for (int b = 0; b < ncu; b++) if (!grp[b]) xa[b % 8]++;
    auto sm = nv.summary(he0, he1);
    const double J = (e1 - e0) * 1e-3;
    std::string out = "{\"bus\":\"" + std::string(D.bus) + "\",\"host\":\"" + D.host + "\",\"gpu_id\":\"" + D.host + ":" + D.uuid.substr(0, 8) + "\",\"gpu_arch\":\"" + D.name
      + "\",\"idx\":" + std::to_string(idx) + ",\"name\":\"" + name + "\",\"hr\":\"" + hrs + "\",\"data\":\"" + dstr + "\",\"pat\":\"" + pat + "\",\"patb\":\"" + patb + "\",\"hx\":\"" + hx + "\"";
    char buf[1600];
    snprintf(buf, sizeof buf, ",\"nh\":%d,\"xcd_cnt\":%s,\"pool_lim\":%s,\"pool_end\":%s,\"placement_errors\":%d,\"unfinished\":%d,\"reset_rsn\":\"0x%llx\",\"reset_ok\":%s,\"reset_mhz\":%.0f,\"reset_temp\":%.1f,"
             "\"total_ms\":%.3f,\"energy_J\":%.2f,\"host_s\":%.4f,\"P_W_counter\":%.2f,\"share4\":%.3f,\"w_max\":%.1f,\"temp\":%.1f,\"nph\":%d,\"fl_b\":%.0f",
             na, jarr(xa, "%d").c_str(), jarr(std::vector<u64>(p.lim, p.lim + 7), "%llu").c_str(), jarr(std::vector<u64>(pool.begin(), pool.begin() + 7), "%llu").c_str(), bad, unfinished,
             rs.rsn_or, (rs.rsn_or & 4) ? "false" : "true", rs.mhz_avg, rs.temp, total_ms, J, he1 - he0, J / (he1 - he0), sm.share4, sm.w_max, sm.temp, p.nph[0], FL_B);
    out += buf; out += garr[0] + garr[1];
    for (auto it = c.m.begin(); it != c.m.end(); ++it) if (it->first == "round" || it->first == "ev") out += ",\"" + it->first + "\":" + it->second;
    for (const char* k : {"arm", "X"}) { auto it = c.m.find(k); if (it != c.m.end()) out += std::string(",\"") + k + "\":\"" + it->second + "\""; }
    out += "}";
    std::cout << out << std::endl; idx++;
  }
  nv.stop(); return 0;
}
