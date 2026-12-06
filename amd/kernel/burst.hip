// burst.hip: pattern player for the MI300X power-limit study (the AMD port of kernel/burst.cu). SYNTHETIC, kernel-level.
// One persistent launch per trial plays a schedule of contiguous phases read with the device wall clock (wall_clock64, 100 MHz).
// One block per CU (64 KB of LDS -> 1 block per CU), NT = 768 threads = 12 waves:
//   waves 0-3  MFMA: one wave per SIMD (a CDNA CU has 4 SIMDs, each with its own matrix core), a batch = 64 x
//              v_mfma_f32_32x32x8_bf16 per wave (4 independent accumulators), operands in registers (random or zero bf16),
//              no memory traffic. The wave compares the wall clock with the next phase edge once per batch.
//   wave 4     ruler (clock probe): dependent v_fma_f32 chain when "on", else s_sleep; logs (wall ns, clock64, fma count)
//              to a per-CU ring every >= ring_us.
//   waves 5-11 workers: light work in the light phases (7 waves; the B200 kernel has 6 light warps).
// Block -> CU: blocks go round-robin over the 8 XCDs (block b runs on XCD b % 8; the host checks it with XCC_ID), so
// slot = b / 8 is the block's index inside its XCD. n= sets the CUs that run (spread evenly over the XCDs, or over xcds=);
// the other blocks exit at once, like the SMs outside the green context in the B200 kernel.
// Config lines on stdin, key=val (as in kernel/burst.cu):
//   name= round= data=urand|zero|normal n=<CUs> xcds=<d>.<d>.. gap=dense|sparse|quiet hr=all|tracer|none reset_s=2 ring_us=50 bin_us=100
//   pat=<tokens>: H<ms> heavy, G<ms> gap, <k>xH<ms>:G<ms>, and light phases (workers; the ruler follows the gap mode):
//     C copy over 2 x 8 GB (16 x 1 KB per wave step, nontemporal loads and stores), F FMA (4 chains per lane),
//     S LDS reads (ds_read_b128 over 48 KB), L reads of a 2 MB set (L2-resident in every XCD), N reads of a 64 MB set
//     (above L2, inside the 256 MB Infinity Cache), P pointer chase (one dependent chain per wave over 2 GB),
//     V GEMV on an 8 GB bf16 W (HBM), W GEMV on the first 2 MB of W (L2), X GEMV on the first 64 MB of W (Infinity Cache),
//     U the V loop with CU-owned rows (no CU reads the rows of another), M medium MFMA on mk= CUs (spread over the XCDs),
//     on all running CUs of the XCDs in mdom=<d>.<d>.., or on the first c_d CUs (slots) of each XCD d with mper=<c0>.<c1>...<c7>.
//   cuwin=<a>:<b> adds cu_win = [cu, xcd, slot, clock MHz, ruler FMA per us] of every running CU over a..b ms (bins inside it).
// Output: one JSON row per trial on stdout (the keys of kernel/burst.cu, plus fl_b = FLOP per batch); binned traces (float32,
//   [9 series][2 quantities][nbins]: XCD 0-7 + all CUs; clock MHz from clock64 / wall, ruler FMA per us) to <LM_OUT>/<LM_TAG>_<idx>.f32.
#include <iostream>
#include "common_amd.h"
using namespace cap;

typedef short v4s __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));   // native vector (HIP uint4 is a struct; nontemporal builtins need this)
constexpr int NT = 768, NMMA = 4, RULER = 4, W0 = 5, NWK = NT / 64 - W0;   // waves: 0-3 MFMA, 4 ruler, 5-11 workers
constexpr int LDS_BYTES = 65536;
constexpr int MAXPH = 4096, PHS = 5;          // per (CU, phase): batches, batches in first 2 ms, first batch t, last batch t, light units
constexpr int REC = 3;                        // ring record: t (ns), clock64, fma count
constexpr double FL_B = 64.0 * 2 * 32 * 32 * 8;   // FLOP per batch: 64 x MFMA 32x32x8
enum { K_GAP = 0, K_HEAVY = 1, K_COPY = 2, K_FFMA = 3, K_MED = 4, K_SMEM = 5, K_L2 = 7, K_CHASE = 8, K_GEMV_L = 9, K_GEMV_S = 10,
       K_GEMV_LR = 13, K_MALL = 14, K_GEMV_M = 15 };
constexpr size_t CBYTES = 8ull << 30;     // copy buffers (each of src, dst), GEMV W = the copy source
constexpr size_t L2SET = 2ull << 20;       // L2-resident set (L2 = 4 MB per XCD)
constexpr size_t MALLSET = 64ull << 20;    // Infinity-Cache-resident set (256 MB)
constexpr int GV_ROW = 8192;               // GEMV row: 4096 bf16 = 8 KB = 8 x 1 KB wave loads; x in LDS at 0..8 KB
constexpr int SMEM_OFF = 16384;            // S phase: 48 KB of LDS above x
constexpr u64 CH_LINES = 1ull << 24;       // pointer chase: 2^24 lines of 128 B = 2 GB, full-period LCG
enum { G_DENSE = 0, G_SPARSE = 1, G_QUIET = 2 };

struct Params {
  int data, nph, gapmode, hruler, noprobe; float sd; long long total_ns, ring_ns; unsigned rcap; int ncnt[8], mcnt[8];
  const long long* ph_end; const int* ph_kind; const u4* csrc; u4* cdst; const uint32_t* chase;
  u64* t0; volatile u64* h_t0; volatile int* h_flag;
  u64* phs; u64* ring; unsigned* rcount; unsigned* cuout; float* sink;
};

DEVI void fma_chain(float& x, float a, float b) { asm volatile("v_fma_f32 %0, %0, %1, %2" : "+v"(x) : "v"(a), "v"(b)); }
DEVI v4s opnd(int lane, int k, int data, float sd, unsigned seed) {
  v4s r; for (int j = 0; j < 4; j++) r[j] = (short)bf16_bits((size_t)(k * 64 + lane) * 4 + j, data, sd, seed); return r;
}

__global__ void __launch_bounds__(NT, 1) burst_kernel(Params p) {
  extern __shared__ uint8_t lds[];
  const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 6, lane = tid & 63;
  const unsigned xcc = xcc_id(), slot = b / 8;
  if (tid == 0) { p.cuout[2 * b] = cu_uid(); p.cuout[2 * b + 1] = xcc; }
  const bool active = (int)slot < p.ncnt[xcc];
  if (!active) return;
  const bool is_med = (int)slot < p.mcnt[xcc], tracer = slot == 0;
  for (int i = tid; i < GV_ROW / 2; i += NT) ((unsigned short*)lds)[i] = bf16_bits(i, D_URAND, 0.f, 0x2c1b3c6du);   // GEMV x
  for (int i = tid; i < (LDS_BYTES - SMEM_OFF) / 4; i += NT) ((unsigned*)(lds + SMEM_OFF))[i] = hash32(i);
  if (tid == 0) {
    u64 tv = gt() + 400000ull; u64 old = atomicCAS(p.t0, 0ull, tv);
    if (old == 0ull) { *p.h_t0 = tv; __threadfence_system(); *p.h_flag = 1; __threadfence_system(); }
  }
  __syncthreads();
  const u64 t0 = __atomic_load_n(p.t0, __ATOMIC_RELAXED), tend = t0 + (u64)p.total_ns;
  while (gt() < t0) {}
  if (w < NMMA) {
    const unsigned seed = hash32(b * 1000003u + 12345u + w * 7919u);
    const v4s A0 = opnd(lane, 0, p.data, p.sd, seed), B0 = opnd(lane, 1, p.data, p.sd, seed), A1 = opnd(lane, 2, p.data, p.sd, seed), B1 = opnd(lane, 3, p.data, p.sd, seed);
    const v4s A2 = opnd(lane, 4, p.data, p.sd, seed), B2 = opnd(lane, 5, p.data, p.sd, seed), A3 = opnd(lane, 6, p.data, p.sd, seed), B3 = opnd(lane, 7, p.data, p.sd, seed);
    v16f c0 = {}, c1 = {}, c2 = {}, c3 = {};
    int ph = 0; u64 pstart = t0, edge = t0 + (u64)p.ph_end[0]; int kind = p.ph_kind[0];
    u64 nb = 0, nb2 = 0, tf = 0, tl = 0; const u64 w2 = 2000000ull;
    auto mm = [&](int k) { return k == K_HEAVY || (k == K_MED && is_med); };
    auto flush = [&]() {
      if (lane == 0 && mm(kind) && nb) { u64* s = p.phs + ((u64)b * MAXPH + ph) * PHS;
        atomicAdd(s, nb); atomicAdd(s + 1, nb2); if (w == 0) { s[2] = tf; s[3] = tl; } }
      nb = nb2 = tf = tl = 0; };
    for (;;) {
      const u64 now = gt();
      if (now >= edge) {
        flush();
        if (++ph >= p.nph) break;
        pstart = edge; edge = t0 + (u64)p.ph_end[ph]; kind = p.ph_kind[ph];
        continue;
      }
      if (mm(kind)) {
#pragma unroll
        for (int r = 0; r < 16; r++) {
          c0 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(A0, B0, c0, 0, 0, 0); c1 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(A1, B1, c1, 0, 0, 0);
          c2 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(A2, B2, c2, 0, 0, 0); c3 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(A3, B3, c3, 0, 0, 0);
        }
        if (!tf) tf = now; tl = now; nb++; if (now - pstart < w2) nb2++;
      } else __builtin_amdgcn_s_sleep(8);
    }
    float acc = 0.f; for (int i = 0; i < 16; i++) acc += c0[i] + c1[i] + c2[i] + c3[i];
    if (acc == 12345.678f) p.sink[b] = acc;
  } else if (w == RULER) {
    float x = 1.0f + lane * 1e-3f; const float a = 0.999999f, bb = 1e-6f;
    const bool tr = tracer && !p.noprobe;
    u64* ring = p.ring + (u64)b * p.rcap * REC; unsigned nr = 0;
    u64 n = 0, nextw = t0; int ph = 0; u64 edge = t0 + (u64)p.ph_end[0]; int kind = p.ph_kind[0];
    for (;;) {
      const u64 now = gt();
      if (now >= tend) break;
      while (now >= edge && ph + 1 < p.nph) { ph++; edge = t0 + (u64)p.ph_end[ph]; kind = p.ph_kind[ph]; }
      const bool on = !p.noprobe && ((kind == K_HEAVY && (p.hruler || tr)) || (kind == K_MED && is_med) || p.gapmode == G_DENSE || (p.gapmode == G_SPARSE && tr));
      if (on) {
#pragma unroll 1
        for (int s = 0; s < 4; s++) {
#pragma unroll
          for (int k = 0; k < 256; k++) fma_chain(x, a, bb);
        }
        n += 4 * 256;
      } else __builtin_amdgcn_s_sleep(8);
      const u64 c = clock64(); const u64 g = gt();
      if (g >= nextw && nr < p.rcap) {
        if (lane == 0) { u64* r = ring + (u64)nr * REC; r[0] = g; r[1] = c; r[2] = n; }
        nr++; nextw = g + (u64)p.ring_ns;
      }
    }
    if (x == 12345.f) p.sink[b] = x;
    if (lane == 0) p.rcount[b] = nr;
  } else {   // workers
    const int wk = w - W0; int nact = 0; for (int d = 0; d < 8; d++) nact += p.ncnt[d];
    const u64 gw = (u64)b * NWK + wk, gnw = (u64)gridDim.x * NWK;   // global wave id over all blocks (inactive ones never run)
    float f0 = 1.f + tid * 1e-3f, f1 = f0 + .1f, f2 = f0 + .2f, f3 = f0 + .3f; const float a = 0.999999f, bb = 1e-6f; float gy = 0.f;
    int ph = 0; u64 edge = t0 + (u64)p.ph_end[0]; int kind = p.ph_kind[0]; u64 cnt = 0, it = 0; uint32_t chi = 0; unsigned sacc = 0;
    const uint8_t* src = (const uint8_t*)p.csrc;
    for (;;) {
      const u64 now = gt();
      if (now >= tend) break;
      if (now >= edge) {
        if (cnt && lane == 0) atomicAdd(p.phs + ((u64)b * MAXPH + ph) * PHS + 4, cnt);
        cnt = 0;
        while (now >= edge && ph + 1 < p.nph) { ph++; edge = t0 + (u64)p.ph_end[ph]; kind = p.ph_kind[ph]; }
        if (now >= edge) break;
      }
      if (kind == K_COPY) {   // 16 x 1 KB per wave step, nontemporal loads and stores over 8 GB; cnt = bytes read + written
        const u64 blk = (gw + it * gnw) * 16; u4 v[16];
#pragma unroll
        for (int j = 0; j < 16; j++) v[j] = __builtin_nontemporal_load((const u4*)(src + (((blk + j) * 1024) & (CBYTES - 1)) + lane * 16));
#pragma unroll
        for (int j = 0; j < 16; j++) __builtin_nontemporal_store(v[j], (u4*)((uint8_t*)p.cdst + (((blk + j) * 1024) & (CBYTES - 1)) + lane * 16));
        it++; cnt += 16ull * 1024 * 2;
      } else if (kind == K_SMEM) {   // ds_read_b128, 8 in flight per lane, 8 rounds per step over 48 KB; cnt = bytes read
#pragma unroll 1
        for (int r = 0; r < 8; r++) {
#pragma unroll
          for (int j = 0; j < 8; j++) { const uint32_t off = (uint32_t)(((it * 64 + r * 8 + j) * (u64)(NWK * 64 * 16) + (u64)(wk * 64 + lane) * 16) % (LDS_BYTES - SMEM_OFF));
            const u4 q = *(const volatile u4*)(lds + SMEM_OFF + (off & ~15u)); sacc ^= q.x ^ q.y ^ q.z ^ q.w; }
        }
        it++; cnt += 64ull * 16 * 64;
      } else if (kind == K_L2 || kind == K_MALL) {   // reads of a 2 MB (L2) or 64 MB (Infinity Cache) set, 16 x 1 KB per wave step; cnt = bytes read
        const u64 blk = (gw + it * gnw) * 16, msk = (kind == K_L2 ? L2SET : MALLSET) - 1; u4 v[16];
#pragma unroll
        for (int j = 0; j < 16; j++) v[j] = *(const u4*)(src + (((blk + j) * 1024) & msk) + lane * 16);
#pragma unroll
        for (int j = 0; j < 16; j++) sacc ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
        it++; cnt += 16ull * 1024;
      } else if (kind == K_GEMV_L || kind == K_GEMV_S || kind == K_GEMV_M || kind == K_GEMV_LR) {   // one 8 KB row of bf16 W per wave step, x from LDS, fp32 FMA, reduce; cnt = bytes of W
        const u64 rmask = (kind == K_GEMV_L || kind == K_GEMV_LR ? CBYTES : kind == K_GEMV_S ? L2SET : MALLSET) / GV_ROW - 1;
        const u64 nr = (CBYTES / GV_ROW) / (u64)nact, own = (u64)(slot * 8 + xcc);   // U: CU-owned rows (own = dense index of this CU)
        const u64 row = kind == K_GEMV_LR ? own % nact * nr + ((u64)wk + it * NWK) % nr : ((gw + it * gnw) & rmask);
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
        gy += y; it++; cnt += GV_ROW;
      } else if (kind == K_CHASE) {   // one dependent chain per wave (lane 0), 8 hops per step over 2 GB; cnt = hops
        if (it == 0) chi = (uint32_t)(hash32((unsigned)gw * 2654435761u + 99u) & (CH_LINES - 1));
        if (lane == 0) {
#pragma unroll
          for (int j = 0; j < 8; j++) chi = __builtin_nontemporal_load(p.chase + (u64)chi * 32);
        }
        chi = __shfl(chi, 0, 64); it++; cnt += 8;
      } else if (kind == K_FFMA) {   // 4 chains x 256 FMA per lane; cnt = FLOP of this wave
#pragma unroll 1
        for (int s = 0; s < 4; s++) {
#pragma unroll
          for (int k = 0; k < 64; k++) { fma_chain(f0, a, bb); fma_chain(f1, a, bb); fma_chain(f2, a, bb); fma_chain(f3, a, bb); }
        }
        cnt += 4ull * 256 * 2 * 64;
      } else __builtin_amdgcn_s_sleep(8);
    }
    if (cnt && lane == 0) atomicAdd(p.phs + ((u64)b * MAXPH + ph) * PHS + 4, cnt);
    if (f0 + f1 + f2 + f3 + gy == 12345.f || sacc == 0x9e3779b9u || chi == 0xffffffffu) p.sink[b] = f0 + gy + (float)sacc;
  }
}

__global__ void fill_chase(uint32_t* c) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < CH_LINES; i += (u64)gridDim.x * blockDim.x)
    c[i * 32] = (uint32_t)((1664525ull * i + 1013904223ull) & (CH_LINES - 1));
}

// ---------------- host
static double now_s() { return Smi::now(); }
static double med(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template <class T> static std::string jarr(const std::vector<T>& v, const char* f) { std::string s = "["; char b[64]; for (size_t i = 0; i < v.size(); i++) { snprintf(b, sizeof b, f, v[i]); s += (i ? "," : ""); s += b; } return s + "]"; }

static int kind_of(char k) {
  switch (k) { case 'H': return K_HEAVY; case 'C': return K_COPY; case 'F': return K_FFMA; case 'M': return K_MED; case 'S': return K_SMEM;
    case 'L': return K_L2; case 'N': return K_MALL; case 'P': return K_CHASE; case 'V': return K_GEMV_L; case 'W': return K_GEMV_S;
    case 'X': return K_GEMV_M; case 'U': return K_GEMV_LR; default: return K_GAP; }
}
static bool parse_pat(const std::string& s, std::vector<long long>& ends, std::vector<int>& kinds, bool merge = true) {
  ends.clear(); kinds.clear(); long long t = 0;
  auto add = [&](char k, double ms) { if (ms <= 0) return; t += (long long)(ms * 1e6 + 0.5); ends.push_back(t); kinds.push_back(kind_of(k)); };
  std::stringstream ss(s); std::string tok;
  while (std::getline(ss, tok, ',')) {
    auto x = tok.find('x');
    if (x != std::string::npos && x > 0 && isdigit(tok[0])) {
      const int k = atoi(tok.substr(0, x).c_str()); const std::string body = tok.substr(x + 1); auto c = body.find(':');
      if (c == std::string::npos) return false;
      const std::string A = body.substr(0, c), B = body.substr(c + 1);
      for (int i = 0; i < k; i++) { add(A[0], atof(A.c_str() + 1)); add(B[0], atof(B.c_str() + 1)); }
    } else if (!tok.empty() && strchr("HGCFMSLNPVWXU", tok[0])) add(tok[0], atof(tok.c_str() + 1));
    else return false;
  }
  if (!merge) return !ends.empty() && (int)ends.size() <= MAXPH;
  std::vector<long long> e2; std::vector<int> k2;
  for (size_t i = 0; i < ends.size(); i++) { if (!k2.empty() && k2.back() == kinds[i]) e2.back() = ends[i]; else { e2.push_back(ends[i]); k2.push_back(kinds[i]); } }
  ends = e2; kinds = k2; return !ends.empty() && (int)ends.size() <= MAXPH;
}
// spread n over the XCDs in xl (round-robin, at most per CUs each)
static std::vector<int> spread(int n, const std::vector<int>& xl, int per) {
  std::vector<int> c(8, 0); for (int i = 0; n > 0 && i < 8 * per; i++) { int d = xl[i % xl.size()]; if (c[d] < per) { c[d]++; n--; } } return c;
}

int main() {
  Dev D = init_dev();
  CK(hipFuncSetAttribute((const void*)burst_kernel, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_BYTES));
  const int ncu = D.ncu, per = ncu / 8;
  if (ncu % 8) { fprintf(stderr, "CU count %d is not a multiple of 8 XCDs\n", ncu); return 1; }
  const char* outdir = getenv("LM_OUT"); const char* tag = getenv("LM_TAG");
  const std::string od = outdir ? outdir : ".", tg = tag ? tag : "burst";
  const unsigned RCAP_MAX = 240000;
  Params P0; memset(&P0, 0, sizeof P0);
  u64* d_t0; CK(hipMalloc(&d_t0, 8)); P0.t0 = d_t0;
  long long* d_end; CK(hipMalloc(&d_end, MAXPH * 8)); int* d_kind; CK(hipMalloc(&d_kind, MAXPH * 4));
  u4 *d_cs, *d_cd; CK(hipMalloc(&d_cs, CBYTES)); CK(hipMalloc(&d_cd, CBYTES));
  fill_bf16<<<1216, 256>>>((unsigned short*)d_cs, CBYTES / 2, D_URAND, 0.f, 777u); CK(hipDeviceSynchronize()); CK(hipMemset(d_cd, 0, CBYTES));
  u64* d_phs; CK(hipMalloc(&d_phs, (size_t)ncu * MAXPH * PHS * 8));
  u64* d_ring; CK(hipMalloc(&d_ring, (size_t)ncu * RCAP_MAX * REC * 8));
  unsigned* d_rc; CK(hipMalloc(&d_rc, ncu * 4)); unsigned* d_cu; CK(hipMalloc(&d_cu, ncu * 8));
  float* d_sink; CK(hipMalloc(&d_sink, ncu * 4));
  uint32_t* d_ch; CK(hipMalloc(&d_ch, CH_LINES * 128)); fill_chase<<<1216, 256>>>(d_ch); CK(hipDeviceSynchronize());
  P0.ph_end = d_end; P0.ph_kind = d_kind; P0.csrc = d_cs; P0.cdst = d_cd; P0.chase = d_ch; P0.phs = d_phs; P0.ring = d_ring; P0.rcount = d_rc; P0.cuout = d_cu; P0.sink = d_sink;
  volatile u64* h; CK(hipHostMalloc((void**)&h, 256, hipHostMallocMapped)); memset((void*)h, 0, 256);
  u64* hd; CK(hipHostGetDevicePointer((void**)&hd, (void*)h, 0));
  P0.h_t0 = hd; P0.h_flag = (volatile int*)(hd + 1); volatile int* h_flag = (volatile int*)(h + 1);
  { hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1)); CK(hipMemcpy(d_cd, d_cs, CBYTES, hipMemcpyDeviceToDevice));
    CK(hipEventRecord(e0)); for (int i = 0; i < 10; i++) CK(hipMemcpyAsync(d_cd, d_cs, CBYTES, hipMemcpyDeviceToDevice)); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms; CK(hipEventElapsedTime(&ms, e0, e1)); fprintf(stderr, "# hipMemcpy D2D 8 GB: %.3g B/s (read + write)\n", 10.0 * 2 * CBYTES / (ms * 1e-3)); }
  const double off = gt_offset();
  Smi nv; nv.start(D.metrics);
  fprintf(stderr, "# gt offset %.6f\n", off);
  std::string line; int idx = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    Cfg c(line);
    const std::string name = c.s("name", ""), dstr = c.s("data", "urand"), gstr = c.s("gap", "sparse"), pat = c.s("pat", "G50,H100,G1000");
    std::vector<long long> ends; std::vector<int> kinds;
    if (!parse_pat(pat, ends, kinds, c.d("nomerge", 0) == 0)) { fprintf(stderr, "bad pat %s\n", pat.c_str()); return 1; }
    // running CUs: n spread over xcds= (default all 8)
    std::vector<int> xl; { const std::string xs = c.s("xcds", ""); if (xs.empty()) for (int d = 0; d < 8; d++) xl.push_back(d);
      else { std::stringstream ss(xs); std::string t; while (std::getline(ss, t, '.')) xl.push_back(atoi(t.c_str())); } }
    const int nreq = (int)c.d("n", ncu); const std::vector<int> nc = spread(nreq, xl, per); int nA = 0; for (int x : nc) nA += x;
    // medium MFMA CUs: mk spread over the running XCDs, or every running CU of the XCDs in mdom=
    const int mk = (int)c.d("mk", 0); const std::string mdoms = c.s("mdom", ""); std::vector<int> mc(8, 0), mdl;
    const std::string mpers = c.s("mper", "");
    if (!mpers.empty()) { if (mk || !mdoms.empty()) { fprintf(stderr, "mper with mk or mdom: %s\n", line.c_str()); return 1; }
      std::stringstream ss(mpers); std::string t; int d = 0; while (std::getline(ss, t, '.') && d < 8) { mc[d] = std::min(atoi(t.c_str()), nc[d]); if (mc[d]) mdl.push_back(d); d++; } }
    else if (!mdoms.empty()) { if (mk) { fprintf(stderr, "mdom and mk together: %s\n", line.c_str()); return 1; }
      std::stringstream ss(mdoms); std::string t; while (std::getline(ss, t, '.')) { const int d = atoi(t.c_str()); mdl.push_back(d); mc[d] = nc[d]; } }
    else if (mk) { std::vector<int> run; for (int d = 0; d < 8; d++) if (nc[d]) run.push_back(d); std::vector<int> m2 = spread(mk, run, per); for (int d = 0; d < 8; d++) mc[d] = std::min(m2[d], nc[d]); }
    Params p = P0; p.data = data_kind(dstr); p.sd = (float)c.d("sd", 0.02); p.nph = (int)ends.size();
    for (int d = 0; d < 8; d++) { p.ncnt[d] = nc[d]; p.mcnt[d] = mc[d]; }
    p.gapmode = gstr == "dense" ? G_DENSE : gstr == "quiet" ? G_QUIET : G_SPARSE;
    const std::string hrs = c.s("hr", "all"); p.hruler = hrs == "all"; p.noprobe = hrs == "none";
    p.total_ns = ends.back(); p.ring_ns = (long long)(c.d("ring_us", 50) * 1e3);
    p.rcap = (unsigned)std::min<double>(RCAP_MAX, p.total_ns / (double)p.ring_ns * 1.2 + 1000);
    const double bin_us = c.d("bin_us", 100);
    CK(hipMemcpy(d_end, ends.data(), ends.size() * 8, hipMemcpyHostToDevice)); CK(hipMemcpy(d_kind, kinds.data(), kinds.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemset(d_t0, 0, 8)); CK(hipMemset(d_phs, 0, (size_t)ncu * MAXPH * PHS * 8)); CK(hipMemset(d_rc, 0, ncu * 4)); CK(hipMemset(d_cu, 0xff, ncu * 8));
    CK(hipDeviceSynchronize());
    const double reset_s = c.d("reset_s", 2.0);
    std::this_thread::sleep_for(std::chrono::duration<double>(reset_s));
    const double hr = now_s(); auto rs = nv.summary(hr - 0.1, hr);
    *h_flag = 0; nv.clear();
    const u64 e0 = nv.energy_mj(); const double he0 = now_s();
    hipLaunchKernelGGL(burst_kernel, dim3(ncu), dim3(NT), LDS_BYTES, 0, p); CK(hipGetLastError());
    double tw = now_s();
    while (*h_flag == 0) if (now_s() - tw > 10) { fprintf(stderr, "kernel did not start\n"); return 1; }
    const u64 t0g = *(volatile u64*)h; const double h0 = t0g * 1e-9 - off;
    const double t0_wall = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count() - (now_s() - h0);
    CK(hipDeviceSynchronize());
    const u64 e1 = nv.energy_mj(); const double he1 = now_s();
    const double h1 = h0 + p.total_ns * 1e-9;
    std::vector<double> nt; std::vector<unsigned> nmhz, nmw, ntemp, nrsn, nmem; std::vector<std::vector<float>> ngfx(8);
    { std::lock_guard<std::mutex> l(nv.mu); for (auto& x : nv.s) if (x.t >= h0 - 0.05 && x.t <= h1 + 0.05) { nt.push_back((x.t - h0) * 1e3); nmhz.push_back(x.mhz); nmw.push_back(x.mw / 1000); ntemp.push_back(x.temp); nrsn.push_back((unsigned)x.reasons); nmem.push_back(x.memmhz); for (int d = 0; d < 8; d++) ngfx[d].push_back(x.gfx[d]); } }
    auto sm = nv.summary(h0, h1);
    std::vector<unsigned> rc(ncu); CK(hipMemcpy(rc.data(), d_rc, ncu * 4, hipMemcpyDeviceToHost));
    std::vector<unsigned> cu(2 * ncu); CK(hipMemcpy(cu.data(), d_cu, ncu * 8, hipMemcpyDeviceToHost));
    std::vector<u64> phs((size_t)ncu * MAXPH * PHS); CK(hipMemcpy(phs.data(), d_phs, phs.size() * 8, hipMemcpyDeviceToHost));
    std::vector<u64> ring((size_t)ncu * p.rcap * REC); CK(hipMemcpy(ring.data(), d_ring, ring.size() * 8, hipMemcpyDeviceToHost));
    // placement check: block b on XCD b % 8, one block per CU
    int bad_xcc = 0; { std::vector<unsigned> u; for (int b = 0; b < ncu; b++) { if ((int)cu[2 * b + 1] != b % 8) bad_xcc++; u.push_back(cu[2 * b]); }
      std::sort(u.begin(), u.end()); const int dup = (int)(u.end() - std::unique(u.begin(), u.end())); bad_xcc += dup * 1000; }
    std::vector<int> act; for (int b = 0; b < ncu; b++) if ((int)(b / 8) < nc[b % 8]) act.push_back(b);
    const double bin_ns = bin_us * 1e3; const int nbin = (int)std::ceil(p.total_ns / bin_ns);
    std::vector<float> sc((size_t)ncu * nbin, 0), sg((size_t)ncu * nbin, 0), sf((size_t)ncu * nbin, 0);
    double rsp = 0; long nrsp = 0; unsigned rmin = ~0u;
    for (int b : act) {
      const u64* r = &ring[(size_t)b * p.rcap * REC]; rmin = std::min(rmin, rc[b]);
      for (unsigned i = 1; i < rc[b]; i++) {
        const double g0 = (double)(r[(i - 1) * REC] - t0g), g1 = (double)(r[i * REC] - t0g), dg = g1 - g0;
        if (dg <= 0) continue; rsp += dg; nrsp++;
        const int k = (int)((g0 + g1) * 0.5 / bin_ns); if (k < 0 || k >= nbin) continue;
        sc[(size_t)b * nbin + k] += (float)(r[i * REC + 1] - r[(i - 1) * REC + 1]); sg[(size_t)b * nbin + k] += (float)dg;
        sf[(size_t)b * nbin + k] += (float)(r[i * REC + 2] - r[(i - 1) * REC + 2]);
      }
    }
    std::vector<float> tr9((size_t)9 * 2 * nbin, -1.f);
    { std::vector<std::vector<double>> vc(9), vf(9);
      for (int k = 0; k < nbin; k++) {
        for (int d = 0; d < 9; d++) { vc[d].clear(); vf[d].clear(); }
        for (int b : act) { const float g = sg[(size_t)b * nbin + k]; if (g <= 0) continue; const int d = b % 8;
          const double cm = sc[(size_t)b * nbin + k] / g * 1e3, fr = sf[(size_t)b * nbin + k] / g * 1e3;
          vc[d].push_back(cm); if (fr > 0) vf[d].push_back(fr); vc[8].push_back(cm); if (fr > 0) vf[8].push_back(fr); }
        for (int d = 0; d < 9; d++) { tr9[((size_t)d * 2 + 0) * nbin + k] = (float)med(vc[d]); tr9[((size_t)d * 2 + 1) * nbin + k] = (float)med(vf[d]); }
      } }
    char fn[512]; snprintf(fn, sizeof fn, "%s/%s_%04d.f32", od.c_str(), tg.c_str(), idx);
    { std::ofstream f(fn, std::ios::binary); f.write((const char*)tr9.data(), tr9.size() * 4); }
    std::vector<double> pb, pb2, pe0, pe1, plt;
    for (int i = 0; i < p.nph; i++) {
      { double lt = 0; for (int b : act) lt += phs[((size_t)b * MAXPH + i) * PHS + 4]; plt.push_back(lt); }
      if (kinds[i] != K_HEAVY && kinds[i] != K_MED) { pb.push_back(-1); pb2.push_back(-1); pe0.push_back(-1); pe1.push_back(-1); continue; }
      const double st = (i ? ends[i - 1] : 0), en = ends[i]; double s0 = 0, s2 = 0, m0 = 0, m1 = 0;
      for (int b : act) { const u64* s = &phs[((size_t)b * MAXPH + i) * PHS]; s0 += s[0]; s2 += s[1];
        if (s[0] && s[2]) { m0 = std::max(m0, ((double)(s[2] - t0g) - st) * 1e-3); m1 = std::max(m1, (en - (double)(s[3] - t0g)) * 1e-3); } }
      pb.push_back(s0); pb2.push_back(s2); pe0.push_back(m0); pe1.push_back(m1);
    }
    std::vector<std::pair<int, double>> smb;
    if (std::count(kinds.begin(), kinds.end(), (int)K_MED))
      for (int b : act) { double x = 0; for (int i = 0; i < p.nph; i++) if (kinds[i] == K_MED) x += phs[((size_t)b * MAXPH + i) * PHS]; smb.push_back({(int)cu[2 * b], x}); }
    std::sort(smb.begin(), smb.end());
    std::vector<int> smA, trsm, mdsm; std::vector<std::vector<int>> doms(8);
    for (int b : act) { smA.push_back((int)cu[2 * b]); doms[b % 8].push_back((int)cu[2 * b]); if (b / 8 == 0) trsm.push_back((int)cu[2 * b]); if ((int)(b / 8) < mc[b % 8]) mdsm.push_back((int)cu[2 * b]); }
    std::sort(smA.begin(), smA.end());
    const double Pj = (e1 - e0) / 1000.0 / (he1 - he0);
    std::string out; char bb[1400];
    snprintf(bb, sizeof bb, "{\"bus\":\"%s\",\"host\":\"%s\",\"gpu_id\":\"%s\",\"gpu_arch\":\"%s\",\"idx\":%d,\"name\":\"%s\",\"hr\":\"%s\",\"round\":%d,\"ev\":%d,\"data\":\"%s\",\"gap\":\"%s\",\"pat\":\"%s\",\"n_req\":%d,\"nA\":%d,\"xcd_cnt\":%s,"
             "\"reset_s\":%.2f,\"reset_rsn\":\"0x%llx\",\"reset_mhz\":%.0f,\"reset_temp\":%.1f,\"reset_w\":%.1f,\"reset_ok\":%s,\"placement_errors\":%d,"
             "\"total_ms\":%.3f,\"ring_us\":%.1f,\"ring_dt_us\":%.2f,\"ring_min\":%u,\"rcap\":%u,\"bin_us\":%.1f,\"nbin\":%d,\"trace\":\"%s\",\"fl_b\":%.0f,",
             D.bus, D.host.c_str(), (D.host + ":" + D.uuid.substr(0, 8)).c_str(), D.name.c_str(), idx, name.c_str(), hrs.c_str(), (int)c.d("round", -1), (int)c.d("ev", -1), dstr.c_str(), gstr.c_str(), pat.c_str(), nreq, nA, jarr(nc, "%d").c_str(),
             reset_s, rs.rsn_or, rs.mhz_avg, rs.temp, rs.w_avg, (rs.rsn_or & 4) ? "false" : "true", bad_xcc,
             p.total_ns * 1e-6, p.ring_ns * 1e-3, nrsp ? rsp / nrsp * 1e-3 : -1, rmin, p.rcap, bin_us, nbin, fn, FL_B);
    out = bb;
    snprintf(bb, sizeof bb, "\"t0_wall\":%.6f,", t0_wall); out += bb;
    snprintf(bb, sizeof bb, "\"P_W_counter\":%.2f,\"nvml_mhz\":%.1f,\"w_avg\":%.2f,\"w_max\":%.2f,\"share4\":%.4f,\"reasons\":\"0x%llx\",\"temp\":%.1f,\"nsamp\":%d,"
             "\"share_sthm\":%.4f,\"share_vrthm\":%.4f,\"share_hbmthm\":%.4f,\"share_prochot\":%.4f,",
             Pj, sm.mhz_avg, sm.w_avg, sm.w_max, sm.share4, sm.rsn_or, sm.temp, sm.n, sm.share_thm[0], sm.share_thm[1], sm.share_thm[2], sm.share_thm[3]);
    out += bb;
    std::vector<double> pst; for (int i = 0; i < p.nph; i++) pst.push_back((i ? ends[i - 1] : 0) * 1e-6);
    out += "\"ph_kind\":" + jarr(kinds, "%d") + ",\"ph_start_ms\":" + jarr(pst, "%.3f") + ",\"ph_batches\":" + jarr(pb, "%.0f") + ",\"ph_batches_2ms\":" + jarr(pb2, "%.0f") + ",\"ph_light\":" + jarr(plt, "%.0f") + ",\"mk\":" + std::to_string(mk) + ",\"med_sm\":" + jarr(mdsm, "%d");
    out += ",\"mdom\":" + jarr(mdl, "%d") + ",\"n_mma_sm\":" + std::to_string(mdsm.size()) + ",\"dom_variant\":\"XCD\"";
    { std::string ds = ",\"doms\":["; for (size_t d = 0; d < doms.size(); d++) ds += (d ? "," : "") + jarr(doms[d], "%d"); out += ds + "]"; }
    { std::string ms = ",\"m_batches_sm\":["; for (size_t i = 0; i < smb.size(); i++) { char q[48]; snprintf(q, sizeof q, "%s[%d,%.0f]", i ? "," : "", smb[i].first, smb[i].second); ms += q; } out += ms + "]"; }
    out += ",\"ph_edge0_us\":" + jarr(pe0, "%.1f") + ",\"ph_edge1_us\":" + jarr(pe1, "%.1f");
    // cuwin=<a>:<b> (ms from the launch): per running CU, mean clock MHz (clock64 / wall) and ruler FMA per us in that window
    { const std::string cw = c.s("cuwin", "");
      if (!cw.empty()) { const double wa = atof(cw.c_str()) * 1e6, wb = atof(cw.substr(cw.find(':') + 1).c_str()) * 1e6;
        std::string cs = ",\"cuwin_ms\":[" + std::to_string(wa * 1e-6) + "," + std::to_string(wb * 1e-6) + "],\"cu_win\":[";
        bool first = true;
        for (int b : act) { double C = 0, G = 0, F = 0;
          for (int k = (int)(wa / bin_ns); k < nbin && (k + 1) * bin_ns <= wb; k++) { C += sc[(size_t)b * nbin + k]; G += sg[(size_t)b * nbin + k]; F += sf[(size_t)b * nbin + k]; }
          char q[96]; snprintf(q, sizeof q, "%s[%d,%d,%d,%.1f,%.2f]", first ? "" : ",", (int)cu[2 * b], b % 8, b / 8, G > 0 ? C / G * 1e3 : -1.0, G > 0 ? F / G * 1e3 : -1.0);
          cs += q; first = false; }
        out += cs + "]"; } }
    out += ",\"tracer_sm\":" + jarr(trsm, "%d") + ",\"sm_a\":" + jarr(smA, "%d") + ",\"nomerge\":" + std::to_string((int)c.d("nomerge", 0));
    out += ",\"nv_t_ms\":" + jarr(nt, "%.2f") + ",\"nv_mhz\":" + jarr(nmhz, "%u") + ",\"nv_w\":" + jarr(nmw, "%u") + ",\"nv_temp\":" + jarr(ntemp, "%u") + ",\"nv_rsn\":" + jarr(nrsn, "%u") + ",\"nv_memmhz\":" + jarr(nmem, "%u");
    { std::string gs = ",\"nv_gfx_xcd\":["; for (int d = 0; d < 8; d++) gs += (d ? "," : "") + jarr(ngfx[d], "%.0f"); out += gs + "]"; }
    out += "}";
    puts(out.c_str()); fflush(stdout); idx++;
  }
  nv.stop(); return 0;
}
