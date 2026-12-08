// schedule.cu: fixed-work schedule player for the B200 power-limit study (schedule test G4). SYNTHETIC, kernel-level.
// Same MMA loop, copy loop and ruler as burst.cu, but a phase ends when this SM has done its WORK QUOTA, not at a time edge.
// So two schedules of the same total work can be compared by total time and energy.
// One persistent launch on all SMs (one CTA per SM). Each SM walks the phase list on its own.
//   warp 0  : MMA (Hq phases) and the timer for G phases.
//   warp 1  : ruler. FFMA chain in Hq phases (hr=all, as in burst.cu) and always on the 8 tracer SMs; it keeps no ring,
//             the per-phase clock comes from clock64 / globaltimer at the phase edges.
//   warps 2-7: copy (Cq phases): 16 x 512 B per warp step, ld.cg / st.cs over 2 x 8 GB (DRAM-bound, as burst.cu kind C).
//             FFMA (Fq/Fp): 4 chains x 256 FFMA per lane per unit (as burst.cu kind F). Chase (Pq/Pp): one dependent HBM chain
//             per warp, 8 hops per step over 2 GB (as burst.cu kind P). Fq quota in units, Pq quota in hops (per SM).
//             GEMV (Yq/Yp: 8 GB W in HBM, Zq/Zp: 32 MB W in L2), fed by a TMA ring as burst.cu kinds Y/Z: lane 0 of warps 2, 3 issue
//             16 KB tiles (2 rows of W) into 8 slots at smem 64-192 KB, warps 4-7 consume (x in registers, fp32 FMA, shuffle reduce).
//             Yq/Zq: quota in MB of W per SM; CTA b reads its own 1/148 of W (as burst.cu). Yp/Zp: the producers grab runs of
//             16 tiles from a global counter (one sweep of W, each tile once per wrap). Work = bytes of W read.
// Config lines on stdin, key=val: name= round= ev= data=urand|zero reset_s=2 hr=all|tracer
//   pat=<tokens>, comma-separated: Hq<batches per SM>, Cq<MB per SM>, G<ms> (idle), <k>x<A>:<B> (k pairs),
//   Hp / Cp / Fp / Pp / Yp / Zp = take work from a shared pool (pool=<H batches>:<C MB>[:<F units>:<P hops>[:<Y MB>:<Z MB>]], totals) until it is empty.
//   rk=<k> rw=<MB> (reuse, Y kinds only): W is read as windows of rw MB (default 32); each window is read rk times, then the next one
//   (k = 1 is a plain stream, large k is L2-resident). rk unset = plain Y. Quota mode: each CTA reads its own slice of each window.
//   nh=<n> and patb=<tokens>: blocks 0..n-1 run pat, the others run patb (two SM groups at the exact count n, no
//   green-context rounding). With pools, both groups drain the same work, so the split balances itself.
// Output: one JSON row per launch: total_ms (last SM to finish), energy, and per phase: median and max end time over SMs,
//   median duration, total work, median per-SM clock (MHz).
#include <iostream>
#include <cstring>
#include "ptx.cuh"
#include "common.cuh"
using namespace cap;

constexpr int NT = 256, BBYTES = 32768, ABYTES = 16384, SMEM_BYTES = 200 * 1024, MAXQ = 512, QREC = 5;   // rec: t_end, clk_end, work, -, -
enum { Q_G = 0, Q_H = 1, Q_C = 2, Q_HP = 3, Q_CP = 4, Q_F = 5, Q_FP = 6, Q_P = 7, Q_PP = 8, Q_Y = 9, Q_Z = 10, Q_YP = 11, Q_ZP = 12 };
constexpr u64 HGRAB = 64, CGRAB = 1ull << 20;   // pool grab size: 64 MMA batches, 1 MB of copy (r+w bytes)
constexpr u64 FGRAB = 16, PGRAB = 256;          // pool grab size: 16 FFMA units, 256 chase hops (per warp)
constexpr u64 CH_LINES = 1ull << 24;            // pointer chase: 2^24 lines of 128 B = 2 GB, full-period LCG chain (as burst.cu)
DEVI u64 gt_w() { return __shfl_sync(0xffffffffu, gt(), 0); }
constexpr size_t CBYTES = 8ull << 30;
constexpr size_t L2BYTES = 32ull << 20;    // Z: the first 32 MB of the copy source (L2-resident)
// TMA GEMV (as burst.cu): one row of W = 4096 bf16 = 8 KB; x at smem 48-56 KB (above the MMA tiles); ring of GV_S slots of 2 rows at 64-192 KB
constexpr int GV_ROW = 8192, GV_S = 8, GV_TILE = 2 * GV_ROW, GV_NP = 2, GV_NC = 4;
constexpr uint32_t GV_XOFF = 49152, GV_ROFF = 65536;
constexpr u64 GV_GRAB = 16;                // pool grab: 16 tiles = 256 KB of W
static_assert(GV_ROFF + GV_S * GV_TILE + 1023 <= SMEM_BYTES, "GEMV ring must fit in the dynamic smem");
static_assert(GV_XOFF + GV_ROW <= GV_ROFF, "x must not overlap the ring");
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {   // 1D TMA: global -> shared, completes tx bytes on bar
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

struct Params {
  int data, nph[2], nh, hruler, noprobe; const int* kind; const u64* quota; u64* pool; u64 poolH, poolC, poolF, poolP, poolY, poolZ, rk, rlt; const uint32_t* chase;   // quota: batches (Hq), bytes (Cq), ns (G)
  const unsigned char* tracer; const uint4* csrc; uint4* cdst;
  u64* t0; volatile u64* h_t0; volatile int* h_flag; u64* rec; u64* rec0; float* sink;
};

// TMA GEMV phase (Yq/Zq/Yp/Zp) of one light warp, the whole phase per call. Not inlined, so that it does not change the code of the MMA warp
// (the MMA issue loop is codegen-sensitive). Params fields go by value: a reference to the __grid_constant__ Params gave invalid local reads. gtile = the ring position of this warp; it goes on across phases (slot parity).
// Producer pi issues positions pi, pi + 2, ...; consumer c takes c, c + 4, ... (from producer c & 1). The end of the phase is the
// burst.cu handshake: the producer publishes its next position (s_gend), its consumers leave below it and acknowledge (s_gack).
__device__ __noinline__ void gemv_phase(u64* pool, const u64 poolY, const u64 poolZ, const u64 rk, const u64 rlt, const uint4* csrc, const int ph, const int kk, const int b, const int w, const int lane, uint8_t* smem, u64& gtile, float& gy,
    uint64_t* gfull, uint64_t* gempty, volatile u64* s_gend, volatile int* s_gendph, volatile int* s_gack, unsigned long long* s_cb, unsigned long long* s_cw, int* s_cdone,
    u64* rec, volatile int* s_ph, const u64* QUOTA) {
  const bool isY = kk == Q_Y || kk == Q_YP, pooled = kk == Q_YP || kk == Q_ZP;
  const u64 wt = (isY ? CBYTES : L2BYTES) / GV_TILE, nt = wt / gridDim.x, tb = (u64)b * nt; const uint32_t ring = smem_u32(smem) + GV_ROFF;
  if (w < 2 + GV_NP) {
    const int pi = w - 2;
    if (lane == 0) {
      const u64 nq = (QUOTA[ph] + GV_TILE - 1) / GV_TILE, nqp = (nq + GV_NP - 1 - pi) / GV_NP, lim = isY ? poolY : poolZ; u64 rc = 0, re = 0, ni = 0, rb = 0;   // rb: reuse window base of this grab
      const bool ru = isY && rk; const uint32_t ls = (uint32_t)(rlt / gridDim.x), lsk = ls * (uint32_t)rk;   // reuse: divide once per grab (pool) or in 32 bits (quota), not per tile in 64 bits   // nqp: this producer's share of the quota
      for (;;) {
        u64 tile;
        if (pooled) {
          if (rc == re) { const u64 old = atomicAdd((unsigned long long*)&pool[isY ? 4 : 5], (unsigned long long)GV_GRAB); if (old >= lim) break; rc = old; re = min(old + GV_GRAB, lim);
                          if (ru) rb = (old / (rlt * rk)) * rlt + old % rlt - old; }   // a grab stays inside one pass (rlt % GV_GRAB == 0)
          tile = ru ? (rb + rc) & (wt - 1) : rc % wt; rc++;
        } else {
          if (ni++ >= nqp) break;
          if (ru) { const uint32_t sl = (uint32_t)gtile; tile = ((u64)(sl / lsk) * rlt + (u64)b * ls + sl % ls) & (wt - 1); }   // sl: this CTA's stream position, goes on across phases
          else tile = tb + gtile % nt;
        }
        const int sl = (int)(gtile % GV_S);
        mbar_wait(&gempty[sl], (uint32_t)(((gtile / GV_S) & 1) ^ 1));
        mbar_arrive_expect_tx(&gfull[sl], GV_TILE);
        bulk_g2s(ring + sl * GV_TILE, (const uint8_t*)csrc + tile * GV_TILE, GV_TILE, &gfull[sl]);
        gtile += GV_NP;
      }
      s_gend[pi] = gtile; __threadfence_block(); s_gendph[pi] = ph;
      for (int c = pi; c < GV_NC; c += GV_NP) while (s_gack[c] != ph) {}
    }
    __syncwarp();
    gtile = __shfl_sync(0xffffffffu, gtile, 0);
  } else {
    const int c = w - 2 - GV_NP, pi = c & 1; uint4 xr[16]; const uint32_t xb = smem_u32(smem) + GV_XOFF + lane * 16; u64 nbytes = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[j].x), "=r"(xr[j].y), "=r"(xr[j].z), "=r"(xr[j].w) : "r"(xb + j * 512));
    for (;;) {
      const int sl = (int)(gtile % GV_S); const uint32_t par = (uint32_t)((gtile / GV_S) & 1); bool done = false;
      for (;;) {
        if (__shfl_sync(0xffffffffu, (int)mbar_try_wait(smem_u32(&gfull[sl]), par), 0)) break;
        if (s_gendph[pi] == ph && gtile >= s_gend[pi]) { done = true; break; }
      }
      if (__shfl_sync(0xffffffffu, (int)done, 0)) { if (lane == 0) { __threadfence_block(); s_gack[c] = ph; } __syncwarp(); break; }
#pragma unroll 1
      for (int r = 0; r < 2; r++) {
        const uint32_t rb = ring + sl * GV_TILE + r * GV_ROW + lane * 16;
        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) { uint4 v;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(rb + j * 512));
          g0 = fmaf(__uint_as_float(v.x << 16), __uint_as_float(xr[j].x << 16), g0); g0 = fmaf(__uint_as_float(v.x & 0xffff0000u), __uint_as_float(xr[j].x & 0xffff0000u), g0);
          g1 = fmaf(__uint_as_float(v.y << 16), __uint_as_float(xr[j].y << 16), g1); g1 = fmaf(__uint_as_float(v.y & 0xffff0000u), __uint_as_float(xr[j].y & 0xffff0000u), g1);
          g2 = fmaf(__uint_as_float(v.z << 16), __uint_as_float(xr[j].z << 16), g2); g2 = fmaf(__uint_as_float(v.z & 0xffff0000u), __uint_as_float(xr[j].z & 0xffff0000u), g2);
          g3 = fmaf(__uint_as_float(v.w << 16), __uint_as_float(xr[j].w << 16), g3); g3 = fmaf(__uint_as_float(v.w & 0xffff0000u), __uint_as_float(xr[j].w & 0xffff0000u), g3); }
        float y = (g0 + g1) + (g2 + g3);
#pragma unroll
        for (int o = 16; o; o >>= 1) y += __shfl_xor_sync(0xffffffffu, y, o);
        gy += y;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&gempty[sl]);
      gtile += GV_NC; nbytes += GV_TILE;
    }
    if (lane == 0) atomicAdd(&s_cw[ph], (unsigned long long)nbytes);
    __syncwarp();
  }
  if (lane == 0 && atomicAdd(&s_cdone[ph], 1) == (NT - 64) / 32 - 1) {   // as finish() in the kernel
    u64* r = rec + (u64)ph * QREC; r[0] = gt(); r[1] = clock64(); r[2] = s_cw[ph]; __threadfence_block(); *s_ph = ph + 1; }
  __syncwarp();
  while (*s_ph == ph) __nanosleep(500);
}

__global__ void __launch_bounds__(NT, 1) schedule_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* Bs = smem; uint8_t* As = smem + BBYTES;
  __shared__ uint64_t bar[2], fin, gfull[GV_S], gempty[GV_S]; __shared__ volatile u64 s_gend[GV_NP]; __shared__ volatile int s_gendph[GV_NP], s_gack[GV_NC]; __shared__ uint32_t s_tmem; __shared__ volatile int s_ph; __shared__ unsigned long long s_cb[MAXQ]; __shared__ unsigned s_sm;
  const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const unsigned seed = hash32(b * 1000003u + 12345u);
  for (int i = tid; i < BBYTES; i += NT) { unsigned short v = bf16_bits(i >> 1, p.data, 0.02f, seed); Bs[i] = (i & 1) ? (v >> 8) : (v & 0xff); }
  for (int i = tid; i < ABYTES; i += NT) { unsigned short v = bf16_bits(i >> 1, p.data, 0.02f, seed ^ 0x5bd1e995u); As[i] = (i & 1) ? (v >> 8) : (v & 0xff); }
  for (int i = tid; i < GV_ROW / 2; i += NT) *(unsigned short*)(smem + GV_XOFF + 2 * i) = bf16_bits(i, D_URAND, 0.f, 0x2c1b3c6du);   // GEMV x (as burst.cu)
  for (int i = tid; i < MAXQ; i += NT) s_cb[i] = 0;
  if (tid == 0) s_sm = smid();
  fence_proxy_async_smem();
  if (tid == 0) {
    s_ph = 0; mbar_init(&bar[0], 1); mbar_init(&bar[1], 1); mbar_init(&fin, 1);
    for (int i = 0; i < GV_S; i++) { mbar_init(&gfull[i], 1); mbar_init(&gempty[i], 1); }
    for (int i = 0; i < GV_NP; i++) { s_gend[i] = 0; s_gendph[i] = -1; }   // here, not in an if (tid < k): that form changed the MMA loop code
    for (int i = 0; i < GV_NC; i++) s_gack[i] = -1;
    fence_mbar_init();
    u64 tv = gt() + 400000ull; u64 old = atomicCAS(p.t0, 0ull, tv);
    if (old == 0ull) { *p.h_t0 = tv; __threadfence_system(); *p.h_flag = 1; __threadfence_system(); }
  }
  if (w == 0) { tmem_alloc(&s_tmem, 256); tmem_relinquish(); }
  tc_fence_before(); __syncthreads(); tc_fence_after();
  const u64 t0 = *(volatile u64*)p.t0;
  while (gt() < t0) {}
  u64* rec = p.rec + (u64)b * MAXQ * QREC;
  const int grp = b >= p.nh, NPH = p.nph[grp]; const int* KIND = p.kind + grp * MAXQ; const u64* QUOTA = p.quota + grp * MAXQ;
  __shared__ unsigned long long s_cw[MAXQ]; __shared__ int s_cdone[MAXQ];
  for (int i = tid; i < MAXQ; i += NT) { s_cw[i] = 0; s_cdone[i] = 0; }
  __syncthreads();
  if (tid == 0) { p.rec0[b * 2] = gt(); p.rec0[b * 2 + 1] = clock64(); }
  auto finish = [&](int ph, u64 work) {   // called by one lane: record the phase end, move the SM to the next phase
    u64* r = rec + (u64)ph * QREC; r[0] = gt(); r[1] = clock64(); r[2] = work; __threadfence_block(); s_ph = ph + 1; };
  if (w == 0) {
    constexpr uint32_t idesc = make_idesc_bf16(128, 256);
    const uint32_t tm = s_tmem;
    const uint64_t ad = make_sdesc_k_sw128(smem_u32(As)), bd = make_sdesc_k_sw128(smem_u32(Bs));
    uint32_t ph2[2] = {0, 0}, acc = 0; int q = 0; bool pend[2] = {false, false};
    auto batch = [&]() {
#pragma unroll 1
      for (int j = 0; j < 16; j++)
#pragma unroll
        for (int k = 0; k < 4; k++) { umma_bf16_ss_w(tm, ad + 2 * k, bd + 2 * k, idesc, acc); acc = 1; }
      umma_commit_w(&bar[q]); pend[q] = true;
      if (pend[q ^ 1]) { mbar_wait(&bar[q ^ 1], ph2[q ^ 1]); ph2[q ^ 1] ^= 1; pend[q ^ 1] = false; }
      q ^= 1;
    };
    auto drain = [&]() { for (int k = 0; k < 2; k++) if (pend[k]) { mbar_wait(&bar[k], ph2[k]); ph2[k] ^= 1; pend[k] = false; } };
    for (int ph = 0; ph < NPH; ph++) {
      const int k = KIND[ph]; const u64 qv = QUOTA[ph];
      if (k == Q_H) { u64 nb = 0; while (nb < qv) { batch(); nb++; } drain(); if (lane == 0) finish(ph, nb); __syncwarp(); }
      else if (k == Q_HP) {
        u64 nb = 0;
        for (;;) {
          u64 old = 0; if (lane == 0) old = atomicAdd((unsigned long long*)&p.pool[0], (unsigned long long)HGRAB);
          old = __shfl_sync(0xffffffffu, old, 0);
          if (old >= p.poolH) break;
          const u64 n = min(HGRAB, p.poolH - old);
          for (u64 i = 0; i < n; i++) batch();
          nb += n;
        }
        drain(); if (lane == 0) finish(ph, nb); __syncwarp(); }
      else if (k == Q_G) { const u64 te = gt_w() + qv; while (gt() < te) __nanosleep(1000); if (lane == 0) finish(ph, 0); __syncwarp(); }
      else { while (s_ph == ph) __nanosleep(500); }
    }
    umma_commit_w(&fin); mbar_wait(&fin, 0);
  } else if (w == 1) {   // ruler
    float x = 1.0f + lane * 1e-3f; const float a = 0.999999f, bb = 1e-6f; const bool tr = p.tracer[s_sm] != 0 && !p.noprobe;
    for (;;) {
      const int ph = s_ph; if (ph >= NPH) break;
      if (tr || ((KIND[ph] == Q_H || KIND[ph] == Q_HP) && p.hruler)) {
#pragma unroll
        for (int k = 0; k < 256; k++) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x) : "f"(a), "f"(bb));
      } else __nanosleep(1000);
    }
    if (x == 12345.f) p.sink[b] = x;
  } else {   // light workers: copy, FFMA, chase
    const int nw = NT - 64, gw = b * (nw / 32) + (w - 2), gnw = gridDim.x * (nw / 32); u64 it = 0;
    float f0 = 1.0f + lane * 1e-3f, f1 = f0 + 0.1f, f2 = f0 + 0.2f, f3 = f0 + 0.3f; const float fa = 0.999999f, fb = 1e-6f;
    uint32_t chi = (uint32_t)(hash32((unsigned)gw * 2654435761u + 99u) & (CH_LINES - 1));
    auto fstep = [&]() {   // one FFMA unit (as burst.cu K_FFMA)
#pragma unroll 1
      for (int s = 0; s < 4; s++) {
#pragma unroll
        for (int k = 0; k < 64; k++) { asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f0) : "f"(fa), "f"(fb)); asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f1) : "f"(fa), "f"(fb));
          asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f2) : "f"(fa), "f"(fb)); asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f3) : "f"(fa), "f"(fb)); }
      } };
    auto pstep = [&]() {   // 8 chase hops (as burst.cu K_CHASE)
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 8; j++) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(chi) : "l"(p.chase + (u64)chi * 32));
      }
      chi = __shfl_sync(0xffffffffu, chi, 0); };
    u64 gtile = (w < 2 + GV_NP) ? (u64)(w - 2) : (u64)(w - 2 - GV_NP); float gy = 0.f;
    for (;;) {
      const int ph = s_ph; if (ph >= NPH) break;
      const int kk = KIND[ph];
      if (kk >= Q_Y && kk <= Q_ZP) { gemv_phase(p.pool, p.poolY, p.poolZ, p.rk, p.rlt, p.csrc, ph, kk, b, w, lane, smem, gtile, gy, gfull, gempty, s_gend, s_gendph, s_gack, s_cb, s_cw, s_cdone, rec, &s_ph, QUOTA); continue; }
      if (kk == Q_FP || kk == Q_PP) {   // pooled FFMA / chase: each warp reserves a grab at a time; the last warp out ends the SM's phase
        const bool isf = kk == Q_FP; const u64 lim = isf ? p.poolF : p.poolP, grab = isf ? FGRAB : PGRAB, per = isf ? 1 : 8;
        for (;;) {
          u64 old = 0; if (lane == 0) old = atomicAdd((unsigned long long*)&p.pool[isf ? 2 : 3], (unsigned long long)grab);
          old = __shfl_sync(0xffffffffu, old, 0);
          if (old >= lim) break;
          const u64 n = min(grab, lim - old);
          for (u64 t = 0; t < n; t += per) { if (isf) fstep(); else pstep(); }
          if (lane == 0) atomicAdd(&s_cw[ph], n);
          __syncwarp();
        }
        if (lane == 0 && atomicAdd(&s_cdone[ph], 1) == nw / 32 - 1) finish(ph, s_cw[ph]);
        __syncwarp();
        while (s_ph == ph) __nanosleep(500);
        continue;
      }
      if (kk == Q_F || kk == Q_P) {   // per-SM quota: units (F) or hops (P); the step that reaches the quota ends the SM's phase
        const unsigned long long add = kk == Q_F ? 1 : 8;
        if (kk == Q_F) fstep(); else pstep();
        if (lane == 0) { const unsigned long long old = atomicAdd(&s_cb[ph], add); if (old < QUOTA[ph] && old + add >= QUOTA[ph]) finish(ph, old + add); }
        __syncwarp();
        continue;
      }
      if (KIND[ph] == Q_CP) {   // pooled copy: each warp reserves 1 MB (64 steps) at a time; the last warp out ends the SM's phase
        const uint8_t* src = (const uint8_t*)p.csrc; uint8_t* dst = (uint8_t*)p.cdst;
        for (;;) {
          u64 old = 0; if (lane == 0) old = atomicAdd((unsigned long long*)&p.pool[1], (unsigned long long)CGRAB);
          old = __shfl_sync(0xffffffffu, old, 0);
          if (old >= p.poolC) break;
          const u64 st0 = old / (16ull * 512 * 2), nst = (min(CGRAB, p.poolC - old) + 16ull * 512 * 2 - 1) / (16ull * 512 * 2);
          for (u64 t = 0; t < nst; t++) {
            uint4 v[16]; const u64 blk = (st0 + t) * 16;
#pragma unroll
            for (int j = 0; j < 16; j++) { const u64 off = (((blk + j) * 512) & (CBYTES - 1)) + lane * 16;
              asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w) : "l"(src + off)); }
#pragma unroll
            for (int j = 0; j < 16; j++) { const u64 off = (((blk + j) * 512) & (CBYTES - 1)) + lane * 16;
              asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst + off), "r"(v[j].x), "r"(v[j].y), "r"(v[j].z), "r"(v[j].w) : "memory"); }
          }
          if (lane == 0) atomicAdd(&s_cw[ph], nst * 16ull * 512 * 2);
          __syncwarp();
        }
        if (lane == 0 && atomicAdd(&s_cdone[ph], 1) == nw / 32 - 1) finish(ph, s_cw[ph]);
        __syncwarp();
        while (s_ph == ph) __nanosleep(500);
        continue;
      }
      if (KIND[ph] != Q_C) { __nanosleep(500); continue; }
      const u64 blk = ((u64)gw + it * (u64)gnw) * 16; uint4 v[16]; const uint8_t* src = (const uint8_t*)p.csrc; uint8_t* dst = (uint8_t*)p.cdst;
#pragma unroll
      for (int j = 0; j < 16; j++) { const u64 off = (((blk + j) * 512) & (CBYTES - 1)) + lane * 16;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w) : "l"(src + off)); }
#pragma unroll
      for (int j = 0; j < 16; j++) { const u64 off = (((blk + j) * 512) & (CBYTES - 1)) + lane * 16;
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst + off), "r"(v[j].x), "r"(v[j].y), "r"(v[j].z), "r"(v[j].w) : "memory"); }
      it++;
      if (lane == 0) {
        const unsigned long long add = 16ull * 512 * 2, old = atomicAdd(&s_cb[ph], add);
        if (old < QUOTA[ph] && old + add >= QUOTA[ph]) finish(ph, old + add);
      }
      __syncwarp();
    }
    if (f0 + f1 + f2 + f3 == 12345.f || chi == 0xffffffffu || gy == 12345.f) p.sink[b] = f0 + gy;   // keeps the FFMA chains and the chase live (never true)
  }
  __syncwarp();
  tc_fence_before(); __syncthreads(); tc_fence_after();
  if (w == 0) tmem_dealloc(s_tmem, 256);
}

// pointer-chase chain (as burst.cu): line i (128 B) holds the next line index of a full-period LCG mod 2^24
__global__ void fill_chase(uint32_t* c) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < CH_LINES; i += (u64)gridDim.x * blockDim.x)
    c[i * 32] = (uint32_t)((1664525ull * i + 1013904223ull) & (CH_LINES - 1));
}

// ---------------- host
static double now_s() { return Nvml::now(); }
template <class T> static std::string jarr(const std::vector<T>& v, const char* f) { std::string s = "["; char b[64]; for (size_t i = 0; i < v.size(); i++) { snprintf(b, sizeof b, f, v[i]); s += (i ? "," : ""); s += b; } return s + "]"; }
static double medv(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static bool parse_q(const std::string& s, std::vector<int>& kinds, std::vector<u64>& quota) {
  kinds.clear(); quota.clear();
  auto add = [&](const std::string& t) -> bool {
    if (t.size() > 2 && t[0] == 'H' && t[1] == 'q') { kinds.push_back(Q_H); quota.push_back((u64)atoll(t.c_str() + 2)); return true; }
    if (t.size() > 2 && t[0] == 'C' && t[1] == 'q') { kinds.push_back(Q_C); quota.push_back((u64)(atof(t.c_str() + 2) * 1048576.0)); return true; }
    if (t == "Hp") { kinds.push_back(Q_HP); quota.push_back(0); return true; }
    if (t == "Cp") { kinds.push_back(Q_CP); quota.push_back(0); return true; }
    if (t.size() > 2 && t[0] == 'F' && t[1] == 'q') { kinds.push_back(Q_F); quota.push_back((u64)atoll(t.c_str() + 2)); return true; }
    if (t.size() > 2 && t[0] == 'P' && t[1] == 'q') { kinds.push_back(Q_P); quota.push_back((u64)atoll(t.c_str() + 2)); return true; }
    if (t == "Fp") { kinds.push_back(Q_FP); quota.push_back(0); return true; }
    if (t == "Pp") { kinds.push_back(Q_PP); quota.push_back(0); return true; }
    if (t.size() > 2 && (t[0] == 'Y' || t[0] == 'Z') && t[1] == 'q') { kinds.push_back(t[0] == 'Y' ? Q_Y : Q_Z); quota.push_back((u64)(atof(t.c_str() + 2) * 1048576.0)); return true; }
    if (t == "Yp") { kinds.push_back(Q_YP); quota.push_back(0); return true; }
    if (t == "Zp") { kinds.push_back(Q_ZP); quota.push_back(0); return true; }
    if (t.size() > 1 && t[0] == 'G') { kinds.push_back(Q_G); quota.push_back((u64)(atof(t.c_str() + 1) * 1e6)); return true; }
    return false; };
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
  Dev D = init_dev(); const int nsm = D.nsm;
  CK(cudaFuncSetAttribute(schedule_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  Params P0; memset(&P0, 0, sizeof P0);
  u64* d_t0; CK(cudaMalloc(&d_t0, 8)); P0.t0 = d_t0;
  int* d_kind; CK(cudaMalloc(&d_kind, 2 * MAXQ * 4)); u64* d_q; CK(cudaMalloc(&d_q, 2 * MAXQ * 8)); u64* d_pool; CK(cudaMalloc(&d_pool, 64));
  unsigned char* d_tr; CK(cudaMalloc(&d_tr, 256));
  uint4 *d_cs, *d_cd; CK(cudaMalloc(&d_cs, CBYTES)); CK(cudaMalloc(&d_cd, CBYTES)); fill_bytes<<<1184, 256>>>((unsigned char*)d_cs, CBYTES, 0, D_URAND, 0.02f, 777u); CK(cudaDeviceSynchronize()); CK(cudaMemset(d_cd, 0, CBYTES));
  // E4 (toggle study): env WFILL replaces the GEMV W (the copy source, 8 GB; Z reads its first 32 MB).
  //   unset or "rnz": the default above (random bf16, |v| in [0.5,1));  "zero": all 0 bytes;  "file:<path>": the raw bytes of <path>, repeated to 8 GB.
  if (const char* wf = getenv("WFILL")) {
    std::string w(wf);
    if (w == "zero") CK(cudaMemset(d_cs, 0, CBYTES));
    else if (w.rfind("file:", 0) == 0) {
      FILE* f = fopen(w.c_str() + 5, "rb"); if (!f) { fprintf(stderr, "WFILL: cannot open %s\n", w.c_str() + 5); return 1; }
      fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET); if (n > CBYTES) n = CBYTES; n &= ~(size_t)4095;
      std::vector<unsigned char> hbuf(n); if (fread(hbuf.data(), 1, n, f) != n) { fprintf(stderr, "WFILL: short read\n"); return 1; } fclose(f);
      for (size_t o = 0; o < CBYTES; o += n) CK(cudaMemcpy((unsigned char*)d_cs + o, hbuf.data(), std::min(n, CBYTES - o), cudaMemcpyHostToDevice));
      fprintf(stderr, "WFILL: %zu bytes from %s, repeated to %zu\n", n, w.c_str() + 5, (size_t)CBYTES);
    } else if (w != "rnz") { fprintf(stderr, "WFILL: unknown %s\n", wf); return 1; }
    CK(cudaDeviceSynchronize());
  }
  u64* d_rec; CK(cudaMalloc(&d_rec, (size_t)nsm * MAXQ * QREC * 8)); u64* d_rec0; CK(cudaMalloc(&d_rec0, nsm * 16));
  float* d_sink; CK(cudaMalloc(&d_sink, nsm * 4));
  P0.kind = d_kind; P0.quota = d_q; P0.pool = d_pool; P0.tracer = d_tr; P0.csrc = d_cs; P0.cdst = d_cd; P0.rec = d_rec; P0.rec0 = d_rec0; P0.sink = d_sink;
  { uint32_t* d_ch; CK(cudaMalloc(&d_ch, CH_LINES * 128)); fill_chase<<<1184, 256>>>(d_ch); CK(cudaDeviceSynchronize()); P0.chase = d_ch; }
  volatile u64* h; CK(cudaHostAlloc((void**)&h, 256, cudaHostAllocMapped));
  u64* hd; CK(cudaHostGetDevicePointer((void**)&hd, (void*)h, 0));
  P0.h_t0 = hd; P0.h_flag = (volatile int*)(hd + 1); volatile int* h_flag = (volatile int*)(h + 1);
  // tracers: the lowest-numbered SM of each clock domain (indexed by %smid on the device)
  Part full = make_part(D, nsm); std::vector<unsigned char> tr(256, 0);
  Nvml nv; nv.start(D.nd);
  std::string line; int idx = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    Cfg c(line);
    const std::string hrs = c.s("hr", "all"), name = c.s("name", ""), dstr = c.s("data", "urand"), pat = c.s("pat", "Hq1000");
    std::vector<int> kinds[2]; std::vector<u64> quota[2];
    const std::string patb = c.s("patb", ""); const int nh = (int)c.d("nh", nsm);
    if (!parse_q(pat, kinds[0], quota[0]) || (nh < nsm && !parse_q(patb, kinds[1], quota[1]))) { fprintf(stderr, "bad pat %s / %s\n", pat.c_str(), patb.c_str()); return 1; }
    const int ng = nh < nsm ? 2 : 1;
    Params p = P0; p.data = data_kind(dstr); p.nh = nh; p.hruler = hrs == "all"; p.noprobe = hrs == "none";
    for (int g = 0; g < 2; g++) {
      p.nph[g] = g < ng ? (int)kinds[g].size() : 0;
      if (g < ng) { CK(cudaMemcpy(d_kind + g * MAXQ, kinds[g].data(), kinds[g].size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_q + g * MAXQ, quota[g].data(), quota[g].size() * 8, cudaMemcpyHostToDevice)); }
    }
    { std::vector<std::string> pv; std::stringstream ps(c.s("pool", "0:0")); std::string t; while (std::getline(ps, t, ':')) pv.push_back(t);
      while (pv.size() < 6) pv.push_back("0");
      p.poolH = (u64)atoll(pv[0].c_str()); p.poolC = (u64)(atof(pv[1].c_str()) * 1048576.0); p.poolF = (u64)atoll(pv[2].c_str()); p.poolP = (u64)atoll(pv[3].c_str());
      p.poolY = (u64)(atof(pv[4].c_str()) * 1048576.0) / GV_TILE; p.poolZ = (u64)(atof(pv[5].c_str()) * 1048576.0) / GV_TILE; }
    p.rk = (u64)c.d("rk", 0); p.rlt = (u64)(c.d("rw", 32) * 1048576.0) / GV_TILE;   // reuse: rk passes over each window of rw MB (Y kinds only; rk = 0: plain Y)
    if (p.rk && (p.rlt < (u64)nsm || p.rlt % GV_GRAB)) { fprintf(stderr, "bad rw\n"); return 1; }
    CK(cudaMemset(d_pool, 0, 64));
    std::fill(tr.begin(), tr.end(), 0); for (int d = 0; d < 8; d++) for (int s = 0; s < nsm; s++) if (D.dom_of[s] == d) { tr[s] = 1; break; }
    CK(cudaMemcpy(d_tr, tr.data(), 256, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_t0, 0, 8)); CK(cudaMemset(d_rec, 0, (size_t)nsm * MAXQ * QREC * 8)); CK(cudaDeviceSynchronize());
    const double reset_s = c.d("reset_s", 2.0);
    std::this_thread::sleep_for(std::chrono::duration<double>(reset_s));
    const double hr = now_s(); auto rs = nv.summary(hr - 0.1, hr);
    *h_flag = 0; nv.clear();
    const u64 e0 = nv.energy_mj(); const double he0 = now_s();
    schedule_kernel<<<nsm, NT, SMEM_BYTES, full.sA>>>(p); CK(cudaGetLastError());
    const double tw = now_s();
    while (*h_flag == 0) if (now_s() - tw > 10) { fprintf(stderr, "kernel did not start\n"); return 1; }
    CK(cudaStreamSynchronize(full.sA));
    const u64 e1 = nv.energy_mj(); const double he1 = now_s();
    const u64 t0g = *(volatile u64*)h;
    std::vector<u64> rec((size_t)nsm * MAXQ * QREC), rec0(nsm * 2), pool(6);
    CK(cudaMemcpy(rec.data(), d_rec, rec.size() * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(rec0.data(), d_rec0, rec0.size() * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(pool.data(), d_pool, 48, cudaMemcpyDeviceToHost));
    // per group and phase: end time over the group's SMs (median, max), duration and clock per SM (median), total work
    double total_ms = 0; std::string garr[2];
    for (int g = 0; g < ng; g++) {
      std::vector<double> pend_med, pend_max, pdur_med, pclk_med, pwork;
      const int s0 = g ? nh : 0, s1 = g ? nsm : nh;
      for (int ph = 0; ph < (int)kinds[g].size(); ph++) {
        std::vector<double> e, d, ck; double wsum = 0;
        for (int s = s0; s < s1; s++) {
          const u64* r = &rec[((size_t)s * MAXQ + ph) * QREC];
          const u64 ts = ph ? rec[((size_t)s * MAXQ + ph - 1) * QREC] : rec0[s * 2], cs = ph ? rec[((size_t)s * MAXQ + ph - 1) * QREC + 1] : rec0[s * 2 + 1];
          const double te = (r[0] - (double)t0g) * 1e-6, dt = (r[0] - (double)ts) * 1e-6; e.push_back(te); d.push_back(dt);
          if (r[0] > ts) ck.push_back((double)(r[1] - cs) / (double)(r[0] - ts) * 1e3); wsum += (double)r[2];
        }
        pend_med.push_back(medv(e)); pend_max.push_back(*std::max_element(e.begin(), e.end())); pdur_med.push_back(medv(d)); pclk_med.push_back(medv(ck)); pwork.push_back(wsum);
        total_ms = std::max(total_ms, pend_max.back());
      }
      const std::string pre = g ? ",\"g1_" : ",\"";
      garr[g] = pre + "ph_kind\":" + jarr(kinds[g], "%d") + pre + "ph_quota\":" + jarr(quota[g], "%llu") + pre + "ph_end_med_ms\":" + jarr(pend_med, "%.3f") + pre + "ph_end_max_ms\":" + jarr(pend_max, "%.3f")
         + pre + "ph_dur_med_ms\":" + jarr(pdur_med, "%.4f") + pre + "ph_clk_med\":" + jarr(pclk_med, "%.1f") + pre + "ph_work\":" + jarr(pwork, "%.0f");
    }
    auto sm = nv.summary(he0, he1);
    const double J = (e1 - e0) * 1e-3;
    std::string out = "{\"bus\":\"" + std::string(D.bus) + "\",\"idx\":" + std::to_string(idx) + ",\"name\":\"" + name + "\",\"hr\":\"" + hrs + "\",\"data\":\"" + dstr + "\",\"pat\":\"" + pat + "\",\"patb\":\"" + patb + "\"";
    char buf[1200];
    snprintf(buf, sizeof buf, ",\"nh\":%d,\"poolH\":%llu,\"poolC\":%llu,\"poolH_end\":%llu,\"poolC_end\":%llu,\"poolF\":%llu,\"poolP\":%llu,\"poolF_end\":%llu,\"poolP_end\":%llu,\"poolY_t\":%llu,\"poolZ_t\":%llu,\"poolY_end_t\":%llu,\"poolZ_end_t\":%llu,\"reset_rsn\":\"0x%llx\",\"reset_ok\":%s,\"total_ms\":%.3f,\"energy_J\":%.2f,\"host_s\":%.4f,\"P_W_counter\":%.2f,\"share4\":%.3f,\"temp\":%.1f,\"nph\":%d,\"rk\":%llu,\"rw_t\":%llu",
             nh, (unsigned long long)p.poolH, (unsigned long long)p.poolC, (unsigned long long)pool[0], (unsigned long long)pool[1],
             (unsigned long long)p.poolF, (unsigned long long)p.poolP, (unsigned long long)pool[2], (unsigned long long)pool[3],
             (unsigned long long)p.poolY, (unsigned long long)p.poolZ, (unsigned long long)pool[4], (unsigned long long)pool[5],
             (unsigned long long)rs.rsn_or, (rs.rsn_or & 4) ? "false" : "true", total_ms, J, he1 - he0, J / (he1 - he0), sm.share4, sm.temp, p.nph[0], (unsigned long long)p.rk, (unsigned long long)p.rlt);
    out += buf; out += garr[0] + garr[1];
    for (auto it = c.m.begin(); it != c.m.end(); ++it) if (it->first == "round" || it->first == "ev") out += ",\"" + it->first + "\":" + it->second;
    out += "}";
    std::cout << out << std::endl; idx++;
  }
  nv.stop(); return 0;
}
