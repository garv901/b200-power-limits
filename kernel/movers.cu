// movers.cu: data movement between the domains of one B200 (plans/data_movement_energy.md). SYNTHETIC, kernel-level.
//
// Every process first finds the die of each 4 KB chunk of its own 4 GB buffer and the die of each SM, by latency
// (CUDA 13.1 has no locality-domain API): SMs of clock domain D0 read 2 cold lines of every chunk; the cycles split in two tiers.
// Die X = the die of D0. The tiers of D2 SMs confirm it; a sample from every SM gives the die of each SM.
//
// Config lines on stdin (key=val). mode=topo: one topology row (clusters -> GPCs, address granule, chase latency curves).
// mode=move (default): one launch of T ms with one CTA per SM (256 threads, 200 KB smem):
//   warp 0 = MMA (the H loop of burst.cu: 64 x tcgen05 M128 N256 K16 bf16 per batch, 2 commits in flight) on SMs of hsm=
//   warp 1 = clock probe (clock64 + globaltimer at the window edges and every ring_us; no FFMA)
//   warps 2-7 = movers on SMs of msm=, kind=:
//     ldg  ld.global.cg.v4 (each warp: 2 chunks of 4 KB per step)      stg  st.global.cs.v4 (same addressing)
//     tld  TMA 1D bulk global->smem, 5 slots of 4 KB per warp           tst  TMA 1D bulk smem->global (bulk_group, <= 5 pending)
//     lds  ld.shared.v4 over 64 KB                                      tcl  tcgen05.ld 32x32b.x32 (TMEM -> registers)
//     tcp  tcgen05.cp 128x256b (smem -> TMEM, 4 KB per op)
//   src=near|far|mix: the chunks of the reader's own die, of the other die, or all chunks in address order (= cudaMalloc).
//   ws=hbm (disjoint slices of the 4 GB buffer, 7/8 of each die's chunks) | l2 (a set of l2mb MB per die, read by all readers).
//   duty=<pct>: each mover warp sleeps (100 - duty) / duty of its step time after each step (rate limiter).
//   lat=near|far: one SM of D0 (excluded from msm/hsm) runs a cold 2-line chunk chase in the last 1/8 of the die's chunks (loaded latency).
//   SM sets: all, none, X, Y, dom.<d>.<d>, cnt.<n> (n SMs round-robin over the domains), cntX.<n>, cntY.<n>, rest (msm only: not in hsm).
//   data=urand|zero (MMA tiles), fill=urand|zero|const (the 4 GB buffer and the store source), T=<ms>, w0/w1 (window fractions).
// Output: one JSON row per line on stdout; clock trace float32 [9][nbin] (8 domains + all SMs) to $LM_OUT/<LM_TAG>_<idx>.f32.
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include "ptx.cuh"
#include "common.cuh"
using namespace cap;

constexpr int NT = 256, SMEM_BYTES = 200 * 1024, BBYTES = 32768, ABYTES = 16384;
constexpr uint32_t CHUNK = 4096, STG_OFF = 65536, NSTG = 32;   // staging: 32 x 4 KB at smem 64-192 KB
constexpr size_t BUF = 4ull << 30;
constexpr uint32_t NCH = (uint32_t)(BUF / CHUNK);
constexpr int NW = 6, SLOTS = 5;   // mover warps 2..7; TMA slots per warp (6 x 5 x 4 KB = 120 KB)
constexpr int OUTN = 10;           // per CTA: bytes_win, batches_win, clk0, gt0, clk1, gt1, lat_cyc, lat_n, bytes_all, smid
enum { MV_NONE = 0, MV_LDG, MV_STG, MV_TLD, MV_TST, MV_LDS, MV_TCL, MV_TCP, MV_DSM, MV_MC, MV_HLD, NKIND };
static const char* KN[] = {"none", "ldg", "stg", "tld", "tst", "lds", "tcl", "tcp", "dsm", "mc", "hld"};
constexpr size_t HBUF = 1ull << 30;   // pinned, mapped host buffer (kind hld, lat=host, copy rows)

DEVI uint32_t ldcg32(const void* p) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI u64 ldcg64(const void* p) { u64 v; asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEVI u64 clk() { u64 c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
DEVI uint32_t use32(uint32_t v) { uint32_t r; asm volatile("add.u32 %0, %1, 1;" : "=r"(r) : "r"(v) : "memory"); return r; }   // waits for v
DEVI u64 use64(u64 v) { u64 r; asm volatile("add.u64 %0, %1, 1;" : "=l"(r) : "l"(v) : "memory"); return r; }
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEVI uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI uint32_t mapa_u32(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void cl_sync() { asm volatile("barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;" ::: "memory"); }
DEVI void bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar, uint16_t m) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;" :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "h"(m) : "memory");
}
DEVI void mbar_arrive_remote(uint32_t a) { asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(a) : "memory"); }
DEVI bool mbar_wait_until(uint64_t* bar, uint32_t ph, u64 deadline) { const uint32_t a = smem_u32(bar); while (!mbar_try_wait(a, ph)) if (gt() > deadline) return false; return true; }
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}

// ============================================================ topology kernels
// 2 cold lines (offset 0 and off2 + (v & mask)) of each chunk; cycles to lat[i]. CTAs whose SM has slot >= 0 probe chunks [slot*per, ...).
__global__ void __launch_bounds__(32, 1) k_lat(const uint8_t* buf, const int* sm_slot, const uint32_t* chunks, uint32_t nchunks, uint32_t per,
                                              uint32_t off2, unsigned mask, uint16_t* lat, u64* cg /* per slot: clk, gt */) {
  extern __shared__ uint8_t s_[];
  if (threadIdx.x) return;
  s_[0] = 0;
  const int slot = sm_slot[smid()];
  if (slot < 0) return;
  const uint32_t a = (uint32_t)slot * per, b = min(nchunks, a + per);
  const u64 c0 = clk(), g0 = gt(); uint32_t acc = 0;
  for (uint32_t i = a; i < b; i++) {
    const uint8_t* p = buf + (u64)chunks[i] * CHUNK;
    const u64 t0 = clk();
    const uint32_t v = ldcg32(p); const uint32_t v2 = ldcg32(p + off2 + (v & mask));
    acc += use32(v2);
    const u64 t1 = clk();
    { const u64 dd = t1 - t0; lat[i] = (uint16_t)(dd > 65535ull ? 65535ull : dd); }
  }
  cg[2 * slot] = clk() - c0; cg[2 * slot + 1] = gt() - g0;
  if (acc == 0x12345u) lat[0] = 0;
}
// stream reads of [0, n) bytes by all CTAs (evicts L2)
__global__ void k_flush(const uint4* p, size_t n, unsigned* sink) {
  uint32_t a = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 16; i += (size_t)gridDim.x * blockDim.x) { uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i)); a ^= v.x ^ v.w; }
  if (a == 0x9e3779b9u) *sink = a;
}
__global__ void k_cluster(int* out, long long spin) {
  extern __shared__ uint8_t s_[];
  if (threadIdx.x == 0) { s_[0] = 1; out[blockIdx.x] = (int)smid(); const u64 t = gt(); while ((long long)(gt() - t) < spin) {} }
}
__global__ void k_write_chain(uint8_t* buf, const u64* order, uint32_t n) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) *(u64*)(buf + order[i]) = order[(i + 1) % n];
}
__global__ void __launch_bounds__(32, 1) k_chase(const uint8_t* buf, int target, u64 start, uint32_t nwarm, uint32_t ntime, u64* out) {
  extern __shared__ uint8_t s_[];
  if (threadIdx.x) return;
  s_[0] = 0;
  if ((int)smid() != target) return;
  u64 o = start;
  for (uint32_t i = 0; i < nwarm; i++) o = ldcg64(buf + o);
  o = use64(o) - 1;
  const u64 c0 = clk(), g0 = gt();
  for (uint32_t i = 0; i < ntime; i++) o = ldcg64(buf + o);
  o = use64(o) - 1;
  const u64 c1 = clk(), g1 = gt();
  out[0] = c1 - c0; out[1] = g1 - g0; out[2] = o;
}
__global__ void k_fill(uint32_t* p, size_t nw, int kind) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nw; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t v = 0;
    if (kind == 1) v = (uint32_t)bf16_bits(2 * i, D_URAND, 0.f, 777u) | ((uint32_t)bf16_bits(2 * i + 1, D_URAND, 0.f, 777u) << 16);
    else if (kind == 2) v = 0x3F803F80u;   // bf16 1.0 pairs
    p[i] = v;
  }
}

// ============================================================ move kernel
struct MP {
  int kind, data, fill, duty; u64 total_ns, w0_ns, w1_ns, ring_ns; unsigned rcap, mask;
  uint8_t* buf; const uint32_t* arr;
  const unsigned char *sm_mma, *sm_mv, *sm_lat; const unsigned *sm_off, *sm_len, *sm_rot;
  u64* t0; volatile u64* h_t0; volatile int* h_flag;
  u64* out; u64* ring; unsigned* rcount; float* sink; int tcols;
  int cl, lat_host; const uint8_t* hbuf; unsigned hmask;   // cluster size; latency probe on host memory; host buffer (device pointer), chunk mask
};
DEVI u64 gt_w() { return __shfl_sync(0xffffffffu, gt(), 0); }

__global__ void __launch_bounds__(NT, 1) move_kernel(const __grid_constant__ MP p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* Bs = smem; uint8_t* As = smem + BBYTES;
  __shared__ uint64_t bar[2], fin, bmv[NW * SLOTS], emv[NW * SLOTS]; __shared__ uint32_t s_tmem; __shared__ unsigned s_sm;
  const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  if (tid == 0) s_sm = smid();
  const unsigned seed = hash32(b * 1000003u + 12345u);
  for (int i = tid; i < BBYTES; i += NT) { unsigned short v = bf16_bits(i >> 1, p.data, 0.02f, seed); Bs[i] = (i & 1) ? (v >> 8) : (v & 0xff); }
  for (int i = tid; i < ABYTES; i += NT) { unsigned short v = bf16_bits(i >> 1, p.data, 0.02f, seed ^ 0x5bd1e995u); As[i] = (i & 1) ? (v >> 8) : (v & 0xff); }
  for (int i = tid; i < (int)(NSTG * CHUNK / 4); i += NT) {   // staging area: the store source / tcgen05.cp source / ld.shared region
    uint32_t v = p.fill == 0 ? 0u : p.fill == 2 ? 0x3F803F80u : (uint32_t)bf16_bits(2 * i, D_URAND, 0.f, seed) | ((uint32_t)bf16_bits(2 * i + 1, D_URAND, 0.f, seed) << 16);
    *(uint32_t*)(smem + STG_OFF + 4 * i) = v;
  }
  fence_proxy_async_smem();
  if (tid == 0) {
    mbar_init(&bar[0], 1); mbar_init(&bar[1], 1); mbar_init(&fin, 1);
    for (int i = 0; i < NW * SLOTS; i++) { mbar_init(&bmv[i], 1); mbar_init(&emv[i], p.cl); }
    fence_mbar_init();
    u64 tv = gt() + 400000ull; u64 old = atomicCAS(p.t0, 0ull, tv);
    if (old == 0ull) { *p.h_t0 = tv; __threadfence_system(); *p.h_flag = 1; __threadfence_system(); }
  }
  if (w == 0) { tmem_alloc(&s_tmem, p.tcols); tmem_relinquish(); }
  tc_fence_before(); __syncthreads(); tc_fence_after();
  if (p.cl > 1) cl_sync();   // peers' smem and barriers ready
  const u64 t0 = *(volatile u64*)p.t0, tend = t0 + p.total_ns, tw0 = t0 + p.w0_ns, tw1 = t0 + p.w1_ns;
  const unsigned sm = s_sm;
  u64* out = p.out + (u64)b * OUTN;
  if (tid == 0) out[9] = sm;
  while (gt() < t0) {}
  if (w == 0) {   // ---------------- MMA (burst.cu H loop)
    if (p.sm_mma[sm]) {
      constexpr uint32_t idesc = make_idesc_bf16(128, 256);
      const uint32_t tm = s_tmem;
      const uint64_t ad = make_sdesc_k_sw128(smem_u32(As)), bd = make_sdesc_k_sw128(smem_u32(Bs));
      uint32_t ph2[2] = {0, 0}, acc = 0; int q = 0; bool pend[2] = {false, false}; u64 nb = 0;
      for (;;) {
        const u64 now = gt_w();
        if (now >= tend) break;
#pragma unroll 1
        for (int j = 0; j < 16; j++)
#pragma unroll
          for (int k = 0; k < 4; k++) { umma_bf16_ss_w(tm, ad + 2 * k, bd + 2 * k, idesc, acc); acc = 1; }
        umma_commit_w(&bar[q]); pend[q] = true;
        if (pend[q ^ 1]) { mbar_wait(&bar[q ^ 1], ph2[q ^ 1]); ph2[q ^ 1] ^= 1; pend[q ^ 1] = false; }
        q ^= 1;
        if (now >= tw0 && now < tw1) nb++;
      }
      for (int k = 0; k < 2; k++) if (pend[k]) { mbar_wait(&bar[k], ph2[k]); ph2[k] ^= 1; pend[k] = false; }
      if (lane == 0) out[1] = nb;
    }
    umma_commit_w(&fin); mbar_wait(&fin, 0);
  } else if (w == 1) {   // ---------------- clock probe
    u64* ring = p.ring + (u64)b * p.rcap * 2; unsigned nr = 0; bool g0 = false, g1 = false; u64 nextw = t0;
    for (;;) {
      const u64 c = clk(), g = gt();
      if (g >= tw0 && !g0) { g0 = true; if (lane == 0) { out[2] = c; out[3] = g; } }
      if (g >= tw1 && !g1) { g1 = true; if (lane == 0) { out[4] = c; out[5] = g; } }
      if (g >= nextw && nr < p.rcap) { if (lane == 0) { ring[2 * nr] = g; ring[2 * nr + 1] = c; } nr++; nextw = g + p.ring_ns; }
      if (g >= tend) break;
      __nanosleep(1000);
    }
    if (lane == 0) p.rcount[b] = nr;
  } else if (p.sm_lat[sm]) {   // ---------------- loaded latency probe (warp 2, lane 0)
    if (w == 2 && lane == 0) {
      const unsigned off = p.sm_off[sm], len = p.sm_len[sm]; unsigned j = 0; u64 cyc = 0, n = 0; uint32_t acc = 0, ln = 0;
      for (;;) {
        const u64 g = gt();
        if (g >= tend) break;
        const uint8_t* q = (p.lat_host ? p.hbuf + (u64)(p.arr[off + j] & p.hmask) * CHUNK : p.buf + (u64)p.arr[off + j] * CHUNK) + (ln & 15) * 128;
        if (++j >= len) { j = 0; ln++; }
        const u64 c0 = clk();
        const uint32_t v = ldcg32(q); const uint32_t v2 = ldcg32(q + 2048 + (v & p.mask));
        acc += use32(v2);
        const u64 c1 = clk();
        if (g >= tw0 && g < tw1) { cyc += c1 - c0; n++; }
      }
      out[6] = cyc; out[7] = n;
      if (acc == 0x12345u) p.sink[b] = (float)acc;
    }
  } else if (p.sm_mv[sm] && p.kind != MV_NONE) {   // ---------------- movers, warps 2..7
    const int wi = w - 2; const unsigned off = p.sm_off[sm], len = p.sm_len[sm]; unsigned j = (p.sm_rot[sm] + wi) % (len ? len : 1);
    auto nextc = [&]() { const uint32_t c = p.arr[off + j]; j += NW; if (j >= len) j -= len; return c; };
    u64 bw = 0, ball = 0; uint32_t acc = 0;
    const int duty = p.duty;
    auto limit = [&](u64 st) { if (duty < 100) { const u64 now = gt(); const u64 until = now + (now - st) * (u64)(100 - duty) / (u64)duty; while (gt() < until) __nanosleep(500); } };
    if (p.kind == MV_LDG || p.kind == MV_STG || p.kind == MV_HLD) {
      const bool st = p.kind == MV_STG;
      uint8_t* const bb = p.kind == MV_HLD ? (uint8_t*)p.hbuf : p.buf; const uint32_t cm = p.kind == MV_HLD ? p.hmask : 0xffffffffu;
      uint4 sv[8];
#pragma unroll
      for (int k = 0; k < 8; k++) sv[k] = *(const uint4*)(smem + STG_OFF + ((wi * 8 + k) * 512 + lane * 16) % (NSTG * CHUNK));
      for (;;) {
        const u64 now = gt_w();
        if (now >= tend) break;
        const uint32_t c0 = nextc(), c1 = nextc();
        uint8_t* q0 = bb + (u64)(c0 & cm) * CHUNK + lane * 16; uint8_t* q1 = bb + (u64)(c1 & cm) * CHUNK + lane * 16;
        if (!st) {
          uint4 v[16];
#pragma unroll
          for (int k = 0; k < 8; k++) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[k].x), "=r"(v[k].y), "=r"(v[k].z), "=r"(v[k].w) : "l"(q0 + k * 512));
#pragma unroll
          for (int k = 0; k < 8; k++) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[8 + k].x), "=r"(v[8 + k].y), "=r"(v[8 + k].z), "=r"(v[8 + k].w) : "l"(q1 + k * 512));
#pragma unroll
          for (int k = 0; k < 16; k++) acc ^= v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
        } else {
#pragma unroll
          for (int k = 0; k < 8; k++) asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(q0 + k * 512), "r"(sv[k].x), "r"(sv[k].y), "r"(sv[k].z), "r"(sv[k].w) : "memory");
#pragma unroll
          for (int k = 0; k < 8; k++) asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(q1 + k * 512), "r"(sv[k].x), "r"(sv[k].y), "r"(sv[k].z), "r"(sv[k].w) : "memory");
        }
        ball += 2 * CHUNK; if (now >= tw0 && now < tw1) bw += 2 * CHUNK;
        limit(now);
      }
    } else if (p.kind == MV_TLD) {
      if (lane == 0) {
        const uint32_t base = smem_u32(smem) + STG_OFF + wi * SLOTS * CHUNK; uint64_t* bs = &bmv[wi * SLOTS];
        uint32_t par = 0; bool iss[SLOTS] = {}; int s = 0;
        for (;;) {
          const u64 now = gt();
          if (now >= tend) break;
          if (iss[s]) { mbar_wait(&bs[s], (par >> s) & 1); par ^= 1u << s; ball += CHUNK; if (now >= tw0 && now < tw1) bw += CHUNK; }
          const uint32_t c = nextc();
          mbar_arrive_expect_tx(&bs[s], CHUNK); bulk_g2s(base + s * CHUNK, p.buf + (u64)c * CHUNK, CHUNK, &bs[s]); iss[s] = true;
          s = (s + 1 == SLOTS) ? 0 : s + 1;
          limit(now);
        }
        for (int k = 0; k < SLOTS; k++) { if (iss[s]) { mbar_wait(&bs[s], (par >> s) & 1); par ^= 1u << s; } s = (s + 1 == SLOTS) ? 0 : s + 1; }
      }
    } else if (p.kind == MV_TST) {
      if (lane == 0) {
        const uint32_t base = smem_u32(smem) + STG_OFF + wi * SLOTS * CHUNK; int s = 0;
        for (;;) {
          const u64 now = gt();
          if (now >= tend) break;
          const uint32_t c = nextc();
          bulk_s2g(p.buf + (u64)c * CHUNK, base + s * CHUNK, CHUNK); bulk_commit(); bulk_wait<SLOTS>();
          ball += CHUNK; if (now >= tw0 && now < tw1) bw += CHUNK;
          s = (s + 1 == SLOTS) ? 0 : s + 1;
          limit(now);
        }
        bulk_wait<0>();
      }
    } else if (p.kind == MV_LDS) {   // as burst.cu S: 8 rounds x 8 ld.shared.v4 per lane per step over the 128 KB staging area
      const uint32_t sb = smem_u32(smem) + STG_OFF; const int wt = tid - 64; u64 it = 0;
      for (;;) {
        const u64 now = gt_w();
        if (now >= tend) break;
#pragma unroll 1
        for (int r = 0; r < 8; r++) {
#pragma unroll
          for (int k = 0; k < 8; k++) { const uint32_t o = (uint32_t)(((it * 64 + r * 8 + k) * (u64)(NW * 32 * 16) + (u64)wt * 16) & (NSTG * CHUNK - 1)); uint32_t x0, x1, x2, x3;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(sb + o)); acc ^= x0 ^ x1 ^ x2 ^ x3; }
        }
        it++; ball += 64ull * 16 * 32; if (now >= tw0 && now < tw1) bw += 64ull * 16 * 32;
        limit(now);
      }
    } else if (p.kind == MV_TCL) {   // as burst.cu T: tcgen05.ld 32x32b.x32 x2 per round, columns 256..511 of the warp's lane quadrant
      const uint32_t ta = s_tmem + ((uint32_t)((w & 3) * 32) << 16) + 256u;
      for (;;) {
        const u64 now = gt_w();
        if (now >= tend) break;
#pragma unroll 1
        for (int r = 0; r < 4; r++) {
          uint32_t r0[32], r1[32]; const uint32_t c0 = (uint32_t)(r * 2) * 32;
          tmem_ld32(ta + c0, r0); tmem_ld32(ta + c0 + 32, r1); tmem_ld_wait();
#pragma unroll
          for (int k = 0; k < 32; k++) acc ^= r0[k] ^ r1[k];
        }
        ball += 8ull * 4096; if (now >= tw0 && now < tw1) bw += 8ull * 4096;
        limit(now);
      }
    } else if (p.kind == MV_TCP) {   // tcgen05.cp 128x256b: 8 ops (32 KB) then commit + wait
      uint32_t par = 0; uint64_t* bb = &bmv[wi * SLOTS];
      for (;;) {
        const u64 now = gt_w();
        if (now >= tend) break;
#pragma unroll
        for (int k = 0; k < 8; k++) sf_cp_128x256b(s_tmem + 256u + (uint32_t)(((wi * 8 + k) & 31) * 8), smem_u32(smem) + STG_OFF + (uint32_t)(((wi * 8 + k) & 31) * CHUNK));
        umma_commit_w(bb); mbar_wait(bb, par); par ^= 1;
        ball += 8ull * CHUNK; if (now >= tw0 && now < tw1) bw += 8ull * CHUNK;
        limit(now);
      }
    } else if (p.kind == MV_DSM) {   // ld.shared::cluster.v4 from the staging area of a peer CTA (cl 2: the other SM of the TPC; else rank ^ cl/2)
      const uint32_t rk = cl_rank(), peer = p.cl == 2 ? (rk ^ 1u) : (rk ^ (uint32_t)(p.cl / 2));
      const uint32_t sb = mapa_u32(smem_u32(smem) + STG_OFF, peer); const int wt = tid - 64; u64 it = 0;
      for (;;) {
        const u64 now = gt_w();
        if (now >= tend) break;
#pragma unroll 1
        for (int r = 0; r < 8; r++) {
#pragma unroll
          for (int k = 0; k < 8; k++) { const uint32_t o = (uint32_t)(((it * 64 + r * 8 + k) * (u64)(NW * 32 * 16) + (u64)wt * 16) & (NSTG * CHUNK - 1)); uint32_t x0, x1, x2, x3;
            asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(sb + o)); acc ^= x0 ^ x1 ^ x2 ^ x3; }
        }
        it++; ball += 64ull * 16 * 32; if (now >= tw0 && now < tw1) bw += 64ull * 16 * 32;
        limit(now);
      }
    } else if (p.kind == MV_MC) {   // TMA 1D bulk load with multicast to all CTAs of the cluster; rank 0 issues; bytes = bytes landed in this CTA's smem
      if (lane == 0) {
        const uint32_t rk = cl_rank(); const uint16_t msk = (uint16_t)((1u << p.cl) - 1u);
        const uint32_t base = smem_u32(smem) + STG_OFF + wi * SLOTS * CHUNK; uint64_t* fb = &bmv[wi * SLOTS]; uint64_t* eb = &emv[wi * SLOTS];
        uint32_t fpar = 0, epar = 0; const u64 dl = tend + 2000000ull;
        for (int s = 0; s < SLOTS; s++) mbar_arrive_expect_tx(&fb[s], CHUNK);
        if (rk == 0) for (int s = 0; s < SLOTS; s++) bulk_g2s_mc(base + s * CHUNK, p.buf + (u64)nextc() * CHUNK, CHUNK, &fb[s], msk);
        int s = 0;
        for (;;) {
          if (!mbar_wait_until(&fb[s], (fpar >> s) & 1, dl)) break;
          fpar ^= 1u << s;
          const u64 now = gt();
          ball += CHUNK; if (now >= tw0 && now < tw1) bw += CHUNK;
          mbar_arrive_expect_tx(&fb[s], CHUNK);
          mbar_arrive_remote(mapa_u32(smem_u32(&eb[s]), 0));
          if (rk == 0 && now < tend) {
            if (!mbar_wait_until(&eb[s], (epar >> s) & 1, dl)) break;
            epar ^= 1u << s;
            bulk_g2s_mc(base + s * CHUNK, p.buf + (u64)nextc() * CHUNK, CHUNK, &fb[s], msk);
            limit(now);
          }
          s = (s + 1 == SLOTS) ? 0 : s + 1;
        }
      }
    }
    if (acc == 0x9e3779b9u) p.sink[b] = (float)acc;
    // per-warp byte counts: TMA kinds count on lane 0 only, the others are identical in every lane (count once)
    if (lane == 0) { atomicAdd((unsigned long long*)&out[0], (unsigned long long)bw); atomicAdd((unsigned long long*)&out[8], (unsigned long long)ball); }
  }
  __syncwarp();
  tc_fence_before(); __syncthreads(); tc_fence_after();
  if (p.cl > 1) cl_sync();   // no CTA leaves while a peer may still read its smem or signal its barriers
  if (w == 0) tmem_dealloc(s_tmem, p.tcols);
}

// ============================================================ host
static double now_s() { return Nvml::now(); }
template <class T> static double medv(std::vector<T> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return (double)v[v.size() / 2]; }
template <class T> static std::string jarr(const std::vector<T>& v, const char* f) { std::string s = "["; char b[64]; for (size_t i = 0; i < v.size(); i++) { snprintf(b, sizeof b, f, v[i]); s += (i ? "," : ""); s += b; } return s + "]"; }

struct Topo {
  std::vector<uint8_t> chunk_die;         // 0 = die X (die of D0), 1 = die Y, per chunk of the buffer
  std::vector<int> sm_die;                // per SM id (-1 = not seen)
  std::vector<double> sm_near_cyc, sm_far_cyc, sm_mhz;
  std::vector<int> dom_die;               // majority die of each clock domain
  std::vector<uint32_t> X, Y;             // chunk lists in address order
  double cA_near = 0, cA_far = 0, agreeB = 0, mhzA = 0; int nprobeA = 0, nprobeB = 0; std::string json;
};

static int g_nsm = 148;
// run k_lat with the SMs of `sms` (slot = index) over `chunks`; returns cycles per chunk and the mean probe MHz
static std::vector<uint16_t> run_lat(const uint8_t* buf, const std::vector<int>& sms, const std::vector<uint32_t>& chunks, unsigned mask, double* mhz, uint32_t off2 = 2048) {
  std::vector<int> slot(256, -1); for (size_t i = 0; i < sms.size(); i++) slot[sms[i]] = (int)i;
  int* d_slot; uint32_t* d_ch; uint16_t* d_lat; u64* d_cg;
  CK(cudaMalloc(&d_slot, 256 * 4)); CK(cudaMalloc(&d_ch, chunks.size() * 4)); CK(cudaMalloc(&d_lat, chunks.size() * 2)); CK(cudaMalloc(&d_cg, sms.size() * 16));
  CK(cudaMemcpy(d_slot, slot.data(), 256 * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_ch, chunks.data(), chunks.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(d_lat, 0, chunks.size() * 2)); CK(cudaMemset(d_cg, 0, sms.size() * 16));
  const uint32_t per = (uint32_t)((chunks.size() + sms.size() - 1) / sms.size());
  k_lat<<<g_nsm, 32, SMEM_BYTES>>>(buf, d_slot, d_ch, (uint32_t)chunks.size(), per, off2, mask, d_lat, d_cg); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<uint16_t> lat(chunks.size()); CK(cudaMemcpy(lat.data(), d_lat, chunks.size() * 2, cudaMemcpyDeviceToHost));
  std::vector<u64> cg(sms.size() * 2); CK(cudaMemcpy(cg.data(), d_cg, cg.size() * 8, cudaMemcpyDeviceToHost));
  if (mhz) { double s = 0; int n = 0; for (size_t i = 0; i < sms.size(); i++) if (cg[2 * i + 1]) { s += cg[2 * i] * 1e3 / cg[2 * i + 1]; n++; } *mhz = n ? s / n : -1; }
  CK(cudaFree(d_slot)); CK(cudaFree(d_ch)); CK(cudaFree(d_lat)); CK(cudaFree(d_cg));
  return lat;
}
// 2-means on the cycles (log scale): returns threshold and the two centers
static void two_means(const std::vector<uint16_t>& v, double& thr, double& lo, double& hi) {
  std::vector<double> s; s.reserve(v.size()); for (auto x : v) if (x) s.push_back(log((double)x));
  std::sort(s.begin(), s.end()); lo = s[s.size() / 10]; hi = s[s.size() * 9 / 10];
  for (int it = 0; it < 50; it++) { const double t = 0.5 * (lo + hi); double a = 0, b = 0; size_t na = 0, nb = 0; for (double x : s) if (x < t) { a += x; na++; } else { b += x; nb++; } if (na) lo = a / na; if (nb) hi = b / nb; }
  thr = exp(0.5 * (lo + hi)); lo = exp(lo); hi = exp(hi);
}

static Topo classify(Dev& D, uint8_t* buf, unsigned mask) {
  Topo T; std::vector<uint32_t> all(NCH); std::iota(all.begin(), all.end(), 0u);
  std::vector<int> sA = D.doms[0], sB = D.doms[2]; T.nprobeA = (int)sA.size(); T.nprobeB = (int)sB.size();
  double mA, mB;
  const auto lA = run_lat(buf, sA, all, mask, &mA);
  const auto lB = run_lat(buf, sB, all, mask, &mB);   // pass A swept 4 GB, so the head of the buffer is out of L2 again
  double thr, lo, hi; two_means(lA, thr, lo, hi); T.cA_near = lo; T.cA_far = hi; T.mhzA = mA;
  // a chunk is kept only when both passes put it in opposite tiers (near for one die's SMs, far for the other); else chunk_die = 2 (not used)
  double thrB, loB, hiB; two_means(lB, thrB, loB, hiB);
  T.chunk_die.resize(NCH); size_t agree = 0, nb = 0;
  for (uint32_t i = 0; i < NCH; i++) {
    const bool nA = lA[i] && lA[i] < thr, fA = lA[i] >= thr, nB = lB[i] && lB[i] < thrB, fB = lB[i] >= thrB;
    T.chunk_die[i] = (nA && fB) ? 0 : (fA && nB) ? 1 : 2;
    if (lA[i] && lB[i]) { nb++; agree += T.chunk_die[i] != 2; }
  }
  T.agreeB = nb ? (double)agree / nb : -1;
  for (uint32_t i = 0; i < NCH; i++) if (T.chunk_die[i] < 2) (T.chunk_die[i] ? T.Y : T.X).push_back(i);
  // every SM: 192 chunks of its own (disjoint between SMs), from the first 3/4 of the buffer (out of L2 after pass B)
  std::vector<int> sms(D.nsm); std::vector<uint32_t> samp; const uint32_t per = 192;
  { std::vector<int> ids; for (int s = 0; s < 256; s++) if (D.dom_of[s] >= 0) ids.push_back(s); sms = ids; }
  for (size_t k = 0; k < sms.size(); k++) for (uint32_t i = 0; i < per; i++) samp.push_back((uint32_t)(((u64)i * sms.size() + k) * 37 % (NCH * 3ull / 4)));
  double mS; const auto lS = run_lat(buf, sms, samp, mask, &mS);
  T.sm_die.assign(256, -1); T.sm_near_cyc.assign(256, -1); T.sm_far_cyc.assign(256, -1);
  for (size_t k = 0; k < sms.size(); k++) {
    std::vector<double> cx, cy;
    for (uint32_t i = 0; i < per; i++) { const size_t q = k * per + i; if (!lS[q] || T.chunk_die[samp[q]] == 2) continue; (T.chunk_die[samp[q]] ? cy : cx).push_back(lS[q]); }
    const double mx = medv(cx), my = medv(cy); const int s = sms[k];
    T.sm_die[s] = mx < my ? 0 : 1; T.sm_near_cyc[s] = std::min(mx, my); T.sm_far_cyc[s] = std::max(mx, my);
  }
  T.dom_die.assign(D.doms.size(), -1);
  for (size_t d = 0; d < D.doms.size(); d++) { int c0 = 0, c1 = 0; for (int s : D.doms[d]) (T.sm_die[s] == 0 ? c0 : c1)++; T.dom_die[d] = c0 >= c1 ? 0 : 1; }
  char b[512];
  snprintf(b, sizeof b, "\"cls_nX\":%zu,\"cls_nY\":%zu,\"cls_near_cyc\":%.1f,\"cls_far_cyc\":%.1f,\"cls_nearB_cyc\":%.1f,\"cls_farB_cyc\":%.1f,\"cls_mhzA\":%.1f,\"cls_mhzB\":%.1f,\"cls_mhzS\":%.1f,\"cls_agreeB\":%.5f,\"cls_probeA\":%d,\"cls_probeB\":%d",
           T.X.size(), T.Y.size(), lo, hi, loB, hiB, mA, mB, mS, T.agreeB, T.nprobeA, T.nprobeB);
  T.json = b;
  std::vector<int> sd; std::vector<double> sn, sf; for (int s = 0; s < 256; s++) if (T.sm_die[s] >= 0) { sd.push_back(T.sm_die[s]); sn.push_back(T.sm_near_cyc[s]); sf.push_back(T.sm_far_cyc[s]); }
  T.json += ",\"sm_ids\":" + jarr(sms, "%d") + ",\"sm_die\":" + jarr(sd, "%d") + ",\"sm_near_cyc\":" + jarr(sn, "%.0f") + ",\"sm_far_cyc\":" + jarr(sf, "%.0f") + ",\"dom_die\":" + jarr(T.dom_die, "%d");
  // cycle histograms of pass A and B (bins of 16 cycles up to 2048)
  std::vector<unsigned> hA(128, 0), hB(128, 0); for (uint32_t i = 0; i < NCH; i++) { hA[std::min(127, lA[i] / 16)]++; hB[std::min(127, lB[i] / 16)]++; }
  T.json += ",\"histA16\":" + jarr(hA, "%u") + ",\"histB16\":" + jarr(hB, "%u");
  fprintf(stderr, "# classify: X %zu Y %zu chunks, near %.0f far %.0f cyc (thr %.0f), agree B %.4f, dom_die %s\n", T.X.size(), T.Y.size(), lo, hi, thr, T.agreeB, jarr(T.dom_die, "%d").c_str());
  return T;
}

// SM set parser
static std::vector<int> smset(const std::string& s, Dev& D, Topo& T, const std::vector<int>& excl, const std::vector<int>& hsm) {
  std::vector<int> ids; for (int x = 0; x < 256; x++) if (D.dom_of[x] >= 0) ids.push_back(x);
  auto ex = [&](int x) { return std::count(excl.begin(), excl.end(), x) > 0; };
  std::vector<int> r;
  auto rr = [&](int die, int n) { std::vector<std::vector<int>> by(D.doms.size()); for (size_t d = 0; d < D.doms.size(); d++) if (die < 0 || T.dom_die[d] == die) for (int x : D.doms[d]) if (!ex(x)) by[d].push_back(x);
    for (size_t i = 0; (int)r.size() < n; i++) { bool any = false; for (size_t d = 0; d < by.size() && (int)r.size() < n; d++) if (i < by[d].size()) { r.push_back(by[d][i]); any = true; } if (!any) break; } };
  if (s == "all") { for (int x : ids) if (!ex(x)) r.push_back(x); }
  else if (s == "none") {}
  else if (s == "X" || s == "Y") { for (int x : ids) if (!ex(x) && T.sm_die[x] == (s == "Y")) r.push_back(x); }
  else if (s == "rest") { for (int x : ids) if (!ex(x) && !std::count(hsm.begin(), hsm.end(), x)) r.push_back(x); }
  else if (s.rfind("dom.", 0) == 0) { std::stringstream ss(s.substr(4)); std::string t; while (std::getline(ss, t, '.')) { const int d = atoi(t.c_str()); if (d >= 0 && d < (int)D.doms.size()) for (int x : D.doms[d]) if (!ex(x)) r.push_back(x); } }
  else if (s.rfind("cntX.", 0) == 0) rr(0, atoi(s.c_str() + 5));
  else if (s.rfind("cntY.", 0) == 0) rr(1, atoi(s.c_str() + 5));
  else if (s.rfind("cnt.", 0) == 0) rr(-1, atoi(s.c_str() + 4));
  else { fprintf(stderr, "bad SM set %s\n", s.c_str()); exit(1); }
  std::sort(r.begin(), r.end()); return r;
}

static void topo_row(Dev& D, Topo& T, uint8_t* buf, unsigned mask, const Cfg& c, int idx) {
  std::string out = "{\"mode\":\"topo\",\"bus\":\"" + std::string(D.bus) + "\",\"idx\":" + std::to_string(idx) + ",\"name\":\"" + c.s("name", "topo") + "\",\"dom_variant\":\"" + std::string(1, D.variant) + "\"," + T.json;
  // ---- T1: clusters of k CTAs (1 CTA per SM): SMs in one cluster are in one GPC
  CK(cudaFuncSetAttribute(k_cluster, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  CK(cudaFuncSetAttribute(k_cluster, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  int* d_o; CK(cudaMalloc(&d_o, 4096 * 4));
  out += ",\"clusters\":{";
  for (int k : {2, 4, 8, 16}) {
    cudaLaunchConfig_t lc = {}; cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = k; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    lc.blockDim = dim3(32); lc.dynamicSmemBytes = SMEM_BYTES; lc.attrs = at; lc.numAttrs = 1; lc.gridDim = dim3(k);
    int ncl = 0; cudaError_t e = cudaOccupancyMaxActiveClusters(&ncl, (void*)k_cluster, &lc);
    if (e != cudaSuccess || ncl <= 0) { cudaGetLastError(); out += std::string(k == 2 ? "" : ",") + "\"" + std::to_string(k) + "\":{\"ncl\":0}"; continue; }
    std::string groups = "[";
    for (int rep = 0; rep < 3; rep++) {
      lc.gridDim = dim3(ncl * k);
      CK(cudaLaunchKernelEx(&lc, k_cluster, d_o, 200000ll)); CK(cudaDeviceSynchronize());
      std::vector<int> o(ncl * k); CK(cudaMemcpy(o.data(), d_o, o.size() * 4, cudaMemcpyDeviceToHost));
      for (int g = 0; g < ncl; g++) { std::vector<int> v(o.begin() + g * k, o.begin() + (g + 1) * k); std::sort(v.begin(), v.end()); groups += (groups.size() > 1 ? "," : "") + jarr(v, "%d"); }
    }
    out += std::string(k == 2 ? "" : ",") + "\"" + std::to_string(k) + "\":{\"ncl\":" + std::to_string(ncl) + ",\"groups\":" + groups + "]}";
  }
  out += "}";
  // ---- T3b: address granule: 512 B blocks of a 16 MB region, from 8 SMs of D0 and of D2 (flush between)
  {
    const uint32_t nb = 16u << 20 >> 9; std::vector<uint32_t> blk(nb);
    // reuse k_lat with CHUNK-sized index: pass byte offsets / 4096 is not possible for 512 B blocks, so use a 512 B "chunk" via off2 = 256 and indices of 4 KB chunks + sub-block
    // implementation: the region is the last 16 MB of the buffer; block i -> chunk index (NCH - 4096) + i / 8, sub-block offset (i % 8) * 512 handled by mask trick below
    (void)blk;
    std::vector<int> sa(D.doms[0].begin(), D.doms[0].begin() + std::min<size_t>(8, D.doms[0].size())), sb(D.doms[2].begin(), D.doms[2].begin() + 8);
    // probe with 8 copies of the chunk list, one per sub-block offset: run_lat reads p and p + off2; set off2 = 256 and shift the base by the sub-block via the buffer pointer
    unsigned* d_sink; CK(cudaMalloc(&d_sink, 4));
    std::vector<uint32_t> ch(4096); for (uint32_t i = 0; i < 4096; i++) ch[i] = NCH - 4096 + i;
    std::vector<std::vector<uint16_t>> la(8), lb(8);
    for (int sub = 0; sub < 8; sub++) {
      k_flush<<<4 * D.nsm, 256>>>((const uint4*)buf, 1ull << 30, d_sink); CK(cudaDeviceSynchronize());
      la[sub] = run_lat(buf + sub * 512, sa, ch, mask, nullptr, 256);
      k_flush<<<4 * D.nsm, 256>>>((const uint4*)buf, 1ull << 30, d_sink); CK(cudaDeviceSynchronize());
      lb[sub] = run_lat(buf + sub * 512, sb, ch, mask, nullptr, 256);
    }
    std::vector<int> die512; for (uint32_t i = 0; i < 4096; i++) for (int sub = 0; sub < 8; sub++) die512.push_back(la[sub][i] < lb[sub][i] ? 0 : 1);
    int minrun = 1 << 30, cur = 1, mixed = 0, agree4k = 0;
    for (size_t i = 1; i < die512.size(); i++) { if (die512[i] == die512[i - 1]) cur++; else { minrun = std::min(minrun, cur); cur = 1; } }
    for (uint32_t i = 0; i < 4096; i++) { int s = 0; for (int sub = 0; sub < 8; sub++) s += die512[i * 8 + sub]; if (s != 0 && s != 8) mixed++; agree4k += ((s >= 4) == (T.chunk_die[NCH - 4096 + i] == 1)); }
    char b[256]; snprintf(b, sizeof b, ",\"gran_minrun_512B\":%d,\"gran_mixed_4k\":%d,\"gran_agree_4k\":%d", minrun, mixed, agree4k); out += b;
    std::vector<int> head(die512.begin(), die512.begin() + 512); out += ",\"gran_die512_head\":" + jarr(head, "%d");
    CK(cudaFree(d_sink));
  }
  // ---- A1: chase latency curves, sets of near / far chunks, from the first SM of D0 (die X) and of D2 (die Y)
  {
    u64* d_out; CK(cudaMalloc(&d_out, 24)); u64* d_ord; CK(cudaMalloc(&d_ord, (100ull << 20) / 128 * 8));
    std::mt19937_64 rng(12345);
    out += ",\"chase\":[";
    bool first = true;
    for (int who : {0, 2}) {
      const int sm = D.doms[who][0]; const int die = T.sm_die[sm];
      for (int far = 0; far < 2; far++) {
        const auto& L = ((die == 0) != (far == 1)) ? T.X : T.Y;
        for (double mb : {0.0625, 0.5, 2.0, 8.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0}) {
          const uint32_t nch = std::max<uint32_t>(1, (uint32_t)(mb * (1 << 20) / CHUNK)), nl = nch * 32;
          std::vector<u64> ord; ord.reserve(nl);
          const uint32_t start = (uint32_t)(rng() % (L.size() / 2));
          for (uint32_t i = 0; i < nch; i++) for (uint32_t l = 0; l < 32; l++) ord.push_back((u64)L[start + i] * CHUNK + l * 128);
          std::shuffle(ord.begin(), ord.end(), rng);
          CK(cudaMemcpy(d_ord, ord.data(), nl * 8, cudaMemcpyHostToDevice));
          k_write_chain<<<4 * D.nsm, 256>>>(buf, d_ord, nl); CK(cudaDeviceSynchronize());
          const uint32_t nwarm = std::min<uint32_t>(nl * 2, 2u << 20), ntime = 65536;
          CK(cudaFuncSetAttribute(k_chase, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
          k_chase<<<D.nsm, 32, SMEM_BYTES>>>(buf, sm, ord[0], nwarm, ntime, d_out); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
          u64 r[3]; CK(cudaMemcpy(r, d_out, 24, cudaMemcpyDeviceToHost));
          char b[256]; snprintf(b, sizeof b, "%s{\"sm\":%d,\"sm_die\":%d,\"far\":%d,\"mb\":%.4g,\"cyc\":%.2f,\"ns\":%.2f}", first ? "" : ",", sm, die, far, mb, (double)r[0] / ntime, (double)r[1] / ntime);
          out += b; first = false;
        }
      }
    }
    out += "]";
    CK(cudaFree(d_out)); CK(cudaFree(d_ord));
  }
  out += "}"; puts(out.c_str()); fflush(stdout);
}

// ---- A3 (replication of remote lines in the local L2) and A4 (host memory latency from each die). One row.
// For each case: build a random chain over the 128 B lines of a set, flush L2 (stream 1 GB of the buffer tail), optionally warm the set
// from another SM, then time pass 1 (first touch by the probe SM) and pass 2 (again) from the probe SM (first SM of die X).
static void repl_row(Dev& D, Topo& T, uint8_t* buf, uint8_t* hdev, const Cfg& c, int idx) {
  std::string out = "{\"mode\":\"repl\",\"bus\":\"" + std::string(D.bus) + "\",\"idx\":" + std::to_string(idx) + ",\"name\":\"" + c.s("name", "repl") + "\",\"dom_die\":" + jarr(T.dom_die, "%d") + ",\"cases\":[";
  int sX = -1, sX2 = -1, sY = -1;
  for (int s = 0; s < 256; s++) { if (T.sm_die[s] == 0) { if (sX < 0) sX = s; else if (sX2 < 0 && D.dom_of[s] != D.dom_of[sX]) sX2 = s; } if (T.sm_die[s] == 1 && sY < 0) sY = s; }
  u64* d_out; CK(cudaMalloc(&d_out, 24)); u64* d_ord; CK(cudaMalloc(&d_ord, (64ull << 20) / 128 * 8)); unsigned* d_sink; CK(cudaMalloc(&d_sink, 4));
  CK(cudaFuncSetAttribute(k_chase, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  std::mt19937_64 rng(777); bool first = true;
  auto flush = [&]() { k_flush<<<4 * D.nsm, 256>>>((const uint4*)(buf + (3ull << 30)), 1ull << 30, d_sink); CK(cudaDeviceSynchronize()); };
  auto chase = [&](const uint8_t* base, int sm, u64 start, uint32_t nwarm, uint32_t nt) { k_chase<<<D.nsm, 32, SMEM_BYTES>>>(base, sm, start, nwarm, nt, d_out); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    u64 r[3]; CK(cudaMemcpy(r, d_out, 24, cudaMemcpyDeviceToHost)); return (double)r[1] / std::max<uint32_t>(nt, 1); };
  for (double mb : {2.0, 8.0, 32.0}) for (int far = 0; far < 2; far++) for (const char* warm : {"none", "self", "otherX", "Y"}) {
    const auto& L = far ? T.Y : T.X;
    const uint32_t nch = (uint32_t)(mb * (1 << 20) / CHUNK), nl = nch * 32;
    std::vector<u64> ord; ord.reserve(nl); const uint32_t st = (uint32_t)(rng() % (L.size() / 4));   // first quarter of the list: below 3 GB, out of the flush region
    for (uint32_t i = 0; i < nch; i++) for (uint32_t l = 0; l < 32; l++) ord.push_back((u64)L[st + i] * CHUNK + l * 128);
    std::shuffle(ord.begin(), ord.end(), rng);
    CK(cudaMemcpy(d_ord, ord.data(), nl * 8, cudaMemcpyHostToDevice));
    k_write_chain<<<4 * D.nsm, 256>>>(buf, d_ord, nl); CK(cudaDeviceSynchronize());
    flush();
    const std::string w = warm;
    if (w == "self") chase(buf, sX, ord[0], nl, 1);
    else if (w == "otherX") chase(buf, sX2, ord[0], nl, 1);
    else if (w == "Y") chase(buf, sY, ord[0], nl, 1);
    const double p1 = chase(buf, sX, ord[0], 0, nl), p2 = chase(buf, sX, ord[0], 0, nl);
    char b[256]; snprintf(b, sizeof b, "%s{\"mb\":%.3g,\"far\":%d,\"warm\":\"%s\",\"pass1_ns\":%.1f,\"pass2_ns\":%.1f}", first ? "" : ",", mb, far, warm, p1, p2); out += b; first = false;
  }
  out += "],\"host\":[";
  // A4: host memory chase (cold lines, 32 MB of the pinned buffer) from the first SM of die X and of die Y
  first = true;
  for (int who = 0; who < 2; who++) {
    const uint32_t nl = 8192; std::vector<u64> ord(nl); for (uint32_t i = 0; i < nl; i++) ord[i] = (u64)i * 4096 + (rng() % 32) * 128;
    std::shuffle(ord.begin(), ord.end(), rng);
    CK(cudaMemcpy(d_ord, ord.data(), nl * 8, cudaMemcpyHostToDevice));
    k_write_chain<<<4 * D.nsm, 256>>>(hdev, d_ord, nl); CK(cudaDeviceSynchronize()); flush();
    const int sm = who ? sY : sX; const double p1 = chase(hdev, sm, ord[0], 0, nl), p2 = chase(hdev, sm, ord[0], 0, nl);
    char b[200]; snprintf(b, sizeof b, "%s{\"sm\":%d,\"die\":%d,\"pass1_ns\":%.1f,\"pass2_ns\":%.1f}", first ? "" : ",", sm, who, p1, p2); out += b; first = false;
  }
  char b[128]; snprintf(b, sizeof b, "],\"smX\":%d,\"smX2\":%d,\"smY\":%d}", sX, sX2, sY); out += b;
  puts(out.c_str()); fflush(stdout);
  CK(cudaFree(d_out)); CK(cudaFree(d_ord)); CK(cudaFree(d_sink));
}

// ---- copy-engine rows: cudaMemcpyAsync of cmb MB between the pinned host buffer and the device buffer for T ms (kind h2d | d2h)
static void copy_row(Dev& D, Nvml& nv, uint8_t* buf, uint8_t* hbuf, const Cfg& c, int idx) {
  const std::string k = c.s("kind", "h2d"); const size_t cb = (size_t)(c.d("cmb", 256) * (1 << 20)); const double Tms = c.d("T", 2000), w0f = c.d("w0", 0.4), w1f = c.d("w1", 0.95);
  cudaStream_t st; CK(cudaStreamCreate(&st));
  std::this_thread::sleep_for(std::chrono::duration<double>(c.d("reset_s", 1.0)));
  const double hr = now_s(); auto rs = nv.summary(hr - 0.1, hr); nv.clear();
  const double t0 = now_s(); double ta = -1, tb = -1; u64 ea = 0, eb = 0; double bytes = 0; size_t off = 0;
  while (now_s() < t0 + Tms * 1e-3) {
    uint8_t* d = buf + off; off = (off + cb) % (2ull << 30);
    if (k == "h2d") CK(cudaMemcpyAsync(d, hbuf, cb, cudaMemcpyHostToDevice, st)); else CK(cudaMemcpyAsync(hbuf, d, cb, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    const double t = now_s();
    if (ta < 0 && t >= t0 + Tms * w0f * 1e-3) { ta = t; ea = nv.energy_mj(); }
    else if (ta >= 0 && tb < 0) { bytes += cb; if (t >= t0 + Tms * w1f * 1e-3) { tb = t; eb = nv.energy_mj(); } }
  }
  auto sm = nv.summary(ta, tb);
  char b[1024]; snprintf(b, sizeof b, "{\"mode\":\"copy\",\"bus\":\"%s\",\"idx\":%d,\"name\":\"%s\",\"round\":%d,\"kind\":\"%s\",\"cmb\":%.0f,\"reset_ok\":%s,\"GBps\":%.2f,\"P_W\":%.2f,\"w_avg\":%.2f,\"share4\":%.4f,\"nvml_mhz\":%.1f,\"temp\":%.1f,\"win_s\":%.3f}",
           D.bus, idx, c.s("name", "").c_str(), (int)c.d("round", -1), k.c_str(), cb / 1048576.0, (rs.rsn_or & 4) ? "false" : "true", bytes / (tb - ta) * 1e-9, (eb - ea) * 1e-3 / (tb - ta), sm.w_avg, sm.share4, sm.mhz_avg, sm.temp, tb - ta);
  puts(b); fflush(stdout); CK(cudaStreamDestroy(st));
}

int main() {
  Dev D = init_dev(); g_nsm = D.nsm;
  CK(cudaFuncSetAttribute(move_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  CK(cudaFuncSetAttribute(k_lat, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  const char* outdir = getenv("LM_OUT"); const char* tag = getenv("LM_TAG");
  const std::string od = outdir ? outdir : ".", tg = tag ? tag : "movers";
  uint8_t* buf; CK(cudaMalloc(&buf, BUF));
  uint8_t* hbuf; CK(cudaHostAlloc((void**)&hbuf, HBUF, cudaHostAllocMapped)); uint8_t* hdev; CK(cudaHostGetDevicePointer((void**)&hdev, hbuf, 0));
  { uint64_t x = 88172645463325252ull; for (size_t i = 0; i < HBUF / 8; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; ((uint64_t*)hbuf)[i] = x; } }
  CK(cudaFuncSetAttribute(move_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  std::map<int, int> ncl_of;   // cluster size -> max active clusters of move_kernel
  int cur_fill = 1; k_fill<<<4 * D.nsm, 256>>>((uint32_t*)buf, BUF / 4, cur_fill); CK(cudaDeviceSynchronize());
  const unsigned mask = 0;   // runtime zero: the second line address depends on the first load
  const double tc0 = now_s(); Topo T = classify(D, buf, mask); const double tcls = now_s() - tc0;
  fprintf(stderr, "# classify took %.1f s\n", tcls);
  // chunk lists: [Xm | Ym | ALLm | Xlat | Ylat | Xl2 | Yl2 | MIXl2], Xm = first 7/8 of X (address order), Xlat = the last 1/8
  const size_t nxm = T.X.size() * 7 / 8, nym = T.Y.size() * 7 / 8;
  std::vector<uint32_t> Xm(T.X.begin(), T.X.begin() + nxm), Ym(T.Y.begin(), T.Y.begin() + nym), Xl(T.X.begin() + nxm, T.X.end()), Yl(T.Y.begin() + nym, T.Y.end()), ALLm;
  std::merge(Xm.begin(), Xm.end(), Ym.begin(), Ym.end(), std::back_inserter(ALLm));
  std::vector<uint32_t> arr; std::map<std::string, std::pair<unsigned, unsigned>> L;   // name -> (offset, length)
  auto add = [&](const std::string& n, const std::vector<uint32_t>& v) { L[n] = {(unsigned)arr.size(), (unsigned)v.size()}; arr.insert(arr.end(), v.begin(), v.end()); };
  add("Xm", Xm); add("Ym", Ym); add("ALLm", ALLm); add("Xlat", Xl); add("Ylat", Yl);
  uint32_t* d_arr; CK(cudaMalloc(&d_arr, (arr.size() + 3 * (256u << 20) / CHUNK) * 4));
  CK(cudaMemcpy(d_arr, arr.data(), arr.size() * 4, cudaMemcpyHostToDevice));
  const unsigned l2base = (unsigned)arr.size();
  const unsigned RCAP_MAX = 120000;
  u64* d_t0; CK(cudaMalloc(&d_t0, 8)); u64* d_out; CK(cudaMalloc(&d_out, 256 * OUTN * 8));
  u64* d_ring; CK(cudaMalloc(&d_ring, (size_t)D.nsm * RCAP_MAX * 2 * 8)); unsigned* d_rc; CK(cudaMalloc(&d_rc, D.nsm * 4)); float* d_sink; CK(cudaMalloc(&d_sink, D.nsm * 4));
  unsigned char *d_mma, *d_mv, *d_lat; CK(cudaMalloc(&d_mma, 256)); CK(cudaMalloc(&d_mv, 256)); CK(cudaMalloc(&d_lat, 256));
  unsigned *d_off, *d_len, *d_rot; CK(cudaMalloc(&d_off, 1024)); CK(cudaMalloc(&d_len, 1024)); CK(cudaMalloc(&d_rot, 1024));
  volatile u64* h; CK(cudaHostAlloc((void**)&h, 256, cudaHostAllocMapped)); u64* hd; CK(cudaHostGetDevicePointer((void**)&hd, (void*)h, 0));
  volatile int* h_flag = (volatile int*)(h + 1);
  const double off = gt_offset(0);
  Nvml nv; nv.start(D.nd);
  std::string line; int idx = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    Cfg c(line);
    const std::string mode = c.s("mode", "move");
    if (mode == "topo") { topo_row(D, T, buf, mask, c, idx++); cur_fill = -1; continue; }
    if (mode == "repl") { repl_row(D, T, buf, hdev, c, idx++); cur_fill = -1; continue; }
    if (mode == "copy") { copy_row(D, nv, buf, hbuf, c, idx++); cur_fill = -1; continue; }
    const std::string kname = c.s("kind", "none"), src = c.s("src", "near"), ws = c.s("ws", "hbm"), lat = c.s("lat", "none"), fills = c.s("fill", "urand"), dstr = c.s("data", "urand");
    int kind = -1; for (int k = 0; k < NKIND; k++) if (kname == KN[k]) kind = k;
    if (kind < 0) { fprintf(stderr, "bad kind %s\n", kname.c_str()); return 1; }
    const int fill = fills == "zero" ? 0 : fills == "const" ? 2 : 1;
    if (fill != cur_fill) { k_fill<<<4 * D.nsm, 256>>>((uint32_t*)buf, BUF / 4, fill); CK(cudaDeviceSynchronize()); cur_fill = fill; }
    // SM roles
    const std::string latsm = c.s("latsm", "X");
    int lat_sm = D.doms[0][0]; if (latsm == "Y") for (int x = 0; x < 256; x++) if (T.sm_die[x] == 1) { lat_sm = x; break; }
    std::vector<int> excl; if (lat != "none") excl.push_back(lat_sm);
    std::vector<int> hs = smset(c.s("hsm", "none"), D, T, excl, {}), ms = smset(c.s("msm", "all"), D, T, excl, hs);
    std::vector<unsigned char> mma(256, 0), mv(256, 0), la(256, 0); for (int x : hs) mma[x] = 1; for (int x : ms) mv[x] = 1; if (lat != "none") la[lat_sm] = 1;
    // chunk slices per SM
    std::vector<unsigned> so(256, 0), sl(256, 1), sr(256, 0);
    const bool l2 = ws == "l2"; const double l2mb = c.d("l2mb", 8);
    if (l2) {   // L2 sets: the first l2mb MB of Xm and Ym; MIX = both interleaved
      const unsigned n = (unsigned)(l2mb * (1 << 20) / CHUNK);
      std::vector<uint32_t> xs(Xm.begin(), Xm.begin() + n), ys(Ym.begin(), Ym.begin() + n), mx; for (unsigned i = 0; i < n; i++) { mx.push_back(xs[i]); mx.push_back(ys[i]); } mx.resize(n);
      std::vector<uint32_t> l2a = xs; l2a.insert(l2a.end(), ys.begin(), ys.end()); l2a.insert(l2a.end(), mx.begin(), mx.end());
      CK(cudaMemcpy(d_arr + l2base, l2a.data(), l2a.size() * 4, cudaMemcpyHostToDevice));
      int k = 0;
      for (int x : ms) { const int die = T.sm_die[x]; const int which = src == "mix" ? 2 : ((die == 0) != (src == "far")) ? 0 : 1;
        so[x] = l2base + which * n; sl[x] = n; sr[x] = (unsigned)((u64)k++ * 97 % n); }
    } else {
      std::vector<int> rx, ry, ra;   // readers of Xm, Ym, ALLm
      for (int x : ms) { const int die = T.sm_die[x]; if (src == "mix") ra.push_back(x); else if ((die == 0) != (src == "far")) rx.push_back(x); else ry.push_back(x); }
      auto slice = [&](const std::vector<int>& rd, const char* ln) { const auto lo = L[ln]; for (size_t i = 0; i < rd.size(); i++) { const unsigned a = (unsigned)((u64)lo.second * i / rd.size()), b = (unsigned)((u64)lo.second * (i + 1) / rd.size()); so[rd[i]] = lo.first + a; sl[rd[i]] = std::max(1u, b - a); sr[rd[i]] = 0; } };
      slice(rx, "Xm"); slice(ry, "Ym"); slice(ra, "ALLm");
    }
    if (lat != "none") { const int die = T.sm_die[lat_sm]; const auto lo = L[((die == 0) != (lat == "far")) ? "Xlat" : "Ylat"]; so[lat_sm] = lo.first; sl[lat_sm] = lo.second; }
    CK(cudaMemcpy(d_mma, mma.data(), 256, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_mv, mv.data(), 256, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_lat, la.data(), 256, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_off, so.data(), 1024, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_len, sl.data(), 1024, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_rot, sr.data(), 1024, cudaMemcpyHostToDevice));
    MP p; memset(&p, 0, sizeof p);
    p.kind = kind; p.data = data_kind(dstr); p.fill = fill; p.duty = std::max(1, std::min(100, (int)c.d("duty", 100)));
    const double Tms = c.d("T", 3000), w0f = c.d("w0", 0.4), w1f = c.d("w1", 0.95);
    p.total_ns = (u64)(Tms * 1e6); p.w0_ns = (u64)(Tms * w0f * 1e6); p.w1_ns = (u64)(Tms * w1f * 1e6); p.ring_ns = (u64)(c.d("ring_us", 200) * 1e3);
    p.rcap = (unsigned)std::min<double>(RCAP_MAX, p.total_ns / (double)p.ring_ns * 1.2 + 100); p.mask = mask;
    p.buf = buf; p.arr = d_arr; p.sm_mma = d_mma; p.sm_mv = d_mv; p.sm_lat = d_lat; p.sm_off = d_off; p.sm_len = d_len; p.sm_rot = d_rot;
    p.t0 = d_t0; p.h_t0 = hd; p.h_flag = (volatile int*)(hd + 1); p.out = d_out; p.ring = d_ring; p.rcount = d_rc; p.sink = d_sink;
    p.tcols = (kind == MV_TCL || kind == MV_TCP) ? 512 : 256;
    p.cl = std::max(1, (int)c.d("cl", 1)); p.lat_host = lat == "host"; p.hbuf = hdev; p.hmask = (unsigned)(HBUF / CHUNK - 1);
    if ((kind == MV_DSM || kind == MV_MC) && p.cl < 2) { fprintf(stderr, "kind %s needs cl >= 2\n", kname.c_str()); return 1; }
    cudaLaunchConfig_t lc = {}; cudaLaunchAttribute lat_[1]; lc.blockDim = dim3(NT); lc.dynamicSmemBytes = SMEM_BYTES; lc.gridDim = dim3(D.nsm);
    if (p.cl > 1) {
      lat_[0].id = cudaLaunchAttributeClusterDimension; lat_[0].val.clusterDim.x = p.cl; lat_[0].val.clusterDim.y = 1; lat_[0].val.clusterDim.z = 1; lc.attrs = lat_; lc.numAttrs = 1;
      if (!ncl_of.count(p.cl)) { int n = 0; lc.gridDim = dim3(p.cl); CK(cudaOccupancyMaxActiveClusters(&n, (void*)move_kernel, &lc)); ncl_of[p.cl] = n; }
      lc.gridDim = dim3(std::min(D.nsm, ncl_of[p.cl] * p.cl));
    }
    const int grid = (int)lc.gridDim.x;
    CK(cudaMemset(d_t0, 0, 8)); CK(cudaMemset(d_out, 0, 256 * OUTN * 8)); CK(cudaMemset(d_rc, 0, D.nsm * 4)); CK(cudaDeviceSynchronize());
    const double reset_s = c.d("reset_s", 1.0);
    std::this_thread::sleep_for(std::chrono::duration<double>(reset_s));
    const double hr = now_s(); auto rs = nv.summary(hr - 0.1, hr);
    *h_flag = 0; nv.clear();
    CK(cudaLaunchKernelEx(&lc, move_kernel, p)); CK(cudaGetLastError());
    const double tw = now_s();
    while (*h_flag == 0) if (now_s() - tw > 10) { fprintf(stderr, "kernel did not start\n"); return 1; }
    const u64 t0g = *(volatile u64*)h; const double h0 = t0g * 1e-9 - off;
    auto sleep_until = [&](double t) { const double d = t - now_s(); if (d > 0) std::this_thread::sleep_for(std::chrono::duration<double>(d)); };
    sleep_until(h0 + Tms * w0f * 1e-3); const double ea0 = now_s(); const u64 e0 = nv.energy_mj(); const double ea1 = now_s();
    sleep_until(h0 + Tms * w1f * 1e-3); const double eb0 = now_s(); const u64 e1 = nv.energy_mj(); const double eb1 = now_s();
    CK(cudaDeviceSynchronize());
    const double Pw = (e1 - e0) * 1e-3 / (0.5 * (eb0 + eb1) - 0.5 * (ea0 + ea1));
    auto sm = nv.summary(h0 + Tms * w0f * 1e-3, h0 + Tms * w1f * 1e-3);
    std::vector<u64> o(256 * OUTN); CK(cudaMemcpy(o.data(), d_out, o.size() * 8, cudaMemcpyDeviceToHost));
    std::vector<unsigned> rc(D.nsm); CK(cudaMemcpy(rc.data(), d_rc, D.nsm * 4, cudaMemcpyDeviceToHost));
    std::vector<u64> ring((size_t)D.nsm * p.rcap * 2); CK(cudaMemcpy(ring.data(), d_ring, ring.size() * 8, cudaMemcpyDeviceToHost));
    const double win_s = Tms * (w1f - w0f) * 1e-3;
    double bytes = 0, batches = 0, latc = 0, latn = 0; std::vector<double> mhz(256, -1);
    for (int bb = 0; bb < D.nsm; bb++) { const u64* q = &o[(size_t)bb * OUTN]; const int s = (int)q[9]; bytes += q[0]; batches += q[1]; latc += q[6]; latn += q[7];
      if (q[5] > q[3]) mhz[s] = (double)(q[4] - q[2]) * 1e3 / (double)(q[5] - q[3]); }
    auto grp = [&](const std::vector<int>& v) { std::vector<double> x; for (int s : v) if (mhz[s] > 0) x.push_back(mhz[s]); return medv(x); };
    std::vector<int> sx, sy, sidle; for (int s = 0; s < 256; s++) if (D.dom_of[s] >= 0) { (T.sm_die[s] == 0 ? sx : sy).push_back(s); if (!mma[s] && !mv[s] && !la[s]) sidle.push_back(s); }
    std::vector<double> dm; for (auto& d : D.doms) dm.push_back(grp(d));
    // binned clock trace: 8 domains + all
    const double bin_ns = c.d("bin_us", 500) * 1e3; const int nbin = (int)std::ceil(p.total_ns / bin_ns);
    std::vector<float> tr((size_t)9 * nbin, -1.f);
    { std::vector<std::vector<std::vector<double>>> v(9, std::vector<std::vector<double>>(nbin));
      std::vector<int> smv(D.nsm); for (int bb = 0; bb < D.nsm; bb++) smv[bb] = (int)o[(size_t)bb * OUTN + 9];
      for (int bb = 0; bb < D.nsm; bb++) { const u64* r = &ring[(size_t)bb * p.rcap * 2]; std::vector<double> sc(nbin, 0), sg(nbin, 0);
        for (unsigned i = 1; i < rc[bb]; i++) { const double g0 = (double)(r[2 * (i - 1)] - t0g), g1 = (double)(r[2 * i] - t0g); if (g1 <= g0) continue; const int k = (int)(0.5 * (g0 + g1) / bin_ns); if (k < 0 || k >= nbin) continue; sc[k] += (double)(r[2 * i + 1] - r[2 * (i - 1) + 1]); sg[k] += g1 - g0; }
        const int d = D.dom_of[smv[bb]]; for (int k = 0; k < nbin; k++) if (sg[k] > 0) { const double m = sc[k] / sg[k] * 1e3; if (d >= 0) v[d][k].push_back(m); v[8][k].push_back(m); } }
      for (int d = 0; d < 9; d++) for (int k = 0; k < nbin; k++) tr[(size_t)d * nbin + k] = (float)medv(v[d][k]); }
    char fn[512]; snprintf(fn, sizeof fn, "%s/%s_%04d.f32", od.c_str(), tg.c_str(), idx);
    { std::ofstream f(fn, std::ios::binary); f.write((const char*)tr.data(), tr.size() * 4); }
    const double lat_mhz = lat != "none" ? mhz[lat_sm] : -1;
    std::string js; char b[2048];
    snprintf(b, sizeof b, "{\"mode\":\"move\",\"bus\":\"%s\",\"idx\":%d,\"name\":\"%s\",\"round\":%d,\"kind\":\"%s\",\"src\":\"%s\",\"ws\":\"%s\",\"l2mb\":%.3g,\"duty\":%d,\"data\":\"%s\",\"fill\":\"%s\",\"lat\":\"%s\","
             "\"hsm\":\"%s\",\"msm\":\"%s\",\"n_mma\":%zu,\"n_mv\":%zu,\"T_ms\":%.1f,\"w0\":%.3f,\"w1\":%.3f,\"reset_ok\":%s,\"reset_rsn\":\"0x%llx\",\"reset_w\":%.1f,\"reset_temp\":%.1f,"
             "\"bytes_win\":%.0f,\"GBps\":%.2f,\"batches_win\":%.0f,\"TFLOPs\":%.2f,\"P_W\":%.2f,\"w_avg\":%.2f,\"w_max\":%.2f,\"share4\":%.4f,\"reasons\":\"0x%llx\",\"nvml_mhz\":%.1f,\"temp\":%.1f,\"nsamp\":%d,"
             "\"mhz_all\":%.1f,\"mhz_mma\":%.1f,\"mhz_mv\":%.1f,\"mhz_idle\":%.1f,\"mhz_X\":%.1f,\"mhz_Y\":%.1f,\"lat_sm\":%d,\"lat_cyc\":%.1f,\"lat_ns\":%.1f,\"lat_n\":%.0f,\"trace\":\"%s\",\"nbin\":%d,\"bin_us\":%.1f",
             D.bus, idx, c.s("name", "").c_str(), (int)c.d("round", -1), kname.c_str(), src.c_str(), ws.c_str(), l2mb, p.duty, dstr.c_str(), fills.c_str(), lat.c_str(),
             c.s("hsm", "none").c_str(), c.s("msm", "all").c_str(), hs.size(), ms.size(), Tms, w0f, w1f, (rs.rsn_or & 4) ? "false" : "true", rs.rsn_or, rs.w_avg, rs.temp,
             bytes, bytes / win_s * 1e-9, batches, batches * 64.0 * 2 * 128 * 256 * 16 / win_s * 1e-12, Pw, sm.w_avg, sm.w_max, sm.share4, sm.rsn_or, sm.mhz_avg, sm.temp, sm.n,
             grp(sx.size() + sy.size() ? [&] { std::vector<int> a = sx; a.insert(a.end(), sy.begin(), sy.end()); return a; }() : sx), grp(hs), grp(ms), grp(sidle), grp(sx), grp(sy),
             lat != "none" ? lat_sm : -1, latn ? latc / latn / 2 : -1, (latn && lat_mhz > 0) ? latc / latn / 2 / lat_mhz * 1e3 : -1, latn, fn, nbin, bin_ns * 1e-3);
    js = b;
    js += ",\"cl\":" + std::to_string(p.cl) + ",\"grid\":" + std::to_string(grid) + ",\"latsm\":\"" + latsm + "\"";
    js += ",\"mhz_dom\":" + jarr(dm, "%.1f") + ",\"dom_die\":" + jarr(T.dom_die, "%d") + ",\"dom_variant\":\"" + std::string(1, D.variant) + "\"";
    { std::vector<double> bx, by; for (int bb = 0; bb < D.nsm; bb++) { const u64* q = &o[(size_t)bb * OUTN]; if (q[0]) (T.sm_die[q[9]] == 0 ? bx : by).push_back((double)q[0]); }
      double sxb = 0, syb = 0; for (double x : bx) sxb += x; for (double y : by) syb += y;
      snprintf(b, sizeof b, ",\"GBps_X\":%.2f,\"GBps_Y\":%.2f,\"cls_near_cyc\":%.1f,\"cls_far_cyc\":%.1f,\"cls_agreeB\":%.5f,\"cls_s\":%.2f", sxb / win_s * 1e-9, syb / win_s * 1e-9, T.cA_near, T.cA_far, T.agreeB, tcls); js += b; }
    js += "}"; puts(js.c_str()); fflush(stdout); idx++;
  }
  nv.stop(); return 0;
}
