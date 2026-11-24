// ridge.cu: the power cap at the ridge point, with a naive and an optimized MMA issue loop (B200, sm_100a, bf16).
// Results: results/ridge.md. Setup: kernel/README.md (section "Ridge-point kernel"). Main arm: opt.
//
// The kernel is a cut-down version of the first kernel of the study (see results/ridge_baseline.md).
// One persistent CTA per SM (224 KB smem), 2 warps:
//   thread 0  (producer): TMA ring of S = 12 slots of 16 KB A tiles (128 rows x 128 B, SW128) from a 4 GB HBM buffer
//              (each CTA walks its own region, no L2 reuse). full[s]: expect_tx; empty[s]: released by the MMA warp.
//              It reads the globaltimer on each tile for the stop test.
//   thread 1  (probe): clock64 vs globaltimer over the window (the SM clock of the row).
//   warp 1    (MMA): waits full[s], issues k tcgen05.mma (cta_group::1, M128 N256 K16, 128 cycles of tensor work each) with
//              the arrived tile as A and a resident 32 KB B tile, then tcgen05.commit -> empty[s].
//              k per tile follows a Bresenham sequence, so the mean MMAs per tile is I / 64 (I = FLOP per HBM byte).
//              A tile holds 4 K16 slices (128 B per row), so MMA j uses slice j % 4: with k > 4 the MMAs use the same
//              data again. The FLOP count is right, but this is not a GEMM (k is the reuse of each loaded byte).
//              In these comments k = MMAs per tile and n = active SMs (config n=).
//
// Arms (the MMA warp loop only; the producer and the probe are the same in all arms):
//   naive = the base loop shape: slot t % 12, k from the Bresenham counter, poll full[s] (try_wait in a loop),
//           k MMAs, one commit per tile. The window counter (globaltimer read + test) runs once per 16 tiles.
//   K     = k is a compile-time constant (NK) and the 12 slots are unrolled (no modulo, no Bresenham counter).
//   L     = after the MMAs of a tile, a non-blocking test of the next full[]; if it passed, the next wait is skipped.
//   C2    = one commit per 2 tiles (odd slots); the producer waits on empty[s | 1].
//   opt   = K + L + C2. All 8 combinations are built: naive, K, L, C2, KL, KC2, LC2, opt.
// Anchors: I = 0 (TMA only, the MMA warp releases each slot with a plain arrive), I = inf (MMA only on a resident tile).
// noload=1 (I > 0): the producer arrives on full[s] with no TMA (the loop alone, no HBM traffic).
//
// Work is counted by the MMA warp for ticks inside the window [t0 + win_a dur, t0 + win_b dur]; the host reads the NVML
// energy counter at the same edges. Configs on stdin, one per line:
//   I=<int|inf> data=zero|urand arm=<arm> [n=148] [dur_s=3.5] [win_a=0.4] [win_b=0.95] [pre_idle_ms=300] [noload=0] [name=..]
// One JSON line per config on stdout (the arm is in "xarm").
// Not checked: the numerical result (the accumulators are not read).
// dtype=bf16 (default) | fp8 (e4m3, kind::f8f6f4, fp32 accumulate; arms naive and opt only). The tile is the same in BYTES: A tile 128 rows
// x 128 B (16 KB), resident B tile 256 rows x 128 B, MMA M128 N256 with K = 32 elements = 32 bytes (fp8) instead of K16 (bf16). So the TMA
// stream, the ring, the smem layout and the MMA issue pattern (k MMAs per 16 KB tile, 128 tensor cycles each) are the same as bf16, and a
// tile holds 128 fp8 elements per row along K (bf16: 64). One fp8 MMA is 2*128*256*32 FLOP = 128 FLOP per tile byte, so the MMAs per tile
// are k = I / 128 (bf16: I / 64) and I counts tensor FLOP per HBM byte for both. fp8 data: urand = per byte a random sign, exponent field
// 6 and 3 random mantissa bits (|v| in [0.5, 1), the fp8 twin of the bf16 urand; no NaN: e4m3 has no Inf, NaN = 0x7F / 0xFF);
// urandx = fp8 only: full random bytes with the NaN codes mapped to 0x7E / 0xFE (more bit toggling than urand).
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include "../ptx.cuh"   // kernel/ptx.cuh (mbarrier, TMA, tcgen05 wrappers)
#include "host.cuh"   // kernel/ridge/host.cuh (NVML sampler, device init, config parser)

constexpr int S = 12;                       // ring slots (12 x 16 KB + 32 KB B = 224 KB)
constexpr int TILE = 16384;                 // A tile bytes: 128 rows x 128 B
constexpr int BBYTES = 256 * 128;           // resident B tile: N = 256 rows x 128 B
constexpr int SMEM_BYTES = BBYTES + S * TILE + 1024;
constexpr int ROWS = 262144, COLS = 8192;   // 4 GB buffer viewed as bf16 [ROWS][COLS] (16 KB per row)
constexpr int NT = 64;                      // 2 warps: warp 0 = producer (thread 0) + probe (thread 1), warp 1 = MMA
constexpr int TICK = 16;                    // tiles per window-counter update (one timer read per 16 tiles)
constexpr int XK = 2, XL = 4, XC2 = 8;      // arm bits
constexpr int XF8 = 16;                     // dtype bit in V: fp8 e4m3 (set by dtype=fp8)

struct Params {
  CUtensorMap tm;
  int n_active, data, I, noload;
  long long dur_ns, win_a_ns, win_b_ns;
  u64* t0; volatile int* h_flag;
  u64* blk;                                 // per block: [0] flop [1] bytes [2] mma cycles [3] mma ns [4] smid [5]/[6] probe cycles/ns
};

__device__ __forceinline__ u64 gt() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI u64 gt_w() { return __shfl_sync(0xffffffffu, gt(), 0); }   // warp-uniform time
__host__ __device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
// urand word: a bf16 pair, each with a random sign and |v| in [0.5, 1) 
__host__ __device__ __forceinline__ unsigned rand_word(unsigned h) {
  unsigned h2 = hash32(h + 99);
  unsigned lo = ((h >> 31) << 15) | (126u << 7) | (h & 127u), hi = ((h2 >> 31) << 15) | (126u << 7) | (h2 & 127u);
  return lo | (hi << 16);
}
// fp8 word (4 e4m3 bytes) from a hash: mode 1 = urand (sign, exponent field 6, 3 random mantissa bits), mode 2 = urandx (random byte, NaN code avoided)
__host__ __device__ __forceinline__ unsigned rand_word8(unsigned h, int mode) {
  unsigned w = 0;
  for (int i = 0; i < 4; i++) {
    const unsigned x = (h >> (8 * i)) & 0xFFu;
    unsigned b = mode == 1 ? ((x & 0x80u) | (6u << 3) | (x & 7u)) : x;
    if ((b & 0x7Fu) == 0x7Fu) b ^= 1u;
    w |= b << (8 * i);
  }
  return w;
}
template <bool F8> DEVI void umma_ss_w(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  if constexpr (F8) umma_fp8_ss_w(d, a, b, idesc, acc); else umma_bf16_ss_w(d, a, b, idesc, acc);
}
DEVI bool mbar_test_wait(uint32_t addr, uint32_t parity) {   // non-blocking test (arm L)
  uint32_t ok;
  asm volatile("{\n .reg .pred P;\n mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2;\n selp.u32 %0, 1, 0, P;\n}\n"
               : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  return ok != 0;
}

// ---------------- MMA warp (all 32 lanes run it; elect.sync inside the issue picks one lane)
template <int V, int NK>
__device__ __forceinline__ void mma_role(const Params& p, uint8_t* smem, uint32_t tm, uint64_t* full, uint64_t* empty, uint64_t* fin,
                                         volatile int* s_stop, volatile int* s_nissued, u64 tend, u64 w0, u64 w1) {
  uint8_t* Bs = smem; uint8_t* As = smem + BBYTES;
  const int b = blockIdx.x;
  constexpr bool f8 = V & XF8;
  constexpr uint32_t idesc = f8 ? make_idesc_fp8(128, 256) : make_idesc_bf16(128, 256);
  constexpr int u = f8 ? 128 : 64;                                // FLOP/B of one MMA on one 16 KB tile
  constexpr u64 fl_mma = 2ull * 128 * 256 * (f8 ? 32 : 16);
  const uint64_t bd = make_sdesc_k_sw128(smem_u32(Bs));
  u64 cF = 0, cB = 0, c0 = 0, g0 = 0, c1 = 0, g1 = 0; bool in = false;
  auto tick = [&](u64 f, u64 by) {                                // window counter: one globaltimer read
    const u64 now = gt_w();
    if (now >= w0 && now < w1) { cF += f; cB += by; if (!in) { in = true; c0 = clock64(); g0 = now; } c1 = clock64(); g1 = now; }
  };
  uint32_t acc = 0;
  if (p.I < 0) {
    // I = inf: batches of 64 MMAs on the resident A slot 0, two batches in flight (commit to empty[0] / empty[1])
    const uint64_t ad = make_sdesc_k_sw128(smem_u32(As));
    uint32_t ph[2] = {0, 0}; int it = 0;
    for (;;) {
      if (gt_w() >= tend) break;
      const int q = it & 1;
#pragma unroll 1
      for (int j = 0; j < 16; j++)
#pragma unroll
        for (int k = 0; k < 4; k++) { umma_ss_w<f8>(tm, ad + 2 * k, bd + 2 * k, idesc, acc); acc = 1; }
      umma_commit_w(&empty[q]);
      if (it > 0) { mbar_wait(&empty[q ^ 1], ph[q ^ 1]); ph[q ^ 1] ^= 1; }
      it++;
      tick(64 * fl_mma, 0);
    }
  } else if (p.I == 0) {
    // I = 0: TMA only; release each slot with a plain arrive (the naive loop shape, no MMA)
    int nt = 0;
    for (int t = 0;; t++) {
      const int s = t % S; const uint32_t fa = smem_u32(&full[s]), par = (t / S) & 1;
      bool got;
      for (;;) {
        got = __shfl_sync(0xffffffffu, (int)mbar_try_wait(fa, par), 0);
        if (got || __shfl_sync(0xffffffffu, (int)(*s_stop && t >= *s_nissued), 0)) break;
      }
      if (!got) break;
      mbar_arrive_w(&empty[s]);
      if (++nt == TICK) { tick(0, (u64)TICK * TILE); nt = 0; }
    }
  } else {
    // I > 0: the study loop. Without K: the naive shape (t % S, Bresenham k; variable n). With K: k = NK, unrolled slots.
    constexpr bool bK = V & XK, bL = V & XL, bC2 = V & XC2;
    const int nb = p.I / u, rem = p.I % u;
    bool pre = false; u64 pf = 0, pb = 0; int nt = 0;
    auto wait_full = [&](int s, uint32_t par, int t) -> bool {      // poll full[s]; L skips it when the look-ahead test passed
      if (bL && pre) return true;
      const uint32_t fa = smem_u32(&full[s]);
      bool got;
      for (;;) {
        got = __shfl_sync(0xffffffffu, (int)mbar_try_wait(fa, par), 0);
        if (got || __shfl_sync(0xffffffffu, (int)(*s_stop && t >= *s_nissued), 0)) break;
      }
      return got;
    };
    auto finish = [&](int s, int s2, uint32_t par2, int n) {        // after the MMAs of the tile in slot s
      if constexpr (bL) pre = __shfl_sync(0xffffffffu, (int)mbar_test_wait(smem_u32(&full[s2]), par2), 0);
      if constexpr (bC2) { if (s & 1) umma_commit_w(&empty[s]); }   // odd slot: one commit covers the pair (s - 1, s)
      else umma_commit_w(&empty[s]);
      pf += n * fl_mma; pb += TILE;                                  // count in registers, one timer read per 16 tiles
      if (++nt == TICK) { tick(pf, pb); pf = 0; pb = 0; nt = 0; }
    };
    if constexpr (!bK) {
      int qacc = 0;
      for (int t = 0;; t++) {
        const int s = t % S;
        const uint32_t par = (t / S) & 1;
        if (!wait_full(s, par, t)) break;
        int n = nb; qacc += rem; if (qacc >= u) { qacc -= u; n++; }
        const uint64_t ad = make_sdesc_k_sw128(smem_u32(As + s * TILE));
#pragma unroll 1
        for (int j = 0; j < n; j++) { const int k = j & 3; umma_ss_w<f8>(tm, ad + 2 * k, bd + 2 * k, idesc, acc); acc = 1; }
        finish(s, (t + 1) % S, ((t + 1) / S) & 1, n);
      }
    } else {
      const uint64_t ad0 = make_sdesc_k_sw128(smem_u32(As));
      uint32_t par = 0;
      for (int r = 0;; r++) {
#pragma unroll
        for (int s = 0; s < S; s++) {                                // compile-time slot
          if (!wait_full(s, par, r * S + s)) goto done;
          const uint64_t ad = ad0 + (uint64_t)(s * (TILE >> 4));
#pragma unroll
          for (int i = 0; i < NK; i++) { umma_ss_w<f8>(tm, ad + 2 * (i & 3), bd + 2 * (i & 3), idesc, acc); acc = 1; }
          finish(s, s + 1 < S ? s + 1 : 0, s + 1 < S ? par : par ^ 1, NK);
        }
        par ^= 1;
      }
    }
  done:;
  }
  umma_commit_w(fin);
  mbar_wait(fin, 0);                                               // all MMAs done before TMEM dealloc
  if ((threadIdx.x & 31) == 0) {
    p.blk[b * 16 + 0] = cF; p.blk[b * 16 + 1] = cB; p.blk[b * 16 + 2] = c1 - c0; p.blk[b * 16 + 3] = in ? g1 - g0 : 0;
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); p.blk[b * 16 + 4] = sm;
  }
}

template <int V, int NK = 0>
__global__ void __launch_bounds__(NT, 1) ridge_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* As = smem + BBYTES;                                     // slot s at As + s * TILE (1024-B aligned)
  __shared__ uint64_t full[S], empty[S], fin;
  __shared__ uint32_t s_tmem; __shared__ volatile int s_stop, s_nissued;
  const int b = blockIdx.x, tid = threadIdx.x;
  if (b >= p.n_active) return;
  for (int i = tid; i < (BBYTES + S * TILE) / 4; i += NT)          // B and all A slots (A slot 0 is the operand for I = inf)
    ((unsigned*)smem)[i] = !p.data ? 0u : (V & XF8) ? rand_word8(hash32(b * 1000003u + i * 7u + 12345u), p.data) : rand_word(hash32(b * 1000003u + i * 7u + 12345u));
  fence_proxy_async_smem();
  if (tid == 0) {
    for (int s = 0; s < S; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); }
    mbar_init(&fin, 1); fence_mbar_init(); s_stop = 0; s_nissued = 0;
    u64 old = atomicCAS(p.t0, 0ull, gt() + 300000ull);              // common start time, 300 us ahead
    if (old == 0ull) { *p.h_flag = 1; __threadfence_system(); }
  }
  if (tid >= 32) { tmem_alloc(&s_tmem, 256); tmem_relinquish(); }
  tc_fence_before(); __syncthreads(); tc_fence_after();
  const u64 t0 = *(volatile u64*)p.t0, tend = t0 + p.dur_ns, w0 = t0 + p.win_a_ns, w1 = t0 + p.win_b_ns;
  while (gt() < t0) {}

  if (tid == 0 && p.I >= 0) {
    // ---------------- producer: TMA ring
    const int r0 = (int)((long long)b * ROWS / p.n_active);
    int nrb = ROWS / p.n_active / 128; if (nrb < 1) nrb = 1;
    for (int t = 0;; t++) {
      const int s = t % S;
      mbar_wait(&empty[(V & XC2) ? (s | 1) : s], ((t / S) & 1) ^ 1);   // C2: slot pairs share empty[s | 1]
      if (gt() >= tend) { s_nissued = t; __threadfence_block(); s_stop = 1; break; }
      const int col = (t & 127) * 64;                 // 128 boxes of 64 bf16 per 16 KB row, then the next 128-row block
      int row = r0 + ((t >> 7) % nrb) * 128; if (row > ROWS - 128) row = ROWS - 128;
      if (p.noload) { mbar_arrive(&full[s]); continue; }   // noload: slot handed over at once, no HBM traffic
      mbar_arrive_expect_tx(&full[s], TILE);
      tma_load_2d(As + s * TILE, &p.tm, &full[s], col, row);
    }
  } else if (tid == 1) {
    // ---------------- probe lane (warp 0 never issues tcgen05): clock64 vs globaltimer over the window
    u64 g = gt(); while (g < w0) { __nanosleep(500); g = gt(); }
    const u64 c0 = clock64(), g0 = gt(); u64 c1 = c0, g1 = g0;
    for (;;) { __nanosleep(1000); const u64 gg = gt(); if (gg >= w1) { c1 = clock64(); g1 = gt(); break; } }
    p.blk[b * 16 + 5] = c1 - c0; p.blk[b * 16 + 6] = g1 - g0;
  } else if (tid >= 32) {
    mma_role<V, NK>(p, smem, s_tmem, full, empty, &fin, &s_stop, &s_nissued, tend, w0, w1);
  }
  __syncwarp();
  tc_fence_before(); __syncthreads(); tc_fence_after();
  if (tid >= 32) tmem_dealloc(s_tmem, 256);
}

__global__ void fill_kernel(unsigned* q, size_t n, int data, int f8) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const unsigned h = hash32((unsigned)i ^ hash32((unsigned)(i >> 32) + 77u));
    q[i] = !data ? 0u : f8 ? rand_word8(h, data) : rand_word(h);
  }
}

static void sleep_until_s(double t) { double d = t - cap::Nvml::now(); if (d > 0) std::this_thread::sleep_for(std::chrono::duration<double>(d)); }
static double median(std::vector<double> v) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

typedef void (*KF)(const Params);
template <int V> static KF kern(int n) {   // n = k MMAs per tile (bf16: I / 64, fp8: I / 128). Without K: one kernel for all k; with K: one kernel per k
  if constexpr ((V & XK) == 0) return ridge_kernel<V>;
  else switch (n) {
    case 1: return ridge_kernel<V, 1>; case 2: return ridge_kernel<V, 2>; case 3: return ridge_kernel<V, 3>; case 4: return ridge_kernel<V, 4>;
    case 5: return ridge_kernel<V, 5>; case 6: return ridge_kernel<V, 6>; case 8: return ridge_kernel<V, 8>; case 12: return ridge_kernel<V, 12>;
    case 10: return ridge_kernel<V, 10>; case 16: return ridge_kernel<V, 16>; case 24: return ridge_kernel<V, 24>; case 32: return ridge_kernel<V, 32>;   // set ridge_high (I = 640-2048)
    default: return nullptr;
  }
}

int main() {
  cap::Dev D = cap::init_dev(); const int nsm = D.nsm;
  static Params p; memset(&p, 0, sizeof p);
  void* buf; const size_t nbytes = (size_t)ROWS * COLS * 2; CK(cudaMalloc(&buf, nbytes));
  CK(cudaMalloc(&p.t0, 8)); CK(cudaMalloc(&p.blk, nsm * 16 * 8));
  int* h_flag; CK(cudaHostAlloc(&h_flag, 64, cudaHostAllocMapped)); int* dh; CK(cudaHostGetDevicePointer(&dh, h_flag, 0)); p.h_flag = dh;
  { cuuint32_t box[2] = {64, 128}, es[2] = {1, 1}; cuuint64_t dim[2] = {COLS, ROWS}, st[1] = {COLS * 2};
    CUresult r = cuTensorMapEncodeTiled(&p.tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, buf, dim, st, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r) { fprintf(stderr, "cuTensorMapEncodeTiled %d\n", (int)r); return 1; } }
  const std::map<std::string, int> armv = {{"naive", 0}, {"K", XK}, {"L", XL}, {"C2", XC2},
                                           {"KL", XK | XL}, {"KC2", XK | XC2}, {"LC2", XL | XC2}, {"opt", XK | XL | XC2}};
  auto pick = [&](int v, int n) -> KF {
    switch (v) {
      case 0: return kern<0>(n); case XK: return kern<XK>(n); case XL: return kern<XL>(n); case XC2: return kern<XC2>(n);
      case XK | XL: return kern<XK | XL>(n); case XK | XC2: return kern<XK | XC2>(n); case XL | XC2: return kern<XL | XC2>(n);
      case XK | XL | XC2: return kern<XK | XL | XC2>(n);
      case XF8: return kern<XF8>(n); case XF8 | XK | XL | XC2: return kern<XF8 | XK | XL | XC2>(n);   // fp8: naive and opt only
      default: return nullptr;
    }
  };
  { int occ = 0; KF k0 = ridge_kernel<0>; CK(cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k0, NT, SMEM_BYTES)); if (occ != 1) { fprintf(stderr, "occupancy %d\n", occ); return 1; } }
  cap::Nvml nv; nv.start(D.nd, 1000);
  int filled = -1;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    cap::Cfg c(line);
    const std::string Is = c.s("I", "0"), ds = c.s("data", "urand"), arm = c.s("arm", "naive");
    p.I = Is == "inf" ? -1 : atoi(Is.c_str()); p.noload = (int)c.d("noload", 0);
    if (!armv.count(arm)) { fprintf(stderr, "unknown arm %s\n", arm.c_str()); return 1; }
    const std::string dt = c.s("dtype", "bf16");
    if (dt != "bf16" && dt != "fp8") { fprintf(stderr, "dtype must be bf16 or fp8\n"); return 1; }
    const bool f8 = dt == "fp8"; const int ku = f8 ? 128 : 64;   // I step of one MMA per tile
    if (f8 && arm != "naive" && arm != "opt") { fprintf(stderr, "dtype=fp8 supports arms naive and opt only\n"); return 1; }
    const int v = armv.at(arm) | (f8 ? XF8 : 0);
    if ((v & ~XF8) && (p.I <= 0 || ((v & XK) && p.I % ku))) { fprintf(stderr, "arm %s: needs I > 0%s\n", arm.c_str(), (v & XK) ? (f8 ? ", I % 128 = 0" : ", I % 64 = 0") : ""); return 1; }
    if (p.noload && p.I <= 0) { fprintf(stderr, "noload needs I > 0\n"); return 1; }
    KF kf = pick(v, p.I / ku);
    if (!kf) { fprintf(stderr, "arm %s: no kernel for k = %d MMAs per tile\n", arm.c_str(), p.I / ku); return 1; }
    static std::map<KF, bool> attr; if (!attr[kf]) { CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES)); attr[kf] = true; }
    p.data = ds == "zero" ? 0 : ds == "urandx" ? 2 : 1;
    if (ds != "zero" && ds != "urand" && !(ds == "urandx" && f8)) { fprintf(stderr, "data must be zero or urand (fp8 also urandx)\n"); return 1; }
    p.n_active = (int)c.d("n", nsm);
    const double dur = c.d("dur_s", 3.5), wa = c.d("win_a", 0.4), wb = c.d("win_b", 0.95), win = (wb - wa) * dur;
    p.dur_ns = (long long)(dur * 1e9); p.win_a_ns = (long long)(wa * dur * 1e9); p.win_b_ns = (long long)(wb * dur * 1e9);
    if (filled != p.data + 4 * f8) { fill_kernel<<<4096, 256>>>((unsigned*)buf, nbytes / 4, p.data, f8); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); filled = p.data + 4 * f8; }
    std::this_thread::sleep_for(std::chrono::milliseconds((int)c.d("pre_idle_ms", 300)));
    CK(cudaMemset(p.t0, 0, 8)); CK(cudaMemset(p.blk, 0, nsm * 128)); CK(cudaDeviceSynchronize()); *(volatile int*)h_flag = 0;
    kf<<<nsm, NT, SMEM_BYTES>>>(p); CK(cudaGetLastError());
    { double tw = cap::Nvml::now(); while (*(volatile int*)h_flag == 0) if (cap::Nvml::now() - tw > 10) { fprintf(stderr, "kernel did not start\n"); return 1; } }
    const double h0 = cap::Nvml::now() + 0.0003;
    double hA = h0 + wa * dur, hB = h0 + wb * dur;
    sleep_until_s(hA); const unsigned long long eA = nv.energy_mj(); hA = cap::Nvml::now();
    sleep_until_s(hB); const unsigned long long eB = nv.energy_mj(); hB = cap::Nvml::now();
    { cudaError_t q;   // watchdog: a launch that runs 15 s past its duration is a hang; report it and stop
      while ((q = cudaStreamQuery(0)) == cudaErrorNotReady) {
        if (cap::Nvml::now() - h0 > dur + 15) { fprintf(stderr, "HANG: %s\n", line.c_str()); printf("{\"hang\":1,\"cfg\":\"%s\"}\n", line.c_str()); fflush(stdout); exit(3); }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      CK(q); }
    std::vector<u64> hb(nsm * 16); CK(cudaMemcpy(hb.data(), p.blk, hb.size() * 8, cudaMemcpyDeviceToHost));
    double F = 0, B = 0; std::vector<double> m1, m2;
    for (int i = 0; i < p.n_active; i++) { const u64* h = &hb[i * 16]; F += h[0]; B += h[1];
      if (h[3]) m2.push_back((double)h[2] / h[3] * 1e3);
      if (h[6]) m1.push_back((double)h[5] / h[6] * 1e3); }
    const double A_F = F / win / 1e12, A_B = B / win / 1e12;
    const cap::Nvml::Sum sm = nv.summary(hA, hB); const double P = (eB - eA) / 1000.0 / (hB - hA);
    const bool vz = ds == "zero" && cap::valid_zero(sm) && P < 950.0;
    printf("{\"name\":\"%s\",\"round\":%d,\"I\":\"%s\",\"prec\":\"%s\",\"data\":\"%s\",\"mode\":\"cont\",\"n\":%d,\"A_main\":%.4f,"
           "\"TFLOPS\":%.2f,\"TBs\":%.4f,\"P_W\":%.2f,\"w_max_nvml\":%.1f,\"mhz_true\":%.1f,\"mhz_true_mmawarp\":%.1f,\"mhz_nvml\":%.0f,"
           "\"temp\":%.1f,\"share4\":%.3f,\"reasons\":\"0x%llx\",\"nsamp\":%d,\"valid_zero\":%d,\"stages\":%d,\"noload\":%d,\"xarm\":\"%s\",\"bus\":\"%s\"}\n",
           c.s("name", "").c_str(), (int)c.d("round", 0), Is.c_str(), dt.c_str(), ds.c_str(), p.n_active, p.I == 0 ? A_B : A_F, A_F, A_B, P, sm.w_max,
           median(m1), median(m2), sm.mhz_avg, sm.temp, sm.share4, sm.rsn_or, sm.n, (int)vz, S, p.noload, arm.c_str(), D.bus);
    fflush(stdout);
  }
  nv.stop();
  return 0;
}
