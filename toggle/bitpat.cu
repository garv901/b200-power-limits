// bitpat: does the bit pattern of the data change memory / interconnect power on B200?
// Separates "count of 1s" (Hamming weight) from "bit toggles" (transitions on a wire between beats).
//
// Ops (each runs for SEC seconds; the first WARM seconds are dropped):
//   read   stream-read an 8 GiB HBM buffer (ld.global.cs, XOR-reduce into a register)
//   write  stream-write 8 GiB to HBM; data comes from a 24 MiB L2-resident source with the same pattern
//   copy   HBM -> HBM copy (8 GiB src -> 8 GiB dst)
//   readl2 stream-read the 24 MiB source again and again (L2 hits, no HBM)
//   h2d    pinned host -> device copies over PCIe (1 GiB), d2h the reverse
//   pf, smem, dsmem: D1 paths (HBM -> L2 only; SM-local shared memory; partner SM's shared memory), see the kernels
// Patterns are 32-bit words w(i) = base(i) ^ rnd(i):
//   base(i) = A or B, alternating every 2^k bytes; rnd(i) = random bits with P(bit=1) = p (p and 1-p have the same
//   toggle rate 2p(1-p) but opposite 1-counts), or 0.
// Power: NVML total energy (board), POWER_INSTANT scope GPU and scope MEMORY (HBM rail), temps, clocks, 10 ms samples.
// env COMP=1: the two 8 GiB HBM buffers are compressible (cuMemCreate, CU_MEM_ALLOCATION_COMP_GENERIC).
// usage: bitpat <out.csv> [sec=5] [warm=1.5] [passes=2] [ops=read,write,copy,readl2,h2d,d2h] [pats=all]
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nvml.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cmath>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define NK(x) do { nvmlReturn_t r_ = (x); if (r_ != NVML_SUCCESS) { fprintf(stderr, "%s:%d nvml %s\n", __FILE__, __LINE__, nvmlErrorString(r_)); } } while (0)

struct Pat { const char *name; uint32_t A, B; int k; int rmode; int lanes; int prm; int inv; };
// inv = 1 (D1, software-inversion bound): after the fill, each byte is inverted when more than 4 of its bits differ from the
//   same byte of the previous 32 B sector (as stored), so at most 4 bits per byte flip between sectors. No flags are kept:
//   this is the free upper bound of a software DBI code, not a usable encoding.
// lanes > 0: only the first `lanes` bytes of each 32 B sector take the A/B alternation (the rest stay A);
// lanes < 0: only bytes at positions that are multiples of -lanes within the sector. prm: parameter of rmode 11/12.
// rmode 9: the same bf16 N(0,0.02) values as rmode 8, stored as byte planes: in each 4 KiB block the first 2 KiB hold the high bytes
//   (sign + 7 exponent bits) of 2048 values and the last 2 KiB their low bytes. Same information, fewer toggles in the high plane.
// rmode 10: same split with 32-byte granularity (16 high bytes, 16 low bytes per 32-byte group of 16 values).
// rmode: 0 none, 1 p=1/2, 2 p=1/4, 3 p=3/4, 4 p=1/8, 5 p=7/8, 6 p=1/16, 7 p=15/16, 8 bf16 N(0, 0.02) pairs
static const Pat PATS[] = {
  {"zero", 0, 0, 30, 0}, {"ones", ~0u, ~0u, 30, 0}, {"c55", 0x55555555u, 0x55555555u, 30, 0},
  {"alt4", 0, ~0u, 2, 0}, {"alt16", 0, ~0u, 4, 0}, {"alt32", 0, ~0u, 5, 0}, {"alt64", 0, ~0u, 6, 0},
  {"alt128", 0, ~0u, 7, 0}, {"alt256", 0, ~0u, 8, 0}, {"alt4k", 0, ~0u, 12, 0},
  {"a55aa4", 0x55555555u, 0xAAAAAAAAu, 2, 0}, {"a55aa64", 0x55555555u, 0xAAAAAAAAu, 6, 0},
  {"r50", 0, 0, 30, 1}, {"r25", 0, 0, 30, 2}, {"r75", 0, 0, 30, 3}, {"r12", 0, 0, 30, 4}, {"r88", 0, 0, 30, 5},
  {"r06", 0, 0, 30, 6}, {"r94", 0, 0, 30, 7}, {"bf16n", 0, 0, 30, 8},
  {"bf16bp", 0, 0, 30, 9}, {"bf16bp32", 0, 0, 30, 10},
  // E2: flip the low k bits of every byte at each 32 B sector boundary (fkK), and the same masks held constant (ckK)
  {"fk1", 0, 0x01010101u, 5, 0}, {"fk2", 0, 0x03030303u, 5, 0}, {"fk3", 0, 0x07070707u, 5, 0}, {"fk4", 0, 0x0F0F0F0Fu, 5, 0},
  {"fk5", 0, 0x1F1F1F1Fu, 5, 0}, {"fk6", 0, 0x3F3F3F3Fu, 5, 0}, {"fk7", 0, 0x7F7F7F7Fu, 5, 0}, {"fk8", 0, 0xFFFFFFFFu, 5, 0},
  {"ck1", 0x01010101u, 0x01010101u, 30, 0}, {"ck2", 0x03030303u, 0x03030303u, 30, 0}, {"ck3", 0x07070707u, 0x07070707u, 30, 0},
  {"ck4", 0x0F0F0F0Fu, 0x0F0F0F0Fu, 30, 0}, {"ck5", 0x1F1F1F1Fu, 0x1F1F1F1Fu, 30, 0}, {"ck6", 0x3F3F3F3Fu, 0x3F3F3F3Fu, 30, 0},
  {"ck7", 0x7F7F7F7Fu, 0x7F7F7F7Fu, 30, 0}, {"ck8", 0xFFFFFFFFu, 0xFFFFFFFFu, 30, 0},
  // E2: all 8 bits flip at the sector boundary, but only in some byte lanes of the 32 B sector
  {"ln1", 0, ~0u, 5, 0, 1}, {"ln4", 0, ~0u, 5, 0, 4}, {"ln8", 0, ~0u, 5, 0, 8}, {"ln16", 0, ~0u, 5, 0, 16},
  {"ln8s", 0, ~0u, 5, 0, -4}, {"ln16s", 0, ~0u, 5, 0, -2},
  // D1: random and bf16 data after free software inversion (inv = 1)
  {"r50i", 0, 0, 30, 1, 0, 0, 1}, {"bf16i", 0, 0, 30, 8, 0, 0, 1},
  // E3: set compressibility. zlNN: NN % of 128 B lines all zero, the rest random; lbN: every byte random in its low N bits
  {"zl25", 0, 0, 30, 11, 0, 25}, {"zl50", 0, 0, 30, 11, 0, 50}, {"zl75", 0, 0, 30, 11, 0, 75}, {"zl90", 0, 0, 30, 11, 0, 90},
  {"lb1", 0, 0, 30, 12, 0, 1}, {"lb2", 0, 0, 30, 12, 0, 2}, {"lb4", 0, 0, 30, 12, 0, 4}, {"lb6", 0, 0, 30, 12, 0, 6},
};
static const int NPAT = sizeof(PATS) / sizeof(PATS[0]);

__host__ __device__ inline uint32_t hsh(uint64_t i, uint32_t salt) {   // splitmix64 finalizer, 32 bits out
  uint64_t z = i * 0x9E3779B97F4A7C15ull + (uint64_t)salt * 0xBF58476D1CE4E5B9ull + 0x94D049BB133111EBull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return (uint32_t)(z ^ (z >> 31));
}
__device__ inline uint32_t bf16n(uint64_t i, int half) {
  uint32_t a = hsh(i, 11 + 2 * half), b = hsh(i, 12 + 2 * half);
  float u1 = (a + 1.0f) * 2.3283064e-10f, u2 = b * 2.3283064e-10f;
  float g = sqrtf(-2.f * logf(u1)) * cospif(2.f * u2) * 0.02f;
  return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(g));
}
__global__ void fill(uint32_t *p, uint64_t nw, Pat P, uint32_t salt) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < nw; i += (uint64_t)gridDim.x * blockDim.x) {
    uint32_t base = (((i * 4) >> P.k) & 1) ? P.B : P.A, r = 0;
    if (P.lanes) {
      uint32_t m = 0;
      for (int q = 0; q < 4; q++) { int pos = (int)((i * 4 + q) & 31); bool on = P.lanes > 0 ? pos < P.lanes : (pos % (-P.lanes)) == 0; if (on) m |= 0xFFu << (8 * q); }
      base = P.A ^ ((base ^ P.A) & m);
    }
    uint64_t j = i + ((uint64_t)salt << 40);
    switch (P.rmode) {
      case 1: r = hsh(j, 1); break;
      case 2: r = hsh(j, 1) & hsh(j, 2); break;
      case 3: r = hsh(j, 1) | hsh(j, 2); break;
      case 4: r = hsh(j, 1) & hsh(j, 2) & hsh(j, 3); break;
      case 5: r = hsh(j, 1) | hsh(j, 2) | hsh(j, 3); break;
      case 6: r = hsh(j, 1) & hsh(j, 2) & hsh(j, 3) & hsh(j, 4); break;
      case 7: r = hsh(j, 1) | hsh(j, 2) | hsh(j, 3) | hsh(j, 4); break;
      case 8: r = bf16n(j, 0) | (bf16n(j, 1) << 16); break;
      case 9: case 10: {   // byte i*4..i*4+3 of the block: value v = (block*G + idx), plane hi/lo
        const uint64_t G = P.rmode == 9 ? 2048 : 16;                    // values per block
        uint64_t byte0 = i * 4, blk = byte0 / (2 * G), off = byte0 % (2 * G); int hi = off < G; uint64_t v0 = blk * G + (hi ? off : off - G);
        uint32_t w = 0;
        for (int q = 0; q < 4; q++) { uint64_t v = v0 + q; uint64_t jj = v / 2 + ((uint64_t)salt << 40); uint32_t x = bf16n(jj, (int)(v & 1));
          w |= ((hi ? (x >> 8) : x) & 0xFFu) << (8 * q); }
        r = w; break; }
      case 11: r = (hsh(((i * 4) >> 7) + ((uint64_t)salt << 40), 7) % 100 < (uint32_t)P.prm) ? 0u : hsh(j, 1); break;
      case 12: r = hsh(j, 1) & (((1u << P.prm) - 1u) * 0x01010101u); break;
    }
    p[i] = base ^ r;
  }
}
// inv: thread = (chunk of 4096 sectors, byte lane); walks its chunk in address order (32 threads of a warp = 32 lanes
// of the same sector, so accesses coalesce). The first sector of each chunk is left as is.
__global__ void binv(uint8_t *p, uint64_t nbytes) {
  const uint64_t CS = 4096; uint64_t nsec = nbytes / 32, nch = (nsec + CS - 1) / CS;
  for (uint64_t t = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; t < nch * 32; t += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t c = t / 32, L = t % 32, s0 = c * CS, s1 = min(nsec, s0 + CS);
    uint8_t prev = p[s0 * 32 + L];
    for (uint64_t q = s0 + 1; q < s1; q++) {
      uint8_t v = p[q * 32 + L];
      if (__popc((uint32_t)(uint8_t)(v ^ prev)) > 4) v = (uint8_t)~v;
      p[q * 32 + L] = v; prev = v;
    }
  }
}
__global__ void rd(const uint4 *__restrict__ p, uint64_t n, uint32_t *sink, uint32_t magic) {
  uint32_t acc = 0;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    uint4 v = __ldcs(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == magic) sink[0] = acc;
}
__global__ void wr(uint4 *__restrict__ d, uint64_t n, const uint4 *__restrict__ s, uint64_t ns) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
    __stcs(d + i, __ldcg(s + (i % ns)));
}
__global__ void cp(uint4 *__restrict__ d, const uint4 *__restrict__ s, uint64_t n) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
    __stcs(d + i, __ldcs(s + i));
}

// D1 (where is the DBI-like coding?): three paths that skip parts of the HBM read path.
// pf: HBM -> L2 only (cp.async.bulk.prefetch.L2 of 64 KiB per warp, paced by one 16 B load; from toggle/e5). The SMs
//     receive almost nothing, so the HBM link and L2 fill are measured without the L2 -> SM crossbar.
__global__ void pf(const char *__restrict__ p, uint64_t nbytes, uint32_t *sink, uint32_t magic) {
  const uint32_t CH = 65536; uint64_t nch = nbytes / CH; uint32_t acc = 0;
  uint64_t w = (blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) / 32, nw = (uint64_t)gridDim.x * blockDim.x / 32;
  int lane = threadIdx.x & 31;
  for (uint64_t c = w; c < nch; c += nw) {
    const char *a = p + c * CH;
    if (lane == 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a), "r"(CH) : "memory");
    __syncwarp();
    if (lane == 0) { uint4 v = __ldcs((const uint4 *)(a + CH - 16)); acc ^= v.x ^ v.w; }
  }
  if (acc == magic) sink[0] = acc;
}
// smem / dsmem: each block copies a 32 KiB slice of the L2-resident source into shared memory once, then reads it again
// and again (smem: its own; dsmem: the partner block's in a 2-block cluster, over the SM-to-SM network). Each step the
// warp's 512 B window moves by 32 B on odd steps, so the 16 B a thread receives alternates between the two kinds of
// 32 B sector (a bank always serves the same address mod 128, so without the shift no wire would see a toggle).
#define SMB 32768
#define SMR 256
__device__ __forceinline__ void smem_body(const uint4 *__restrict__ src, uint64_t nsrc, uint32_t *sink, uint32_t magic, bool remote) {
  __shared__ __align__(16) uint4 t[SMB / 16];
  const int N = SMB / 16;
  uint64_t off = ((uint64_t)blockIdx.x * N) % (nsrc - N);
  for (int i = threadIdx.x; i < N; i += blockDim.x) t[i] = src[off + i];
  uint32_t base = (uint32_t)__cvta_generic_to_shared(t);
  if (remote) {
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
    uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rk));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(base) : "r"(base), "r"(rk ^ 1u));
  } else __syncthreads();
  uint32_t acc = 0;
  for (int j = 0; j < SMR * 2; j++) {
    int idx = (threadIdx.x + j * blockDim.x + 2 * (j & 1)) & (N - 1);
    uint32_t a = base + idx * 16, x, y, z, w;
    if (remote) asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(a));
    else asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(a));
    acc ^= x ^ y ^ z ^ w;
  }
  if (remote) asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (acc == magic) sink[0] = acc;
}
__global__ void __launch_bounds__(1024) smem_rd(const uint4 *__restrict__ s, uint64_t n, uint32_t *sink, uint32_t magic) { smem_body(s, n, sink, magic, false); }
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(1024) dsmem_rd(const uint4 *__restrict__ s, uint64_t n, uint32_t *sink, uint32_t magic) { smem_body(s, n, sink, magic, true); }

// ---------- NVML sampler ----------
struct Sample { double t; double pg, pm; int tg, tm; unsigned sm, mem; unsigned long long reasons; };
static nvmlDevice_t H;
static std::atomic<bool> g_run{false}, g_quit{false};
static std::vector<Sample> g_samp;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void sampler() {
  while (!g_quit) {
    if (!g_run) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
    nvmlFieldValue_t f[4]; memset(f, 0, sizeof f);
    f[0].fieldId = NVML_FI_DEV_POWER_INSTANT; f[0].scopeId = NVML_POWER_SCOPE_GPU;
    f[1].fieldId = NVML_FI_DEV_POWER_AVERAGE; f[1].scopeId = NVML_POWER_SCOPE_MEMORY;   // INSTANT is not served for memory scope
    f[2].fieldId = NVML_FI_DEV_MEMORY_TEMP;
    f[3].fieldId = NVML_FI_DEV_POWER_INSTANT; f[3].scopeId = NVML_POWER_SCOPE_MEMORY;
    nvmlDeviceGetFieldValues(H, 4, f);
    static bool once = false; if (!once) { once = true; fprintf(stderr, "nvml rc: gpu_inst %d mem_avg %d mem_temp %d mem_inst %d\n", f[0].nvmlReturn, f[1].nvmlReturn, f[2].nvmlReturn, f[3].nvmlReturn); }
    Sample s{}; s.t = now();
    s.pg = f[0].nvmlReturn == NVML_SUCCESS ? f[0].value.uiVal / 1000.0 : -1;
    s.pm = f[1].nvmlReturn == NVML_SUCCESS ? f[1].value.uiVal / 1000.0 : -1;
    s.tm = f[2].nvmlReturn == NVML_SUCCESS ? (int)f[2].value.uiVal : -1;
    unsigned tg = 0; nvmlDeviceGetTemperature(H, NVML_TEMPERATURE_GPU, &tg); s.tg = tg;
    nvmlDeviceGetClockInfo(H, NVML_CLOCK_SM, &s.sm); nvmlDeviceGetClockInfo(H, NVML_CLOCK_MEM, &s.mem);
    nvmlDeviceGetCurrentClocksEventReasons(H, &s.reasons);
    g_samp.push_back(s);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

static void *comp_alloc(size_t n) {   // compressible device memory (Blackwell generic compression)
  CUmemAllocationProp pr = {}; pr.type = CU_MEM_ALLOCATION_TYPE_PINNED; pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  int dev; CK(cudaGetDevice(&dev)); pr.location.id = dev; pr.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
  size_t g; cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED); n = (n + g - 1) / g * g;
  CUmemGenericAllocationHandle h; if (cuMemCreate(&h, n, &pr, 0) != CUDA_SUCCESS) { fprintf(stderr, "cuMemCreate failed\n"); exit(1); }
  CUmemAllocationProp got = {}; cuMemGetAllocationPropertiesFromHandle(&got, h);
  fprintf(stderr, "comp alloc %zu bytes, granted compressionType %d\n", n, (int)got.allocFlags.compressionType);
  CUdeviceptr va; cuMemAddressReserve(&va, n, 0, 0, 0); cuMemMap(va, n, 0, h, 0);
  CUmemAccessDesc ad = {}; ad.location = pr.location; ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; cuMemSetAccess(va, n, &ad, 1);
  return (void *)va;
}
static std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> o; size_t a = 0;
  while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); if (b > a) o.push_back(s.substr(a, b - a)); a = b + 1; }
  return o;
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: bitpat out.csv [sec] [warm] [passes] [ops] [pats]\n"); return 2; }
  double SEC = argc > 2 ? atof(argv[2]) : 5, WARM = argc > 3 ? atof(argv[3]) : 1.5; int PASSES = argc > 4 ? atoi(argv[4]) : 2;
  auto ops = split(argc > 5 ? argv[5] : "read,write,copy,readl2,h2d,d2h");
  std::vector<int> pats;
  if (argc > 6 && strcmp(argv[6], "all")) { for (auto &n : split(argv[6])) for (int i = 0; i < NPAT; i++) if (n == PATS[i].name) pats.push_back(i); }
  else for (int i = 0; i < NPAT; i++) pats.push_back(i);

  NK(nvmlInit_v2());
  char bus[32]; cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0)); CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));
  NK(nvmlDeviceGetHandleByPciBusId_v2(bus, &H));
  int sms = prop.multiProcessorCount;
  const uint64_t NB = 8ull << 30, NS = 24ull << 20, NH = 1ull << 30;
  uint32_t *a, *b, *s, *sink; void *hp;
  bool comp = getenv("COMP") && atoi(getenv("COMP"));
  CK(cudaFree(0));
  if (comp) { a = (uint32_t *)comp_alloc(NB); b = (uint32_t *)comp_alloc(NB); } else { CK(cudaMalloc(&a, NB)); CK(cudaMalloc(&b, NB)); } CK(cudaMalloc(&s, NS)); CK(cudaMalloc(&sink, 64)); CK(cudaMallocHost(&hp, NH));
  cudaStream_t st; CK(cudaStreamCreate(&st));
  // E6: ops p2pw (cudaMemcpyPeer to GPU 1) and p2pr (kernel on GPU 0 reads GPU 1 memory over NVLink) need a second visible GPU
  uint32_t *pb = nullptr; nvmlDevice_t H2 = nullptr; bool p2p = false;
  for (auto &o : ops) if (o.rfind("p2p", 0) == 0) p2p = true;
  if (p2p) {
    int nd = 0; CK(cudaGetDeviceCount(&nd)); if (nd < 2) { fprintf(stderr, "p2p needs 2 visible GPUs\n"); return 3; }
    int can = 0; CK(cudaDeviceCanAccessPeer(&can, 0, 1)); fprintf(stderr, "peer access 0->1: %d\n", can);
    char bus2[32]; CK(cudaDeviceGetPCIBusId(bus2, sizeof bus2, 1)); NK(nvmlDeviceGetHandleByPciBusId_v2(bus2, &H2));
    CK(cudaSetDevice(1)); CK(cudaMalloc(&pb, NB)); CK(cudaDeviceEnablePeerAccess(0, 0));
    CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0));
    fprintf(stderr, "p2p peer bus %s\n", bus2);
  }
  FILE *fo = fopen(argv[1], "w");
  fprintf(fo, "bus,pass,op,pat,ones_frac,tog_lag4,tog_lag32,tog_lag64,sec,gbps,board_w,pg_w,pm_w,pm_sd,tg,tm,sm_mhz,mem_mhz,reasons,n,peer_w\n");
  std::thread th(sampler);
  int grid = sms * 4, blk = 1024;

  // measured pattern statistics on 1 MiB: ones fraction and toggle fraction between words 4, 32 and 64 bytes apart
  auto stats = [&](uint32_t *p, double *o) {
    static std::vector<uint32_t> h(1 << 18); CK(cudaMemcpy(h.data(), p, h.size() * 4, cudaMemcpyDeviceToHost));
    double ones = 0, t1 = 0, t8 = 0, t16 = 0;
    for (size_t i = 0; i < h.size(); i++) {
      ones += __builtin_popcount(h[i]);
      if (i >= 1) t1 += __builtin_popcount(h[i] ^ h[i - 1]);
      if (i >= 8) t8 += __builtin_popcount(h[i] ^ h[i - 8]);
      if (i >= 16) t16 += __builtin_popcount(h[i] ^ h[i - 16]);
    }
    o[0] = ones / (32.0 * h.size()); o[1] = t1 / (32.0 * (h.size() - 1)); o[2] = t8 / (32.0 * (h.size() - 8)); o[3] = t16 / (32.0 * (h.size() - 16));
  };

  auto run_cell = [&](int pass, const std::string &op, int pi) {
    const Pat &P = PATS[pi]; double st4[4];
    // fill: every buffer the op touches gets the pattern (salts differ so src/dst/l2 sources are independent random draws)
    auto fl = [&](uint32_t *q, uint64_t nb, uint32_t salt) { fill<<<sms * 8, 512>>>(q, nb / 4, P, salt); if (P.inv) binv<<<sms * 8, 512>>>((uint8_t *)q, nb); };
    fl(a, NB, 1); fl(s, NS, 2);
    if (op == "copy" || op == "h2d") fl(b, NB, 3);   // dst starts with the same pattern too
    if (op.rfind("p2p", 0) == 0) { CK(cudaDeviceSynchronize()); CK(cudaSetDevice(1)); fl(pb, NB, 4); CK(cudaDeviceSynchronize()); CK(cudaSetDevice(0)); }
    CK(cudaDeviceSynchronize()); stats(op == "p2pr" ? pb : a, st4);
    if (op == "h2d") { CK(cudaMemcpy(hp, a, NH, cudaMemcpyDeviceToHost)); }
    uint64_t bytes_per = 0;
    auto launch = [&]() {
      if (op == "read") { rd<<<grid, blk, 0, st>>>((const uint4 *)a, NB / 16, sink, 0x9e3779b9u); bytes_per = NB; }
      else if (op == "write") { wr<<<grid, blk, 0, st>>>((uint4 *)a, NB / 16, (const uint4 *)s, NS / 16); bytes_per = NB; }
      else if (op == "copy") { cp<<<grid, blk, 0, st>>>((uint4 *)b, (const uint4 *)a, NB / 16); bytes_per = NB; }
      else if (op == "readl2") { for (int r = 0; r < 32; r++) rd<<<grid, blk, 0, st>>>((const uint4 *)s, NS / 16, sink, 0x9e3779b9u); bytes_per = NS * 32; }
      else if (op == "h2d") { CK(cudaMemcpyAsync(b, hp, NH, cudaMemcpyHostToDevice, st)); bytes_per = NH; }
      else if (op == "d2h") { CK(cudaMemcpyAsync(hp, a, NH, cudaMemcpyDeviceToHost, st)); bytes_per = NH; }
      else if (op == "p2pw") { CK(cudaMemcpyPeerAsync(pb, 1, a, 0, NB, st)); bytes_per = NB; }
      else if (op == "pf") { pf<<<grid, blk, 0, st>>>((const char *)a, NB, sink, 0x9e3779b9u); bytes_per = NB; }   // gbps not DRAM bytes (E5: ~28 %)
      else if (op == "smem") { smem_rd<<<sms * 2, 1024, 0, st>>>((const uint4 *)s, NS / 16, sink, 0x9e3779b9u); bytes_per = (uint64_t)sms * 2 * SMB * SMR * 2; }
      else if (op == "dsmem") { dsmem_rd<<<sms * 2, 1024, 0, st>>>((const uint4 *)s, NS / 16, sink, 0x9e3779b9u); bytes_per = (uint64_t)sms * 2 * SMB * SMR * 2; }
      else if (op == "p2pr") { rd<<<grid, blk, 0, st>>>((const uint4 *)pb, NB / 16, sink, 0x9e3779b9u); bytes_per = NB; }
      else { fprintf(stderr, "unknown op %s\n", op.c_str()); exit(2); }
    };
    // E3: ONESHOT=1 runs each op once (for ncu counters), no timing loop
    if (getenv("ONESHOT") && atoi(getenv("ONESHOT"))) { launch(); CK(cudaStreamSynchronize(st)); printf("oneshot %s %s ones=%.3f tog32=%.3f\n", op.c_str(), P.name, st4[0], st4[2]); fflush(stdout); return; }
    // warm-up phase
    double t0 = now(); while (now() - t0 < WARM) { launch(); CK(cudaStreamSynchronize(st)); }
    unsigned long long e0, e1, f0 = 0, f1 = 0; nvmlDeviceGetTotalEnergyConsumption(H, &e0); if (H2) nvmlDeviceGetTotalEnergyConsumption(H2, &f0);
    g_samp.clear(); g_samp.reserve(4096); g_run = true;
    double t1 = now(); uint64_t moved = 0; int it = 0;
    while (now() - t1 < SEC - WARM) { launch(); moved += bytes_per; if (++it % 4 == 0) CK(cudaStreamSynchronize(st)); }
    CK(cudaStreamSynchronize(st)); double t2 = now(); g_run = false; nvmlDeviceGetTotalEnergyConsumption(H, &e1); if (H2) nvmlDeviceGetTotalEnergyConsumption(H2, &f1);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    double pg = 0, pm = 0, pm2 = 0, tg = 0, tm = 0, sm = 0, mem = 0; unsigned long long rs = 0; int n = 0;
    for (auto &x : g_samp) { pg += x.pg; pm += x.pm; pm2 += x.pm * x.pm; tg += x.tg; tm += x.tm; sm += x.sm; mem += x.mem; rs |= x.reasons; n++; }
    if (!n) n = 1;
    if (getenv("TRACE")) { static FILE *tf = nullptr; if (!tf) { tf = fopen(getenv("TRACE"), "w"); fprintf(tf, "pass,op,pat,t,pg_w,pm_w,tg,tm,sm,mem,reasons\n"); }
      for (auto &x : g_samp) fprintf(tf, "%d,%s,%s,%.4f,%.1f,%.1f,%d,%d,%u,%u,0x%llx\n", pass, op.c_str(), P.name, x.t, x.pg, x.pm, x.tg, x.tm, x.sm, x.mem, x.reasons);
      fflush(tf); }
    double dt = t2 - t1, pmm = pm / n;
    fprintf(fo, "%s,%d,%s,%s,%.4f,%.4f,%.4f,%.4f,%.3f,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.0f,%.0f,0x%llx,%d,%.2f\n", bus, pass, op.c_str(), P.name,
            st4[0], st4[1], st4[2], st4[3], dt, moved / dt / 1e9, (e1 - e0) / 1000.0 / dt, pg / n, pmm, sqrt(std::max(0.0, pm2 / n - pmm * pmm)),
            tg / n, tm / n, sm / n, mem / n, rs, n, H2 ? (f1 - f0) / 1000.0 / dt : -1.0);
    fflush(fo);
    printf("%d %-6s %-8s ones=%.3f tog4=%.3f  %7.1f GB/s  board %6.1f W  mem %6.1f W  Tg %.1f Tm %.1f\n", pass, op.c_str(), P.name, st4[0], st4[1],
           moved / dt / 1e9, (e1 - e0) / 1000.0 / dt, pmm, tg / n, tm / n);
    fflush(stdout);
  };
  // idle reference
  auto idle = [&](int pass) {
    unsigned long long e0, e1; nvmlDeviceGetTotalEnergyConsumption(H, &e0); g_samp.clear(); g_run = true; double t1 = now();
    std::this_thread::sleep_for(std::chrono::milliseconds((int)(1000 * (SEC - WARM)))); g_run = false; double t2 = now();
    nvmlDeviceGetTotalEnergyConsumption(H, &e1); std::this_thread::sleep_for(std::chrono::milliseconds(15));
    double pm = 0, pg = 0, tg = 0, tm = 0; int n = 0; for (auto &x : g_samp) { pm += x.pm; pg += x.pg; tg += x.tg; tm += x.tm; n++; } if (!n) n = 1;
    fprintf(fo, "%s,%d,idle,none,0,0,0,0,%.3f,0,%.2f,%.2f,%.2f,0,%.2f,%.2f,0,0,0x0,%d,-1\n", bus, pass, t2 - t1, (e1 - e0) / 1000.0 / (t2 - t1), pg / n, pm / n, tg / n, tm / n, n);
    printf("%d idle board %.1f W mem %.1f W\n", pass, (e1 - e0) / 1000.0 / (t2 - t1), pm / n); fflush(fo);
  };
  bool noidle = getenv("NOIDLE") && atoi(getenv("NOIDLE"));   // E8: long cells without the idle windows
  for (int pass = 0; pass < PASSES; pass++) {
    if (!noidle) idle(pass);
    std::vector<std::pair<std::string, int>> cells;
    for (auto &op : ops) for (int pi : pats) cells.push_back({op, pi});
    if (pass % 2) std::reverse(cells.begin(), cells.end());
    for (auto &c : cells) run_cell(pass, c.first, c.second);
  }
  if (!noidle) idle(PASSES);
  g_quit = true; th.join(); fclose(fo);
  printf("done\n");
  return 0;
}
