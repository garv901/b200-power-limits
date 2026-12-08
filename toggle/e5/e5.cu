// E5: where does the random-vs-zero HBM read power go? The same 8 GiB buffer (or a 24 MiB L2-resident one) is
// streamed through paths that stop at different stages:
//   pf      HBM -> L2 only: each warp issues cp.async.bulk.prefetch.L2 of a 64 KiB chunk, then loads one 16 B word
//           at the end of the chunk (to pace the stream; 1/4096 of the bytes reach registers)
//   tma     HBM -> shared memory: one block per SM, thread 0 runs a 4-stage ring of 32 KiB cp.async.bulk copies
//           (mbarrier complete_tx); no thread ever reads the data
//   ldg     HBM -> registers: ld.global.cs + XOR, grid = 4 x SMs x 1024 threads (same as toggle/bitpat read)
//   ldgN    HBM -> registers on N SMs (N = 37, 74, 148): N blocks x 1024 threads, 150 KB dynamic smem so one block
//           per SM, 4 loads in flight per thread
//   l2      24 MiB L2-resident buffer re-read with ldg (no HBM)
// Patterns: zero, r50, alt32, bf16n (fill code copied from toggle/bitpat.cu).
// Power: NVML energy counter (board), POWER_AVERAGE scope MEMORY (HBM rail), temps, clocks, reasons; 10 ms samples.
// usage: e5 <out.csv> [sec=5] [warm=1.5] [passes=2] [paths=pf,tma,ldg,ldg37,ldg74,ldg148,l2] [pats=zero,r50,alt32,bf16n]
//        e5 --once <path> <pat>   (one launch of the path, for ncu dram__bytes checks)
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

struct Pat { const char *name; uint32_t A, B; int k; int rmode; };
static const Pat PATS[] = { {"zero", 0, 0, 30, 0}, {"r50", 0, 0, 30, 1}, {"alt32", 0, ~0u, 5, 0}, {"bf16n", 0, 0, 30, 8} };
static const int NPAT = 4;

__host__ __device__ inline uint32_t hsh(uint64_t i, uint32_t salt) {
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
    uint32_t base = (((i * 4) >> P.k) & 1) ? P.B : P.A, r = 0; uint64_t j = i + ((uint64_t)salt << 40);
    if (P.rmode == 1) r = hsh(j, 1); else if (P.rmode == 8) r = bf16n(j, 0) | (bf16n(j, 1) << 16);
    p[i] = base ^ r;
  }
}
// (c) and reference: LDG to registers
__global__ void rd(const uint4 *__restrict__ p, uint64_t n, uint32_t *sink, uint32_t magic) {
  uint32_t acc = 0;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    uint4 v = __ldcs(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == magic) sink[0] = acc;
}
// (d) LDG on N SMs, one block per SM (dynamic smem pads occupancy), 4 independent loads per iteration
__global__ void rd4(const uint4 *__restrict__ p, uint64_t n, uint32_t *sink, uint32_t magic) {
  uint32_t acc = 0; uint64_t st = (uint64_t)gridDim.x * blockDim.x, i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  for (; i + 3 * st < n; i += 4 * st) {
    uint4 a = __ldcs(p + i), b = __ldcs(p + i + st), c = __ldcs(p + i + 2 * st), d = __ldcs(p + i + 3 * st);
    acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
  }
  for (; i < n; i += st) { uint4 v = __ldcs(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == magic) sink[0] = acc;
}
// (a) L2 prefetch: one 64 KiB bulk prefetch per warp-iteration, paced by one 16 B load at the chunk end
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
// (b) TMA bulk copy HBM -> smem, ring of NST stages of CH bytes; the data is never read
#define NST 4
#define TCH 32768
__global__ void tma(const char *__restrict__ p, uint64_t nbytes, uint32_t *sink) {
  extern __shared__ __align__(128) char sm[];
  __shared__ __align__(8) uint64_t bar[NST];
  uint64_t nch = nbytes / TCH;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; s++) { uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar[s]); asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b)); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    auto issue = [&](int s, uint64_t c) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar[s]), d = (uint32_t)__cvta_generic_to_shared(sm + s * TCH);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(TCH) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d), "l"(p + c * TCH), "r"(TCH), "r"(b) : "memory");
    };
    uint32_t ph[NST] = {0};
    for (int s = 0; s < NST; s++) { uint64_t c = blockIdx.x + (uint64_t)s * gridDim.x; if (c < nch) issue(s, c); }
    for (uint64_t it = 0;; it++) {
      int s = it % NST; uint64_t c = blockIdx.x + it * gridDim.x; if (c >= nch) break;
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar[s]), done = 0;
      while (!done) asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }" : "=r"(done) : "r"(b), "r"(ph[s]) : "memory");
      ph[s] ^= 1;
      uint64_t nx = c + (uint64_t)NST * gridDim.x; if (nx < nch) issue(s, nx);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && sm[0] == 123 && sm[TCH] == 45 && blockIdx.x == 999999) sink[0] = 1;   // never true; keeps smem live
}

struct Sample { double t; double pg, pm; int tg, tm; unsigned sm, mem; unsigned long long reasons; };
static nvmlDevice_t H; static std::atomic<bool> g_run{false}, g_quit{false}; static std::vector<Sample> g_samp;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void sampler() {
  while (!g_quit) {
    if (!g_run) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
    nvmlFieldValue_t f[3]; memset(f, 0, sizeof f);
    f[0].fieldId = NVML_FI_DEV_POWER_INSTANT; f[0].scopeId = NVML_POWER_SCOPE_GPU;
    f[1].fieldId = NVML_FI_DEV_POWER_AVERAGE; f[1].scopeId = NVML_POWER_SCOPE_MEMORY;
    f[2].fieldId = NVML_FI_DEV_MEMORY_TEMP;
    nvmlDeviceGetFieldValues(H, 3, f);
    Sample s{}; s.t = now();
    s.pg = f[0].nvmlReturn == NVML_SUCCESS ? f[0].value.uiVal / 1000.0 : -1; s.pm = f[1].nvmlReturn == NVML_SUCCESS ? f[1].value.uiVal / 1000.0 : -1;
    s.tm = f[2].nvmlReturn == NVML_SUCCESS ? (int)f[2].value.uiVal : -1;
    unsigned tg = 0; nvmlDeviceGetTemperature(H, NVML_TEMPERATURE_GPU, &tg); s.tg = tg;
    nvmlDeviceGetClockInfo(H, NVML_CLOCK_SM, &s.sm); nvmlDeviceGetClockInfo(H, NVML_CLOCK_MEM, &s.mem);
    nvmlDeviceGetCurrentClocksEventReasons(H, &s.reasons);
    g_samp.push_back(s); std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}
static std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> o; size_t a = 0;
  while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); if (b > a) o.push_back(s.substr(a, b - a)); a = b + 1; }
  return o;
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: e5 out.csv [sec] [warm] [passes] [paths] [pats] | e5 --once path pat\n"); return 2; }
  bool once = !strcmp(argv[1], "--once");
  double SEC = 5, WARM = 1.5; int PASSES = 2; std::vector<std::string> paths = split("pf,tma,ldg,ldg37,ldg74,ldg148,l2"); std::vector<int> pats = {0, 1, 2, 3};
  if (once) { paths = {argv[2]}; pats.clear(); for (int i = 0; i < NPAT; i++) if (!strcmp(argv[3], PATS[i].name)) pats.push_back(i); }
  else {
    if (argc > 2) SEC = atof(argv[2]); if (argc > 3) WARM = atof(argv[3]); if (argc > 4) PASSES = atoi(argv[4]);
    if (argc > 5) paths = split(argv[5]);
    if (argc > 6) { pats.clear(); for (auto &n : split(argv[6])) for (int i = 0; i < NPAT; i++) if (n == PATS[i].name) pats.push_back(i); }
  }
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0)); int sms = prop.multiProcessorCount;
  const uint64_t NB = 8ull << 30, NS = 24ull << 20;
  uint32_t *a, *s, *sink; CK(cudaMalloc(&a, NB)); CK(cudaMalloc(&s, NS)); CK(cudaMalloc(&sink, 64));
  CK(cudaFuncSetAttribute(tma, cudaFuncAttributeMaxDynamicSharedMemorySize, NST * TCH));
  CK(cudaFuncSetAttribute(rd4, cudaFuncAttributeMaxDynamicSharedMemorySize, 150 * 1024));
  cudaStream_t st; CK(cudaStreamCreate(&st));
  auto launch = [&](const std::string &op) -> uint64_t {
    if (op == "pf") { pf<<<sms * 4, 1024, 0, st>>>((const char *)a, NB, sink, 0x9e3779b9u); return NB; }
    if (op == "tma") { tma<<<sms, 32, NST * TCH, st>>>((const char *)a, NB, sink); return NB; }
    if (op == "ldg") { rd<<<sms * 4, 1024, 0, st>>>((const uint4 *)a, NB / 16, sink, 0x9e3779b9u); return NB; }
    if (op.rfind("ldg", 0) == 0) { int n = atoi(op.c_str() + 3); rd4<<<n, 1024, 150 * 1024, st>>>((const uint4 *)a, NB / 16, sink, 0x9e3779b9u); return NB; }
    if (op == "l2") { for (int r = 0; r < 32; r++) rd<<<sms * 4, 1024, 0, st>>>((const uint4 *)s, NS / 16, sink, 0x9e3779b9u); return NS * 32; }
    fprintf(stderr, "bad path %s\n", op.c_str()); exit(2);
  };
  auto dofill = [&](int pi) { fill<<<sms * 8, 512>>>(a, NB / 4, PATS[pi], 1); fill<<<sms * 8, 512>>>(s, NS / 4, PATS[pi], 2); CK(cudaDeviceSynchronize()); };
  if (once) {   // fill, one warm launch, one timed launch (ncu profiles every launch of the named kernel; filter with -c / --launch-skip)
    dofill(pats[0]); launch(paths[0]); CK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, st); uint64_t b = launch(paths[0]); cudaEventRecord(e1, st); CK(cudaEventSynchronize(e1));
    float ms; cudaEventElapsedTime(&ms, e0, e1); printf("once %s %s %.3f ms %.1f GB/s\n", paths[0].c_str(), PATS[pats[0]].name, ms, b / ms / 1e6);
    return 0;
  }
  nvmlInit_v2(); char bus[32]; CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0)); nvmlDeviceGetHandleByPciBusId_v2(bus, &H);
  FILE *fo = fopen(argv[1], "w");
  fprintf(fo, "bus,pass,path,pat,sec,gbps,board_w,pg_w,pm_w,tg,tm,sm_mhz,mem_mhz,reasons,n\n");
  std::thread th(sampler);
  auto measure = [&](int pass, const std::string &op, const char *pat) {
    double t0 = now(); while (now() - t0 < WARM) { launch(op); CK(cudaStreamSynchronize(st)); }
    unsigned long long e0, e1; nvmlDeviceGetTotalEnergyConsumption(H, &e0); g_samp.clear(); g_samp.reserve(4096); g_run = true;
    double t1 = now(); uint64_t moved = 0; int it = 0;
    while (now() - t1 < SEC - WARM) { moved += launch(op); if (++it % 4 == 0) CK(cudaStreamSynchronize(st)); }
    CK(cudaStreamSynchronize(st)); double t2 = now(); g_run = false; nvmlDeviceGetTotalEnergyConsumption(H, &e1);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    double pg = 0, pm = 0, tg = 0, tm = 0, sm = 0, mem = 0; unsigned long long rs = 0; int n = 0;
    for (auto &x : g_samp) { pg += x.pg; pm += x.pm; tg += x.tg; tm += x.tm; sm += x.sm; mem += x.mem; rs |= x.reasons; n++; }
    if (!n) n = 1; double dt = t2 - t1;
    fprintf(fo, "%s,%d,%s,%s,%.3f,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%.0f,%.0f,0x%llx,%d\n", bus, pass, op.c_str(), pat, dt, moved / dt / 1e9,
            (e1 - e0) / 1000.0 / dt, pg / n, pm / n, tg / n, tm / n, sm / n, mem / n, rs, n); fflush(fo);
    printf("%d %-7s %-6s %8.1f GB/s board %6.1f W mem %6.1f W SM %4.0f Tm %.1f\n", pass, op.c_str(), pat, moved / dt / 1e9, (e1 - e0) / 1000.0 / dt, pm / n, sm / n, tm / n);
    fflush(stdout);
  };
  for (int pass = 0; pass < PASSES; pass++) {
    std::vector<int> pp = pats; std::vector<std::string> oo = paths;
    if (pass % 2) { std::reverse(pp.begin(), pp.end()); std::reverse(oo.begin(), oo.end()); }
    for (int pi : pp) { dofill(pi); for (auto &op : oo) measure(pass, op, PATS[pi].name); }
  }
  g_quit = true; th.join(); fclose(fo); printf("done\n"); return 0;
}
