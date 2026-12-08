// E4: decode-style GEMV y = W x with weights streamed from HBM, in bf16, fp8 (e4m3, fp32 scale per 128) and fp4
// (e2m1, e8m0 scale per 32, MXFP4-like). One question: does the weight data (zero / random bytes / real weights) change
// power, SM clock and throughput of a memory-bound decode kernel?
// K = 4096 per row; W is 4 GiB in every format (rows = 4 GiB / row bytes); x (fp32 in registers, as half2 for fp8/fp4).
// A warp walks rows; lane l takes 16 B at offsets l*16 + s*512 of the row, so its x values are fixed: x lives in registers.
// Cells run SEC s each (first WARM s dropped); passes alternate forward / reverse order. NVML as toggle/bitpat.cu:
// board power from the energy counter, HBM rail = POWER_AVERAGE scope MEMORY, SM clock, clocks-event reasons.
// usage: gemv <out.csv> <weights dir> [sec=6] [warm=1.5] [passes=2] [cells=all]
//   cells: comma list of fmt:data with fmt in bf16,fp8,fp4 and data in zero,rand,real (fp8 also qwen)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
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
constexpr int K = 4096;
constexpr uint64_t NB = 4ull << 30;   // bytes of W in every format

__device__ __forceinline__ float2 bf2(uint32_t w) { return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)); }

// bf16: row = 8192 B = 16 steps of 512 B; lane holds 16 steps x 8 x values (fp32) = 128 registers
__global__ void __launch_bounds__(256) gemv_bf16(const uint4 *__restrict__ W, uint64_t rows, const float *__restrict__ xg, float *y) {
  const int lane = threadIdx.x & 31; const uint64_t warp = (blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) >> 5, nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  __shared__ float xsh[K];   // x in shared memory (registers held all of x before: low occupancy, 4.8 TB/s)
  for (int i = threadIdx.x; i < K; i += blockDim.x) xsh[i] = xg[i];
  __syncthreads();
#define x(s, j) xsh[(s) * 256 + lane * 8 + (j)]
  for (uint64_t r = warp; r < rows; r += nw) {
    const uint4 *row = W + r * (K * 2 / 16); float acc = 0.f; uint4 vv[16];
#pragma unroll
    for (int s = 0; s < 16; s++) vv[s] = __ldcs(row + s * 32 + lane);
#pragma unroll
    for (int s = 0; s < 16; s++) {
      uint4 v = vv[s]; float2 a = bf2(v.x), b = bf2(v.y), c = bf2(v.z), d = bf2(v.w);
      acc = fmaf(a.x, x(s, 0), acc); acc = fmaf(a.y, x(s, 1), acc); acc = fmaf(b.x, x(s, 2), acc); acc = fmaf(b.y, x(s, 3), acc);
      acc = fmaf(c.x, x(s, 4), acc); acc = fmaf(c.y, x(s, 5), acc); acc = fmaf(d.x, x(s, 6), acc); acc = fmaf(d.y, x(s, 7), acc);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
    if (lane == 0) y[r] = acc;
  }
}
// fp8: row = 4096 B = 8 steps; lane holds 8 steps x 16 values as 8 half2 = 64 registers; scale per 128 values (fp32)
__global__ void __launch_bounds__(256) gemv_fp8(const uint4 *__restrict__ W, const float *__restrict__ sc, uint64_t rows, const float *__restrict__ xg, float *y) {
  const int lane = threadIdx.x & 31; const uint64_t warp = (blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) >> 5, nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  __shared__ __half2 xh8[K / 2];
  for (int i = threadIdx.x; i < K / 2; i += blockDim.x) xh8[i] = __floats2half2_rn(xg[2 * i], xg[2 * i + 1]);
  __syncthreads();
  for (uint64_t r = warp; r < rows; r += nw) {
    const uint4 *row = W + r * (K / 16); const float *srow = sc + r * (K / 128); float acc = 0.f; uint4 vv[8]; float sv[8];
#pragma unroll
    for (int s = 0; s < 8; s++) { vv[s] = __ldcs(row + s * 32 + lane); sv[s] = __ldg(srow + s * 4 + (lane >> 3)); }
#pragma unroll
    for (int s = 0; s < 8; s++) {
      uint4 v = vv[s]; const float scl = sv[s];
      const uint32_t u[4] = {v.x, v.y, v.z, v.w}; __half2 h = __float2half2_rn(0.f);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        __half2 lo = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u[q] & 0xffff), __NV_E4M3));
        __half2 hi = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u[q] >> 16), __NV_E4M3));
        h = __hfma2(lo, xh8[s * 256 + lane * 8 + 2 * q], h); h = __hfma2(hi, xh8[s * 256 + lane * 8 + 2 * q + 1], h);
      }
      float2 f = __half22float2(h); acc = fmaf(f.x + f.y, scl, acc);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
    if (lane == 0) y[r] = acc;
  }
}
// fp4: row = 2048 B = 4 steps; lane holds 4 steps x 32 values as 16 half2 = 64 registers; e8m0 scale byte per 32 values (= per 16 B)
__global__ void __launch_bounds__(256) gemv_fp4(const uint4 *__restrict__ W, const uint8_t *__restrict__ sc, uint64_t rows, const float *__restrict__ xg, float *y) {
  const int lane = threadIdx.x & 31; const uint64_t warp = (blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) >> 5, nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  __shared__ __half2 xh4[K / 2];
  for (int i = threadIdx.x; i < K / 2; i += blockDim.x) xh4[i] = __floats2half2_rn(xg[2 * i], xg[2 * i + 1]);
  __syncthreads();
  for (uint64_t r = warp; r < rows; r += nw) {
    const uint4 *row = W + r * (K / 32); const uint8_t *srow = sc + r * (K / 32); float acc = 0.f; uint4 vv[4]; uint32_t ev[4];
#pragma unroll
    for (int s = 0; s < 4; s++) { vv[s] = __ldcs(row + s * 32 + lane); ev[s] = __ldg(srow + s * 32 + lane); }
#pragma unroll
    for (int s = 0; s < 4; s++) {
      uint4 v = vv[s]; const float scl = __uint_as_float(ev[s] << 23);
      const uint32_t u[4] = {v.x, v.y, v.z, v.w}; __half2 h = __float2half2_rn(0.f);
#pragma unroll
      for (int q = 0; q < 4; q++)
#pragma unroll
        for (int bt = 0; bt < 4; bt++)
          h = __hfma2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((u[q] >> (8 * bt)) & 0xff), __NV_E2M1)), xh4[s * 512 + lane * 16 + 4 * q + bt], h);
      float2 f = __half22float2(h); acc = fmaf(f.x + f.y, scl, acc);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
    if (lane == 0) y[r] = acc;
  }
}
__global__ void fill_rand(uint32_t *p, uint64_t n, uint32_t salt) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t z = (i + ((uint64_t)salt << 40)) * 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    p[i] = (uint32_t)(z ^ (z >> 31));
  }
}
__global__ void fill_f32(float *p, uint64_t n, float v) { for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) p[i] = v; }

// ---------- NVML sampler (as toggle/bitpat.cu) ----------
struct Sample { double t, pg, pm; int tg, tm; unsigned sm, mem; unsigned long long reasons; };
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
    unsigned tg = 0; s.tg = nvmlDeviceGetTemperature(H, NVML_TEMPERATURE_GPU, &tg) == NVML_SUCCESS ? (int)tg : -1;
    nvmlDeviceGetClockInfo(H, NVML_CLOCK_SM, &s.sm); nvmlDeviceGetClockInfo(H, NVML_CLOCK_MEM, &s.mem);
    nvmlDeviceGetCurrentClocksEventReasons(H, &s.reasons);
    g_samp.push_back(s);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}
static std::vector<std::string> split(const std::string &s, char c = ',') {
  std::vector<std::string> o; size_t a = 0;
  while (a <= s.size()) { size_t b = s.find(c, a); if (b == std::string::npos) b = s.size(); if (b > a) o.push_back(s.substr(a, b - a)); a = b + 1; }
  return o;
}
#include <map>
static std::map<std::string, std::vector<uint8_t>> g_files;   // host cache: each weight file is read once
static const std::vector<uint8_t> &readf(const std::string &p, size_t n) {
  auto it = g_files.find(p); if (it != g_files.end()) return it->second;
  std::vector<uint8_t> &b = g_files[p]; b.resize(n); FILE *f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
  size_t got = fread(b.data(), 1, n, f); fclose(f); if (got != n) { fprintf(stderr, "short read %s: %zu of %zu\n", p.c_str(), got, n); exit(1); }
  return b;
}
static float h2f_host(uint16_t h) { __half_raw r; r.x = h; return __half2float(__half(r)); }

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: gemv out.csv wdir [sec] [warm] [passes] [cells]\n"); return 2; }
  const std::string wdir = argv[2];
  double SEC = argc > 3 ? atof(argv[3]) : 6, WARM = argc > 4 ? atof(argv[4]) : 1.5; int PASSES = argc > 5 ? atoi(argv[5]) : 2;
  auto cells = split(argc > 6 ? argv[6] : "bf16:zero,bf16:rand,bf16:real,fp8:zero,fp8:rand,fp8:real,fp8:qwen,fp4:zero,fp4:rand,fp4:real");
  nvmlInit_v2(); char bus[32]; cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0)); CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));
  nvmlDeviceGetHandleByPciBusId_v2(bus, &H); const int sms = prop.multiProcessorCount;
  uint4 *W; float *s8, *xg, *y; uint8_t *s4;
  CK(cudaMalloc(&W, NB)); CK(cudaMalloc(&s8, NB / 128 * 4)); CK(cudaMalloc(&s4, NB * 2 / 32)); CK(cudaMalloc(&xg, K * 4)); CK(cudaMalloc(&y, (NB / 2048) * 4));
  { std::vector<float> hx(K); uint32_t z = 12345; for (int i = 0; i < K; i++) { z = z * 1664525u + 1013904223u; hx[i] = ((z >> 8) * (1.0f / 16777216.0f) - 0.5f) * 2.0f; }
    CK(cudaMemcpy(xg, hx.data(), K * 4, cudaMemcpyHostToDevice)); }
  FILE *fo = fopen(argv[1], "w");
  fprintf(fo, "bus,pass,fmt,data,rows,wbytes,sec,gbps,gelem_s,board_w,pg_w,pm_w,tg,tm,sm_mhz,mem_mhz,reasons,n,check\n");
  std::thread th(sampler);
  auto run_cell = [&](int pass, const std::string &cell) {
    auto fd = split(cell, ':'); const std::string fmt = fd[0], data = fd[1];
    const uint64_t rowb = fmt == "bf16" ? 8192 : fmt == "fp8" ? 4096 : 2048, rows = NB / rowb;
    const uint64_t sbytes = fmt == "fp8" ? NB / 128 * 4 : fmt == "fp4" ? NB * 2 / 32 : 0;
    // fill W and scales
    if (data == "zero") CK(cudaMemset(W, 0, NB));
    else if (data == "rand") fill_rand<<<sms * 8, 512>>>((uint32_t *)W, NB / 4, 7);
    else {
      std::string f = fmt == "bf16" ? "bf16_4g.bin" : fmt == "fp8" ? (data == "qwen" ? "fp8_qwen.bin" : "fp8_own.bin") : "fp4_own.bin";
      const auto &b = readf(wdir + "/" + f, NB); CK(cudaMemcpy(W, b.data(), NB, cudaMemcpyHostToDevice));
    }
    if (fmt == "fp8") {
      if (data == "real") { const auto &b = readf(wdir + "/fp8_own.scale", NB / 128 * 4); CK(cudaMemcpy(s8, b.data(), b.size(), cudaMemcpyHostToDevice)); }
      else fill_f32<<<sms * 8, 512>>>(s8, NB / 128, 1.0f);
    }
    if (fmt == "fp4") {   // e8m0 byte = float exponent field: 127 = scale 1
      if (data == "real") { const auto &b = readf(wdir + "/fp4_own.scale", NB * 2 / 32 * 4); std::vector<uint8_t> e(NB * 2 / 32);
        for (size_t i = 0; i < e.size(); i++) { uint32_t u; memcpy(&u, &b[4 * i], 4); e[i] = (uint8_t)(u >> 23); }
        CK(cudaMemcpy(s4, e.data(), e.size(), cudaMemcpyHostToDevice)); }
      else CK(cudaMemset(s4, 127, NB * 2 / 32));
    }
    CK(cudaDeviceSynchronize());
    auto launch = [&]() {
      if (fmt == "bf16") gemv_bf16<<<sms * 8, 256>>>(W, rows, xg, y);
      else if (fmt == "fp8") gemv_fp8<<<sms * 8, 256>>>(W, s8, rows, xg, y);
      else gemv_fp4<<<sms * 8, 256>>>(W, s4, rows, xg, y);
    };
    // check row 0 against a host reference (real data only; fp32 vs half accumulation, so a relative error)
    double check = 0;
    if (data != "zero" && data != "rand") {
      launch(); CK(cudaDeviceSynchronize()); float g0; CK(cudaMemcpy(&g0, y, 4, cudaMemcpyDeviceToHost));
      std::vector<uint8_t> rb(rowb); CK(cudaMemcpy(rb.data(), W, rowb, cudaMemcpyDeviceToHost)); std::vector<float> hx(K); CK(cudaMemcpy(hx.data(), xg, K * 4, cudaMemcpyDeviceToHost));
      double ref = 0, mag = 0;
      for (int k = 0; k < K; k++) {
        double w;
        if (fmt == "bf16") { uint32_t u = (uint32_t)(rb[2 * k] | (rb[2 * k + 1] << 8)) << 16; float f; memcpy(&f, &u, 4); w = f; }
        else if (fmt == "fp8") { float sc; CK(cudaMemcpy(&sc, s8 + k / 128, 4, cudaMemcpyDeviceToHost)); w = h2f_host(__nv_cvt_fp8_to_halfraw(rb[k], __NV_E4M3).x) * sc; }
        else { uint8_t e; CK(cudaMemcpy(&e, s4 + k / 32, 1, cudaMemcpyDeviceToHost)); uint32_t su = (uint32_t)e << 23; float sc; memcpy(&sc, &su, 4);
               w = h2f_host(__nv_cvt_fp4_to_halfraw((rb[k / 2] >> (4 * (k & 1))) & 0xf, __NV_E2M1).x) * sc; }
        ref += w * hx[k]; mag += fabs(w * hx[k]);
      }
      check = fabs(g0 - ref) / std::max(mag, 1e-30);
    }
    double t0 = now(); while (now() - t0 < WARM) { launch(); CK(cudaDeviceSynchronize()); }
    unsigned long long e0, e1; nvmlDeviceGetTotalEnergyConsumption(H, &e0); g_samp.clear(); g_samp.reserve(4096); g_run = true;
    double t1 = now(); uint64_t it = 0;
    while (now() - t1 < SEC - WARM) { launch(); if (++it % 4 == 0) CK(cudaDeviceSynchronize()); }
    CK(cudaDeviceSynchronize()); double t2 = now(); g_run = false; nvmlDeviceGetTotalEnergyConsumption(H, &e1);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    double pg = 0, pm = 0, tg = 0, tm = 0, sm = 0, mem = 0; unsigned long long rs = 0; int n = 0;
    for (auto &x : g_samp) { pg += x.pg; pm += x.pm; tg += x.tg; tm += x.tm; sm += x.sm; mem += x.mem; rs |= x.reasons; n++; }
    if (!n) n = 1; const double dt = t2 - t1, by = (double)it * (NB + sbytes), el = (double)it * rows * K;
    fprintf(fo, "%s,%d,%s,%s,%llu,%llu,%.3f,%.1f,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%.0f,%.0f,0x%llx,%d,%.2e\n", bus, pass, fmt.c_str(), data.c_str(),
            (unsigned long long)rows, (unsigned long long)(NB + sbytes), dt, by / dt / 1e9, el / dt / 1e9, (e1 - e0) / 1000.0 / dt, pg / n, pm / n, tg / n, tm / n,
            sm / n, mem / n, rs, n, check);
    fflush(fo);
    printf("%d %-5s %-5s %7.1f GB/s %7.1f Gelem/s  board %6.1f W  mem %6.1f W  SM %4.0f MHz  Tm %.1f  rs 0x%llx  check %.1e\n", pass, fmt.c_str(), data.c_str(),
           by / dt / 1e9, el / dt / 1e9, (e1 - e0) / 1000.0 / dt, pm / n, sm / n, tm / n, rs, check);
    fflush(stdout);
  };
  for (int pass = 0; pass < PASSES; pass++) {
    std::vector<std::string> cs = cells; if (pass % 2) std::reverse(cs.begin(), cs.end());
    for (auto &c : cs) run_cell(pass, c);
  }
  g_quit = true; th.join(); fclose(fo); printf("done\n"); return 0;
}
