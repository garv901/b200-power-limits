// common_amd.h: host/device helpers for the MI300X (gfx942) port of the power-limit microbenchmarks (header only).
// The AMD counterpart of kernel/common.cuh: device ids, data fills, the gpu_metrics sampler (the NVML sampler there),
// the device <-> host time offset and the config parser. Build: hipcc --offload-arch=gfx942 -O3 -std=c++17
//
// Differences to the B200 code, in short (amd/README.md has the details):
//  * Time base: wall_clock64() (s_memrealtime, 100 MHz on MI300X) instead of globaltimer. Times in the output are ns.
//  * SM id -> CU id: u = XCC_ID * 256 + HW_ID[15:8] (SE, SH, CU). A "clock domain" is an XCD (8 per MI300X).
//  * NVML -> amdgpu gpu_metrics (sysfs, format 1.9, updated every 1 ms by the SMU firmware). Power and clocks there are
//    firmware averages (time constant ~100 ms); PPT_RESIDENCY_ACC counts 1 per ms while the package power limit (PPT) is
//    active, so it is the analogue of NVML clocks-event reason 0x4: a sample gets reasons |= 4 when the counter moved.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s @%s:%d: %s\n", #x, __FILE__, __LINE__, hipGetErrorString(e_)); exit(1);} } while (0)
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__

namespace cap {

constexpr double WALL_NS = 10.0;   // ns per wall_clock64 tick (100 MHz; checked against hipDeviceAttributeWallClockRate in init_dev)

// ---------------- device basics
DEVI u64 gt() { return wall_clock64() * 10ull; }   // ns, like %globaltimer
DEVI unsigned xcc_id() { unsigned v; asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(v)); return v & 0xf; }
DEVI unsigned hw_id() { unsigned v; asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(v)); return v; }
DEVI unsigned cu_uid() { return xcc_id() * 256u + ((hw_id() >> 8) & 0xffu); }   // XCC, SE, SH, CU: unique per physical CU
__host__ __device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }

// ---------------- data fills. kind: 0 zero, 1 urand (random sign, |v| in [0.5,1)), 2 normal(0, sd)  (as in common.cuh)
enum { D_ZERO = 0, D_URAND = 1, D_NORMAL = 2 };
inline int data_kind(const std::string& s) { return s == "zero" ? D_ZERO : s == "normal" ? D_NORMAL : D_URAND; }
__host__ __device__ inline float gauss(size_t i, unsigned seed) {
  unsigned h = hash32((unsigned)i ^ seed ^ (unsigned)(i >> 32) * 0x9e3779b9U), h2 = hash32(h + 0x51ed27u);
  float u1 = ((h >> 8) + 1) * (1.f / 16777217.f), u2 = (h2 >> 8) * (1.f / 16777216.f);
  return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}
__host__ __device__ inline unsigned short bf16_bits(size_t i, int kind, float sd, unsigned seed) {
  if (kind == D_ZERO) return 0;
  unsigned h = hash32((unsigned)i ^ seed ^ (unsigned)(i >> 32) * 0x9e3779b9U);
  if (kind == D_URAND) return (unsigned short)(((h >> 31) << 15) | (126u << 7) | (h & 127u));
  float f = sd * gauss(i, seed); unsigned u; memcpy(&u, &f, 4); return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}
__global__ void fill_bf16(unsigned short* q, size_t n, int kind, float sd, unsigned seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) q[i] = bf16_bits(i, kind, sd, seed);
}
__global__ void mark_k(u64* m) { m[0] = gt(); __threadfence_system(); }

// ---------------- gpu_metrics sampler (1 ms): power, gfxclk per XCD, UCLK, hotspot temperature, PPT residency, energy
// Format 1.9 = a list of attributes: u64 encoding (unit << 24 | type << 20 | id << 10 | instances), then the values.
// Attribute ids from enum amdgpu_metrics_attr_id (drivers/gpu/drm/amd/include/kgd_pp_interface.h).
enum { A_TEMP_HOTSPOT = 0, A_SOCKET_POWER = 3, A_ENERGY_ACC = 7, A_PROCHOT_RES = 10, A_PPT_RES = 11, A_STHM_RES = 12, A_VRTHM_RES = 13, A_HBMTHM_RES = 14,
       A_GFXCLK = 33, A_UCLK = 37 };
// reasons bits of a sample (the counter moved since the last sample): 0x4 PPT, 0x8 socket thermal, 0x10 VR thermal, 0x20 HBM thermal, 0x40 PROCHOT
constexpr double ENERGY_UJ = 15.259;   // uJ per ENERGY_ACCUMULATOR count on MI300X (amd-smi TOTAL_ENERGY_CONSUMPTION / counter)
struct Metrics { bool ok = false; double power_w = 0, temp = 0, uclk = 0; u64 energy = 0, ppt = 0, res[4] = {0, 0, 0, 0}; std::vector<double> gfx; };   // res: socket THM, VR THM, HBM THM, PROCHOT
inline Metrics parse_metrics(const unsigned char* b, size_t n) {
  Metrics m; if (n < 8 || b[2] != 1 || b[3] != 9) return m;
  int cnt; memcpy(&cnt, b + 4, 4); size_t o = 8;
  static const int TSZ[8] = {1, 1, 2, 2, 4, 4, 8, 8};
  for (int a = 0; a < cnt && o + 8 <= n; a++) {
    u64 enc; memcpy(&enc, b + o, 8); o += 8;
    const int typ = (enc >> 20) & 0xf, id = (enc >> 10) & 0x3ff, inst = enc & 0x3ff; if (typ > 7) return m;
    const int sz = TSZ[typ]; if (o + (size_t)sz * inst > n) return m;
    auto val = [&](int k) -> u64 { u64 v = 0; memcpy(&v, b + o + (size_t)k * sz, sz); return v; };
    if (id == A_TEMP_HOTSPOT) m.temp = (double)val(0);
    else if (id == A_SOCKET_POWER) m.power_w = (double)val(0);
    else if (id == A_ENERGY_ACC) m.energy = val(0);
    else if (id == A_PPT_RES) m.ppt = val(0);
    else if (id == A_STHM_RES) m.res[0] = val(0);
    else if (id == A_VRTHM_RES) m.res[1] = val(0);
    else if (id == A_HBMTHM_RES) m.res[2] = val(0);
    else if (id == A_PROCHOT_RES) m.res[3] = val(0);
    else if (id == A_UCLK) m.uclk = (double)val(0);
    else if (id == A_GFXCLK) { m.gfx.clear(); for (int k = 0; k < inst; k++) m.gfx.push_back((double)val(k)); }
    o += (size_t)sz * inst;
  }
  m.ok = true; return m;
}
struct Sample { double t; unsigned mhz, mw, temp; unsigned long long reasons; unsigned memmhz; u64 ppt, energy; float gfx[8]; };
struct Smi {
  std::string path; std::vector<Sample> s; std::mutex mu; std::atomic<bool> run{true}; std::thread th;
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  bool read(Metrics& m) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) return false;
    unsigned char buf[4096]; const size_t n = fread(buf, 1, sizeof buf, f); fclose(f);
    m = parse_metrics(buf, n); return m.ok;
  }
  void start(const std::string& p, int period_us = 1000) {
    path = p; th = std::thread([this, period_us] {
      u64 last_ppt = ~0ull, last_res[4] = {~0ull, ~0ull, ~0ull, ~0ull};
      while (run) { Metrics m; Sample x{}; x.t = now();
        if (read(m)) {
          double mean = 0; for (double g : m.gfx) mean += g; if (!m.gfx.empty()) mean /= m.gfx.size();
          x.mhz = (unsigned)(mean + 0.5); x.mw = (unsigned)(m.power_w * 1000); x.temp = (unsigned)m.temp; x.memmhz = (unsigned)m.uclk;
          x.ppt = m.ppt; x.energy = m.energy; for (size_t k = 0; k < 8 && k < m.gfx.size(); k++) x.gfx[k] = (float)m.gfx[k];
          x.reasons = (last_ppt != ~0ull && m.ppt > last_ppt) ? 4ull : 0ull; last_ppt = m.ppt;
          for (int k = 0; k < 4; k++) { if (last_res[k] != ~0ull && m.res[k] > last_res[k]) x.reasons |= 8ull << k; last_res[k] = m.res[k]; }
          std::lock_guard<std::mutex> l(mu); s.push_back(x); if (s.size() > 400000) s.erase(s.begin(), s.begin() + 200000);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(period_us)); } });
  }
  void stop() { run = false; if (th.joinable()) th.join(); }
  void clear() { std::lock_guard<std::mutex> l(mu); s.clear(); }
  u64 energy_mj() { Metrics m; return read(m) ? (u64)(m.energy * ENERGY_UJ * 1e-3) : 0; }
  struct Sum { double mhz_avg = 0, mhz_min = 0, mhz_max = 0, w_avg = 0, w_max = 0, temp = 0, share4 = 0, share_thm[4] = {0, 0, 0, 0}; unsigned long long rsn_or = 0; int n = 0; };
  Sum summary(double a, double b) {
    std::lock_guard<std::mutex> l(mu); Sum r; r.mhz_min = 1e9; int n4 = 0, nt[4] = {0, 0, 0, 0};
    for (auto& x : s) if (x.t >= a && x.t <= b) { r.n++; r.mhz_avg += x.mhz; r.mhz_min = std::min(r.mhz_min, (double)x.mhz); r.mhz_max = std::max(r.mhz_max, (double)x.mhz);
      r.w_avg += x.mw * 1e-3; r.w_max = std::max(r.w_max, x.mw * 1e-3); r.temp += x.temp; r.rsn_or |= x.reasons; n4 += (x.reasons & 0x4) ? 1 : 0; for (int k = 0; k < 4; k++) nt[k] += (x.reasons & (8ull << k)) ? 1 : 0; }
    if (r.n) { r.mhz_avg /= r.n; r.w_avg /= r.n; r.temp /= r.n; r.share4 = (double)n4 / r.n; for (int k = 0; k < 4; k++) r.share_thm[k] = (double)nt[k] / r.n; } else r.mhz_min = 0;
    return r;
  }
};

// ---------------- device
struct Dev { int ncu = 0; char bus[64]; std::string metrics, name, host, uuid; int wall_khz = 0; };
inline Dev init_dev() {
  Dev D; CK(hipSetDevice(0)); CK(hipFree(0));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0)); D.ncu = p.multiProcessorCount; D.name = p.gcnArchName;
  CK(hipDeviceGetPCIBusId(D.bus, sizeof D.bus, 0));
  { char hn[256] = {0}; gethostname(hn, sizeof hn - 1); D.host = hn; const size_t dot = D.host.find('.'); if (dot != std::string::npos) D.host.resize(dot); }
  { hipUUID u; CK(hipDeviceGetUuid(&u, 0)); char x[40]; for (int i = 0; i < 16; i++) snprintf(x + 2 * i, 3, "%02x", (unsigned char)u.bytes[i]); D.uuid = x; }
  for (char* c = D.bus; *c; c++) *c = (char)tolower(*c);
  CK(hipDeviceGetAttribute(&D.wall_khz, hipDeviceAttributeWallClockRate, 0));
  if (D.wall_khz != 100000) { fprintf(stderr, "wall clock rate %d kHz, expected 100000 (WALL_NS)\n", D.wall_khz); exit(1); }
  D.metrics = std::string("/sys/bus/pci/devices/") + D.bus + "/gpu_metrics";
  Smi t; Metrics m; t.path = D.metrics;
  if (!t.read(m)) { fprintf(stderr, "cannot read gpu_metrics 1.9 at %s\n", D.metrics.c_str()); exit(1); }
  fprintf(stderr, "# %s CUs=%d host=%s uuid=%s bus=%s metrics=%s (%zu gfxclk instances)\n", D.name.c_str(), D.ncu, D.host.c_str(), D.uuid.c_str(), D.bus, D.metrics.c_str(), m.gfx.size());
  return D;
}

// host time <-> device time offset: gt_s = host_s + off
inline double gt_offset() {
  static u64* c = nullptr; if (!c) CK(hipMalloc(&c, 8)); std::vector<double> o;
  for (int i = 0; i < 5; i++) { double h0 = Smi::now(); mark_k<<<1, 1>>>(c); CK(hipDeviceSynchronize()); double h1 = Smi::now();
    u64 g; CK(hipMemcpy(&g, c, 8, hipMemcpyDeviceToHost)); o.push_back(g * 1e-9 - 0.5 * (h0 + h1)); }
  std::sort(o.begin(), o.end()); return o[2];
}

// ---------------- config line parsing: key=val tokens (as in common.cuh)
struct Cfg {
  std::map<std::string, std::string> m;
  explicit Cfg(const std::string& line) { std::istringstream is(line); std::string t; while (is >> t) { auto e = t.find('='); if (e != std::string::npos) m[t.substr(0, e)] = t.substr(e + 1); } }
  double d(const char* k, double def) const { auto i = m.find(k); return i == m.end() ? def : atof(i->second.c_str()); }
  std::string s(const char* k, const char* def) const { auto i = m.find(k); return i == m.end() ? def : i->second; }
};

}  // namespace cap
