// Copied 2026-11-26 from ~/thermal-power-cap/study/arsplit/probe.cu (unchanged below). Build: nvcc -O2 -arch=sm_100a -shared -Xcompiler -fPIC probe.cu -o libprobe.so
// probe.cu (from ../smtune/probe.cu = ../smsplit/probe.cu; arsplit change: __nanosleep(2000) between samples so the probe warp does
// not compete for issue slots with co-resident work, job 23912 showed the spinning probe slowing a 4-SM NCCL partition) -> libprobe.so.
// pr_start(stream): one 32-thread CTA (no shared memory) samples (globaltimer, clock64) every >= 10 us until pr_stop.
#include <cuda_runtime.h>
#include <stdint.h>
typedef unsigned long long u64;
__device__ __forceinline__ u64 gt() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__global__ void probe_k(volatile int* stop, u64* tr, int cap, int* cnt) {
  if (threadIdx.x) return;
  int n = 0; u64 last = 0;
  while (!*stop && n < cap) { const u64 g = gt(); if (g - last >= 10000) { tr[2 * n] = g; tr[2 * n + 1] = clock64(); n++; last = g; } else __nanosleep(2000); }
  cnt[0] = n; cnt[1] = smid();
}
__global__ void mark_k(u64* m, int i) { m[i] = gt(); }
static int *h_stop, *d_stop, *d_cnt; static u64 *d_tr, *d_mk; static int g_cap, g_mkn; static cudaStream_t g_ps;
extern "C" {
int pr_init(int cap, int lanes, int mkn) {
  g_cap = cap; g_mkn = mkn;
  if (cudaHostAlloc(&h_stop, 64, cudaHostAllocMapped) || cudaHostGetDevicePointer(&d_stop, h_stop, 0)) return 1;
  if (cudaMalloc(&d_tr, (size_t)cap * 16) || cudaMalloc(&d_cnt, 64) || cudaMalloc(&d_mk, (size_t)lanes * mkn * 8)) return 2;
  return 0;
}
int pr_start(void* s) { g_ps = (cudaStream_t)s; *(volatile int*)h_stop = 0; probe_k<<<1, 32, 0, g_ps>>>(d_stop, d_tr, g_cap, d_cnt); return (int)cudaGetLastError(); }
int pr_stop(u64* host, int* smid_out) {   // returns number of samples, copies 2n u64 to host
  *(volatile int*)h_stop = 1; cudaStreamSynchronize(g_ps);
  int c[2]; cudaMemcpy(c, d_cnt, 8, cudaMemcpyDeviceToHost); cudaMemcpy(host, d_tr, (size_t)c[0] * 16, cudaMemcpyDeviceToHost);
  *smid_out = c[1]; return c[0];
}
void pr_mark(void* s, int lane, int i) { mark_k<<<1, 1, 0, (cudaStream_t)s>>>(d_mk + (size_t)lane * g_mkn, i); }
int pr_marks(int lane, int n, u64* host) { return (int)cudaMemcpy(host, d_mk + (size_t)lane * g_mkn, (size_t)n * 8, cudaMemcpyDeviceToHost); }
}
// 2026-11-26: a non-blocking side stream for the probe. A blocking stream would serialize with the legacy default
// stream that PyTorch work uses, so the probe would run before (not during) the work.
extern "C" void* pr_new_stream() { cudaStream_t s; if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)) return 0; return (void*)s; }
