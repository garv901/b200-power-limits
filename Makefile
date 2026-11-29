NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= -gencode arch=compute_100a,code=sm_100a
LIBS = -L/usr/local/cuda/targets/x86_64-linux/lib/stubs -lnvidia-ml -lcuda

all: build/burst build/movers build/schedule build/clock_domains build/ridge/ridge below

build/burst: kernel/burst.cu kernel/common.cuh kernel/ptx.cuh
	@mkdir -p build
	$(NVCC) -Ikernel $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/burst.cu $(LIBS)

build/movers: kernel/movers.cu kernel/common.cuh kernel/ptx.cuh
	$(NVCC) -Ikernel $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/movers.cu $(LIBS)

build/schedule: kernel/schedule.cu kernel/common.cuh kernel/ptx.cuh
	@mkdir -p build
	$(NVCC) -Ikernel $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/schedule.cu $(LIBS)

build/clock_domains: kernel/clock_domains.cu kernel/ptx.cuh
	@mkdir -p build
	$(NVCC) -Ikernel $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/clock_domains.cu $(LIBS)

build/ridge/ridge: kernel/ridge/ridge.cu kernel/ridge/host.cuh kernel/ptx.cuh
	@mkdir -p build/ridge
	$(NVCC) -Ikernel/ridge $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/ridge/ridge.cu $(LIBS)

# results/ridge_below.md: producer_variants.cu (phase B) and its copies for phase C (ring_size, tile_timestamps, tma_box,
# producer_threads). Each is ridge.cu with extra knobs; build/ridge/<name> builds kernel/ridge/<name>.cu.
BELOW = producer_variants ring_size tile_timestamps tma_box producer_threads
$(addprefix build/ridge/,$(BELOW)): build/ridge/%: kernel/ridge/%.cu kernel/ridge/host.cuh kernel/ptx.cuh
	@mkdir -p build/ridge
	$(NVCC) -Ikernel/ridge $(ARCH) -O3 -std=c++17 -lineinfo -o $@ $< $(LIBS)

ridge: build/ridge/ridge
below: $(addprefix build/ridge/,$(BELOW))

cfg:
	python3 harness/configs.py

clean:
	rm -rf build

.PHONY: all cfg clean ridge below
