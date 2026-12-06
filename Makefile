# GHC (RTX 2080): make
# NCSA Delta:     make ARCH=sm_80 (A100), sm_86 (A40), sm_90 (H200)
# NCCL engine:    make bin/mgpu_table_nccl bin/bench_alltoall ARCH=sm_80 [NCCL_HOME=<dir with include/ and lib/>]

CXX ?= g++
NVCC ?= nvcc
ifeq ($(shell which $(NVCC) 2>/dev/null),)
    ifneq ($(wildcard /usr/local/cuda/bin/nvcc),)
        NVCC := /usr/local/cuda/bin/nvcc
    endif
endif
ARCH ?= sm_75

# On Ubuntu 24.04 (GHC), default GCC is 13; CUDA requires GCC 11 host compiler
ifneq ($(wildcard /usr/bin/g++-11),)
    NVCC_CCBIN ?= -ccbin /usr/bin/g++-11
else
    NVCC_CCBIN ?=
endif

CXXFLAGS = -O3 -std=c++17 -Wall -fopenmp -mavx2 -mfma -Iinclude
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) $(NVCC_CCBIN) -Iinclude -Xcompiler -fopenmp,-mavx2,-mfma
NVLIBS = -lgomp
CUBLAS ?= -lcublas

COMMON = src/common/config.cpp src/common/trace.cpp src/common/timing.cpp src/common/check.cpp
GPU_COMMON = src/gpu/embedding.cu
DENSE = src/gpu/dense.cu
MGPU = src/multigpu/shard.cpp src/multigpu/exchange.cu src/multigpu/mgpu_table.cu
HEADERS = $(wildcard include/*.h)

# NCCL from a module or from NCCL_HOME
ifdef NCCL_HOME
    NCCL = -I$(NCCL_HOME)/include -L$(NCCL_HOME)/lib -Xlinker -rpath,$(NCCL_HOME)/lib -lnccl
else
    NCCL = -lnccl
endif

HAVE_NVCC := $(shell which $(NVCC) 2>/dev/null)
ifeq ($(HAVE_NVCC),)
    ifneq ($(wildcard $(NVCC)),)
        HAVE_NVCC := $(NVCC)
    endif
endif
CPU_TARGETS := bin/trace_info bin/check bin/cpu_ref bin/hot_profile
GPU_TARGETS := bin/gpu_single bin/gpu_tier_pool bin/gpu_tier_zerocopy bin/gpu_e2e bin/bench_pcie bin/bench_gather \
               bin/mgpu_table_emul

ifeq ($(HAVE_NVCC),)
all: $(CPU_TARGETS)
else
all: $(CPU_TARGETS) $(GPU_TARGETS)
endif

cpu: $(CPU_TARGETS)
gpu: $(GPU_TARGETS)

bin/cpu_ref: src/ref/cpu_ref.cpp $(COMMON) $(HEADERS)
	mkdir -p bin
	$(CXX) $(CXXFLAGS) src/ref/cpu_ref.cpp $(COMMON) -o $@

bin/trace_info: src/tools/trace_info.cpp $(COMMON) $(HEADERS)
	mkdir -p bin
	$(CXX) $(CXXFLAGS) src/tools/trace_info.cpp $(COMMON) -o $@

bin/hot_profile: src/tools/hot_profile.cpp $(COMMON) $(HEADERS)
	mkdir -p bin
	$(CXX) $(CXXFLAGS) src/tools/hot_profile.cpp $(COMMON) -o $@

bin/check: src/tools/check.cpp $(COMMON) $(HEADERS)
	mkdir -p bin
	$(CXX) $(CXXFLAGS) src/tools/check.cpp $(COMMON) -o $@

bin/gpu_single: src/gpu/gpu_single.cu $(GPU_COMMON) $(COMMON) $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) src/gpu/gpu_single.cu $(GPU_COMMON) $(COMMON) -o $@ $(NVLIBS)

bin/gpu_tier_pool: src/gpu/gpu_tier_pool.cu src/cpu/cold_pool.cpp $(DENSE) $(GPU_COMMON) $(COMMON) $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) src/gpu/gpu_tier_pool.cu src/cpu/cold_pool.cpp $(DENSE) $(GPU_COMMON) $(COMMON) -o $@ $(NVLIBS) $(CUBLAS)

bin/gpu_tier_zerocopy: src/gpu/gpu_tier_zerocopy.cu $(DENSE) $(GPU_COMMON) $(COMMON) $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) src/gpu/gpu_tier_zerocopy.cu $(DENSE) $(GPU_COMMON) $(COMMON) -o $@ $(NVLIBS) $(CUBLAS)

bin/gpu_e2e: src/gpu/gpu_e2e.cu $(DENSE) $(GPU_COMMON) $(COMMON) $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) src/gpu/gpu_e2e.cu $(DENSE) $(GPU_COMMON) $(COMMON) -o $@ $(NVLIBS) $(CUBLAS)

bin/bench_pcie: src/tools/bench_pcie.cu
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) src/tools/bench_pcie.cu -o $@

bin/bench_gather: src/tools/bench_gather.cu $(GPU_COMMON) $(COMMON) $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) src/tools/bench_gather.cu $(GPU_COMMON) $(COMMON) -o $@ $(NVLIBS)

bin/mgpu_table_emul: $(MGPU) $(DENSE) $(GPU_COMMON) $(COMMON) $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) -DMGPU_EMUL $(MGPU) $(DENSE) $(GPU_COMMON) $(COMMON) -o $@ $(NVLIBS) $(CUBLAS) -lpthread

bin/mgpu_table_nccl: $(MGPU) $(DENSE) $(GPU_COMMON) $(COMMON) $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $(MGPU) $(DENSE) $(GPU_COMMON) $(COMMON) -o $@ $(NVLIBS) $(CUBLAS) -lpthread $(NCCL)

bin/bench_alltoall: src/tools/bench_alltoall.cu src/multigpu/shard.cpp src/multigpu/exchange.cu $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) src/tools/bench_alltoall.cu src/multigpu/shard.cpp src/multigpu/exchange.cu -o $@ $(NVLIBS) -lpthread $(NCCL)

clean:
	rm -rf bin

.PHONY: all clean cpu gpu
