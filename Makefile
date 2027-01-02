NVCC ?= nvcc
NVFLAGS := -O3 -std=c++17 -arch=sm_89 -allow-unsupported-compiler \
           -Xcompiler=-pthread --expt-relaxed-constexpr
BLAS_LIBS := -lcublas -lcublasLt -Xlinker=-rpath -Xlinker='$$ORIGIN/blas'
FA_DIR ?= fa
FA_SRC := $(FA_DIR)/csrc/flash_attn/src
FA_INCLUDES := -I$(FA_DIR)/csrc/cutlass/include -I$(FA_SRC) -Ibuild

.DELETE_ON_ERROR:
.PHONY: all
all: build/kotowari

build/kotowari: build/engine.o build/attention.o
	$(NVCC) $(NVFLAGS) $^ $(BLAS_LIBS) -lcrypto -o $@

build/kotowari-trace: build/engine-trace.o build/attention.o
	$(NVCC) $(NVFLAGS) $^ $(BLAS_LIBS) -lcrypto -o $@

# Only the unpartitioned PyTorch reference needs this on the maximum grid.
build/vision_memory.so: checks/vision_memory.cu | build
	$(NVCC) $(NVFLAGS) --shared -Xcompiler=-fPIC --cudart shared $< -o $@

build/engine-trace.o: cuda/engine.cu checks/delta_bench.cuh $(wildcard cuda/*.cuh) | build
	$(NVCC) $(NVFLAGS) -DKOTOWARI_TRACE -c $< -o $@

build/native_attention_test: checks/native_attention_test.cu cuda/native_attention.cuh cuda/native_long.cuh cuda/native_prefill.cuh | build
	$(NVCC) $(NVFLAGS) -Icuda $< $(BLAS_LIBS) -o $@

build/codec_test: checks/codec_test.cu cuda/codec.cuh | build
	$(NVCC) $(NVFLAGS) $< -o $@

build/engine.o: cuda/engine.cu checks/delta_bench.cuh $(wildcard cuda/*.cuh) | build
	$(NVCC) $(NVFLAGS) -c $< -o $@

build:
	mkdir -p $@

build/attention.o: cuda/attention.cu $(FA_SRC)/flash_fwd_kernel.h | build
	$(NVCC) $(NVFLAGS) $(FA_INCLUDES) -c $< -o $@

build/weight-delta: tools/weight_delta/build.cpp | build
	$(CXX) -O3 -std=c++17 -march=native -fopenmp $< -o $@
