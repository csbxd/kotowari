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

build/kotowari: build/engine.o build/attention.o build/decode.o
	$(NVCC) $(NVFLAGS) $^ $(BLAS_LIBS) -o $@

build/native_attention_test: checks/native_attention_test.cu cuda/native_attention.cuh cuda/native_long.cuh cuda/native_prefill.cuh | build
	$(NVCC) $(NVFLAGS) -Icuda $< $(BLAS_LIBS) -o $@

build/codec_test: checks/codec_test.cu cuda/codec.cuh | build
	$(NVCC) $(NVFLAGS) $< -o $@

build/engine.o: cuda/engine.cu $(wildcard cuda/*.cuh) | build
	$(NVCC) $(NVFLAGS) -c $< -o $@

build:
	mkdir -p $@

# A decode row packs 16 query heads. Adapt only the generated mask and
# include it from a private kernel header, leaving the pinned checkout clean.
build/packed_mask.h: $(FA_SRC)/mask.h | build
	test "$$(grep -Fc 'row_idx + 1 + max_seqlen_k - max_seqlen_q' $<)" -eq 2
	sed 's@row_idx + 1 + max_seqlen_k - max_seqlen_q@row_idx / 16 + 1 + max_seqlen_k - max_seqlen_q / 16@g' $< > $@

build/packed_kernel.h: $(FA_SRC)/flash_fwd_kernel.h build/packed_mask.h
	grep -Fq '"mask.h"' $<
	sed 's/"mask.h"/"packed_mask.h"/' $< > $@

build/attention.o: cuda/attention.cu $(FA_SRC)/flash_fwd_kernel.h | build
	$(NVCC) $(NVFLAGS) $(FA_INCLUDES) -c $< -o $@

build/decode.o: cuda/decode.cu build/packed_kernel.h
	$(NVCC) $(NVFLAGS) $(FA_INCLUDES) -c $< -o $@

build/attention_test: checks/attention_test.cu build/decode.o
	$(NVCC) $(NVFLAGS) $^ -o $@

build/benchfa: checks/benchfa.cu build/attention.o
	$(NVCC) $(NVFLAGS) $^ -o $@
