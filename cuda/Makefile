# make                          build the benchmark for a range of GPUs
# make NVCOMP=/path/to/nvcomp   also compare with nvCOMP
# make test DATA=dir            run the kernels under CPU emulation (no GPU needed)
# make usage                    registers and memory used by each kernel
NVCC      ?= nvcc
CXX       ?= g++
ARCH      ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=[sm_90,compute_90]
NVCCFLAGS ?= -O3 -std=c++20 --extended-lambda $(ARCH)
INCLUDES   = -Iinclude

ifdef NVCOMP
  INCLUDES += -DWITH_NVCOMP -I$(NVCOMP)/include
  LIBS     += -L$(NVCOMP)/lib64 -L$(NVCOMP)/lib -l:libnvcomp.so.6 -Xlinker -rpath=$(NVCOMP)/lib64
endif

build/benchmark: src/benchmark.cu include/kernels.hpp include/formats.hpp
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) $< -o $@ $(LIBS)

build/emulated_test: test/emulated_test.cpp test/cuda_emu.hpp include/kernels.hpp include/formats.hpp
	@mkdir -p build
	$(CXX) -std=c++20 -O2 -g -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing $(SANITIZE) -Iinclude -Itest $< -o $@ -pthread

test: build/emulated_test
	build/emulated_test $(DATA)

usage:
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) --resource-usage -c src/benchmark.cu -o /dev/null

clean:
	rm -rf build
.PHONY: test usage clean
