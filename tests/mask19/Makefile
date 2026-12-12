CORE ?= ../../src/core
all: mask_cpu mask_gfx906
kernels.inc: extract.py $(CORE)/dflash2_qwen_fast.cuh $(CORE)/dflash2_qwen.cu
	python3 extract.py $(CORE) > $@
mask_cpu: mask.cpp kernels.inc
	g++ -std=c++17 -O3 -march=native -Wall mask.cpp -o $@
mask_gfx906: mask.cpp kernels.inc
	/opt/rocm/llvm/bin/clang++ -x hip --rocm-path=/opt/rocm --offload-arch=gfx906 -std=c++17 -O3 -DGPU mask.cpp -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib -o $@
