#!/bin/sh
set -e
I=/home/radneon/strata-rd/iq4nl-20261111-iter4
IMG=sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646
docker run --rm --network none -v "$I/src":/work/source:ro -v "$I/isa":/work/isa -w /work/isa   --entrypoint /opt/rocm/lib/llvm/bin/clang++ "$IMG"   -DSTRATA_HIP_GFX906=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERSION=\"0.1.45\" -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1   -I/work/source/include -I/work/source/third_party/llama.cpp/ggml/include -I/work/source/third_party/llama.cpp/ggml/src -isystem /work/source/include/strata/platform/hip_compat -isystem /opt/rocm/include   -O3 -DNDEBUG -std=c++20 --offload-arch=gfx906 -Wall -Wextra   -Rpass-analysis=kernel-resource-usage --save-temps=obj   -x hip -c /work/source/src/kernels/cuda/iq_kernels.cu -o /work/isa/iq_kernels.o > "$I/isa/compile.log" 2>&1
echo $? > "$I/isa/compile.exit"
