#!/bin/sh
set -e
I=/home/radneon/strata-rd/iq4nl-20261111-iter4
IMG=sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646
docker run --rm --network none   -v "$I/src":/work/source:ro -v "$I/build":/work/build   --entrypoint /bin/bash "$IMG" -lc '
    set -e
    cmake -S /work/source -B /work/build -G "Unix Makefiles"       -DCMAKE_BUILD_TYPE=Release       -DSTRATA_HIP_GFX906=ON       -DCMAKE_HIP_ARCHITECTURES=gfx906       -DSTRATA_GGML_DIR=/work/source/third_party/llama.cpp       -DSTRATA_BUILD_TESTS=ON       -DSTRATA_GFX906_HC_BF16_CLONE=ON       -DSTRATA_GFX906_HC_BF16_N4=ON       -DSTRATA_GFX906_HC_F16_EXACT=ON > /work/build/configure.log 2>&1
    echo $? > /work/build/configure.exit
    cmake --build /work/build -j2 --target strata native_expert_bench native_grouped_parity > /work/build/build.log 2>&1
    echo $? > /work/build/build.exit
  '
