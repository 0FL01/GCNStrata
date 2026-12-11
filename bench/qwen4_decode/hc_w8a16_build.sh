#!/bin/bash
# Run from the isolated lab tree root on amude. No GPU execution.
set -eu
model=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/trunk40.gguf
if [[ ! -e trunk40.gguf ]]; then ln -s "$model" trunk40.gguf; fi
[[ trunk40.gguf -ef "$model" ]]
python3 -B bench/qwen4_decode/hc_q8_offsets.py trunk40.gguf >q8.offsets
/opt/rocm/bin/hipcc --offload-arch=gfx906 -std=c++20 -O3 -DNDEBUG \
  -DSTRATA_GEOMETRY_Q4_LITE=1 -DSTRATA_HIP_GFX906=1 -DSTRATA_Q6K_EXPERTS=1 \
  -Ithird_party/ggml -Iinclude -isystem include/strata/platform/hip_compat \
  -Rpass-analysis=kernel-resource-usage -save-temps bench/qwen4_decode/hc_w8a16_probe.cu \
  -o hc_w8a16_probe >build.log 2>&1 || { head -50 build.log; exit 1; }
sha256sum hc_w8a16_probe *gfx906.out
