#!/bin/sh
# micro: CTest under mode17 + direct mode16-vs-17 bench, one GPU index per invocation.
set -u
I4=/home/radneon/strata-rd/iq4nl-20261111-iter4
IMG=sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646
GPU=$1
SHARD=/models/qwen38-flash-next-ud-q2_k_xl/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00004.gguf
base() {
  echo --rm --network none --ipc host --runtime runc --shm-size 67108864 \
    --group-add video --ulimit memlock=-1:-1 --security-opt label=disable \
    --device /dev/kfd --device /dev/dri \
    -v "$I4/build:/work/build:$1" -v /home/radneon/models-nvme:/models:ro
}
echo "GPU $GPU start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run $(base rw) -e HIP_VISIBLE_DEVICES="$GPU" -e STRATA_EXP_MODE=17 --entrypoint /bin/bash \
  "$IMG" -lc 'cd /work/build && ctest -R "^native_grouped_parity$" --output-on-failure' \
  > "$I4/evidence/micro-g$GPU-ctest17.out" 2> "$I4/evidence/micro-g$GPU-ctest17.err"
echo "g$GPU-ctest17 rc=$?"
for L in 0 2 16; do
  for T in 1 2 3 4; do
    docker run $(base ro) -e HIP_VISIBLE_DEVICES="$GPU" --entrypoint /work/build/native_expert_bench \
      "$IMG" "$SHARD" "$L" 8 "$T" 16 17 200 \
      > "$I4/evidence/micro-g$GPU-L$L-T$T.out" 2> "$I4/evidence/micro-g$GPU-L$L-T$T.err"
    echo "g$GPU-L$L-T$T rc=$?"
  done
  docker run $(base ro) -e HIP_VISIBLE_DEVICES="$GPU" -e STRATA_BENCH_MIXED=1 --entrypoint /work/build/native_expert_bench \
    "$IMG" "$SHARD" "$L" 8 8 16 17 200 \
    > "$I4/evidence/micro-g$GPU-L$L-mixedT8.out" 2> "$I4/evidence/micro-g$GPU-L$L-mixedT8.err"
  echo "g$GPU-L$L-mixedT8 rc=$?"
done
echo "GPU $GPU done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
