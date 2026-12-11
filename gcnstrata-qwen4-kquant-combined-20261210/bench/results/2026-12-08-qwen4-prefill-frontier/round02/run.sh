#!/bin/sh
set -eu
front=$HOME/strata-rd/qwen4-prefill-frontier-20261208
for t in 4096 2560; do
 for role in down up inject; do
  case "$role" in down) n=256;k=8192;; up) n=8192;k=256;; inject) n=4;k=8192;; esac
  docker run --rm --init --name "$QWEN4_LAB_NAME" --label qwen4.prefill.frontier=owned --pull never --network none --device=/dev/kfd --device=/dev/dri --group-add video --ipc host -e ROCR_VISIBLE_DEVICES=0 -v "$PWD:/probe:ro" -v "$front/hc-fixtures:/weights:ro" --entrypoint /probe/hc_probe sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646 --t "$t" --n "$n" --k "$k" --w "/weights/blk.0.hc_attn_$role.weight.bf16" --reps 6 --rounds 2 > "$t-$role.jsonl" 2> "$t-$role.err"
 done
done
