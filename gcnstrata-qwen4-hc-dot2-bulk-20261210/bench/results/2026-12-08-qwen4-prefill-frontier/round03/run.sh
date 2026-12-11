#!/bin/sh
set -eu
front=$HOME/strata-rd/qwen4-prefill-frontier-20261208
export PYTHONPATH="$front"
python3 "$front/bench/results/2026-12-08-qwen4-prefill-frontier/probe.py" --out "$PWD" --binary "$PWD/strata" --plan "$PWD/plan.json" --fixtures "$front/fixture-ids.json"
for layer in 0 8 32; do
 for direct in 0 1; do
  docker run --rm --init --name "$QWEN4_LAB_NAME" --label qwen4.prefill.frontier=owned --pull never --network none --device=/dev/kfd --device=/dev/dri --group-add video --ipc host -e ROCR_VISIBLE_DEVICES=0 -e STRATA_MMQ_KQ=1 -e STRATA_MMQ_QWEN4_RESIDENT="$direct" -v "$PWD:/probe:ro" -v "$front/moe-fixtures:/meta:ro" -v "$HOME/models-nvme:$HOME/models-nvme:ro" --entrypoint /probe/qwen4_mmq_probe sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646 "/meta/layer$layer.meta" "/probe/moe-layer$layer.bin" 6 >"mmq-$layer-direct$direct.jsonl" 2>"mmq-$layer-direct$direct.err"
 done
done
for wide in 0 1; do
 rc=0
 docker run --rm --init --name "$QWEN4_LAB_NAME" --label qwen4.prefill.frontier=owned --pull never --network none --device=/dev/kfd --device=/dev/dri --group-add video --ipc host -e ROCR_VISIBLE_DEVICES=0 -e STRATA_GDN_PP=2 -e STRATA_GDN_NOY=1 -e STRATA_GFX906_GDN_256X16="$wide" -v "$PWD:/probe:ro" --entrypoint /probe/gfx906_gdn_rec_head sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646 >"gdn-wide$wide.log" 2>&1 || rc=$?
 printf '%s\n' "$rc" >"gdn-wide$wide.exit"
 test "$rc" -lt 128
done
rc=0
docker run --rm --init --name "$QWEN4_LAB_NAME" --label qwen4.prefill.frontier=owned --pull never --network none --device=/dev/kfd --device=/dev/dri --group-add video --ipc host -e ROCR_VISIBLE_DEVICES=0 -v "$PWD:/probe:ro" --entrypoint /probe/gfx906_gdn_conv_exact sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646 >gdn-conv.log 2>&1 || rc=$?
printf '%s\n' "$rc" >gdn-conv.exit
test "$rc" -lt 128
for t in 4096 2560; do
 for role in down up inject; do
  case "$role" in down) n=256;k=8192;input=down_inject;; up) n=8192;k=256;input=up;; inject) n=4;k=8192;input=down_inject;; esac
  x=$(find "$PWD/hc$t" -maxdepth 1 -name "*attn*$input*" -type f | head -1)
  test -n "$x"
  docker run --rm --init --name "$QWEN4_LAB_NAME" --label qwen4.prefill.frontier=owned --pull never --network none --device=/dev/kfd --device=/dev/dri --group-add video --ipc host -e ROCR_VISIBLE_DEVICES=0 -v "$PWD:/probe:ro" -v "$front/hc-fixtures:/weights:ro" --entrypoint /probe/hc_probe sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646 --t "$t" --n "$n" --k "$k" --w "/weights/blk.0.hc_attn_$role.weight.bf16" --x "/probe/hc$t/$(basename "$x")" --reps 6 --rounds 2 >"hc-$t-$role.jsonl" 2>"hc-$t-$role.err"
 done
done
