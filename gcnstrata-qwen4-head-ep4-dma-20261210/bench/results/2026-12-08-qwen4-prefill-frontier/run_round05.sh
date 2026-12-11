#!/bin/sh
set -eu
front=$HOME/strata-rd/qwen4-prefill-frontier-20261208
image=sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646
for mode in 1 2; do
 for t in 2560 4096; do
  for half in attn ffn; do
   docker run --rm --init --name "$QWEN4_LAB_NAME" --label qwen4.prefill.frontier=owned --pull never --network none --device=/dev/kfd --device=/dev/dri --group-add video --ipc host -e ROCR_VISIBLE_DEVICES=0 -v "$PWD:/probe:ro" -v "$front/hc-fixtures:/weights:ro" -v "$front/round03-profile-micro:/captures:ro" --entrypoint /probe/qwen4_hc_parity "$image" --mode "$mode" --device 0 --t "$t" --down "/weights/blk.0.hc_${half}_down.weight.bf16" --inject "/weights/blk.0.hc_${half}_inject.weight.bf16" --x "/captures/hc$t/hc_l0_${half}_down_inject_t${t}_k8192.bf16" >"hc-object-$mode-$t-$half.log" 2>&1
  done
 done
done
for t in 2560 4096; do
 docker run --rm --init --name "$QWEN4_LAB_NAME" --label qwen4.prefill.frontier=owned --pull never --network none --device=/dev/kfd --device=/dev/dri --group-add video --ipc host -e ROCR_VISIBLE_DEVICES=0 -v "$PWD:/probe:ro" -v "$front/hc-fixtures:/weights:ro" -v "$front/round03-profile-micro:/captures:ro" --entrypoint /probe/hc_lds_probe "$image" --focus 1 --t "$t" --n 256 --k 8192 --w /weights/blk.0.hc_attn_down.weight.bf16 --wi /weights/blk.0.hc_attn_inject.weight.bf16 --x "/captures/hc$t/hc_l0_attn_down_inject_t${t}_k8192.bf16" --reps 12 --rounds 2 >"hc-focus-$t.jsonl" 2>"hc-focus-$t.err"
done
export PYTHONPATH="$front"
mkdir quick profile
python3 "$front/bench/results/2026-12-08-qwen4-prefill-frontier/probe.py" --out "$PWD/quick" --binary "$PWD/strata" --plan "$PWD/plan-quick.json" --fixtures "$front/fixture-ids.json"
python3 - <<'PY'
import json
from pathlib import Path
rows=[json.loads(x) for x in Path('quick/results.jsonl').read_text().splitlines()]
ref={r['n']:r for r in rows if r['arm']=='BASE0'}
for r in rows:
 for k in ('tokens','accept','offered','generated','reused','input_sha256'):
  assert r[k]==ref[r['n']][k],(r['arm'],r['n'],k)
print('MTP_PREFILL8_CLEAN_TOKEN_PARITY_PASS',len(rows),flush=True)
PY
python3 "$front/bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py" run --mode state --binary "$PWD/strata" --source-commit 7135e3e58cb568238442f62541336863af5911a1 --config "$HOME/strata/configs/qwen4-35b-a3b-q4km-pp4-baseline-20261208.json" --model-root "$HOME/models-nvme/qwen4-35b-a3b-abliterated" --runtime-root "$HOME/models-nvme/qwen4-35b-a3b-abliterated/runtime-20261208" --fixtures "$front/fixture-ids.json" --agentops "$front/qualification-fixtures/agentops.private.json" --plan "$PWD/plan-state.json" --out "$PWD/state"
python3 "$front/bench/qwen4_mtp_prefill_compare.py" state/OPT/requests.private.jsonl state/OPT8/requests.private.jsonl --min-cold 65536 --out state/mtp-kv-exact.json
python3 "$front/bench/results/2026-12-08-qwen4-prefill-frontier/probe.py" --out "$PWD/profile" --binary "$PWD/strata" --plan "$PWD/plan-profile.json" --fixtures "$front/fixture-ids.json"
for arm in OPT OPT8; do
 python3 "$front/bench/prefill_pipe_trace.py" "profile/$arm.log" --json "profile/$arm-owner-summary.json" --trace "profile/$arm-owner-timeline.json"
done
