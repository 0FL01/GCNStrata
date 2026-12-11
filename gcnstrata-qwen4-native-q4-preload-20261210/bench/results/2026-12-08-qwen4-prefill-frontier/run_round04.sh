#!/bin/sh
# One pinned lease: exact component checks, then clean same-ELF E2E.
set -eu
front=$HOME/strata-rd/qwen4-prefill-frontier-20261208
image=sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646
for t in 4096 2560; do
 for half in attn ffn; do
  docker run --rm --init --name "$QWEN4_LAB_NAME" --label qwen4.prefill.frontier=owned --pull never --network none --device=/dev/kfd --device=/dev/dri --group-add video --ipc host -e ROCR_VISIBLE_DEVICES=0 -v "$PWD:/probe:ro" -v "$front/hc-fixtures:/weights:ro" -v "$front/round03-profile-micro:/captures:ro" --entrypoint /probe/hc_fused_probe "$image" --t "$t" --n 256 --k 8192 --w "/weights/blk.0.hc_${half}_down.weight.bf16" --wi "/weights/blk.0.hc_${half}_inject.weight.bf16" --x "/captures/hc$t/hc_l0_${half}_down_inject_t${t}_k8192.bf16" --reps 6 --rounds 2 >"hc-fused-$t-$half.jsonl" 2>"hc-fused-$t-$half.err"
 done
done
for layer in 0 8 32; do
 for mode in gather resident compact; do
  direct=1;compact=0
  test "$mode" != gather || direct=0
  test "$mode" != compact || compact=1
  if test "$mode" = gather; then prefixes=0; else prefixes="0 1 31 32 33 127 128 255 256 512 1024"; fi
  for t in $prefixes; do
   docker run --rm --init --name "$QWEN4_LAB_NAME" --label qwen4.prefill.frontier=owned --pull never --network none --device=/dev/kfd --device=/dev/dri --group-add video --ipc host -e ROCR_VISIBLE_DEVICES=0 -e STRATA_MMQ_KQ=1 -e STRATA_MMQ_PROBE_DEFAULT_ONLY=1 -e STRATA_MMQ_QWEN4_RESIDENT="$direct" -e STRATA_MMQ_QWEN4_COMPACT="$compact" -v "$PWD:/probe:ro" -v "$front/moe-fixtures:/meta:ro" -v "$front/round03-profile-micro:/captures:ro" -v "$HOME/models-nvme:$HOME/models-nvme:ro" --entrypoint /probe/qwen4_mmq_probe "$image" "/meta/layer$layer.meta" "/captures/moe-layer$layer.bin" 6 "$t" >"mmq-$layer-$mode-$t.jsonl" 2>"mmq-$layer-$mode-$t.err"
  done
 done
done
python3 - <<'PY'
import json
from pathlib import Path
checks=[]
for p in Path('.').glob('hc-fused-*.jsonl'):
 rows=[json.loads(x) for x in p.read_text().splitlines()]
 r=next(r for r in rows if r.get('kind')=='fusion_parity' and r.get('arm')=='fused_bf16_k16')
 assert r['down_differ']==r['inject_differ']==0,(p,r)
 checks.append({'file':str(p),'result':r})
for p in Path('.').glob('mmq-*.jsonl'):
 rows=[json.loads(x) for x in p.read_text().splitlines()]
 assert len(rows)==3,(p,len(rows))
 for r in rows:assert r['different']==r['nonfinite']==0,(p,r)
 checks.append({'file':str(p),'arms':len(rows),'different':0})
Path('micro-checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print('COMPONENT_PARITY_PASS',len(checks),flush=True)
PY
export PYTHONPATH="$front"
python3 "$front/bench/results/2026-12-08-qwen4-prefill-frontier/probe.py" --out "$PWD" --binary "$PWD/strata" --plan "$PWD/plan.json" --fixtures "$front/fixture-ids.json"
python3 - <<'PY'
import json
from pathlib import Path
rows=[json.loads(x) for x in Path('results.jsonl').read_text().splitlines()]
ref={r['n']:r for r in rows if r['arm']=='Q0'}
for r in rows:
 a=ref[r['n']]
 for k in ('tokens','accept','offered','generated','reused','input_sha256'):
  assert a[k]==r[k],(r['arm'],r['n'],k)
print('E2E_TOKEN_AND_COUNTER_PARITY_PASS',len(rows))
PY
