# R9 T2 HC5 + exact Q8_1 (research, GPU pending)

Base `3ab62782`. Retain BF16 weights, FP32 HC and every visible store. The first 32 threads of wave zero use the same 16/8/4/2/1 XOR tree and finite quantizer as the separate consumer. No Mix7 conversion needed. `STRATA_HC5_Q8` is off by default. On gfx906 Q4 Lite use **only** `STRATA_HC5_Q8=1` (tile32) or `=2` (neighbor), `STRATA_QFUSE=0 STRATA_QFUSE_HC=0 STRATA_HC_ONE_UPT=1`, default HC5, UCOL unset. Use a fresh process for each mode. `=0` is the matched baseline. The verifier requests the existing xq_/native nat_xq_ destinations only for n=2 under this new switch. Existing QFUSE switches alone still select their old paths. Do not combine with live HC capture (it rejects Q8 destinations). Check the actual kernel trace: eligibility still requires HC5, fast norm, sync and ordinary weights.

| arm | CTAs | Up arrivals | VGPR / SGPR | static s_barrier | static s_sleep |
|---|---:|---:|---:|---:|---:|
| selected (+ separate consumer) | 322 | 256 | 73 / 30 | 10 | 2 |
| tile32 | 194 | 128 | 79 / 32 | 11 | 2 |
| neighbor | 322 | 256 | 74 / 30 | 12 | 2 |

amude hipcc gfx906: all three 256 threads, 8192 dynamic + 48 static LDS bytes, no spills or scratch, 3 waves/SIMD. At four waves per CTA, four SIMDs/CU and 60 CUs this gives at most 180 resident CTAs, **not** whole-grid residency. HC5 already depends on forward progress of the low-index producers: first eight CTA norm items signal before waiting, all first 66 CTAs produce Down (33/token), then Up waits on its own token. Both variants retain this assumption; occupancy is not a portable scheduling guarantee. No new inter-CTA wait or back edge. Last Up resets HC sync after all waits. Stream completion orders the next use.

- Tile32 runs two serial 16-column passes with disjoint LDS gate tiles. Only the first prefetch overlaps Down. The second reuses lo and the already acquired rs. One CTA writes both mixed and Q8, no Q8 counter operations or global mixed reload. Risk: reduced concurrent weight reads.
- Neighbor keeps original ownership. After mixed stores, a fence and CTA barrier, thread zero toggles one bit per token in the existing group word (agent acq_rel XOR). Exactly two arrivals per bit: only the second reads both halves, in column order after a barrier and fence. Other token arrivals cannot change that bit. The word returns to zero without reset or spinning. Risk: extra fences, reload and atomic cost.

## CPU build

`~/strata-rd/pp9-hcfuse/build.sh` uses the base include/ggml trees from hc-mix7 with the changed header in `override/`. Equivalent at the branch root:

```bash
/opt/rocm/bin/hipcc --offload-arch=gfx906 -std=c++20 -O3 -DNDEBUG \
  -DSTRATA_GEOMETRY_Q4_LITE=1 -DSTRATA_HIP_GFX906=1 -DSTRATA_Q6K_EXPERTS=1 \
  -Ithird_party/ggml -Iinclude -isystem include/strata/platform/hip_compat \
  -Rpass-analysis=kernel-resource-usage -save-temps -I. -DHC_FUSE9 \
  bench/qwen4_decode/hc_exact7.cu -o hc_fuse9 >build.log 2>&1
```

Built comparator SHA256 `68995c5cf1ac22db9b7a1e0e3f763cb9c38a53e1a963653941ceca5927082029`. Host `verify.cpp` syntax checked, not a full engine build.

## Pending authorized GPU window, lab lock and free devices only

The comparator directly selects all three templates, no runtime flag required.

```bash
set -eu
cd ~/strata-rd/pp9-hcfuse
unset STRATA_HC_ONE_UCOL STRATA_HC_SPLIT STRATA_HC5_Q8
export STRATA_HC_ONE_UPT=1 STRATA_QFUSE=0 STRATA_QFUSE_HC=0
out=$(mktemp -d "$PWD/results.XXXXXX")
pack=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/pack-trunk40
dir=../architectural-frontier-20261211/evidence/e12-hc-capture-t2-r0/01-hc-capture/hc-capture
for h in 0 1; do
  p=$dir/hc-p7-d0-v3-l0-h$h
  ./hc_fuse9 "$pack" "$p-w5-t2.bin" "$p-w6-t2.bin" 8 0 32 >"$out/h$h.log" 2>"$out/h$h.stderr"
  grep -E '"kind":"(cost|in_place_gate|fuse9_gate)"' "$out/h$h.log"
  grep -q PASS_FUSE9_T2 "$out/h$h.log"
done
```

Require both halves: byte comparison of R_after, lo, rs, inject, mixed against captures via selected; XN and all 4608 Q8 bytes against selected, zero counters, poisoned rebind A/B/A, alias, eager/graph and timed replay checks. Compare within-half complete HC+Q8 p50/p95. No parity or latency claim from compilation.
