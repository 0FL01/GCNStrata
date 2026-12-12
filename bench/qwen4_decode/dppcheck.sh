#!/bin/bash
# From swift15-dppcheck, with this probe built against base/1a8041f3 and next/48112acf.
# 0 = host-only. Positive cycles require an externally reserved idle GPU.
set -euo pipefail
cycles=${1:?cycles [layers...]}; shift
[[ $cycles =~ ^([0-9]|[1-9][0-9]|100)$ ]]
if (($# == 0)); then set -- 0 8 32; fi
F=$HOME/strata-rd/qwen4-decode-frontier-20261209
G=$HOME/models-nvme/swift-qwen4-derived-r12-20261212/trunk40.gguf
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export STRATA_Q4_GU_SLICE=1
for L in "$@"; do
    files=()
    for t in 4 1 3 2 2 4 3 1; do
        dir=$F/ep-window-capture-v1/t$t
        if ((t>2)); then dir=$F/ep-window-dflash-bridge-64fd1568/capture-t$t; fi
        pair=("$dir"/capture/*-l"$L"-w*-t"$t".bin)
        [[ ${#pair[@]} == 2 ]]
        files+=("${pair[${#files[@]}/4]}")
    done
    csv=$(IFS=,; echo "${files[*]}")
    for arm in base down both; do
        bin=next; gu=0; down=1
        if [[ $arm == base ]]; then bin=base; down=0; fi
        if [[ $arm == both ]]; then gu=1; fi
        export STRATA_EXPERT_GU_DPP=$gu STRATA_EXPERT_DOWN_DPP=$down DPP_BYTES=$work/$arm
        : > "$DPP_BYTES"
        echo "layer=$L arm=$arm" >&2
        "$bin/build/qwen4_head_ep4_cost_probe" --dpp-check "$G" "$csv" "$cycles" 2> "$work/err" > "$work/result" || { cat "$work/err" >&2; exit 1; }
        cat "$work/result"
        if ((cycles==0)); then continue; fi
        [[ $(stat -c%s "$DPP_BYTES") == $((20*(8*576+8*2048*4+2048*4))) ]]
        if ((L>=8 && L<32)); then
            grep -Fxq "STRATA_Q4_GU_SLICE=1 layer=$L T2 Q4_K down5=1" "$work/err"
            gu=0
        fi
        if [[ $arm != base ]]; then
            grep -Eq "EXPERT_DPP gpu=0 T=2 GU=[0-9]+ Down=[0-9]+ gu_dpp=$gu down_dpp=1$" "$work/err"
            cmp "$work/base" "$DPP_BYTES"
            echo "PASS L=$L $arm HQ/Down/ordered combine" >&2
        fi
    done
done
