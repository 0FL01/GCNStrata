#!/bin/bash
# GPU execution: caller owns the lab lock and an idle device. Run from lab root.
set -euo pipefail
out=$(mktemp -d "$PWD/results.XXXXXX")
echo "$out"
pack=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/pack-trunk40
for t in 2 3; do
    dir=../architectural-frontier-20261211/evidence/e12-hc-capture-t${t}-r0/01-hc-capture/hc-capture
    for a in "$dir"/*-w5-t"$t".bin; do
        b=${a/-w5-/-w6-}
        name=${a##*/}
        log="$out/${name%.bin}"
        ./hc_w8a16_probe "$pack" "$a" "$b" 8 "${1:-0}" 32 >"$log.jsonl" 2>"$log.stderr" || {
            cat "$log.stderr" >&2
            exit 1
        }
        echo "$name"
        grep '"kind":"cost"' "$log.jsonl"
    done
done
