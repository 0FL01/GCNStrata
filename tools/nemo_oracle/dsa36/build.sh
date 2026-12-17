#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:-$here/../ds4}"
printf '%s  ds4.c\n' 6baca374bb9f8f2205b68d140d3ba90d79b7ac85f560fa38c55255ad7c617250 | sha256sum -c -
# Observe only. In particular do not replace ds4's current row with GPU values.
{
 sed '
73531i static float ref_q[4096], ref_iq[512], ref_ik[128], ref_iw[4], ref_o[4096], ref_sc[4097]; static uint32_t ref_ids[2048];
73559a memcpy(ref_iq,qi,sizeof ref_iq); memcpy(ref_ik,ki_raw,sizeof ref_ik); memcpy(ref_iw,wi,sizeof ref_iw);
73577i ref_sc[j]=sc;
73630i memcpy(ref_q,q,sizeof ref_q); memcpy(ref_o,attn_o,sizeof ref_o); memcpy(ref_ids,sel,n_sel*sizeof(*sel));
' ds4.c
 cat "$here/check.c"
} | gcc -x c - -I. -DDS4_NO_GPU -std=gnu11 -O2 -march=native -ffunction-sections -fdata-sections -Wl,--gc-sections -pthread -lm -o "$here/check" "${@:2}"
