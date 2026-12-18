#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:-$here/../ds4}"
printf '%s  ds4.c\n' 6baca374bb9f8f2205b68d140d3ba90d79b7ac85f560fa38c55255ad7c617250 | sha256sum -c -
# Observe only: CPU updates its own state with the original FP32 math.
{
 sed '
73531i static void dump58(unsigned,const char*,int,const void*,unsigned); static float sc58[350000];
73577i sc58[j]=sc;
73630i dump58(pos,"mqa",il,attn_o,4096); if(pos>=2048){ dump58(pos,"sel",il,sel,n_sel); dump58(pos,"score",il,sc58,pos+1); }
74125a dump58(pos,"embed",-1,R,wr_dim);
74139i dump58(pos,"wo",il,u,E);
74141a dump58(pos,"mix",il,R,wr_dim);
74160a dump58(pos,"b",il,R,wr_dim);
74165a dump58(pos,"norm",-1,normed,E);
74239i sc58[j]=sc;
74286i dump58(mpos+1,"mqa",44,attn_o,4096); if(mpos>=2048){ dump58(mpos+1,"sel",44,sel,n_sel); dump58(mpos+1,"score",44,sc58,mpos+1); }
' ds4.c
 cat "$here/ref.c"
} | gcc -x c - -I. -DDS4_NO_GPU -std=gnu11 -O2 -march=native -ffunction-sections -fdata-sections -Wl,--gc-sections -pthread -lm -o "$here/ref58" "${@:2}"
