#!/bin/bash
# Maintenance window only. Native anchors also run both shadow heads in audit.
set -euo pipefail
umask 077
export PYTHONPATH=$PWD/../swift13-pilot/blas OPENBLAS_NUM_THREADS=2
python3 -Bu swift17_live.py preflight
for mode in native base strict; do
    bash ../swift14-svc/locked python3 -Bu swift17_live.py "audit-$mode"
    nice -n 10 python3 -Bu swift17_live.py "check-$mode"
done
# Pairwise ABBA for every pair of arms, separate untraced processes.
for name in 0-native 1-base 2-strict 3-strict 4-base 5-native; do
    bash ../swift14-svc/locked python3 -Bu swift17_live.py "$name"
done
python3 -Bu swift17_live.py compare
