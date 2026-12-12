#!/bin/bash
# Run from ~/strata-rd/swift16-adapter in an established idle lab window.
set -euo pipefail
umask 077
export PYTHONPATH=$PWD/../swift13-pilot/blas OPENBLAS_NUM_THREADS=2
python3 -Bu swift16_adapter.py preflight
for mode in native calibrated adapter; do
    bash ../swift14-svc/locked python3 -Bu swift16_adapter.py "audit-$mode"
    nice -n 10 python3 -Bu swift16_adapter.py "check-$mode"
done
for mode in native calibrated adapter; do
    bash ../swift14-svc/locked python3 -Bu swift16_adapter.py "$mode"
done
python3 -Bu swift16_adapter.py compare
