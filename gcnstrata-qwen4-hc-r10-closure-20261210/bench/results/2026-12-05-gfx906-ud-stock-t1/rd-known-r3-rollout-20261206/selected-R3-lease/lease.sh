#!/bin/sh
# Versioned post-promotion T1 lease; existing template/outer/inner remain pinned.
set -eu
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
test "$(hostname -s)" = amude
test -r driver.py; test ! -e lease.exit; test ! -e last-run
export T1_SELECTED_LEASE_SCRIPT="$PWD/t1_lease_runtime.py"
export T1_SELECTED_LEASE_PINS_SHA=19e0c383b0e511cf64d9b6e3e0c7eabe9374cae11416909042f060b3fadfba81
python3 -B "$T1_SELECTED_LEASE_SCRIPT" preflight "$T1_SELECTED_LEASE_PINS_SHA"
python3 -B "$T1_SELECTED_LEASE_SCRIPT" render "$T1_SELECTED_LEASE_PINS_SHA"
rc=0; sh run-lease.sh "${1:?build name}" >lease.log 2>&1 || rc=$?
python3 -B "$T1_SELECTED_LEASE_SCRIPT" finish "$T1_SELECTED_LEASE_PINS_SHA" "$rc" || rc=5
printf '%s\n' "$rc" >lease.exit
exit "$rc"
