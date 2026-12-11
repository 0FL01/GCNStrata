#!/bin/sh
# Versioned post-promotion T1 lease; existing template/outer/inner remain pinned.
set -eu
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
test "$(hostname -s)" = amude
test -r driver.py; test ! -e lease.exit; test ! -e last-run
export T1_SELECTED_LEASE_SCRIPT="$PWD/t1_lease_runtime.py"
export T1_SELECTED_LEASE_PINS_SHA=2c0afd7213dc70db69b2b4be49685f399d707359474bf8f34d85b72b6d26d7c0
python3 -B "$T1_SELECTED_LEASE_SCRIPT" preflight "$T1_SELECTED_LEASE_PINS_SHA"
python3 -B "$T1_SELECTED_LEASE_SCRIPT" render "$T1_SELECTED_LEASE_PINS_SHA"
rc=0; sh run-lease.sh "${1:?build name}" >lease.log 2>&1 || rc=$?
python3 -B "$T1_SELECTED_LEASE_SCRIPT" finish "$T1_SELECTED_LEASE_PINS_SHA" "$rc" || rc=5
printf '%s\n' "$rc" >lease.exit
exit "$rc"
