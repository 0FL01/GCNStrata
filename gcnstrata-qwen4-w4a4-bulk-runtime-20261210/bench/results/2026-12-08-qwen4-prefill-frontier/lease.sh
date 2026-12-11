#!/bin/sh
# Versioned Qwen4 lease: shared lock, actual selected identities, owned cleanup,
# empty-KFD recovery. Historical R3/Flash-Next bindings remain untouched.
set -eu
test "$(hostname -s)" = amude
lab=$PWD
prod=$HOME/strata
test -r pins.sha256
sha256sum -c pins.sha256
exec 9<"$HOME/strata-rd/gpu.lock"
flock -xn 9
exec 8<"$HOME/gpu.lock"
flock -xn 8
export QWEN4_LAB_NAME=qwen4-prefill-frontier-$$
"$prod/stratactl" status >preflight.log
cat preflight.log
grep -qF 'health: healthy' preflight.log
grep -qF 'Running engine SHA256: 719875aa6cc6cd7362173806a2e0b2b77ad5a83516fb3973fecb23f8b44b7ecd' preflight.log
grep -q 'in flight/queued: 0$' preflight.log
stopped=0
restore() {
 rc=$?
 trap - EXIT INT TERM
 if test "$stopped" = 1; then
  owned=$(docker inspect -f '{{index .Config.Labels "qwen4.prefill.frontier"}}' "$QWEN4_LAB_NAME" 2>/dev/null || true)
  if test "$owned" = owned; then docker rm -f "$QWEN4_LAB_NAME" >/dev/null; fi
  left=45
  while test -n "$(ls -A /sys/class/kfd/kfd/proc)" && test "$left" -gt 0; do sleep 1; left=$((left-1)); done
  test -z "$(ls -A /sys/class/kfd/kfd/proc)" || { echo 'Foreign GPU holder remains; recovery refused'; exit 4; }
  sha256sum -c "$lab/pins.sha256" || exit 5
  "$prod/stratactl" start >"$lab/restore.log" 2>&1 || { cat "$lab/restore.log"; exit 6; }
  cat "$lab/restore.log"
  "$prod/stratactl" status | tee "$lab/restored.log"
 fi
 printf '%s\n' "$rc" >"$lab/lease.exit"
 exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$prod/stratactl" stop
stopped=1
left=45
while test -n "$(ls -A /sys/class/kfd/kfd/proc)" && test "$left" -gt 0; do sleep 1; left=$((left-1)); done
test -z "$(ls -A /sys/class/kfd/kfd/proc)"
timeout -k 30s 2400s "$@"

