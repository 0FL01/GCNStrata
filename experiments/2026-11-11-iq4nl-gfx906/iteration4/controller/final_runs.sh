#!/bin/sh
set -e
cd /home/radneon/strata-rd/iq4nl-20261111-iter4/controller
for spec in P:p16-1:16 B:c17-1:17 B:c17-2:17 P:p16-2:16; do
  exe=$(echo "$spec" | cut -d: -f1)
  tag=$(echo "$spec" | cut -d: -f2)
  mode=$(echo "$spec" | cut -d: -f3)
  echo "ARM_START $tag exe=$exe mode=$mode $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  LABCTL_ROOT=/home/radneon/strata-rd/iq4nl-20261111-iter4 python3 labctl.py arm --exe "$exe" --mode "$mode" --tag "$tag" --bound 900 > /home/radneon/strata-rd/iq4nl-20261111-iter4/evidence/arm-$tag.stdout 2>&1
  echo "ARM_DONE $tag rc=$? $(date -u +%Y-%m-%dT%H:%M:%SZ)"
done
