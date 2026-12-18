#!/bin/bash
# Pass a pristine source tree/archive at RC60; no in-tree patch or build.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?expected GCNStrata-nemo root}"
printf '%s  src/nemo/main.hip\n' 8bf8b4104dacb63bcc28bcd5fc7273cdc66634ea23a9f5282f1359ee09d2ea05 | sha256sum -c -
tmp=$(mktemp -d "$here/hip.XXXXXXXX")
trap 'rm -f "$tmp/main.hip"; rmdir "$tmp"' EXIT
patch --batch --fuzz=0 -p1 -o "$tmp/main.hip" < "$here/../bridge58.patch"
hipcc -std=c++17 -O3 --offload-arch=gfx906 -Iinclude -Isrc/nemo -pthread "$tmp/main.hip" -o "$here/bridge58"
