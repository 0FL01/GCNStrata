#!/bin/bash
# Pass a pristine source tree/archive at 584d45ae; no in-tree patch or build.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?expected GCNStrata-nemo root}"
printf '%s  src/nemo/main.hip\n' 6e7cab8b40dd30fa2dc54801d0e32d8ed54aedbb709db1f526c297cb17e735df | sha256sum -c -
tmp=$(mktemp -d "$here/hip.XXXXXXXX")
trap 'rm -f "$tmp/main.hip"; rmdir "$tmp"' EXIT
patch --batch --fuzz=0 -p1 -o "$tmp/main.hip" < "$here/../bridge39.patch"
hipcc -std=c++17 -O3 --offload-arch=gfx906 -Iinclude -Isrc/nemo -pthread "$tmp/main.hip" -o "$here/bridge39"
