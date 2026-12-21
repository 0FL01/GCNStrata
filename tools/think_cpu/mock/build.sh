#!/usr/bin/env bash
# build.sh ENGINE_TREE OUT MOCK_OBJECT : real engine host code + symbolic runtime.
# Host pass only (device code never runs here); hipcheck.sh checks the gfx906 pass.
set -euo pipefail
T=/home/opencode/ai/strata-attic/think-cpu-toolchain; here=$(cd "$(dirname "$0")" && pwd)
$T/hipcheck.sh "$1/src/nemo/main.hip" "$2.o" --cuda-host-only -O0 -I"$1/include" -I"$1/src" 2>&1 | grep -E 'error' && exit 1
[ "$3" -nt "$here/mock_hip.cpp" ] || nice g++ -std=c++17 -O2 -D__HIP_PLATFORM_AMD__ -I$T/root/usr/include -Wno-attributes -c "$here/mock_hip.cpp" -o "$3"
# The runtime tables must be constructed before the engine registers kernels.
g++ -Wl,--unresolved-symbols=ignore-in-object-files -no-pie "$3" "$2.o" -o "$2" -pthread -ldl 2>/dev/null || g++ "$3" "$2.o" -Wl,--defsym=__hip_fatbin=0 -o "$2" -pthread -ldl
