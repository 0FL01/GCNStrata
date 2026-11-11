#!/bin/sh
set -e
SRC=/home/radneon/strata-rd/src-53e6c6a5
IMG=sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646
for c in 89bad9a4 31da8f5d 004b15cd 68072d30 9e3dbfe7 abe8919c ccba2d5f f71c5307; do
  WT=/home/radneon/strata-rd/tmp/wt-$c
  rm -rf "$WT"
  git -C "$SRC" worktree add --detach "$WT" "$c" >/dev/null 2>&1
  echo "=== $c $(git -C "$WT" log -1 --format='%ad %s' --date=short)"
  docker run --rm --network none     -v "$WT":/work/source:ro -v /home/radneon/strata-rd/iq4nl-20261111-iter3/probe:/work/probe:ro     --entrypoint /opt/rocm/lib/llvm/bin/clang++ "$IMG"     -DSTRATA_HIP_GFX906=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERSION=\"0.1.45\" -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1     -I/work/source/include -I/work/source/third_party/llama.cpp/ggml/src/../include -isystem /work/source/include/strata/platform/hip_compat -isystem /opt/rocm/include     -O3 -DNDEBUG -std=c++20 -x c++ -Xclang -fdump-record-layouts-complete -fsyntax-only /work/probe/probe.cpp 2>/dev/null     | awk '/0 \| class strata::core::RemoteExperts$/{f=1} f && /layers_present_/{print "offset", $1} f && /\[sizeof=/{print "sizeof", $0; exit}'
  git -C "$SRC" worktree remove --force "$WT" >/dev/null 2>&1 || true
done
