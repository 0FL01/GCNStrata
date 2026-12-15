# Group45 — first T2 GDN publication probe (gfx906)

From the GCNStrata worktree root, with ROCm hipcc on PATH:

```bash
set -eu
out=$(mktemp -d)
python3 bench/qwen4_decode/group45/generate.py > "$out/group45.hip"
hipcc -O3 -DNDEBUG -std=c++20 --offload-arch=gfx906 -DSTRATA_HIP_GFX906=1 \
  -DSTRATA_GEOMETRY_Q4_LITE=1 -Iinclude -isystem include/strata/platform/hip_compat \
  -x hip "$out/group45.hip" -o "$out/group45"
# Only in an idle, reserved lab on a gfx906 device:
HIP_VISIBLE_DEVICES=0 "$out/group45"
```

The generator checks b98f4e16 source hashes before extracting the actual kernels.
No runtime link, model, or runtime source edits. Fixed synthetic Q8_0 weights,
paired Q8_1 and matching float inputs, BF16 gate weights and nonzero history/state.
Default XOR64 front, no DPP. All arms include both tokens through the final
Z-gated norm and Q8_1 store; not the subsequent output projection.

* **raw**: unmodified front, MICRO2 conv/L2 + alpha/beta, taped burst, norm.
* **ordered**: change only the front row assignment (target42 group order).
* **split-control**: two 512-CTA ordered fronts on P; publish both after the
  second. C waits for each publication and runs half conv + half burst in FIFO order.
* **overlap**: identical except publish the first half immediately after front 0.
  Only C's first half can overlap P's second front. P waits for C before norm.

Each half owns eight Q/K families and both V/Z heads per family (h and h+16).
The 96 compact conv blocks expand 8→16 per stripe for alpha, beta, and four
channel stripes per token. The 16 burst heads expand the same way. All writes
are disjoint in full-stride scratch; no CTA completion order assumed. History
and state are read-only, first=0. No later pair replay, commit, rollback or STOP.

Four poisoned parity passes per arm before measurement and one after compare
QKV, Z, H, gates, beta, delta tape, normalized Y and Q8_1 bitwise against raw;
float outputs must be finite. This is schedule parity, not a model oracle.
HIP events on P bracket one invocation including the join; 40 warmups and 400
samples per arm with rotating order, synchronized per sample. Includes possible
host enqueue gaps and repeated hot inputs. Compare overlap to split-control to
isolate early publication, then to ordered and raw for net cost. A dependency
change permits but does not demonstrate physical concurrency; check a device
trace separately. No end-to-end inference or production dispatch claim.
