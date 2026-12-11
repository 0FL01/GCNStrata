# Qwen4 decode hardware fixtures

`STRATA_Q4_VERIFY_CAPTURE_DIR` enables bounded captures in the native verifier.
It copies the selected layer's current MoE inputs and actual combined output
inside the graph, before scratch is reused. It exports after the existing
serial or pipelined window completion. It does not enable
`STRATA_VERIFY_PROFILE` or disable that profiler's fast paths. D2D copies,
the export synchronization and file writes still perturb timing: these runs
are diagnostic, never clean TG measurements.

Controls (read before graph capture):

- `STRATA_Q4_VERIFY_CAPTURE_LAYERS=0,3,20,23,32,39` selects global layers.
- `STRATA_Q4_VERIFY_CAPTURE_T=0` accepts every actual width; 1..8 selects one.
- `STRATA_Q4_VERIFY_CAPTURE_WINDOWS=16` bounds exports per actual width per
  owner; maximum 256.
- `STRATA_Q4_VERIFY_CAPTURE_SKIP=8` skips the first eight sampling windows
  of each width. `STRATA_Q4_VERIFY_CAPTURE_EVERY=1` controls subsequent stride.

Unset directory allocates and records nothing. Only ordinary Qwen4
N2048/FF512/top8/256-expert geometry is accepted. Batch-slot windows,
loop visits, remote-expert reduction and prompt-tail windows with head
sampling disabled are not exported. Files are created exclusively, so each
process needs a fresh writable capture directory. Selected layers outside
an owner's range allocate nothing on that owner.

`run_capture_matrix.py --out NEW_DIR -- COMMAND ... '{T}' ...` invokes a
caller-supplied authorized candidate/harness command for 1,2,4,8 with bounded
capture controls. The caller must pass the real width control to the engine
and retain its selected profile, exact requests and lease contract. Missing
actual-width captures fail the matrix; requested width is not evidence that
the engine ran it. The script never manages production. Set skip zero for
very short diagnostic requests; use real AgentOps inputs.

## Binary contract

Each file starts with eight ASCII bytes `Q4MOCAP1`, followed by seventeen
little-endian signed int64 fields in this order:

`version, device, layer_begin, layer_end, layer, T, N, K, owner_window,
position, max_T, groups, flags, n_expert, n_ff, pid, verifier_instance`.

`flags` bits 0..7 identify rows whose shared contribution is still ungated;
bit 16 identifies the all-resident graph. The owner window counter counts
sampling windows accepted by the width filter, including skipped windows.
The process-local verifier instance is also in the filename, so PW2 parity
verifiers on the same GPU cannot collide. It is not a request ID or a count
of committed tokens. Every frame retains
all speculative rows, including rows that may later be rejected.

The arrays are packed without padding: FP32 `X[T,N]`, int32 `ids[T,K]`,
FP32 `weights[T,K]`, FP32 `shared[T,N]`, FP32 `shared_gate[T]`,
FP32 actual `output[T,N]`, then int32 `tokens[T]`. A gated shared row uses
the runtime sigmoid/scale before canonical ordered expert reduction;
unused gate values are zero. No model weights or request text are written.
These are private model activation fixtures and stay outside public git.

`capture.py FILE...` validates lengths, geometry, finite data and routes,
then reports unique expert reuse and striped/contiguous EP2/EP4 placement
models from actual decode captures. Those models are not hardware speedups.

## Host evidence

`python3 bench/qwen4_decode/test_capture.py` compiles the actual C++ writer
with memcpy-only CUDA shims, executes group splits at T1/2/4/8, and checks
every array, metadata field, gated mask and skip/stride/limit behavior through
the independent Python reader. Truncated, extended, wrong-magic frames and
duplicate layer controls are rejected. This validates fixture plumbing;
real gfx906 graph capture and numerical parity remain required.

## Native profiling

See [the native profiling driver](PROFILE_NATIVE.md) for the actual AgentOps corpus protocol and clean/diagnostic modes.
## Native EP2/EP4 hardware component

Build the excluded target `qwen4_decode_ep_probe`. Its command is:

```
qwen4_decode_ep_probe shard.gguf[,shard...] capture.bin owner,peer[,peer,peer] 100
```

The probe loads the captured global layer's 256 native expert blobs from the
actual GGUF shards. A reference graph uses the engine's resident planner,
Q8_1 activation quantizer, grouped native expert kernels and ordered combine.
Each EP rank owns an unmodified subset of the native blobs. Both striped
and contiguous placements compute compact contributions, then scatter their
FP32 words to the original token/top-k slots in uncached owner VRAM. The
owner applies the original combine only after every rank has completed.
Input Q8_1 bytes and route IDs cross the actual peer links in every iteration.

The runtime capture is a required oracle: reference and EP final outputs
must match it word for word, and EP per-expert contributions must match the
reference before reduction. All input arrays, model bytes, route plans and
buffer guards are checked. No synthetic X or invented routing is substituted.
Use the capture run's exact native-kernel dispatch environment: a dispatch
change can change arithmetic and is a distinct experiment.

Four reversed-order rounds report owner GPU elapsed time (including input
transfers, peer work and joins) and host wall time. These are actual-layer
microbenchmarks, not model TG or complete verifier latency. The EP arm has
ordinary host launches for every rank; a future whole-window helper graph
could remove that scheduling cost. All GPU execution and service control
remain the caller's responsibility under the current hardware lease.

The source was compiled and linked on gfx906's installed HIP toolchain with
the retained native-kernel libraries. Hardware parity and timing have not
yet been run at this commit. A successful build establishes no speedup.

## Paired owner helper integration

`STRATA_Q4_EP_HELPER=1` is a default-off runtime prototype. It admits only
Qwen4 PP4 split10/20/30, four visible gfx906 GPUs, ordinary PW0 windows up
to eight rows, no split groups, full resident native experts and unchanged
residency/slot-offset tables. Batch slots, pipelined windows, remote-expert
reduction and adaptive overlap are refused. The peer is `owner ^ 1`.

The original complete expert banks, dense weights, KV/GDN state and tap
placement remain in place. A peer copies the owner's odd experts without
changing their format, then compares every copied byte against the original
over the peer link. Owners compute even experts. Native grouped kernels
retain each expert's dot product; peer contributions return to their original
top-k slots before the existing ordered combine. The copied banks consume
2256, 2320, 2320 and 2712 MiB for owner stages 0..3 on this target. A peer
allocation must retain a 768 MiB reserve; that admission is not proof of
prefill transient capacity.

One helper graph covers all ten layers. Each layer exchanges the already
quantized Q8_1 input and route IDs, then unweighted FP32 contributions.
Uncached peer flags carry the current host-published window epoch; the
helper completion event drains before the epoch can be reused. Waits are
bounded to five seconds. Error/cancel is sticky, the existing verifier
release path wakes both directions, and failed windows cannot be reused.
T changes select a separately captured helper graph with the same bounded
storage and epoch sequence.

The shared planner's executable CPU oracle can be run with:

```
c++ -O2 -std=c++17 -ffp-contract=off -Iinclude bench/qwen4_decode/test_ep_plan.cpp -o /tmp/qwen4_ep_plan
/tmp/qwen4_ep_plan [actual-routing.i32]
```

It checks exact slot coverage, expert pointers, activation token indices,
first-seen group order and canonical FP32 reduction over T1/2/4/8, including
an empty rank, all-one-rank skew, reused experts and invalid routes. The
retained actual layer32 fixture plus randomized cases passed 15,680 cases
and 881,296 reduced words. Runtime integration is still awaiting HIP compile,
hardware parity, STOP/state/restore checks and matched AgentOps qualification.
The first real profile attributes approximately one fifth of verifier time
to routed experts, so this component alone cannot provide the required
overall acceleration; it is also a reusable exchange seam for dense work.

## Four-device dense output rows

`STRATA_Q4_DENSE_PEERS=1` is a separate default-off runtime prototype. It
requires the current Qwen4 PP4 split10/20/30, full resident profile, ordinary
PW0 windows, and no branch/side-mixer/split/adaptive-overlap mode. It refuses
simultaneous `STRATA_Q4_EP_HELPER=1`: combining experiments needs a measured
follow-up, not an unqualified flag cross-product.

All selected actual trunk projections are Q8_0. Each of four devices computes
a complete contiguous quarter of output rows with the original wave64 R1
dot and full input vector. There is no partial-dot reduction, requantization
or reordered FP32 sum. The new `native_qwen4_q8_rows` API takes an explicit
output leading dimension, so the owner's quarter writes directly into the
original token histories. Qwen3.8's special K6144 R2 dispatch is excluded by
the K512/2048/4096 admission. An independent source review found no arithmetic
or stride blocker; hardware word parity remains required.

Each layer has two exchanges: QKV+Z (GDN) or Q+K+V (QSA), then the output
projection. The owner retains HC, alpha/beta, recurrence, convolution,
indexer, attention, KV, commit and tap state. Each peer has one captured
graph over all ten layers for each supported T. Inputs use the owner's
already quantized Q8_1 bytes, copied by captured peer DMA. Results use one
packed DMA per phase into uncached owner staging, followed by one owner
gather that copies full words into their original rows. No host calls occur
per layer at replay time. The bulk-DMA transport is a new hypothesis after
the actual routed-expert probe found every EP2/EP4 case slower despite exact
outputs; it avoids that probe's per-CTA remote-store fences and per-layer
host event scheduling, but does not establish a speedup by itself.

Original weights and all 10,240 resident experts remain present. Each owner
duplicates one quarter of its attention projections onto each of the three
peers. Setup checks direct peer access, four wave64 gfx906 devices, immutable
Q8 row geometry and a 768 MiB reserve, then compares all copied weight bytes
against the original device. Epochs, bounded five-second waits, sticky
failure/cancel and verifier release/drain prevent reuse of a failed window.
The owner gathers before publishing the next phase, which protects shared
staging against reuse across layers and changing T.

```
c++ -O2 -std=c++17 -Iinclude bench/qwen4_decode/test_dense_rows.cpp -o /tmp/qwen4_dense_rows
/tmp/qwen4_dense_rows
```

The CPU oracle passed 60 repeated-width cases and 10,438,272 full-word copies,
including untouched max-T history tails and canaries. It is an address proof,
not a GPU arithmetic, visibility, graph-capture or speed result. Required
hardware gates are original-vs-sharded Q8 outputs with padded leading
dimensions and odd row tails; actual T1/2/4/8 verifier captures; repeated
width/state/STOP/restore checks; and matched AgentOps TG, TTCR and prefill.
Under the verifier stage profiler, Z/Q/K/V projection costs move into the
combined front phase, so individual old operator labels no longer isolate
those projections. Use clean SDK traces and clean E2E arms for conclusions.

The last stage also appends the actual Q8_0 LM head to the same peer graphs.
The head has K2048 and 248,320 rows; each peer stores 135,086,080 unchanged
weight bytes. All logits return in their original vocabulary rows, so
sampling, penalties and nonfinite checks keep their existing full-logit
inputs. This does not use the old Qwen3.8-only Q6 head split. The last owner
allocates staging for the larger head result, while other owners keep the
bounded attention-size staging. Full-head return traffic is part of the
candidate latency and must be measured, not credited as an ideal 4x gain.

`qwen4_decode_q8_rows_probe` is an excluded-from-all CMake target linked to
the freshly built native kernels:

```
qwen4_decode_q8_rows_probe trunk40.gguf actual-moe-capture.bin 0 30
```

It reads the captured layer's actual Q8 attention/shared weights and the
actual LM head. For every adaptive T1..8, including repeated wider/narrower
windows, it compares original MMVQ against uneven contiguous row shards,
one-row launches, odd tails and `ldy=M+37`. Weight bytes, output padding,
inactive max-T tails and allocation canaries must stay unchanged. Its
activation comes from the actual MoE capture, truncated/tiled to each K;
this is explicitly a component arithmetic oracle, not an assertion that
those are the runtime attention/head inputs. Reported quarter-row timing
is compute-only and excludes all peer transport. Runtime parity still
requires matched verifier/state/AgentOps captures with the candidate flag.
