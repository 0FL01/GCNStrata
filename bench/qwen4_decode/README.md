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
