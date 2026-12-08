# Troubleshooting GCNStrata

Start with the exact source, executable and configuration in use. A healthy API process, a loaded model and a passing native engine are different observations. [OPERATIONS](OPERATIONS.md) explains the installed control plane and baseline identities.

## Configuration or model refused

Run `python3 setup.py validate /absolute/path/config.json` and inspect the target metadata with `python3 setup.py inspect /absolute/path/model.gguf`. Only Qwen4Exp and Inkling-2-Mini targets are admitted. A drafter or `clip` projector is allowed in its sidecar role, not as the main target. Inspect every shard needed by the model; the first shard may contain metadata only.

Check executable, pack, tokenizer and sidecar paths in the process's actual mount namespace. Qwen's `qwen35` tokenizer marker and Inkling's `inkling2_loop` target alias are retained compatibility cases. A model name or API alias is not a reliable weight/format identity.

Use `setup.py migrate OLD --output NEW` for an existing supported configuration. Review preserved argv/env before selecting a candidate. Removed platform installer options are not aliases for the new preparation interface.

## HIP configure, link or device failure

Verify the physical device is gfx906 and use `STRATA_HIP_GFX906=ON`, `CMAKE_HIP_ARCHITECTURES=gfx906` and native expert support. Check the real compiler, hipBLAS/rocBLAS libraries, pinned GGML checkout and loader paths as described in [AMD_HIP](AMD_HIP.md). CUDA-shaped filenames belong to the HIP compatibility graph.

Use a fresh build directory after changing toolchain or dependency identity. Preserve the failing command and concise compiler/link output. Compile/link success without devices does not rule out a missing gfx906 code object, kernel arithmetic issue or runtime library mismatch.

## Memory, placement or output changed

Record actual stage allocations, expert residency, CPU worker placement, prompt/context settings and selected routes. Compare with the same precision and placement, fixing adaptive behavior for deterministic checks. A flag can affect scheduling or admission even when a device helper does nothing.

Separate cache capacity refusal from allocation lifetime bugs. Exercise STOP/drain and exception cleanup before freeing or rebinding buffers. Preserve native SAVE identity and serialized enum values; do not “fix” the historic native `cuda` label by renaming it to `hip`.

Use [goals](goals/README.md) and the [ledger](goals/ledger.md) to check known PP4, role-view and memory-management findings. PARK/default-off is not proof that the path is unused. Do not enable a whole historical preset to diagnose one variable.

## Historical receipt path missing

Use [EVIDENCE](EVIDENCE.md) and `tools/restore_evidence.py` to materialize the exact Git blob into an isolated replay directory. Original receipt manifests were not rewritten; their paths and hashes still refer to the measured artifacts. Do not run an old deployment script just because it was restored successfully.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/TROUBLESHOOTING.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
