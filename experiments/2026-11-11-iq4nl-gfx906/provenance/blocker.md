# Qualification blocker: mode16 source build cannot load the production model

Patch base: snapshot S = ab495ec + foreign tracked patch
1c1628f405c04f586c9c0e3747f4b3eec6b55d4f36c2687f2ee29826e15f7df7 + four untracked build inputs.
The task patch (08333472de281b86608adf50cb525a66b8678159122d6feaff28c53980ea566a) is a delta on
top of S, not on the clean ab495ec tree.

P (the deployed binary) and the historical source-53e6 build start with the production config.
The fresh mode16 build B (source snapshot ab495ec + foreign tracked patch) exits during startup:

    strata generate: layer split across 2 GPUs: CUDA0, then CUDA1 (split 27)
    strata generate: this CPU has no AVX-512: the expert kernels run on AVX-2 ...
    strata generate: reading the model's expert shape from
      /models/qwen38-flash-next-ud-q2_k_xl/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf:
      GGUF: data section starts past EOF

The first shard is a metadata-only split shard: GGUF v3, 0 tensors, 67 metadata entries,
10,946,618 bytes. Its header ends at an unaligned position, so the computed data start is
past EOF. The 53e6 source tree keeps the metadata-shard clamp in
include/strata/artifact/gguf_reader.hpp (lines 469-475 there):

    if (data_start_ > size_) {
        // A file with tensors needs its data section.  One without (a split model's metadata-only first
        // shard) may end at its header ... Nothing is read there; the clamp keeps ...
        if (n_tensors != 0) throw std::runtime_error("GGUF: data section starts past EOF");
        data_start_ = size_;
    }

The snapshot header (tracked, unmodified by the foreign working diff; last changed by commit
d11ea857) has only the unconditional throw at line 458. That is a baseline regression relative to
the deployed 53e6 behaviour, not an effect of this task's two-file IQ4 change: the task patch does
not touch generate.cpp, the GGUF reader, or model loading.

Consequences:
- R1 qualification cannot produce comparable native PP/TG or exact IDs: B16 does not reach READY.
- R3 is blocked by the contract's rule for qualification failure; no long runs and no 16-vs-17
  micro matrix were started. 0 of the allowed 8 long runs were used.
- Production was restored to the original container/config/binary; no deployment.

Minimal unlock (out of scope here; would be a separate provenance repair):
restore the metadata-only shard clamp in the baseline, rebuild B, then rerun qualification
P/B16 ABBA before any candidate timing.

Diagnostic evidence: evidence/smoke-B16-startup-failure.stderr,
evidence/smoke-P16-success.stderr, evidence/smoke-source53e6-success.stderr.
The successful smokes' stderr shows the serve summary (64 prompt tokens, 8 generated) and the
session observed their stdout DONE 8 64 ... length ... lines with exit 0; those lines are
transcribed in evidence/smoke-done-lines.txt because the stdout files were not retained. The B
smoke exited during startup before READY.
