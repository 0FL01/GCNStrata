# OrcaRouter Q4_K_S tensor roles

The historical Qwen4Exp Q4_K_S profile has Q4_K gate/up experts and mixed Q5_0/Q5_1 down experts, including roles split across GGUF shards. Its mapped PLE table is Q5_0. These are independent consumers; a loader must follow each role's actual shard and format.

`tools/iq_pack.py --compat-bf16` prepares the supported small projections separately while native expert and PLE bytes stay in their original GGUFs. It records conversions rather than pretending that dequantization restores original precision. Keep this target's tokenizer and the exact generated pack with its source metadata.

For gfx906, build through [AMD_HIP](AMD_HIP.md). `STRATA_ORCA_Q4KS_MMQ=ON` compiles the Q5_0 MMQ instance needed by profiles that use it; runtime selection and numerical qualification remain separate. Use `STRATA_BUILD_TESTS=ON` when building the relevant parity programs.

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_ORCA_Q4KS_MMQ=ON \
  -DSTRATA_BUILD_TESTS=ON
cmake --build build-gfx906 --target strata native_expert_parity ple_q5_parity --parallel 2
```

Inspect the test program's current CLI and supply the actual retained model's complete shard set. Validate Q5_0/Q5_1 mixed expert pairs and PLE separately, then the integrated target, drafter, context and placement. Historical unsupported-pair statements and other-hardware performance in the original guide are not current source admission results.

Use [MODELS](MODELS.md) to prepare an explicit configuration. `--native` and `--ple-gguf` must identify the intended source roles; do not copy another model's dense pack or treat its expert-cache counts as portable.

## Historical record

The [original profile and measurements](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/ORCA_Q4_K_S.md) remain pinned in Git history. Their installer menus, other-hardware recipes and numerical results describe that revision, not the current gfx906 deployment.
