# Qwen4Exp UD-Q4_K_XL

UD-Q4_K_XL is a mixed-quantization Qwen4Exp derivative, not a separate target architecture or setup family. Prepare it as `qwen4exp` using [MODELS](MODELS.md), with an explicit native pack, tokenizer and placement profile.

The historical inspected revision `38bb39ee97821de2c9009abb7e93950eec396e66` used Q4_K gate/up experts, with Q5_K in layer 2, and Q5_1 down experts, with Q8_0 in layers 2, 4, 30, 46 and 47. Dense projections and the output head included Q8_0; the PLE table was IQ4_NL. Its first shard contained metadata only, and a later shard boundary split one layer's gate/up and down roles. Preserve per-role source locations instead of assuming all tensors of a layer occupy one shard.

Inspect the actual files you have; the revision above does not describe every later dynamic quantization. `tools/iq_pack.py --compat-bf16` supports conversion of the required small dense projections with a conversion record. Keep source tensor precision and generated pack precision distinct. Do not copy another model's pack or tokenizer.

A larger expert representation changes host storage, cache slots, transfer traffic and CPU work. Choose resident/mmap budgets, KV representation, context and split explicitly from measurements on the target machine. The old installer RAM thresholds and other-GPU speed figures are not a current recommendation.

The [quantization guide](QUANTS.md) gives the cleanup invariants; [AMD_HIP](AMD_HIP.md) provides the gfx906 build and [RESEARCH_RUNS](RESEARCH_RUNS.md) the integrated qualification contract. The original guide below retains exact historical shard sizes/hashes and numerical evidence.

## Historical record

The [original profile and measurements](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/UNSLOTH_Q4.md) remain pinned in Git history. Their installer menus, other-hardware recipes and numerical results describe that revision, not the current gfx906 deployment.
