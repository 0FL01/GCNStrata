# Qwen4Exp UD-Q6_K_XL

UD-Q6_K_XL is a mixed-quantization Qwen4Exp derivative. Use the `qwen4exp` preparation family and an explicit native pack/tokenizer; [MODELS](MODELS.md) describes the interface.

The inspected historical revision `38bb39ee97821de2c9009abb7e93950eec396e66` had Q6_K gate/up experts in 47 layers, Q8_0 gate/up in layer 2, and Q8_0 down experts throughout. Its first shard contained metadata; another held the output head, and a separate shard held the Q8_0 PLE table. Dense tensors also included F32/BF16 roles. These consumers require more than a generic “6-bit” path.

A Q6_K block holds 256 elements in 210 bytes. The historical Q8_0 PLE row was five 32-element blocks at 34 bytes each, totaling 170 bytes per row. Preserve actual format/row metadata and the original source shards. Converting that table to another format changes its precision and is a distinct model/profile experiment.

Build native experts and the needed K-quant implementations through [AMD_HIP](AMD_HIP.md). An optional MMQ route must be admitted by the actual source and recorded runtime controls; compiling it does not prove execution. Test mixed expert pairs, CPU/GPU consumers, PLE reads and integrated generation/restore with the chosen target and drafter.

Explicitly measure RAM, VRAM and residency for the selected context and topology. Historical installer budget formulas and other-GPU measurements are not current gfx906 defaults. The original guide retains exact shard identities and previous numerical work; [QUANTS](QUANTS.md) states the current retention policy.

## Historical record

The [original profile and measurements](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/UNSLOTH_Q6.md) remain pinned in Git history. Their installer menus, other-hardware recipes and numerical results describe that revision, not the current gfx906 deployment.
