# W4A4 phase profile — R12 early hardware gates

`qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3` passed the own-target short gate and the full 64K prefill cost bound. This is an explicit new arithmetic target: G16 decode and G32 prefill over the same midpoint W4 expert bank. Full state/rollback, 350K capacity and live AgentOps quality remain required.

Runtime source `96d59d2632657e5e281116c37a8bf837dcfd568c`, ELF `53630831c0956da2bd10ab4e78a7d90582b2782001199be71ccb6a9f3e7b7707`, tools `84a2e92ad43966b8a8975b8a0d53e591fee18a32`. The [early receipt](receipts/w4a4-phase-r12-early.json) binds all 34 raw evidence files, immutable job/plan hashes and the source/build/device proofs.

## What changed

The immutable `STRATA_Q4_W4A4=g16-g32pp` control gives the phase choice a separate math identity. All four verifier selectors default to G16. The four prompt selectors explicitly name the Prefill consumer, using G32 for every prompt row; the measured bulk4 entry is chosen at 16 or more rows. The scratch allocation retains the larger G16 upper bound. The W4 bank, whole expert ownership, original head and extra 2.625 GiB payload are unchanged.

The coherent rebuild changed three CPU translation units and reused 148 unchanged objects. The G16 device text/descriptors/metadata match the measured 047 component. The complete per32 object matches the measured 079a114 bulk runtime; its code object occurs exactly once in the new ELF. No new kernel or unmeasured dispatch was introduced.

## Own-target short gate 045

Default-off T1, phase T1 and phase speculative arms consumed the same actual 2046-token input and each generated 64 tokens. The two phase arms matched exactly in tokens and all 30 GDN states across four owners, totaling 65863680 recurrent/convolution bytes. Both new-profile arms witnessed 10240 resident experts, 6144 transformed banks and full 22968008704-byte bank readback under the new phase identity.

The job completed with exit 0, no worker cleanup error and KFD empty. This short check does not claim forced rollback, STOP/reset coverage, capacity or task quality.

## Complete 64K cost gate 046

Each arm ran one 256-token warmup followed by two fresh 65536-token prompts with 32 generated tokens, using separate fresh processes. Selected e12 prefill took 21635.7 and 21664.7 ms; the phase target took 22318.0 and 22272.0 ms. Pooled costs were 43300.4 and 44590.0 ms, ratio 1.0297826348, within the predeclared 1.05 bound.

This reduces the previously measured G16 profile's +8.10% prefill penalty to +2.98%, while remaining a small regression against selected production. The goal is a complete faster workload, so accepted live TTCR/decode and maintained capacity still decide promotion. Neither this cost pass nor G16's earlier 8/8 live quality pass qualifies the phase profile's tasks.

## Continuation

The successful 045/046 packets remain immutable. A new full-gate driver separates their closed prerequisite campaign from the next execution lease, so a campaign transition does not require repeating these GPU measurements. The next candidate must execute its own full state/rollback, actual 350K and the unchanged AgentOps tasks before deployment.
