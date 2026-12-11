# Actual-weight intermediate-neuron discriminator

`neuron_shard_probe.cu` is a bounded layer10 Qwen4 component experiment. It
loads original Q4_K gate/up and Q5_K down weights from GGUF and actual narrow
MoE captures. It never substitutes Phase or another requantized model bank.

The three arms are the native single owner, modulo whole-expert EP4, and
128-of-512 intermediate neurons on each of four GPUs. The neuron arm assigns
every selected expert to all ranks; each rank computes GU, SiLU and Q8_1 on
its 128 rows, then a down partial. It combines the eight local expert partials
in route-slot order and performs one fixed-tree FP32 output reduction. The
shared output is added once. The local down FP32 product/addition order and
the rank-tree summation differ from the original owner. This defines a new
numerical target; it does not claim model-quality qualification.

## Weight representation and oracle

Gate/up rows retain the complete original 2048-element Q4_K rows. A rank's
128-element down slice can cut an original Q5_K block in half. `Down128`
retains the original half scales and all selected integer symbols in 96 bytes:
four unpacked six-bit scales/minima, 64 nibble bytes and 16 high-bit bytes.
There is no dequantize/requantize step. The host checks every packed symbol
against an independent original-block decoder before uploading the bank.

The probe checks original owner versus captured output bitwise; all native
GU, SiLU and Q8_1 slices bitwise; GPU down partials against a scalar oracle
reading the original unsliced 256-element blocks with actual Q8_1 hidden
activations; the fixed rank tree and single shared add bitwise; deterministic
repeats and A/B/A input restoration; and all device buffer guards and immutable
inputs/weights. The scalar and final original-target comparisons require
normalized L2 error below `2e-5` and maximum absolute error below
`2e-4 * max(1, max_abs(reference))`. Actual observed errors must be reported.

## Build and run

Configure the existing build with `STRATA_QWEN4_NEURON_SHARD_PROBE=ON`,
`STRATA_HIP_GFX906=ON`, `CMAKE_HIP_ARCHITECTURES=gfx906`, and
`STRATA_GEOMETRY=q4_lite`; build target `qwen4_neuron_shard_probe`.
The one-phase admission macro is defined only for this executable's exchange
object. Product exchange admission and dispatch stay unchanged.

The hardware owner invokes:

```sh
qwen4_neuron_shard_probe SHARDS_CSV ACTUAL_CAPTURES_CSV ABBA_CYCLES
```

Captures must be actual layer10 frames with top8, embedding2048,
intermediate512, all experts resident and an already gated shared output.
Each width comes from the capture header; T3/T8 are never created by repeating
a T2 frame. All three arms use capacity equal to actual width. Captures can
have a larger original allocated capacity; this is reported explicitly, and
the single-owner time then describes a width-specialized component baseline,
not the original product's exact launch grid. Set a clean dispatch environment: the executable rejects known
overrides that could bypass the GU-only phase or change the arithmetic oracle.

The existing `Qwen4EP4Exchange` provides an identical single reduction for
both distributed arms. JSONL includes actual routes/groups per rank, weight
and input hashes, all numerical gates and individual clean ABBA samples.
`full_one_output_reduce` measures quantize, dynamic plan, all local kernels,
transport and the single shared add. `local_compute` separately excludes the
transport; it is not subtracted from full time. Host time includes exchange
begin/finish and its witness checks; GPU events include actual stream waits.

Inputs and routing are already replicated on four ranks, and the shared
expert output is supplied by the actual capture. Upstream input replication,
shared-expert matrix products, router, attention, state, speculative verifier
and drafter are outside this component. These measurements cannot be summed
into a model t/s claim. Production integration requires the model's own
deterministic T1/Tn, accepted-prefix rollback, AgentOps quality and TTCR gates.
