# Bounded full40 collective fusion

This prototype changes transport node count, not arithmetic or model ownership.
It is default off. `STRATA_Q4_FULL_COLLECTIVE_FUSED=1` requires the existing
`STRATA_Q4_FULL_OWNED=1`, `STRATA_Q4_RANK_OWNED=1` and strict four-gfx906 contract.
The flag accepts only0 or1; unsupported combinations are refused.

The retained path has separate payload, ready signal, wait and cached-copy
kernels for each allgather. The candidate uses one256-thread CTA for payload
and publication, then one256-thread CTA for wait and cached copy. It covers
230 column gathers (160 HC,30 GDN output,40 MoE output),30 GDN whole-Q8 gathers
and80 routed/shared whole-Q8 gathers:340 exchanges per window. That removes
680 kernel nodes per rank. The10 canonical QSA broadcasts and initial/post-PLE
residual broadcasts retain the old path. Payload bytes do not decrease.

## Bounds and ordering

Column layouts are T1..T8 with full widths256 or2048, owned in complete quarters.
Whole-Q8 GDN keeps the paired-head block permutation. Routed/shared Q8_1 keeps
four complete blocks per rank in each16-block row. A producer reads at most
16KiB of its own shard; a receiver copies at most64KiB to cached local memory.
All four peer destinations and ready slots must be present. The existing
unique per-layer/per-half inboxes and epoch slots remain allocated for the
whole window, so a fast rank cannot overwrite a lagging previous consumer.

Every producer thread writes its assigned words through volatile peer pointers,
executes its own system fence, then reaches a CTA barrier. Only after every
writer has crossed that barrier does thread0 publish the epoch and execute a
second system fence. A thread0-only fence would not close the other writers.

On the receive side, thread0 performs the existing bounded epoch/cancel/error
poll. A shared verdict and CTA barrier release the other threads. Each consumer
then executes a system fence before loading the uncached inbox and writing the
ordinary cached output. Failed waits leave output untouched. Cancellation that
arrives during an already released copy may leave transient bytes. The inherited
world finish checks the error word but does not independently check the cancel
word, so a cancellation after the final successful wait has no rejection proof
from this transport change. A future lifecycle qualification requires an
explicit late-cancel finish/commit guard and its own hardware evidence. The5s
timeout and gfx906 clock conversion are unchanged.

AMD's HIP language reference describes system-scope fence visibility and
CTA-barrier synchronization. The build SDK's `amd_device_functions.h` implements
`__threadfence_system` with `__builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "")`.
The old historical HIP no-op-fence documentation is not the selected SDK.
The actual four-GPU oracle remains necessary to establish the combined path.
[AMD HIP fence and synchronization reference](https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.2/how-to/hip_cpp_language_extensions.html#memory-fence-instructions)

## Component and full-runtime gates

`qwen4_decode_rank_collective_probe` uses all four GPUs and exactly the same
uncached peer inboxes, coherent mapped control and device kernels. Its CPU
oracle independently describes the original maps. It exercises all five
transport shapes acrossT1..T8, eager execution and retained graph A→B→A input
reuse with monotonic epochs. Two distinct phases and a bounded rank3 delay
exercise a faster next-phase producer while another consumer is delayed.
It checks every output/inbox/source word, inactive tails and guards. Preset
cancel, existing error, future epoch, stale timeout, cancellation while waiting
and reset have separate cases. Component output makes no inference or TG claim.

Source review and component PASS are prerequisites for full40 same-ELF OFF/ON
T1/state and T4 timing. Exact target IDs, accepted/offered work, full recurrent
state, STOP/reset and capacity gates remain unchanged. The full40 control was
slower at T1; fewer nodes do not establish an E2E speed gain. Clean timing must
decide whether one-CTA transport loses too much throughput or reduces enough
per-phase launch/synchronization cost.
