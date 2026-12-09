# Qwen4 narrow grouped K-quant weight reuse

This is an explicit component experiment. It does not change an environment
default or the engine's expert dispatch. Hardware parity and performance are
pending; the campaign owner alone runs GPU jobs.

## Owned device gate

`run_kquant_component.py` is the host gate for the compiled component. Its
immutable manifest pins the probe/source/link receipt, all actual captures,
configuration and the resolved host loader providers. It imports the pinned
EP runner's installed-lease and fresh full-target-hash checks. An inherited
FD8/FD9 lease and current selected binding are required; the gate performs no
service control and acquires no replacement lease.

The caller selects one physical GPU through `--device`; the native probe sees
only logical device0. Output contains the exact environment/provider closure,
actual fixture selection, full native stdout/stderr and coverage-checked ABBA
records. Timeout or interruption only terminates the retained direct child's
new process group, followed by a bounded KFD drain. Current admission requires
global KFD empty before/after the component; concurrent device partitions need
an explicit allocator proof and must not silently weaken that contract.

This remains component evidence. Decisive engine TG, AgentOps, TTCR and capacity
claims require separate current-target execution and qualification.

## Measured reason for the experiment

The clean-path SDK trace `selected-final-r1/007-df-fixed8-sh0-sdk` contains 35
steady T8 windows. Its native Q4_K/Q5_K gate/up and Q5_K/Q6_K down kernels total
13.5344 ms/window. IQ4_XS gate/up adds 0.8485 ms/window. The generic K-quant paths
repeat weight loading and integer decoding for each routed token. They do not
use the retained `S27` grouped load/apply path.

Actual decode captures cover T1/T2/T4/T8, eight layers and four windows per
layer/width: 128 frames, all with one verifier group. Counting distinct expert
weight parts per four-entry chunk gives ideal weight-work reuse of 1.000,
1.237, 1.522 and 1.772 respectively. These ratios exclude activation work,
occupancy and all other operations. They are a motivation, not speedup claims.

The actual GGUF header has IQ4_XS/Q5_K at captured layers 0/3,
Q4_K/Q5_K at 10/15/20/23, and Q5_K/Q6_K at 32/39. This first API admits the
latter two pairs. Using the per-type average gives an estimated 12.04 ms/window of
coverage within the trace's 14.38 ms routed budget. This estimate is not a
per-layer measurement; down on the IQ4_XS layers remains unchanged.

Private CPU evidence is under
`/home/opencode/ai/qwen4-decode-general-private-20261209/`:
`kquant-route-recon.private.json` and `kquant-native-inventory.private.json`.

## Exact mechanism

`native_qwen4_kquant_grouped` retains the canonical GGUF blobs, grouped plan,
scratch layout and original `ent_dst` top-k slots. There is no repacked bank,
extra allocation, new reduction order or communication. Each native weight
part is loaded once for up to four entries in the same expert group.

The implementation uses the existing S27 Q4_K/Q5_K load/apply functions and adds
Q6_K. Q6_K keeps the original offsets, signed-byte reconstruction, DP4A integer
chain, scale order and FP32 expression. Logical 32-lane K iteration and XOR
reduction stay unchanged. The six candidates are 1/2/4 rows per logical warp,
with global or LDS activation reads. GU and down choices are separate API
fields so a later measured winner can mix them. SwiGLU and Q8_1 quantization
remain the existing two kernels. Transposed reductions and fused SwiGLU are
not enabled by this API.

The admission is gfx906, width 2048 / FF 512, GU Q4_K or Q5_K, down Q5_K or Q6_K,
one through 64 entries and groups, exact native layout, no scaled tail. Phase 0
runs the complete chain, phase 1 GU/SwiGLU/quantization, and phase 2 down only.
The caller must supply the same valid dynamic grouped plan as the old API.

## Executable gate

Build excluded target `qwen4_decode_kquant_reuse_probe`, then run under the
campaign's normal GPU lease:

```text
qwen4_decode_kquant_reuse_probe trunk40.gguf 0 20 capture.bin [capture.bin ...]
```

The driver loads actual native expert tensors and validates every plan entry,
expert pointer, token index and original route slot. Its original native
baseline must first match the captured verifier's combined output exactly.
Each candidate must then match every byte of gate/up/SwiGLU/Q8_1 scratch,
per-expert contributions and canonical combine. Four captured replays after
poisoning the output reject capture-time/stale-output accidents. Allocation
guards and input/weight readback are checked outside timing. Multiple captures
exercise changing T and routes; unsupported IQ4_XS pairs are explicitly reported.

Every phase reports event-timed ABBA samples from captured graphs. Phase 0 also
contains the original activation quantization, resident plan and combine;
phase 1 and phase 2 isolate the two kernel families. Parity and guards are checked
again after timings. These are component timings with warmed resident weights,
not end-to-end TG or a proof of a verifier speedup. The next gates are actual
engine emitted-token/state parity and clean AgentOps timing if a candidate wins.

CPU validation uses the exact compiler/SDK overlay retained by this campaign.
Compiling/linking is allowed without a GPU; neither this document nor the
executable authorizes an independent GPU run or production mutation.
