# Independent eight-row MTP prefill prototype

Status: default off; CPU grouping/observer probes passed. No device parity or
performance gain is established by this receipt.

Enable only the candidate arm with `STRATA_QWEN4_MTP_PREFILL8=1`. The control leaves
the variable absent or sets it to `0`. Any other value is rejected. The opt-in is
restricted to Qwen4-35B (`q4_lite`, 40 layers, hidden 2048, HC4/rank256, 16 query
heads / 2 KV heads, head dimension 256), gfx906 wave64, and decode `max_t=4`.
It requires the exact native-MMVQ layout and refuses the separately ordered
`STRATA_GR_V3` / `STRATA_GR_SPLIT` HC experiments. It does not activate E-9 or MMQ.

## Mechanism and arithmetic scope

The current E-4 path already uploads all input records once, then queues one graph
and four device copies per group, with one final synchronization. This experiment
combines two adjacent complete four-row groups into one eight-row group. The front
of MTP stops after KV append: embedding, FC projections, HC read, K/V projections,
normalization, RoPE, and quantized KV append. No attention, expert MLP, head, draft
selection, or decode chain is added to that prompt path.

The existing native-MMVQ contract is independent per activation column. Its
wave64 kernels retain the lane-to-block mapping, K accumulation order and xor
reduction tree at T4 and T8. The non-wave exact layout has the same guarantee;
its alternative upstream layout is not admitted. FC-hidden already executes in
eight-column pieces across HC streams, so changing four prompt rows to eight
only changes the count of identical FC-hidden calls from two to four. The BF16
`fused_gr_read_multi` contract supports up to eight independent token outputs.
RMSNorm, RoPE and KV append preserve per-row positions and layouts.

These are source-level reasons to expect parity, not a substitute for the device
gate. The existing HIP parity tools and exact full-trajectory/owner-state replay
remain required. In particular T8 can change registers, LDS, occupancy, and the
HC implementation chosen within its bitwise contract; it can also be slower.

## Skip frontier and tail preservation

Changing only the loop stride to eight is incorrect for the experiment's exact
state scope. For example, with `cell0=0, first_needed=4`, the old loop skips cells
0–3; the naive eight-row loop would write them. Although those rows are older than
the attention window, that changes the state observer and weakens the oracle.

`mtp_prefill_group` applies the original four-row group's skip decision first.
Skipped groups advance by the original width. Once a needed group is reached,
eight is selected only when at least eight rows remain; otherwise the original
four-row or 1–3-row group is retained. The exact ordered set of written KV cells
and every short tail group therefore remain unchanged, including an unaligned
`cell0`. A one-row tail keeps the existing norm/RoPE specialization.

The same helper serves the queued E-4 and explicit per-group-sync branches.
With the flag off, it produces the original group partition for every supported
decode capacity 1–8.

The CPU test exercised 104,072 combinations: exhaustive short lengths, all
four-/eight-row boundary alignments, realistic chunk sizes, and lengths through
349,000. It checks ordered written-cell equality, exact OFF partitions and short
tail groups; its naive-eight negative control changes four cells and is rejected.

```bash
cmake --build BUILD --target mtp_prefill_group_test
BUILD/mtp_prefill_group_test
```

The test can also compile directly with C++17 and `-Iinclude`; it has no GPU or
model dependency.

## Resource and policy audit

`max_t_`, `chain_rows_`, `max_drafts_`, draft/round/step loop bounds, head-logit
allocation, and KV-ring sizing retain the original decode policy. The new
`prefill_group_` capacity is separate. All arena allocations previously based on
T now use `max(max_t_, prefill_group_)`, so Rin/R, embedding and FC intermediates,
HC scratch, projections, identity rows and other T-sized scratch have eight rows.
This also gives unused decode-only arena slices additional capacity; they retain
their original execution sizes. The load log records actual arena bytes.

The step/position tape uses `max(2*chain_rows_, prefill_group_)`. For the target
policy it remains eight rows. Mapped token input grows to eight rows; mapped draft
outputs and probability tape stay sized by `chain_rows_`. The existing Q8_1 scratch
already accommodates eight rows at `n_head*head_dim`, which covers every front
projection's input. `fused_gr_read_multi` accepts T8 and its `xn_` scratch scales
with the enlarged arena. Both prefill graph arrays already have nine slots.

Prepare/reserve captures T1–T4 and T8, and sizes the input-record allocation for
the independent prefill capacity. T5–T7 graphs are neither needed nor selected.
Capture admission rejects a group outside the allocated prefill capacity. Full
decode head logits still allocate `max_t_` rows because prompt prefill never calls
the head. The existing caller's stream/lifetime contract and final synchronization
remain unchanged.

## Additional exact drafter-KV gate

The frozen general `qualify.py` records legacy `STATE_HASH mtp` observations but
does not treat their inactive ranges as committed state. This prefill-only change
has a stronger requirement: because the written-cell set is preserved, its entire
legacy MTP hash range must match as well. Run the separate comparator after state
qualification:

```bash
python3 bench/qwen4_mtp_prefill_compare.py \
  STATE_RUN/off/requests.private.jsonl \
  STATE_RUN/on/requests.private.jsonl \
  --out STATE_RUN/mtp-kv-exact.json
```

The tool requires four owner frames and exactly one nonempty MTP owner. For every
normal request it checks input/output identity, trajectory counters, committed
length and all owners' MTP observations. A decode STOP compares MTP only when the
frontier matches; an asynchronous mismatch and prefill STOP are explicitly listed
as skipped. The exact reset/continuation requests after STOP remain mandatory
normal comparisons. Long cold coverage defaults to at least 32768 tokens;
`--min-cold` can raise it for the final 64K qualification.

Comparator CPU probes passed for a matching observation, rejected a changed
drafter KV hash, and rejected an empty/missing drafter owner. The produced receipt
binds both private request files plus their source/ELF/config/resolved-arm receipts.
Neither helper asserts first-logit identity or complete physical-state equality.
Device execution, all-owner committed state, actual MTP accept/reject, lifecycle,
and clean cold/append performance must be recorded before promotion.
