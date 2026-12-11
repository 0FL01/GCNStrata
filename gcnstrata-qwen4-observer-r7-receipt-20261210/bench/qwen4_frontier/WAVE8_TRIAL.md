# Bound actual-input wave8 discriminator

`wave8_trial.py` runs a bounded Q4_K GU experiment using retained model bytes,
activations and route IDs. It requires both `qwen4_mmq_wave8_probe` and
`qwen4_mmq_bucket_probe` to contain the
[device integrity extension](MMQ_GUARDS.md). It does not build code, acquire a
GPU lease, operate the service or qualify production. The caller owns those
steps and native state/E2E qualification under the operational contract.

## Explicit identities

The private seed identifies the actual layer-8 Q4_K/Q5_K offset manifest and
the complete 2560-token capture by SHA-256. The capture has hidden 2048,
top-8 routing and 256 resident experts. The three native tensor ranges are
150994944 bytes of gate, 150994944 bytes of up and 184549376 bytes of down.
Binding hashes those exact ranges, records model size/mtime, validates the
capture extent, finite FP32 activations and expert IDs, and records separate
activation and routing hashes. It does not hash unrelated model tensors.

Both build references must supply an actual 40-character source commit and
SHA-pinned absolute paths to the ELF, source manifest and compiled resource
report. The source manifest has `source_commit` and a `files` mapping from
relative source paths to SHA-256. It must match the seed's qualified source
hashes. The ELF must exist, have ELF magic and be executable. The resource
report must identify that ELF using `binary_sha256` or `elf_sha256` and contain
a nonempty `kernels` list. Both controls must use the same source commit.

Wave8 additionally requires the generated shadow-header manifest. Its complete
`source_sha256` and `generated_sha256` dictionaries must match the pinned
original prototype. Exactly one compiled resource entry must identify
`q4k_j64_wave8`, wave64 and 512 threads.

The first, unguarded compile produced code object
`9163968bbe9c4855b45dbe5462a9734ed3b3b205679f8ab3e161363d33acab6a`.
The guarded rebuild must retain this object identity. If non-code metadata
changes the hash, the build reference must also supply a SHA-pinned
`body_equivalence` receipt with matching old/new object hashes, the exact
kernel `symbol`, `instruction_bytes_equal=true`, and equal actual
`old_instruction_bytes_sha256` and `new_instruction_bytes_sha256`. Matching
resource counts alone do not establish device-body equality.

The seed, build references, final packet and driver itself are SHA-bound.
The private reference template contains null fields until the actual rebuilt
source/ELF evidence is available. It cannot pass `bind` as supplied. No
identity is inferred from an expected build name or a previous ELF.

## The bounded matrix

Fourteen processes cover one retained actual capture:

- Actual prefixes of 1, 33 and 257 tokens use full order and GU J64 to exercise
  partial expert/row groups, with three clean samples each.
- The complete capture with GU J16 and the wave8 flag enabled is a negative
  dispatch control. Applied wave8 groups must be zero.
- Full-order bucket controls bracket the primary comparisons, with six
  samples each. They use the same actual routing and integrity contract.
- Full-order stock/W8/W8/stock and ID-order stock/W8/W8/stock each use the
  same wave8 ELF and six samples per process. The candidate flag is the only
  change inside each A/B/B/A sequence.

The actual routing has 230 active experts. ID order selects fourteen J64
groups and one J48 group. Full order selects six J64 groups and nine smaller
groups. The driver derives all launch counts, selected-J histograms and
rectangular/useful CTA counts from the actual IDs, then requires the probe's
actual dispatch counters to match. It does not accept a requested flag as
evidence that the new kernel ran. There is no combined bucket+wave8 backend
in this experiment.

## Numerical and memory gates

Every process must report `poisoned_replay_gu_down_v1` and
`device_canary_inputs_v1`, a valid gathered reference, zero full-word
differences/nonfinite/poison counts, and the complete expected GU/down extent.
The final timed down output is compared in full. GU and down are both compared
in full in a fresh poisoned replay. Timed GU is not separately copied.

Both the immediate post-timing check and the replay check must cover all
thirteen guarded allocations, 1664 outer canary words, 36864 original Q8
read-guard bytes and every original input byte. Inputs are resident weights,
FP32 activations, slot permutation, source rows, live bounds and initialized
identity entries. Exact byte comparison is the acceptance test; FNV-1a
digests describe the device readback. A missing coverage field, bad digest,
input mutation, guard change or unexpected dispatch stops further arms.

GPU event samples cover the existing MoE component chain. Poisoning, readback,
hashing and host validation remain outside the event brackets. Three warmups
are excluded. Every retained sample must be finite and positive, and the
reported `chain_ms` must equal the C++ upper-middle sample after sorting.
Process wall time is recorded only as a diagnostic. No interval sum is
reported as wall time and no model PP gain is inferred from this component.

The driver rejects profiling, tracing, capture, debug/log and serialization
environment variables, including when set to zero. It uses one explicit
`HIP_VISIBLE_DEVICES` owner and rejects nested ROCR/CUDA visibility masks.
It strips inherited Strata controls and supplies the complete intended
benchmark controls. Build/fixture identities are rechecked before and after
the matrix; the selected ELF is also rechecked before every process.

## Execution contract

The caller fills the private build-reference file after the guarded compile
and static body/resource check. Run the following in the caller's working HIP
execution environment, with all pinned absolute paths mounted unchanged:

```sh
python3 wave8_trial.py bind \
  --seed seed.private.json --seed-sha256 ACTUAL_SEED_SHA256 \
  --refs build-refs.actual.private.json --refs-sha256 ACTUAL_REFS_SHA256 \
  --output packet.actual.private.json

python3 wave8_trial.py verify \
  --packet packet.actual.private.json --packet-sha256 ACTUAL_PACKET_SHA256

python3 wave8_trial.py run \
  --packet packet.actual.private.json --packet-sha256 ACTUAL_PACKET_SHA256 \
  --output NEW_RESULT_DIRECTORY
```

`bind` and `verify` only read files and execute CPU validation. `run` invokes
only the two explicitly pinned probes. The packet hash is emitted by `bind`.
The output directory must be new. Raw JSONL, stderr, argv, exit status and
resolved benchmark environment are retained per process. The final summary
contains separate full/ID comparisons and bracketed bucket context. A failed
process, oracle or postflight identity check prevents a PASS result.

CPU tests use synthetic parser fixtures and mocked process execution; they
cannot establish device correctness or performance. Setting
`QWEN4_WAVE8_ROUTE_FILE` to the private retained 80-KiB routing tail additionally
checks the exact actual dispatch witness. Test fixtures and executables are
removed automatically. The private packet retains raw CPU logs and actual
routing evidence without adding private model paths or data to the repository.
