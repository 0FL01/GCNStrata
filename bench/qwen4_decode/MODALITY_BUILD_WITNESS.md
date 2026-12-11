# Offline classification of an immutable-host modality build

Use `modality_build_witness.py` on a frozen serial-repack control and its
immutable-host successor, built using the same build inputs and toolchain.
It does not run either executable. A pass establishes a **static build
classification**, not arithmetic equivalence, observed residency, selection,
performance, or runtime qualification.

## Inputs and result

Supply the two build roots and a pre-pinned JSON plan. The exact schema is:

```json
{
  "schema": "qwen4.modality-build-pair.v1",
  "baseline": {
    "source_commit": "<full baseline commit>",
    "elf": "strata",
    "elf_sha256": "<64 hex digits>",
    "inventory": "objects.sha256",
    "inventory_sha256": "<64 hex digits>"
  },
  "candidate": {
    "source_commit": "<full candidate commit>",
    "elf": "strata",
    "elf_sha256": "<64 hex digits>",
    "inventory": "objects.sha256",
    "inventory_sha256": "<64 hex digits>"
  },
  "expected_changed_objects": [
    "CMakeFiles/strata.dir/src/program/generate.cpp.o",
    "CMakeFiles/strata_engine.dir/src/core/conversation_memory.cpp.o"
  ]
}
```

List the **same complete object scope** in both inventories, with paths
relative to their build roots. Supported formats are ordinary `sha256sum`
text or a JSON `path -> SHA-256` object. Source commits, the pin for each ELF,
and the expected delta should come from independently frozen build evidence
and a source/dependency review; the tool cannot authenticate a self-issued
plan or prove which compiler ran. Keep the build trees immutable during the
check and verify archive/source/toolchain provenance separately.

```sh
python3 -B bench/qwen4_decode/modality_build_witness.py \
  --plan pair.json --plan-sha256 "$PAIR_SHA256" \
  --baseline-root baseline --candidate-root build --rehash-objects
```

`--rehash-objects` checks every inventoried file, not just the two inventory
manifests. When only manifest and ELF copies remain, the option can be omitted;
the receipt then explicitly records that zero object files were rehashed.
Object additions/removals, a broader or narrower delta, mismatched registered
HIP images, and unexpected host markers each prevent a pass. Exit 0 means the
static classification passed, 1 means a valid but mismatched pair, and 2 means
missing, unsupported, or invalid evidence. Standard output is a JSON receipt.

The reader checks actual executable hashes, mapped ELF sections, uncompressed
clang gfx906 bundle contents, and the ordered HIP registration offsets after
normalizing executable addresses. It compares all `.hip_fatbin` bytes by size
and digest, not only kernel names or architecture strings. It also compares
ordered dynamic `NEEDED`/`RPATH`/`RUNPATH` strings, not the contents of external
libraries. The scope is the supported x86-64 HIP ELF layout; unfamiliar bundle
compression, registration, or architecture fails closed.

## R16 v2 replay (2026-12-11)

[Compact receipt](receipts/20261211-r16-modality-build-witness.json): the recovered
`ec76ae28` source is the immutable-host candidate, and `b4c84521` is the matched
serial-repack control. Rehashed all 156 objects in each arm. Only `generate.cpp.o`
and `conversation_memory.cpp.o` differ; no additions/removals. An independent
`readelf` section extraction confirmed all 24,981,960 `.hip_fatbin` bytes are
identical. Both arms have 77 gfx906 objects and matching registration order
and linkage strings. Exact source archive/manifest byte maps were recomputed
from the two local Git commits for the retained packet paths.

Do not substitute the historical R15 c574 serial runtime or the e12 selected
release copy for the matched control: their `.hip_fatbin` bytes and counts
(75/72) differ from this pair. Their earlier GPU results do not carry across this
ELF comparison. The separately recovered R16 v2 host-memory probe receipt tests
strict namespace telemetry and hypothetical fit only; the tiny probe is not a
native HIP ELF and did not allocate the arena, load the model, or use GPUs. The
original private full local R16 build packet was not recovered. This is a new
paired build, not a reconstruction of its old ELF hashes.

The actual engine gates remain separate: startup memory and arena sealing,
immutable image/bank byte parity, own state and STOP, cache transitions, and
unchanged fixed32 vision. This witness supplies no timing or quality inheritance.
