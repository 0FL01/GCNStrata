# Head-sharded EP4 native adapter

This is a default-off, separate executable for the forty-layer numerical runtime
in `QWEN4_HEAD_EP4_FULL40.md`. It preserves the original target embedding and
head, original dense Q8 weights, GDN4/QSA2 mixers, whole-expert ownership and the
G16 verifier/G32 prompt expert profile. It does not select or replace production.
The frozen full40 functional source `a35dcd4` and its R14 receipt remain unchanged.

Build with `STRATA_QWEN4_HEAD_EP4_RUNTIME=ON` and
`STRATA_QWEN4_HEAD_EP4_NATIVE=ON`, using gfx906 and Qwen4 geometry. The target is
`qwen4_head_ep4_native`. Its CLI takes explicit `--native-pack`, repeated
`--native-gguf`, `--ple-shard`, `--max-context`, `--prefill-chunk`, `--spec`, and an
optional `--drafter`/`--drafter-target`. `--serve` is required. The arithmetic
controls used by the frozen functional packet are admitted explicitly; a
conflicting supplied value is rejected. Both trace build controls remain off in
the clean build. There is no new activation in the ordinary `strata` target.

## Decode and HTTP transport

The executable implements the existing `READY`, `GEN`, `T`, `PP`, `RESUME`,
`REUSED`, `DONE`, `STOP`, `QUIT`, `SAVE`, and `RESTORE` text protocol consumed by
`serve/server.py`. `INFO` declares the distinct numerical identity, all 10240
resident experts, four ranks, text-only scope and session format. It does not
advertise logit-bias support. The existing server performs tokenization and HTTP
accounting; no replacement HTTP implementation or special output accounting is
introduced.

Greedy requests are supported. Nonzero temperature, active penalties, images,
logit bias and shared-prefix pins are refused explicitly. Neutral sampler keys,
turn boundaries and absent control vectors do not change greedy target picks.
The current adapter retains only its live accepted prefix, and otherwise resets
and reads the prompt again. Historical conversation parking/checkpoints and
vision are not implemented or qualified by this prototype. These limits are
declared; it is not a promotion-ready replacement for the selected service.

Prompt G32 reads all but the final prompt token in chunks of at most 512. The
last prompt token begins a T1 G16 verifier window. Each later window contains a
pending anchor and up to seven DFlash2 proposals. Matching target picks are
accepted in order, followed by one verified bonus; EOS and the remaining output
budget bound what is emitted. The canonical input prefix is exactly the prior
anchor followed by every emitted token except the final pending anchor.

DFlash2 runs on rank3, borrows the unchanged target head, reads the original
embedding from its file, and receives only accepted device taps at layers
20/24/28/32/36. Its stream is joined before the runtime can overwrite those taps.
The existing `Dflash2Policy` prices complete verifier-plus-commit windows and
observes actual accepted proposals. `STRATA_DFLASH2_T=0` is adaptive; explicit
1..8 remains available within the admitted `--spec` capacity. A restore resets
proposal state and starts with T1; canonical target state is restored exactly.

The input reader may cancel an executing producer concurrently. Once the
complete window has passed its global verdict gate, canonical commit and
publication of that window's tokens form one bounded host section. STOP cannot
split that section. An interrupted pending producer is aborted to the last
accepted all-layer state before DONE. Counters report emitted tokens, proposals
actually offered, accepted emitted proposals and prompt tokens actually read;
prefill and decode wall clocks include the required handoffs and cancellation
closure. `STATE` and `RESET` are additional diagnostic commands for qualification.

## Session ownership and restore

The adapter uses the existing **SessionFile v1** framing, durability, checksums,
RAM/disk admission and numeric KV format IDs (`kKvInt8 == 1`). The historical
native gfx906 session backend label remains `cuda`. A separate config/layout
identity is `qwen4-head-ep4-rank-major-gdn4-qsa2-session-v1`, combined with the
full40 numerical target, resolved RoPE, capacity and existing sampled model-file
fingerprint. The sampled fingerprint is not a full-file cryptographic proof;
hardware qualification separately pins actual complete input hashes.

The session image concatenates all four ranks' thirty canonical GDN states and
PLE histories in rank/layer order. It contains twenty local QSA owners, rank1
then rank2 in layer order: INT8 K/V, four FP16 scales per cell, the complete valid
indexer pooled prefix including its spare, tail/dead state and block frontier.
Only valid logical cells are stored. Identity page tables and fresh transaction
generations are rebuilt; old tickets, pending transactions and unused capacity
bytes are never restored. SAVE streams the owned KV parts through the existing
16 MiB writer buffer rather than making a second full host KV copy.

RESTORE checks file identity/checksum, exact ownership/dimensions/counts, token
IDs, all canonical floating values, scale values and the indexer frontier before
any device write. Its existing bounded parser admits enough host memory first.
Only then does a drained reset create fresh generations and transfer all owners.
Every rank's committed frontier is checked before publishing the restored token
list. A device transfer failure is fatal and poisons the runtime; partial device
state is never presented as a reusable session. Invalid files leave the live
prefix untouched. `SESSION` progress and `SWAIT` allowances retain the existing
server's session protocol and bounded timing semantics.

## Qualification boundary

The CPU policy fixture exercises every T1..T8 rejection frontier, output cap,
EOS position and the consumed/emitted prefix relation. The host session fixture
checks the new ownership layout, invalid identity/value/extent refusals, and a
twenty-owner round trip through the unchanged file format. These are host tests.

Fresh hardware gates must still compare T1 versus adaptive exact outputs and
all-layer state, test actual native STOP/recovery, SAVE/RESTORE and corrupt-file
refusal with an existing live prefix, and verify actual 350K fill. Real AgentOps
quality, TTCR and decode/prefill speed remain separate requirements. The initial
full40 functional path has no demonstrated speed advantage; broad qualification
of that unchanged slow path is not authorized by the functional pass alone.

## Initial CPU checkpoint

Source `32b4f3a` built coherently from the frozen full40 `a35dcd4` dependency
cache with both trace controls off. The native executable linked successfully;
the existing EP4 component library remained byte-identical. Only the runtime
object changed and the native loop object was added. The final source passed
1516 policy/parser cases and a 67,128,548-byte, twenty-QSA-owner session round
trip with ten invalid-image refusals, compiled with `-Wall -Wextra -Werror`.
Independent reviews found no blocker in the native STOP/commit/tap/counter
contract or the session ownership/import contract. The exact source, executable,
build, CPU fixtures and reviews are pinned in
`bench/qwen4_decode/receipts/20261210-head-ep4-native-cpu.json`. This remains a
CPU and source checkpoint; no native/HTTP hardware qualification is implied.
