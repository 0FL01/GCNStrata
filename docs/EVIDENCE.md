# Evidence and archived source

The active tree contains current implementation, meaningful tests and compact execution context. Historical code, journals, benchmark artifacts and unfinished work are preserved through immutable Git objects and archive refs. They are evidence, not current deployment instructions.

## Reset base and metadata catalogs

The 2026-12-11 reset base is [`dbecb5fc255a3366f764f116ef84050ea7556628`](https://github.com/0FL01/GCNStrata/tree/dbecb5fc255a3366f764f116ef84050ea7556628), also tagged `archive/reset-20261211/base`. History was not rewritten.

Two small compressed catalogs use the same existing `tools/restore_evidence.py`:
- [`evidence_archive.json.gz`](../tools/evidence_archive.json.gz): prior archive, base `3741f9681180e6f0061455b13ca86671a48146e5`; units A01–A04 cover older artifacts, raw bundles and launch/container recipes.
- [`evidence_reset_20261211.json.gz`](../tools/evidence_reset_20261211.json.gz): reset base `dbecb5fc`; A05 covers retired benchmark artifacts/source, A06 historical documentation and pre-reset instructions, A07 other retired source/data.

Each entry records original path, Git blob, SHA-256, byte count, executable mode and unit. Catalogs contain metadata, not copies of archived files. The reset catalog includes the old 4042-line goal and full ledger; they are not required reading for a new agent.

## Restore an exact historical file

```sh
python3 tools/restore_evidence.py \
  --catalog tools/evidence_reset_20261211.json.gz --list --unit A05

python3 tools/restore_evidence.py \
  --catalog tools/evidence_reset_20261211.json.gz \
  bench/qwen4_decode/receipts/20261211-production-warm-agentops-baseline.json \
  --output /absolute/path/isolated-evidence
```

Omit `--catalog` for the older archive. The tool verifies base/path/blob, mode, size and SHA-256, rejects path escapes and differing existing files, and does not execute recovered scripts or change deployment. A shallow clone must fetch the catalog's immutable base first. Preserve those commits before any future history rewrite.

Original manifests and raw receipt hashes retain their original meaning. Use the pinned source/ELF/profile for reproduction; current main is not assumed to be the historical experiment.

## Unfinished implementations and unique work

Before worktree deletion, all 25 original local branch tips were tagged and published under `archive/reset-20261211/<original-branch>`. Useful dirty code received explicit preservation commits:
- HC W8A8: [`071502fbb3c9c521297ca4ad5138c35ca5d38803`](https://github.com/0FL01/GCNStrata/commit/071502fbb3c9c521297ca4ad5138c35ca5d38803), tag `archive/reset-20261211/feat/qwen4-hc-w8a8-20261211`.
- GDN QKV capture/test: [`e1df105709aa48005fcaad79844198613024f980`](https://github.com/0FL01/GCNStrata/commit/e1df105709aa48005fcaad79844198613024f980), tag `archive/reset-20261211/feat/qwen4-gdn-input-native-20261211`.
- EP4 QSA output rows2: [`9469558cf0c4943084eb71b45f22efaff2c01625`](https://github.com/0FL01/GCNStrata/commit/9469558cf0c4943084eb71b45f22efaff2c01625), tag `archive/reset-20261211/rnd/qwen4-ep4-qsa-output-rows2-20261211`.

These snapshots are unfinished and hardware-unqualified. They were not merged into supported runtime for cleanup.

Another 109 source directories had lost their original Git worktree metadata. Their exact files are preserved as named subtrees in [`5c9f33f48c4785aaa1df166820382edbeaff6ae4`](https://github.com/0FL01/GCNStrata/tree/5c9f33f48c4785aaa1df166820382edbeaff6ae4), tag `archive/reset-20261211/loose-worktree-snapshots`. This single archive ref preserved 7,314,365,458 source/evidence bytes before the redundant directories were removed. The active source tree contains no copied archive directory.

All 113 non-main remote branch tips were also preserved under `archive/reset-20261211/origin/<original-branch>` before branch cleanup. Additional amude worktree tips and its dirty HIP implementation are published as tags `archive/reset-20261211/amude/{strata-pr-qualification,iq4nl-deliverable,strata-rnd-sgemm}` and retained in the original `refs/archive/cleanup-20261211/amude/` refs. These are historical source snapshots, not active development branches.

The final cleanup runtime build source is tagged `archive/reset-20261211/validated-cleanup-runtime`; its changes are integrated into main. The exact build flags, source manifest, executable hashes and runtime regression outcomes remain in `/home/radneon/strata-rd/cleanup-runtime-20261211/validation.json`. nc-lab host regression logs are consolidated in `~/.local/share/gcnstrata/evidence/reset-20261211-validation.log.gz`. These records qualify the cleanup's build and host checks only, not a new performance release.

## Current decision evidence

The [compact goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) links exact e12 warm baseline, prefix cache/state, ready Phase cold/native/long-context qualification, Front32/Coeff16, hardware roof and measured budget. The [ledger](goals/ledger.md) links negative directions. [Inkling](INKLING.md) keeps its separate historical entry point.

Raw hardware evidence and ready candidate ELFs remain on amude. Recovery and the actual target/drafter/PLE tensor census are in `$ROOT/cleanup-reset-20261211.json`; see [HANDOVER](HANDOVER.md) for access and paths.

Completed private packets were consolidated outside the active source tree:
- nc-lab: `~/.local/share/gcnstrata/evidence/reset-20261211-private.tar.gz`, SHA-256 `edebd34d18244c19a52ddf5e8f67391f35cb819d16b2359a548dec801dd49504`, 1,759 files verified before deleting 29 packet/output directories.
- amude: `~/.local/share/gcnstrata/evidence/reset-20261211-private.tar.gz`, SHA-256 `0d7472f7b3eb4f2bd888953ef0365399f4d8cfe1d39940c7e4436b27aa185962`, 44,147 files verified before removing 78 source/helper/packet directories and 81 loose historical files.

These are private historical inputs, not executable current controllers. Credentials remain separate in their existing private stores; the connection note moved to `/home/opencode/.config/gcnstrata/access.private.md`.

## Earlier context pack

The older engineering inventory remains [GCNStrata_Cleanup_RECON_2026-12-08_3741f9681180.zip](https://drive.google.com/file/d/1kBNBxEJshO4n8utOMi2xN_pnE-KVDUGV/view), 3,461,740 bytes, SHA-256 `84acb9caa86f7c41f045cad0fd51f12921fa26100a5002a948f9ec666cafb22c`. Access follows its owner's permissions. Its historical product/compatibility decisions are superseded by the current owner reset.
