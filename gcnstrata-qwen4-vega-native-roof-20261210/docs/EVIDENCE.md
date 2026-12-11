# Historical evidence

GCNStrata keeps current source, qualification summaries and active research in the working tree. Historical deploy/benchmark artifacts and large raw receipt bundles are available from immutable Git objects. Removing a raw bundle from the working tree does not retire its research hypothesis.

The catalog is [`tools/evidence_archive.json.gz`](../tools/evidence_archive.json.gz): a compressed JSON index containing the original path, Git blob, SHA-256, byte count, executable mode and archive unit. It contains metadata, not copies of the archived files. Its immutable source is [GCNStrata commit 3741f9681180e6f0061455b13ca86671a48146e5](https://github.com/0FL01/GCNStrata/tree/3741f9681180e6f0061455b13ca86671a48146e5). Git history is not rewritten by this cleanup.

The engineering decisions and original inventories are in [GCNStrata_Cleanup_RECON_2026-12-08_3741f9681180.zip](https://drive.google.com/file/d/1kBNBxEJshO4n8utOMi2xN_pnE-KVDUGV/view), 3,461,740 bytes, SHA-256 `84acb9caa86f7c41f045cad0fd51f12921fa26100a5002a948f9ec666cafb22c`. Access follows the archive owner's Drive permissions.

## Restore exact files

Run from the repository root with Python 3.10 or later:

```sh
python3 tools/restore_evidence.py --list --unit A02
python3 tools/restore_evidence.py \
  bench/results/2026-09-24-final/estimates.json \
  --output /absolute/path/to/research-replay
```

The destination preserves the original relative path. Multiple exact paths or repeated `--unit` selectors are supported. Use an isolated replay directory; a unit can contain large binary receipts. The command checks the base commit, original mode and Git blob, byte count and SHA-256 before writing. It refuses path escapes and differing existing files. It does not fetch from the network, extract tar members, run archived scripts or change a deployment.

If a shallow clone does not contain the base, fetch that exact commit from the source repository first. Before any future history rewrite, preserve the reachable base in a durable Git mirror; the catalog alone cannot recreate a missing blob.

Historical raw receipt JSON/manifests retain their original paths and hashes. Human navigation links use immutable Git URLs where material has moved. To run an old analyzer, hydrate the paths its receipt names and use its pinned source/ELF/profile contract. Current HEAD is not automatically equivalent to a historical experiment.

## Material kept active

The five current qualification/research directories beginning `2026-11-22-gfx906-prefill`, `2026-11-27-gfx906-inkling2-v8`, `2026-11-29-gfx906-qsa-long`, `2026-12-02-loop-t2-decode` and `2026-12-05-gfx906-ud-stock-t1` retain summaries, manifests, scripts, patches and small evidence. Their 40 raw `.tar.gz` bundles are catalogued under A02. Goal records and the hypothesis ledger remain active. New local/untracked research is outside this immutable archive selection.

`deploy/healthcheck.py` and root `logs.sh` remain in the source tree because installed external operational tools consume those paths. Removing historical launch recipes does not authorize changing those installed tools or production selection.

The catalog covers A01 historical artifacts, A02 raw bundles retained by current research, A03 obsolete root launch/configuration recipes and A04 the old hardware-specific container recipe. The A03/A04 files must be treated as historical inputs, not executed as a current installation route.
