# QEngine transfer archive (2026-10-31)

Three records from the bounded QEngine transfer experiment on `benchmark host`, copied
read-only from:

`benchmark host:/home/bench/models-nvme/strata-rnd-storage/qengine-transfer-20261031/source/docs/goals/`

| File | Source SHA-256 | Pre-migration archive SHA-256 |
|---|---|---|
| `2026-10-31-qengine-gfx906.md` | `b8544f52b0e35dc8289a53a46117ef86d85537fabfcc02d50b5c56142686c85b` | same |
| `2026-10-31-qengine-gfx906-results.md` | `7bfb0ae1498ddc230f88d4a53af7361751384f694c05261ecc25c8471c78e424` | `16814caca8fc4c62abbaebb0cd1cce67872534e3fe73f04cd394efe3037a4936` |
| `2026-10-31-qengine-gfx906-shortlist-profile.md` | `8659276932a2ac0368a459e77bc4a0a13351c89409568a4d1513a8acd8396cd3` | same |

Before migration, the archive differed from the source only in three evidence
links in the results file. Migration pinned those links and removed private
operational details. The measurements are unchanged.

The round closed without a production deployment. The records are historical
evidence, not current baselines.

The three benchmark files linked from `2026-10-31-qengine-gfx906-results.md` were
copied from the old engine's `bench/results/` to the control-plane
[`artifacts/qengine-20261031/`](https://github.com/0FL01/strata-mi50-lain/tree/b51e414850e80dbf1a3e389d1d0b7b93557407f1/artifacts/qengine-20261031).
