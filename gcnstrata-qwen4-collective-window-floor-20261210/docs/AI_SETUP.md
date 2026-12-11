# Installation contract for agents

Prepare a gfx906 installation for Qwen4Exp or Inkling-2-Mini using [INSTALL](INSTALL.md), [AMD_HIP](AMD_HIP.md) and [MODELS](MODELS.md). Inspect the actual machine and existing configuration before choosing a build or profile. Preserve dirty source trees, model assets, tokenizer identities and user sessions.

The setup interface is explicit preparation/validation/migration. It does not select a model by RAM, install GPU drivers or packages, or start a service. An existing qualified deployment supplies a baseline; a filename, API alias or previous README example does not.

Record the source commit, dependency/toolchain identity, ELF hashes, target and sidecar metadata, tokenizer, argv/env, physical GPU topology, context, KV precision, placement and cache policy. For existing configurations, migrate to a new file and verify preserved arguments/environment before qualifying it. Keep native SAVE identity and serving backend labels distinct.

Build in an isolated directory, preferably on a separate CPU host. Compile/link and host tests establish only their own obligations. Device-affecting changes require gfx906 parity and the relevant generation, restore, STOP and cache-reuse workload. Follow the actual installed guard/lease/recovery contract; do not bypass stale config identity or interrupt active inference.

After qualification, start and verify a local server explicitly. Use loopback by default and authentication for non-loopback access. Existing external service selection and restart operations belong to that service's control plane. See [OPERATIONS](OPERATIONS.md) for confirmed source consumers and baseline observations.

When a check cannot run, report the exact missing gate and the evidence already collected. Do not label an unexecuted path, resource refusal or CPU-only result as GPU PASS.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/AI_SETUP.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
