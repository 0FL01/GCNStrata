# Models and explicit preparation

GCNStrata targets **AMD gfx906 / Vega 20** and two inference families:

- Qwen4Exp: GGUF architecture `qwen4exp`, including compatible Qwen3.8-Flash-Next derivatives. The native executable is `strata`, selected with `--native` and a prepared pack.
- Inkling-2-Mini: GGUF architecture `inkling2` or `inkling2_loop`. The executable is `strata-poly`, selected with `--model`. The raw architecture stays in provenance; both variants use the Inkling backend.

Model filenames and marketing quant labels do not establish compatibility. Admission reads `general.architecture` from a local GGUF header, even if its extension is different. Conflicting selectors, mismatched declared families and excluded target architectures fail before an engine starts. Loaders retain their tensor geometry, shard, quantization and session-fingerprint checks.

## Preserve a qualified profile

The preferred migration input is the exact configuration used by a qualified deployment, including its executable, packs, tokenizer, sidecars, placement and environment. Copy it to an experimental checkout with the same artifact paths available, then:

```sh
python setup.py migrate /profiles/qualified.json --output strata-qualified-copy.json
python setup.py validate strata-qualified-copy.json
```

Migration preserves `args`, `env`, sampling, cache, restore and other session settings. It adds canonical family/architecture, `backend: hip` and the config schema number. It refuses to overwrite the input. Existing outputs require explicit `--replace`; validation completes before an atomic write. A missing artifact or retired control is an error, never an invitation to select a different precision or placement.

Validation reads headers and checks local executable/tokenizer files. It does not execute an ELF, prove that it was compiled for gfx906, or establish GPU parity/performance. Keep the source SHA, executable hash, GGUF/pack identities, resolved argv/env, device topology and workload with each hardware qualification.

## Prepare a new explicit config

Build the gfx906 HIP engines first; see [AMD_HIP.md](AMD_HIP.md). Extract the tokenizer into a new directory:

```sh
python setup.py tokenizer /models/Inkling-2-Mini-Q4_0.gguf --output /models/inkling-tokenizer
python setup.py prepare \
  --family inkling2 \
  --model /models/Inkling-2-Mini-Q4_0.gguf \
  --exe "$PWD/build-gfx906/bin/strata-poly" \
  --tokenizer /models/inkling-tokenizer \
  --context 262144 \
  --draft-model /models/dflash2-Inkling-2-Mini-Q4_0-mixed.gguf \
  --engine-arg=--tp --engine-arg=2 \
  --engine-arg=--kv --engine-arg=q8_0 \
  --name inkling-2-mini \
  --output strata-inkling2.json
```

The example names local artifacts and explicit controls; it is not a placement recommendation. Use your qualified context, residency, device topology and reserve values. `--engine-args-file FILE` accepts a JSON array of exact additional argv entries, useful for a long profile. `--env KEY=VALUE` records an explicit environment value; `--gpu N` can be repeated to select HIP devices. These values are never passed through a shell. Target/pack/context/sidecar selectors belong in their named setup options, so another argument file cannot hide a conflicting target.

For Qwen, prepare or reuse a matching native pack:

```sh
python tools/iq_pack.py --gguf /models/Qwen3.8-Flash-Next-00001-of-00004.gguf --out /models/qwen-pack
python setup.py tokenizer /models/Qwen3.8-Flash-Next-00001-of-00004.gguf --output /models/qwen-tokenizer
python setup.py prepare \
  --family qwen4exp \
  --model /models/Qwen3.8-Flash-Next-00001-of-00004.gguf \
  --pack /models/qwen-pack \
  --exe "$PWD/build-gfx906/bin/strata" \
  --tokenizer /models/qwen-tokenizer \
  --context 32768 \
  --output strata-qwen4exp.json
```

Keep all numbered shards and preserve their visible names, including HF snapshot symlinks. `iq_pack.py` can emit native expert layouts across shards and roles. Its `--compat-bf16` option rounds selected non-native projections and therefore defines a different precision profile; apply it only when that profile is intended. `tools/strata_pack.py` and `tools/pack_index.py` retain the canonical pack route. New preparation uses explicit `--native`.

A legacy pack-only config needs explicit Qwen4Exp identity and `manifest.json` source provenance. The first `migrate` reads that source GGUF and writes `pack_identity: {architecture, manifest_sha256}` into the copied config. Later admission verifies this binding against the unchanged manifest without requiring the original GGUF to remain online. A changed manifest invalidates the binding and requires migration from verified source provenance again. This migration changes neither pack bytes nor the engine's pack/session fingerprint. The binding is scope provenance; it does not replace the loader's content, geometry or integrity checks.

Inspect headers without transforming weights:

```sh
python setup.py inspect /models/Qwen3.8-Flash-Next-00001-of-00004.gguf
```

Historical fingerprints identify inspected recipes. Their list is not a kernel capability table, and a matching header is not a qualification of the current executable.

## Sidecar roles

Target admission and sidecar admission are distinct:

- Qwen native `--mtp DIR` is a runtime pack containing `dense.txt`, `dense.bin` and `experts.bin`. It is not a GGUF pathname. `tools/mtp_pack.py` and `tools/mtp_rt.py` retain Qwen3.8 preparation; `tools/qwen4_mtp_rt.py` prepares native Qwen4 blk.40 runtimes. See [Qwen4 weight refresh](QWEN4_WEIGHT_REFRESH.md) for the pinned MTP1207 component, output-head-only Global v3.2 merge and their qualification boundaries.
- Inkling `--draft-model FILE` admits architecture `dflash` for its retained DSpark/DFlash2 path. It does not make `dflash` an independently served target family.
- Qwen `--ple-gguf FILE` admits Qwen4Exp or the `strata-ple` table artifact. PLE/N-gram is part of the retained native path.
- A `vision` block uses a `clip` projector and a target GGUF of the same family as inference. CPU elastic vision is retained for **both Qwen and Inkling**. `setup.py prepare --vision-exe ELF --mmproj FILE` writes this block with configurable `--vision-threads` and `--vision-tokens`. Existing qualified vision settings survive migration.

Image input through `strata-vision` remains supported. Image generation, its independent model, installer and `/v1/images/*` endpoints are removed. OpenAI/Anthropic protocol adapters, image embeddings and ordinary SAVE/RESTORE/STOP paths remain.

## Quantization and tokenizer invariants

Keep mixed quantization per tensor and role. Observed Qwen UD profiles include Q6_K, Q8_0, F32, IQ4_XS, BF16, Q5_0, IQ2_S, IQ3_XXS, IQ4_NL and the fork's **type 42 Q2_0**, including mixed expert roles. Observed Inkling target files include Q6_K, F32, Q4_0, Q8_0 and Q4_1; DFlash2 includes Q8_0/F16/F32/Q4_0. Projectors use F32/F16. These observations justify retained format consumers; they do not imply that every tensor placement using these types is qualified.

Preserve the actual Qwen tokenizer pre metadata: earlier compatible Qwen3.8 artifacts use **`pre=qwen35`**, while the inspected Qwen4-35B artifact uses **`pre=qwen4`**. The `qwen35` tokenizer name survives removal of the distinct `qwen35moe` architecture. Inkling uses `pre=inkling2` and its o200k pretokenizer. Extraction preserves ordered merges, token IDs, special IDs and the model's chat template; it does not regenerate them from a different tokenizer package. Session identity, integer KV format values, state hashes and arithmetic paths are preserved by the engines.

## Agent operations

The model registry lists prepared `strata-*.json` configurations. `models.json` can supply display labels, descriptions, notes and aliases; it cannot override model architecture, artifact paths or availability. Excluded configurations may remain visible as unavailable until the operator removes or archives them.

Start a reviewed config with:

```sh
python -m serve.server --engine strata --config strata-inkling2.json
```

The local MCP operations server can inspect/start/stop these prepared configurations; see [MCP_SERVER.md](MCP_SERVER.md). It has no model-download or automatic installer menu. `tools/calibrate.py CONFIG` remains an explicit Qwen measurement tool for an independently reserved host and prints candidate results without rewriting the profile.
