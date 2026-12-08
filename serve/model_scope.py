"""Metadata admission for target models and their typed sidecars.

This checks product scope before an engine starts. Tensor geometry, file spans,
quantization and exact session identity remain the loaders' responsibility.
GGUF architecture is read from the header regardless of the file's name.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from functools import lru_cache
from pathlib import Path

from tools.gguf_reader import GGUFFile

ROOT = Path(__file__).resolve().parents[1]
TARGET_BACKENDS = {"qwen4exp": "qwen4exp", "inkling2": "inkling2", "inkling2_loop": "inkling2"}
# Old installer labels for compatible Qwen4Exp derivatives; these are not GGUF architectures.
FAMILY_ALIASES = {"qwen": "qwen4exp", "swift": "qwen4exp", "coder": "qwen4exp",
                  "unsloth": "qwen4exp", "nvfp4": "qwen4exp", **TARGET_BACKENDS}


def canonical_target_arch(arch: str) -> str:
    try:
        return TARGET_BACKENDS[arch]
    except (KeyError, TypeError):
        raise ValueError(f"unsupported target architecture {arch!r}; expected qwen4exp, inkling2 or inkling2_loop") from None


def config_path(cfg: dict, value: str) -> Path:
    # Keep HF snapshot shard names: resolving a symlink can turn a numbered
    # GGUF shard into a hash-named blob and break the loader's sibling discovery.
    return Path(os.path.abspath(Path(cfg.get("cwd") or ROOT) / value))


def option(args: list[str], flag: str) -> str | None:
    """One unambiguous option value. Repeated selectors cannot hide another model."""
    values = []
    for i, arg in enumerate(args):
        if arg == flag:
            if i + 1 == len(args) or args[i + 1].startswith("--") or not args[i + 1]:
                raise ValueError(f"{flag} needs a value")
            values.append(args[i + 1])
        elif arg.startswith(flag + "="):
            raise ValueError(f"write {flag} and its value as separate args entries")
    if len(values) > 1:
        raise ValueError(f"{flag} is repeated; keep one explicit value")
    return values[0] if values else None


@lru_cache(maxsize=32)
def _read_header(path: str, size: int, mtime_ns: int) -> GGUFFile:
    return GGUFFile(Path(path))


def read_header(path: Path) -> GGUFFile:
    try:
        st = path.stat()
        return _read_header(str(path), st.st_size, st.st_mtime_ns)
    except (OSError, ValueError, KeyError, struct.error, OverflowError) as err:
        raise ValueError(f"cannot read GGUF header {path}: {err}") from None


def _gguf_role(path: Path, role: str, allowed: set[str]) -> dict:
    g = read_header(path)
    arch = g.metadata.get("general.architecture")
    if arch not in allowed:
        raise ValueError(f"{role} {path}: architecture {arch!r} is not valid for this role; expected {', '.join(sorted(allowed))}")
    return {"role": role, "path": str(path), "architecture": arch,
            "tensor_count": len(g.tensors), "tensor_types": g.by_type()}


def _pack(path: Path, names: tuple[str, ...], role: str) -> dict:
    missing = [name for name in names if not (path / name).is_file()]
    if missing:
        raise ValueError(f"{role} {path}: missing {', '.join(missing)}")
    return {"role": role, "path": str(path), "format": "runtime-pack", "files": list(names)}


def validate_model_config(cfg: dict) -> dict:
    """Return model/sidecar provenance, or raise ValueError before allocation/spawn.

    No config fields, environment values or engine arguments are changed. A
    native pack-only config needs an explicit family and readable source
    provenance, or a migrated identity bound to its unchanged manifest. A
    metadata-only first shard is valid: native expert layout and
    split closure are checked by the engine before it uses the weights.
    """
    if not isinstance(cfg, dict):
        raise ValueError("a model config must be an object")
    args = cfg.get("args")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("args must be a list of strings")
    if cfg.get("images"):
        raise ValueError("image generation is outside this engine's scope; remove the images config section")
    native, model = option(args, "--native"), option(args, "--model")
    if native and model:
        raise ValueError("--native and --model select different engines; keep exactly one target")
    if cfg.get("pack_identity") is not None and (native or model):
        raise ValueError("pack_identity is only for a pack-only target; remove it when selecting a GGUF")
    declared = []
    for key in ("arch", "architecture"):
        if cfg.get(key):
            declared.append(canonical_target_arch(cfg[key]))
    if cfg.get("family"):
        try:
            declared.append(FAMILY_ALIASES[cfg["family"]])
        except (KeyError, TypeError):
            raise ValueError(f"unsupported model family {cfg['family']!r}") from None
    pack = option(args, "--pack")
    sidecars = []
    if native or model:
        target = _gguf_role(config_path(cfg, native or model), "target", set(TARGET_BACKENDS))
    elif pack and declared and all(f == "qwen4exp" for f in declared):
        pp = config_path(cfg, pack)
        pack_info = _pack(pp, ("manifest.json", "index.txt", "dense.bin"), "target pack")
        try:
            manifest_bytes = (pp / "manifest.json").read_bytes()
            manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
            source = manifest["source"]["shard1"]
            if manifest.get("format") != "strata-pack" or not isinstance(source, str):
                raise ValueError("expected strata-pack source.shard1 provenance")
        except (OSError, ValueError, TypeError, KeyError) as err:
            raise ValueError(f"target pack {pp}: {err}") from None
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        binding = cfg.get("pack_identity")
        if binding is not None:
            if not isinstance(binding, dict) or set(binding) != {"architecture", "manifest_sha256"}:
                raise ValueError("pack_identity needs architecture and manifest_sha256")
            if binding["architecture"] != "qwen4exp" or binding["manifest_sha256"] != manifest_sha256:
                raise ValueError("pack_identity does not match the retained target and current manifest; migrate the verified source config again")
            target = {**pack_info, "role": "target", "architecture": "qwen4exp"}
        else:
            target = _gguf_role(config_path(cfg, source), "target", {"qwen4exp"})
        target["pack"] = str(pp)
        target["manifest_sha256"] = manifest_sha256
    else:
        raise ValueError("config needs --native Qwen4Exp GGUF or --model Inkling GGUF; legacy pack-only configs need explicit qwen4exp identity and source provenance")
    family = canonical_target_arch(target["architecture"])
    if any(f != family for f in declared):
        raise ValueError(f"declared arch/family does not match target metadata {target['architecture']!r}")
    if native and family != "qwen4exp":
        raise ValueError("--native is the Qwen4Exp engine; Inkling uses --model")
    if model and family != "inkling2":
        raise ValueError("--model is the Inkling engine; Qwen4Exp uses --native")
    if pack:
        if family != "qwen4exp":
            raise ValueError("--pack belongs to the Qwen4Exp engine")
        sidecars.append(_pack(config_path(cfg, pack), ("index.txt", "dense.bin"), "target pack"))
    mtp = option(args, "--mtp")
    if mtp:
        if family != "qwen4exp":
            raise ValueError("--mtp belongs to Qwen4Exp; Inkling uses --draft-model")
        sidecars.append(_pack(config_path(cfg, mtp), ("dense.txt", "dense.bin", "experts.bin"), "MTP pack"))
    draft = option(args, "--draft-model")
    if draft:
        if family != "inkling2":
            raise ValueError("--draft-model belongs to Inkling; Qwen4Exp uses --mtp")
        sidecars.append(_gguf_role(config_path(cfg, draft), "Inkling drafter", {"dflash"}))
    ple = option(args, "--ple-gguf")
    if ple:
        if family != "qwen4exp":
            raise ValueError("--ple-gguf belongs to Qwen4Exp")
        sidecars.append(_gguf_role(config_path(cfg, ple), "PLE", {"qwen4exp", "strata-ple"}))
    vision = cfg.get("vision")
    if vision:
        if not isinstance(vision, dict) or not all(isinstance(vision.get(k), str) and vision[k] for k in ("exe", "model", "mmproj")):
            raise ValueError("vision needs exe, model and mmproj paths")
        vtarget = _gguf_role(config_path(cfg, vision["model"]), "vision target", set(TARGET_BACKENDS))
        if canonical_target_arch(vtarget["architecture"]) != family:
            raise ValueError("vision.model and the inference target belong to different families")
        sidecars.extend((vtarget, _gguf_role(config_path(cfg, vision["mmproj"]), "vision projector", {"clip"})))
    return {"backend": family, "architecture": target["architecture"], "target": target, "sidecars": sidecars}
