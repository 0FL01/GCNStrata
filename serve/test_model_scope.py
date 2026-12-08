"""Header-only admission checks: no weights, GPU, network or engine processes."""
from __future__ import annotations

import copy
import json
import struct
import tempfile
import unittest
from pathlib import Path

from serve.model_scope import validate_model_config


def gguf(path: Path, arch: str, tensor_types=()) -> Path:
    def string(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b
    b = b"GGUF" + struct.pack("<IQQ", 3, len(tensor_types), 1)
    b += string("general.architecture") + struct.pack("<I", 8) + string(arch)
    for i, t in enumerate(tensor_types):
        b += string(f"weight{i}") + struct.pack("<IQIQ", 1, 256, t, i * 1024)
    path.write_bytes(b)
    return path


class Admission(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.native = gguf(self.root / "qwen.weights", "qwen4exp", (0, 6, 8, 14, 18, 20, 22, 23, 30, 42))
        self.ink = gguf(self.root / "inkling.gguf", "inkling2_loop", (0, 2, 3, 8, 14))
        self.draft = gguf(self.root / "drafter.gguf", "dflash", (0, 1, 2, 8))
        self.clip = gguf(self.root / "projector.gguf", "clip", (0, 1))

    def cfg(self, ink=False):
        return {"cwd": str(self.root), "exe": "qualified-engine", "args": ["--model", self.ink.name] if ink else ["--native", self.native.name], "env": {"STRATA_EXAMPLE": "unchanged"}}

    def test_retained_architectures_and_mixed_types(self):
        for arch in ("qwen4exp", "inkling2", "inkling2_loop"):
            with self.subTest(arch=arch):
                path = gguf(self.root / (arch + ".bin"), arch, (0, 2, 8, 14, 42))
                cfg = self.cfg(arch != "qwen4exp")
                cfg["args"][1] = str(path)
                ident = validate_model_config(cfg)
                self.assertEqual(ident["architecture"], arch)
                self.assertEqual(ident["backend"], "qwen4exp" if arch == "qwen4exp" else "inkling2")
                self.assertIn("Q2_0", ident["target"]["tensor_types"])

    def test_excluded_target_architectures_even_with_renamed_extension(self):
        for arch in ("qwen35moe", "qwen3moe", "qwen3", "llama", "gemma4", "glm4moe", "deepseek2", "deepseek4", "lfm2", "kolibri", "dflash", "clip", "", "invented"):
            with self.subTest(arch=arch):
                gguf(self.native, arch)
                with self.assertRaisesRegex(ValueError, "architecture"):
                    validate_model_config(self.cfg())

    def test_wrong_entry_points_rejected(self):
        for cfg in ({"args": ["--native", str(self.ink)]}, {"args": ["--model", str(self.native)]}):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "engine"):
                validate_model_config(cfg)

    def test_conflicting_or_repeated_selectors(self):
        for args in (["--native", str(self.native), "--model", str(self.ink)], ["--native", str(self.native), "--native", str(self.native)], ["--native"], ["--native", "--model"], ["--native=" + str(self.native)]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                validate_model_config({"args": args})

    def test_declarations_cannot_override_metadata(self):
        for key, value in (("arch", "qwen35moe"), ("arch", "inkling2"), ("family", "gemma"), ("family", "inkling2")):
            cfg = self.cfg()
            cfg[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_model_config(cfg)
        cfg = self.cfg()
        cfg["family"] = "unsloth"
        self.assertEqual(validate_model_config(cfg)["backend"], "qwen4exp")

    def test_both_families_keep_cpu_elastic_vision(self):
        for ink in (False, True):
            cfg = self.cfg(ink)
            cfg["vision"] = {"exe": "qualified-vision", "model": str(self.ink if ink else self.native), "mmproj": str(self.clip), "gpu": False, "elastic": True}
            before = copy.deepcopy(cfg)
            ident = validate_model_config(cfg)
            self.assertEqual(ident["sidecars"][-1]["architecture"], "clip")
            self.assertEqual(cfg, before)

    def test_vision_role_and_target_family_are_checked(self):
        cfg = self.cfg()
        cfg["vision"] = {"exe": "vision", "model": str(self.ink), "mmproj": str(self.clip)}
        with self.assertRaisesRegex(ValueError, "different families"):
            validate_model_config(cfg)
        cfg["vision"]["model"] = str(self.native)
        cfg["vision"]["mmproj"] = str(self.draft)
        with self.assertRaisesRegex(ValueError, "vision projector"):
            validate_model_config(cfg)

    def test_inkling_drafter_role(self):
        cfg = self.cfg(True)
        cfg["args"] += ["--draft-model", str(self.draft)]
        self.assertEqual(validate_model_config(cfg)["sidecars"][0]["architecture"], "dflash")
        cfg["args"][-1] = str(self.clip)
        with self.assertRaisesRegex(ValueError, "Inkling drafter"):
            validate_model_config(cfg)
        cfg = self.cfg()
        cfg["args"] += ["--draft-model", str(self.draft)]
        with self.assertRaisesRegex(ValueError, "belongs to Inkling"):
            validate_model_config(cfg)

    def test_native_mtp_is_a_runtime_pack_directory(self):
        pack = self.root / "mtp"
        pack.mkdir()
        for name in ("dense.txt", "dense.bin", "experts.bin"):
            (pack / name).write_bytes(b"fixture")
        cfg = self.cfg()
        cfg["args"] += ["--mtp", str(pack)]
        self.assertEqual(validate_model_config(cfg)["sidecars"][0]["format"], "runtime-pack")
        (pack / "experts.bin").unlink()
        with self.assertRaisesRegex(ValueError, "experts.bin"):
            validate_model_config(cfg)

    def test_ple_role_keeps_native_and_strata_ple(self):
        for arch in ("qwen4exp", "strata-ple"):
            path = gguf(self.root / "ple.gguf", arch)
            cfg = self.cfg()
            cfg["args"] += ["--ple-gguf", str(path)]
            self.assertEqual(validate_model_config(cfg)["sidecars"][0]["architecture"], arch)

    def test_pack_only_requires_explicit_identity_and_source_provenance(self):
        pack = self.root / "pack"
        pack.mkdir()
        for name in ("index.txt", "dense.bin"):
            (pack / name).write_bytes(b"fixture")
        (pack / "manifest.json").write_text(json.dumps({"format": "strata-pack", "source": {"shard1": str(self.native)}}))
        cfg = {"args": ["--pack", str(pack)], "arch": "qwen4exp"}
        self.assertEqual(validate_model_config(cfg)["backend"], "qwen4exp")
        del cfg["arch"]
        with self.assertRaisesRegex(ValueError, "explicit"):
            validate_model_config(cfg)
        cfg["arch"] = "qwen4exp"
        gguf(self.native, "llama")
        with self.assertRaisesRegex(ValueError, "architecture"):
            validate_model_config(cfg)

    def test_corrupt_missing_and_generation_configs_fail_closed(self):
        self.native.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "cannot read GGUF"):
            validate_model_config(self.cfg())
        self.native.unlink()
        with self.assertRaisesRegex(ValueError, "cannot read GGUF"):
            validate_model_config(self.cfg())
        cfg = self.cfg(True)
        cfg["images"] = {"exe": "sd-cli"}
        with self.assertRaisesRegex(ValueError, "image generation"):
            validate_model_config(cfg)


class Registry(unittest.TestCase):
    setUp = Admission.setUp
    cfg = Admission.cfg

    def config(self, ink=False):
        cfg = self.cfg(ink)
        (self.root / "qualified-engine").touch()
        tok = self.root / "tok"
        tok.mkdir(exist_ok=True)
        (tok / "vocab.json").write_text("{}")
        cfg["tokenizer"] = "tok"
        path = self.root / "strata-fixture.json"
        path.write_text(json.dumps(cfg))
        return path

    def test_relative_paths_and_raw_architecture_are_visible(self):
        from serve.models import describe
        entry = describe(self.config(True))
        self.assertEqual(entry["status"], "available")
        self.assertEqual(entry["backend"], "inkling2")
        self.assertEqual(entry["architecture"], "inkling2_loop")
        self.assertIn("Q4_1", entry["tensor_types"])

    def test_metadata_admission_is_used_even_without_gguf_suffix(self):
        from serve.models import describe
        config = self.config()
        gguf(self.native, "qwen35moe")
        entry = describe(config)
        self.assertEqual(entry["status"], "unavailable")
        self.assertIn("qwen35moe", entry["problem"])

    def test_presentation_overlay_cannot_override_scope(self):
        from serve.models import discover
        self.config()
        gguf(self.native, "llama")
        (self.root / "models.json").write_text(json.dumps({"fixture": {"status": "available", "backend": "qwen4exp", "architecture": "qwen4exp", "path": "different", "display_name": "My label", "aliases": ["override"]}}))
        entry = discover(self.root)[0]
        self.assertEqual(entry["status"], "unavailable")
        self.assertEqual(entry["display_name"], "My label")
        self.assertNotEqual(entry["path"], "different")
        self.assertEqual(entry["aliases"], [])


if __name__ == "__main__":
    unittest.main()
