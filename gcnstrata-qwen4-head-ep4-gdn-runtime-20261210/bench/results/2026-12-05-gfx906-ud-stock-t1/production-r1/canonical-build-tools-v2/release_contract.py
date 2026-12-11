#!/usr/bin/env python3
"""Pinned T1 v4 canonical source/build contract. No work occurs on import."""
from pathlib import Path, PurePosixPath
import gzip
import hashlib
import io
import json
import os
import re
import stat
import tarfile

NC_REPO = Path("/home/opencode/ai/GCNStrata-ud-loopfast-20261204")
NC_ARTIFACTS = Path("/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203")
REMOTE_ROOT = Path("/home/radneon/strata-rd/ud-loopfast-20261203")
REMOTE_BUILDS = Path("/home/radneon/strata-rd/qwen38-looped-20261201")
BASE_COMMIT = "ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a"
BASE_TREE = "ef3eb6b2cea8060009f7db085f969f20a200d472"
BASE_ELF = "de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a"
BASE_MANIFEST_SHA = "cc6029f566150f8034a7d9fb00f9622891b144de2dfab3c6a9f3a2649072e2af"
BASE_SOURCE_RECEIPT_SHA = "5a58f901a2624679819a9947baabb8d71d5b7785ed2e39619741a0df84dede75"
CONFIGURE_SHA = "8d80dc9917a8e2e1cfce12d4d723b76b5fb86d6ce67c8212c4c24b4120e76079"
EXPECTED_ELF = "404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb"
CANDIDATE_SOURCE_SHA = "5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934"
CANDIDATE_PINS_SHA = "448e4722a6eef45e7b7935d8314b1731c8ce4fdeef8217c30934b6f48f55c740"
CANDIDATE_PATCH_SHA = "7a958a0042089ecca182dd51bc71b8e97e5ee3da6dcf3ecea0aa9fcc55b5d4a3"
CANDIDATE_BUILD_RECEIPT_SHA = "53ac4ed1a600cadfb40be57cb0c12e1ebf037a5543ab17ffd6d157eef8d10e4b"
CANDIDATE_SOURCE_RECEIPT_SHA = "045c57256337aee68be11655c3b1600fd6dce4d02fa079789319109986f1a772"
IMAGE = "sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646"
I15_RELEASE = "/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203"
I15_COMPOSE_SHA = "28728f21aaf03a5377c08f5c79ce13670af15a762417b00a678e104da31bdec0"
I15_CONFIG_SHA = "80a015bff90510564119494a849778cb3083ef3f21c058ec44cf61681b56bb7a"
I15_QUALIFICATION_SHA = "d9c3c31356859947708c7314e1a23ffc884b17f4c40475ea2b2c336c3eaeed11"
I15_FRONTEND_SHA = "427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d"
I15_IDENTITY_VERIFIER_SHA = "1b276e5fd748bb0ef2e3b3207f11fc3fd9c3e78499551d53f75bcc2ccb06c2f7"
I15_VERIFIER_CONTRACT_SHA = "cd9cf9b69f05bd2a33c2345f2d9b650884e5bdc67fb3a687b8bab1843c9123ef"
LIBRARIES = {
    "libstrata_engine.a": "fc06aa1ef5af20d774c0c9909201b304dc9ccba4b9c9a1cc3d26360174ee65e7",
    "libstrata_kernels.a": "bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1",
    "libstrata_prefill.a": "683dc2baad5fcbc806d339f66613a4250895c80ed5dd5587692775b45d684349",
    "libstrata_spec.a": "5dcd4607589fd6377f7b4f31519abd560549d430ac6596afb1d122a118034452",
}
RUNTIME_PATH = "src/program/generate.cpp"
DOCUMENT_PATHS = {
    "docs/goals/2026-12-03-ud-loopfast-t2.md",
    "docs/goals/README.md",
    "docs/goals/ledger.md",
}
CURATED_PREFIX = "bench/results/2026-12-05-gfx906-ud-stock-t1/"
TOOL_FILES = (
    "release_contract.py",
    "prepare_source_t1_v4.py",
    "build_main_t1_v4_delta.py",
    "README_RU.md",
    "PW2_REVIEW_RU.md",
    "pw2-review-receipt.json",
)
PAYLOAD_NAMES = {
    "manifest.json", "source.diff", "base-manifest.json", "configure.json",
    "candidate-source-pins.json", "candidate.patch",
    "candidate-build-receipt.json", "candidate-source-receipt.json",
    "canonical-selection.json",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def write_bytes(path, data):
    with Path(path).open("xb") as stream:
        stream.write(data)


def put(path, value):
    write_bytes(path, json_bytes(value))


def check_sha(path, expected):
    require(sha(path) == expected, "SHA256 mismatch: " + str(path))


def is_digest(value, size=64):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{" + str(size) + "}", value) is not None


def relative_path(value):
    require(isinstance(value, str) and value, "empty/non-string canonical path")
    p = PurePosixPath(value)
    require(not p.is_absolute() and ".." not in p.parts and "." not in p.parts,
            "unsafe canonical path: " + value)
    require(str(p) == value and not any(ch in value for ch in "\0\r\n"),
            "non-normalized canonical path: " + value)
    return p


def entries_by_path(entries):
    require(isinstance(entries, list), "entries must be a list")
    result = {}
    for entry in entries:
        require(isinstance(entry, dict), "invalid canonical entry")
        name = entry.get("path")
        relative_path(name)
        require(name not in result, "duplicate canonical entry: " + name)
        require(entry.get("mode") in ("100644", "100755", "120000"), "unsupported Git mode: " + name)
        require(type(entry.get("bytes")) is int and entry["bytes"] >= 0, "invalid size: " + name)
        require(is_digest(entry.get("sha256")), "invalid file hash: " + name)
        result[name] = entry
    for name in result:
        require(not any(str(parent) in result for parent in PurePosixPath(name).parents
                        if str(parent) != "."), "file used as a path parent: " + name)
    return result


def allowed_change(name):
    return name == RUNTIME_PATH or name in DOCUMENT_PATHS or name.startswith(CURATED_PREFIX)


def entry_equal(a, b):
    return all(a.get(key) == b.get(key) for key in ("path", "mode", "bytes", "sha256"))


def validate_tree_delta(base, candidate_entries, declared_changes=None):
    require(base.get("commit") == BASE_COMMIT and base.get("tree") == BASE_TREE, "wrong I15 base identity")
    old = entries_by_path(base["entries"])
    new = entries_by_path(candidate_entries)
    require(set(old) <= set(new), "canonical tree deletes an I15 tracked path")
    changed = sorted(name for name, entry in new.items()
                     if name not in old or not entry_equal(old[name], entry))
    require(all(allowed_change(name) for name in changed),
            "unreviewed canonical changes: " + repr([n for n in changed if not allowed_change(n)]))
    require(RUNTIME_PATH in changed and new[RUNTIME_PATH]["sha256"] == CANDIDATE_SOURCE_SHA,
            "canonical generate.cpp is not the pinned v4 source")
    require(new[RUNTIME_PATH]["mode"] == old[RUNTIME_PATH]["mode"] == "100644",
            "runtime Git mode changed")
    for name in DOCUMENT_PATHS:
        require(name in new and new[name]["mode"] == old[name]["mode"], "goal/document mode changed: " + name)
    if declared_changes is not None:
        require(changed == declared_changes, "declared changed paths do not match complete manifests")
    return changed


def verify_filesystem_tree(root, entries):
    """Check all tracked paths, types, Git executable modes, sizes and bytes; no symlink traversal."""
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), "source root must be a real directory")
    expected = entries_by_path(entries)
    files = set()
    dirs = set()
    for here, dirnames, filenames in os.walk(root, followlinks=False):
        parent = Path(here)
        for name in list(dirnames):
            p = parent / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                files.add(rel)
                dirnames.remove(name)
            else:
                dirs.add(rel)
        files.update((parent / name).relative_to(root).as_posix() for name in filenames)
    require(files == set(expected), "source path set differs; missing=" + repr(sorted(set(expected) - files)) +
            " extra=" + repr(sorted(files - set(expected))))
    expected_dirs = {str(parent) for name in expected for parent in PurePosixPath(name).parents
                     if str(parent) != "."}
    require(dirs == expected_dirs, "source directory set differs from canonical implicit directories")
    total = 0
    for name in sorted(expected):
        e = expected[name]
        p = root / name
        st = p.lstat()
        if stat.S_ISLNK(st.st_mode):
            mode = "120000"
            data = os.fsencode(os.readlink(p))
            size = len(data)
            digest = hashlib.sha256(data).hexdigest()
        else:
            require(stat.S_ISREG(st.st_mode), "non-regular source entry: " + name)
            mode = "100755" if st.st_mode & 0o111 else "100644"
            size, digest = st.st_size, sha(p)
        require(mode == e["mode"] and size == e["bytes"] and digest == e["sha256"],
                "source mode/size/hash mismatch: " + name)
        total += size
    return {"files": len(files), "directories": len(dirs), "bytes": total,
            "all_paths_modes_sizes_hashes_match": True}


def deterministic_tar(path, files):
    """Small, reproducible packet: regular files only, normalized owner/mode/time."""
    with Path(path).open("xb") as target:
        with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, data in sorted(files.items()):
                    relative_path(name)
                    require("/" not in name, "packet must have flat members")
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    info.mode = 0o644
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    archive.addfile(info, io.BytesIO(data))


def read_flat_tar(path, names):
    result = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            require(member.name in names and member.name not in result and member.isfile(),
                    "unexpected/duplicate/non-regular packet member: " + member.name)
            require(member.size <= (256 if member.name == "source.diff" else 32) * 1024 * 1024, "packet member exceeds reviewed bound")
            source = archive.extractfile(member)
            require(source is not None, "cannot read packet member")
            result[member.name] = source.read()
            require(len(result[member.name]) == member.size, "short packet member")
    require(set(result) == set(names), "packet member set incomplete")
    return result


def validate_configure(cfg):
    require(isinstance(cfg, list) and all(isinstance(item, str) for item in cfg), "bad configure array")
    require(cfg[:7] == ["cmake", "-S", "/src", "-B", "/build", "-G", "Unix Makefiles"],
            "source/build paths or generator changed")
    require("-DSTRATA_HIP_GFX906=ON" in cfg and "-DCMAKE_HIP_ARCHITECTURES=gfx906" in cfg and
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON" in cfg and "-DSTRATA_UD_ADAPTED_GDN_PROBE=ON" in cfg,
            "I15 configure recipe incomplete")


def validate_packet(payload, commit, manifest_digest):
    require(set(payload) == PAYLOAD_NAMES, "unexpected source packet members")
    require(hashlib.sha256(payload["manifest.json"]).hexdigest() == manifest_digest,
            "source manifest digest mismatch")
    manifest = json.loads(payload["manifest.json"])
    require(manifest["schema"] == "canonical-t1-roleview-v4-source-v1" and manifest["commit"] == commit,
            "wrong canonical source selection")
    require(manifest["base_commit"] == BASE_COMMIT and manifest["base_tree"] == BASE_TREE,
            "wrong canonical base")
    require(is_digest(manifest.get("tree"), 40), "invalid canonical tree id")
    require(manifest["expected_ELF"] == EXPECTED_ELF and manifest["expected_libraries"] == LIBRARIES and
            manifest["image"] == IMAGE, "wrong expected binary/libraries/image")
    require(manifest["GPU_qualified"] is False and manifest["production_promoted"] is False,
            "source packet cannot claim qualification/promotion")
    auxiliary = manifest["payload_sha256"]
    require(set(auxiliary) == PAYLOAD_NAMES - {"manifest.json"}, "payload digest list incomplete")
    for name, digest in auxiliary.items():
        require(hashlib.sha256(payload[name]).hexdigest() == digest, "payload hash mismatch: " + name)
    fixed = {
        "base-manifest.json": BASE_MANIFEST_SHA,
        "configure.json": CONFIGURE_SHA,
        "candidate-source-pins.json": CANDIDATE_PINS_SHA,
        "candidate.patch": CANDIDATE_PATCH_SHA,
        "candidate-build-receipt.json": CANDIDATE_BUILD_RECEIPT_SHA,
        "candidate-source-receipt.json": CANDIDATE_SOURCE_RECEIPT_SHA,
    }
    for name, digest in fixed.items():
        require(auxiliary[name] == digest, "pinned donor receipt changed: " + name)
    base = json.loads(payload["base-manifest.json"])
    validate_tree_delta(base, manifest["entries"], manifest["changed_paths"])
    cfg = json.loads(payload["configure.json"])
    validate_configure(cfg)
    v4_build = json.loads(payload["candidate-build-receipt.json"])
    v4_source = json.loads(payload["candidate-source-receipt.json"])
    require(v4_build["ELF"] == EXPECTED_ELF and v4_build["libraries"] == LIBRARIES,
            "candidate build identity mismatch")
    require(v4_source["configure"] == cfg and v4_source["image"] == IMAGE and
            v4_source["candidate"] == {RUNTIME_PATH: CANDIDATE_SOURCE_SHA},
            "candidate source/configuration mismatch")
    selected = json.loads(payload["canonical-selection.json"])
    require(selected["commit"] == commit and selected["tree"] == manifest["tree"] and
            selected["worktree_bytes_used"] is False and selected["local_main_ref_oid"] == commit,
            "canonical selection mismatch")
    return manifest, base, cfg
