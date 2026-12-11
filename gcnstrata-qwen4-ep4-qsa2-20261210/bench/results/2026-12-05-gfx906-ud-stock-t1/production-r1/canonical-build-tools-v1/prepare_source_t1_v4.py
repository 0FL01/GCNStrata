#!/usr/bin/env python3
"""NC-only canonical Git packet; no SSH, build, GPU, checkout, commit or push."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile

import release_contract as c

D = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", "-C", str(c.NC_REPO), *args], timeout=120)


def fixed_inputs():
    a = c.NC_ARTIFACTS
    files = {
        "base-manifest.json": a / "i15-release-preparation/source-bundle/payload/manifest.json",
        "configure.json": a / "i15-release-preparation/source-bundle/payload/configure.json",
        "candidate-source-pins.json": a / "t1-roleview-i15-runtime-v4/source-pins.json",
        "candidate.patch": a / "t1-roleview-i15-runtime-v4/candidate.patch",
        "candidate-build-receipt.json": a / "t1-roleview-i15-runtime-v4-build-receipt.json",
        "candidate-source-receipt.json": a / "t1-roleview-i15-runtime-v4-source-receipt.json",
    }
    pins = {
        "base-manifest.json": c.BASE_MANIFEST_SHA,
        "configure.json": c.CONFIGURE_SHA,
        "candidate-source-pins.json": c.CANDIDATE_PINS_SHA,
        "candidate.patch": c.CANDIDATE_PATCH_SHA,
        "candidate-build-receipt.json": c.CANDIDATE_BUILD_RECEIPT_SHA,
        "candidate-source-receipt.json": c.CANDIDATE_SOURCE_RECEIPT_SHA,
    }
    for name, path in files.items():
        c.check_sha(path, pins[name])
    c.check_sha(a / "t1-roleview-i15-runtime-v4/src/program/generate.cpp", c.CANDIDATE_SOURCE_SHA)
    original_receipt = a / "i15-release-preparation/actual-build/source-receipt.json"
    c.check_sha(original_receipt, c.BASE_SOURCE_RECEIPT_SHA)
    base = c.read(files["base-manifest.json"])
    c.require(base["commit"] == c.BASE_COMMIT and base["tree"] == c.BASE_TREE, "base manifest identity")
    c.entries_by_path(base["entries"])
    cfg = c.read(files["configure.json"])
    c.validate_configure(cfg)
    original = c.read(original_receipt)
    source = c.read(files["candidate-source-receipt.json"])
    build = c.read(files["candidate-build-receipt.json"])
    c.require(original["commit"] == c.BASE_COMMIT and original["tree"] == c.BASE_TREE and
              original["image"] == c.IMAGE and original["configure"] == cfg, "I15 configure provenance mismatch")
    c.require(source["configure"] == cfg and source["candidate"] == {c.RUNTIME_PATH: c.CANDIDATE_SOURCE_SHA}
              and source["image"] == c.IMAGE and source["base_manifest_sha256"] == c.BASE_MANIFEST_SHA,
              "isolated v4 source provenance mismatch")
    c.require(build["ELF"] == c.EXPECTED_ELF and build["base_ELF"] == c.BASE_ELF and
              build["libraries"] == c.LIBRARIES and build["all_existing_libraries_byte_identical"] is True and
              build["source_receipt_sha256"] == c.CANDIDATE_SOURCE_RECEIPT_SHA, "isolated v4 binary provenance mismatch")
    return files, base


def canonical_entries(commit):
    """Track every blob, then hash Git archive's committed-attribute materialization."""
    records = git("ls-tree", "-r", "-z", "--full-tree", commit).split(b"\0")
    tree = []
    for row in records:
        if not row:
            continue
        meta, name = row.split(b"\t", 1)
        mode, kind, oid = meta.decode("ascii").split()
        path = name.decode("utf-8")
        c.relative_path(path)
        c.require(kind == "blob" and mode in ("100644", "100755", "120000"),
                  "unsupported canonical Git object: " + path)
        c.require(c.is_digest(oid, 40), "invalid blob object id")
        tree.append((path, mode, oid))
    cache, result = {}, []
    proc = subprocess.Popen(["git", "-C", str(c.NC_REPO), "cat-file", "--batch"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for path, mode, oid in sorted(tree):
            if oid not in cache:
                proc.stdin.write((oid + "\n").encode())
                proc.stdin.flush()
                header = proc.stdout.readline().decode("ascii").strip().split()
                c.require(len(header) == 3 and header[0] == oid and header[1] == "blob",
                          "git cat-file did not return the requested blob")
                size = int(header[2])
                h = hashlib.sha256()
                remaining = size
                while remaining:
                    chunk = proc.stdout.read(min(1024 * 1024, remaining))
                    c.require(bool(chunk), "truncated git blob")
                    remaining -= len(chunk)
                    h.update(chunk)
                c.require(proc.stdout.read(1) == b"\n", "invalid git batch record terminator")
                cache[oid] = (size, h.hexdigest())
            size, digest = cache[oid]
            result.append({"path": path, "mode": mode, "bytes": size, "sha256": digest, "git_blob": oid})
        proc.stdin.close()
        c.require(proc.wait(timeout=30) == 0, "git cat-file failed")
        c.require(not proc.stderr.read(), "git cat-file emitted unexpected diagnostics")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()
    raw = c.entries_by_path(result)
    materialized = {}
    proc = subprocess.Popen(
        ["git", "-C", str(c.NC_REPO), "-c", "core.attributesFile=/dev/null",
         "archive", "--format=tar", commit],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        # Deliberately omit --worktree-attributes. I15's committed *.bat eol=crlf
        # rule makes ten Windows files differ from LF blobs; archive bytes are
        # exactly what the frozen physical I15 source manifest records.
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            for member in archive:
                if member.isdir():
                    continue
                name = member.name
                c.relative_path(name)
                c.require(name in raw and name not in materialized, "archive path missing/duplicated in Git tree")
                if member.issym():
                    data = os.fsencode(member.linkname)
                    size, digest, mode = len(data), hashlib.sha256(data).hexdigest(), "120000"
                else:
                    c.require(member.isfile(), "unsupported canonical archive entry")
                    mode = "100755" if member.mode & 0o111 else "100644"
                    source = archive.extractfile(member)
                    c.require(source is not None, "cannot read canonical archive member")
                    h, size = hashlib.sha256(), 0
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                        size += len(chunk)
                    c.require(size == member.size, "canonical archive member truncated")
                    digest = h.hexdigest()
                c.require(mode == raw[name]["mode"], "archive/Git mode mismatch")
                materialized[name] = {
                    "path": name, "mode": mode, "bytes": size, "sha256": digest,
                    "git_blob": raw[name]["git_blob"],
                    "git_blob_bytes": raw[name]["bytes"],
                    "git_blob_sha256": raw[name]["sha256"],
                }
        # Drain trailing tar padding before waiting for a successful archive process.
        while proc.stdout.read(1024 * 1024):
            pass
        c.require(proc.wait(timeout=30) == 0, "git archive failed")
        c.require(not proc.stderr.read(), "git archive emitted unexpected diagnostics")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()
    c.require(set(materialized) == set(raw), "archive omitted canonical paths")
    result = [materialized[name] for name in sorted(materialized)]
    c.entries_by_path(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", help="Exact 40-hex canonical commit already selected in the local main ref")
    parser.add_argument("--main-ref", default="refs/remotes/origin/main",
                        choices=("refs/remotes/origin/main", "refs/heads/main"))
    parser.add_argument("--check-inputs", action="store_true", help="Read pinned donors only; do not freeze any output")
    args = parser.parse_args()
    c.require(not sys.flags.optimize, "do not run with Python -O")
    c.require(D == c.NC_ARTIFACTS / "t1-pw2-release-preparation-v1", "NC preparation path changed")
    files, base = fixed_inputs()
    if args.check_inputs:
        c.require(args.commit is None, "--check-inputs does not select/freeze a canonical commit")
        print(json.dumps({"status": "T1_V4_PREPARATION_INPUTS_CHECKED_ONLY",
                          "base_commit": c.BASE_COMMIT, "base_files": len(base["entries"]),
                          "candidate_source": c.CANDIDATE_SOURCE_SHA, "expected_ELF": c.EXPECTED_ELF,
                          "configure_sha256": c.CONFIGURE_SHA, "libraries": c.LIBRARIES,
                          "source_bundle_created": False, "build_started": False,
                          "GPU_qualified": False, "production_promoted": False}, indent=2))
        return
    c.require(c.is_digest(args.commit, 40), "--commit must be an explicit 40-hex commit")
    commit = args.commit
    c.require(git("rev-parse", "--verify", commit + "^{commit}").decode().strip() == commit,
              "argument is not the selected commit object")
    main_oid = git("rev-parse", "--verify", args.main_ref + "^{commit}").decode().strip()
    c.require(main_oid == commit, "selected commit is not the exact local main ref; no fetch/push is performed here")
    subprocess.run(["git", "-C", str(c.NC_REPO), "merge-base", "--is-ancestor", c.BASE_COMMIT, commit],
                   check=True, timeout=30)
    tree = git("rev-parse", commit + "^{tree}").decode().strip()
    entries = canonical_entries(commit)
    changed = c.validate_tree_delta(base, entries)
    git_changed = sorted(p.decode("utf-8") for p in
                         git("diff", "--no-ext-diff", "--no-textconv", "--no-renames",
                             "--name-only", "-z", c.BASE_COMMIT, commit, "--").split(b"\0") if p)
    c.require(changed == git_changed, "Git change list and full manifest disagree")
    patch = git("diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-renames",
                "--src-prefix=a/", "--dst-prefix=b/", c.BASE_COMMIT, commit, "--")
    c.require(bool(patch), "empty canonical source delta")
    selection = {
        "commit": commit, "tree": tree, "base_commit": c.BASE_COMMIT,
        "local_main_ref": args.main_ref, "local_main_ref_oid": main_oid,
        "remote_publication_checked_by_this_script": False,
        "source_origin": "git ls-tree/cat-file identity plus git archive with committed attributes",
        "archive_worktree_attributes_enabled": False,
        "worktree_bytes_used": False,
        "worktree_status_observed": git("status", "--short", "--untracked-files=no").decode().splitlines(),
        "runtime_changed_paths": [c.RUNTIME_PATH],
        "documentation_paths_allowed": sorted(c.DOCUMENT_PATHS),
        "curated_results_prefix_allowed": c.CURATED_PREFIX,
    }
    payload = {name: path.read_bytes() for name, path in files.items()}
    payload["source.diff"] = patch
    payload["canonical-selection.json"] = c.json_bytes(selection)
    manifest = {
        "schema": "canonical-t1-roleview-v4-source-v1",
        "status": "CANONICAL_SOURCE_SELECTED_NOT_BUILT_NOT_QUALIFIED",
        "commit": commit, "tree": tree, "base_commit": c.BASE_COMMIT, "base_tree": c.BASE_TREE,
        "entries": entries, "changed_paths": changed,
        "payload_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(payload.items())},
        "configure_sha256": c.CONFIGURE_SHA, "expected_ELF": c.EXPECTED_ELF,
        "expected_libraries": c.LIBRARIES, "image": c.IMAGE,
        "source_materialization": "git archive; Git blob hashes also recorded",
        "GPU_qualified": False, "production_promoted": False,
        "candidate_evidence_kind": "isolated CPU build byte identity; hardware gates remain separate",
    }
    payload["manifest.json"] = c.json_bytes(manifest)
    manifest_digest = hashlib.sha256(payload["manifest.json"]).hexdigest()
    c.validate_packet(payload, commit, manifest_digest)
    tool_data = {name: (D / name).read_bytes() for name in c.TOOL_FILES}
    for name in c.TOOL_FILES:
        if name.endswith(".py"):
            compile(tool_data[name], name, "exec", dont_inherit=True)
    tools_manifest = {
        "schema": "canonical-t1-roleview-v4-build-tools-v1",
        "commit": commit, "source_manifest_sha256": manifest_digest,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(tool_data.items())},
        "GPU_qualified": False, "production_promoted": False,
    }
    tool_data["build-tools-manifest.json"] = c.json_bytes(tools_manifest)
    tools_digest = hashlib.sha256(tool_data["build-tools-manifest.json"]).hexdigest()
    out = D / ("canonical-" + commit[:12])
    c.require(not out.exists() and not out.is_symlink(), "refusing to overwrite an existing frozen packet")
    out.mkdir()
    (out / "payload").mkdir()
    (out / "tools").mkdir()
    for name, data in payload.items():
        c.write_bytes(out / "payload" / name, data)
    for name, data in tool_data.items():
        c.write_bytes(out / "tools" / name, data)
    source_archive = out / ("main-t1-roleview-v4-" + commit[:12] + "-delta.tar.gz")
    tools_archive = out / ("main-t1-roleview-v4-" + commit[:12] + "-tools.tar.gz")
    c.deterministic_tar(source_archive, payload)
    c.deterministic_tar(tools_archive, tool_data)
    c.require(c.read_flat_tar(source_archive, c.PAYLOAD_NAMES) == payload, "source archive readback differs")
    c.require(c.read_flat_tar(tools_archive, set(tool_data)) == tool_data, "tool archive readback differs")
    remote_tools = c.REMOTE_ROOT / ("t1-canonical-v4-" + commit[:12] + "-tools")
    result = {
        "status": "CANONICAL_T1_V4_PACKETS_PREPARED_NOT_BUILT_NOT_QUALIFIED",
        "commit": commit, "tree": tree, "source_directory": str(out),
        "files": len(entries), "changed_paths": changed, "worktree_bytes_used": False,
        "source_archive": str(source_archive), "source_archive_sha256": c.sha(source_archive),
        "source_manifest_sha256": manifest_digest,
        "tools_archive": str(tools_archive), "tools_archive_sha256": c.sha(tools_archive),
        "build_tools_manifest_sha256": tools_digest,
        "remote_source_archive": str(c.REMOTE_ROOT / source_archive.name),
        "remote_tools_directory": str(remote_tools),
        "cpu_build_argv_prefix_for_root_review": [
            "python3", "-B", str(remote_tools / "build_main_t1_v4_delta.py"),
            "--commit", commit, "--archive-sha256", c.sha(source_archive),
            "--manifest-sha256", manifest_digest, "--tools-manifest-sha256", tools_digest,
        ],
        "required_launch_proof_arguments": ["--root-proof", "ABSOLUTE_STAGED_ROOT_PROOF_PATH",
                                           "--root-proof-sha256", "ROOT_PROOF_SHA256"],
        "launch_requires_completed_root_proof": True,
        "expected_ELF": c.EXPECTED_ELF, "expected_libraries": c.LIBRARIES,
        "GPU_qualified": False, "production_promoted": False,
    }
    c.put(out / "source-inputs.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
