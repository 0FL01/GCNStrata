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
import hc_policy as hp

D = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", "-C", str(c.NC_REPO), *args], timeout=120)


def fixed_inputs():
    a = c.NC_ARTIFACTS
    files = {
        "base-manifest.json": a / "i15-release-preparation/source-bundle/payload/manifest.json",
        "configure.json": a / "i15-release-preparation/source-bundle/payload/configure.json",
        "candidate-source-pins.json": a / "t1-hc-short-i15-runtime-v5/source-pins.json",
        "candidate.patch": a / "t1-hc-short-i15-runtime-v5/candidate.patch",
        "candidate-build-receipt.json": a / "t1-hc-short-i15-runtime-v5-build-receipt.json",
        "candidate-source-receipt.json": a / "t1-hc-short-i15-runtime-v5-source-receipt.json",
        "inherited-r1-root-proof.json": a / "t1-pw2-release-preparation-v1/root-qualification.json",
    }
    pins = {
        "base-manifest.json": c.BASE_MANIFEST_SHA,
        "configure.json": c.CONFIGURE_SHA,
        "candidate-source-pins.json": c.CANDIDATE_PINS_SHA,
        "candidate.patch": c.CANDIDATE_PATCH_SHA,
        "candidate-build-receipt.json": c.CANDIDATE_BUILD_RECEIPT_SHA,
        "candidate-source-receipt.json": c.CANDIDATE_SOURCE_RECEIPT_SHA,
        "inherited-r1-root-proof.json": hp.R1_ROOT_PROOF_SHA,
    }
    for name, path in files.items():
        c.check_sha(path, pins[name])
    for name, digest in hp.RUNTIME_SOURCES.items():
        c.check_sha(a / "t1-hc-short-i15-runtime-v5" / name, digest)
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
    c.require(source["configure"] == cfg and source["candidate"] == hp.RUNTIME_SOURCES
              and source["image"] == c.IMAGE and source["base_manifest_sha256"] == c.BASE_MANIFEST_SHA,
              "isolated v5 source provenance mismatch")
    c.require(build["ELF"] == c.EXPECTED_ELF and build["base_ELF"] == c.BASE_ELF and
              build["libraries"] == c.LIBRARIES and build["only_prefill_library_changed"] is True and build["existing_N4_kernel_object_byte_identical"] is True and build["N4_kernel_object_sha256"] == hp.N4_SHA and
              build["source_receipt_sha256"] == c.CANDIDATE_SOURCE_RECEIPT_SHA, "isolated v5 binary provenance mismatch")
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
                        choices=("refs/remotes/origin/main",))
    parser.add_argument("--check-inputs", action="store_true", help="Read pinned donors only; do not freeze any output")
    parser.add_argument("--root-proof")
    parser.add_argument("--root-proof-sha256")
    args = parser.parse_args()
    c.require(not sys.flags.optimize, "do not run with Python -O")
    c.require(D == c.NC_ARTIFACTS / "t1-hc-release-preparation-v1.draft", "NC preparation path changed")
    files, base = fixed_inputs()
    if args.check_inputs:
        c.require(args.commit is None and args.root_proof is None and args.root_proof_sha256 is None, "--check-inputs does not select/freeze a canonical commit or proof")
        print(json.dumps({"status": "T1_HC_V5_PREPARATION_INPUTS_CHECKED_ONLY",
                          "base_commit": c.BASE_COMMIT, "base_files": len(base["entries"]),
                          "candidate_sources": hp.RUNTIME_SOURCES, "expected_ELF": c.EXPECTED_ELF,
                          "configure_sha256": c.CONFIGURE_SHA, "libraries": c.LIBRARIES,
                          "source_bundle_created": False, "build_started": False,
                          "GPU_qualified": False, "production_promoted": False}, indent=2))
        return
    c.require(c.is_digest(args.commit, 40), "--commit must be an explicit 40-hex commit")
    commit = args.commit
    c.require(args.root_proof and c.is_digest(args.root_proof_sha256), "explicit completed root proof and hash required")
    proof_path = Path(args.root_proof)
    c.require(proof_path.is_absolute() and proof_path.is_file() and not proof_path.is_symlink(), "root proof path must be regular absolute")
    c.check_sha(proof_path, args.root_proof_sha256)
    hp.validate_proof(c.read(proof_path), c.PRODUCTION_ENV)
    c.require(git("rev-parse", "--verify", commit + "^{commit}").decode().strip() == commit,
              "argument is not the selected commit object")
    main_oid = git("rev-parse", "--verify", args.main_ref + "^{commit}").decode().strip()
    c.require(main_oid == commit, "selected commit is not the exact local main ref; no fetch/push is performed here")
    published = git("ls-remote", "--exit-code", "origin", "refs/heads/main").decode().splitlines()
    c.require(published == [commit + "\trefs/heads/main"], "explicit commit is not the published origin/main")
    subprocess.run(["git", "-C", str(c.NC_REPO), "merge-base", "--is-ancestor", hp.R1_COMMIT, commit], check=True, timeout=30)
    subprocess.run(["git", "-C", str(c.NC_REPO), "merge-base", "--is-ancestor", c.BASE_COMMIT, commit],
                   check=True, timeout=30)
    tree = git("rev-parse", commit + "^{tree}").decode().strip()
    entries = canonical_entries(commit)
    changed = c.validate_tree_delta(base, entries)
    actual_entries = c.entries_by_path(entries)
    for path, pinned in hp.CURATED_SOURCE_PINS.items():
        c.require(path in actual_entries and all(actual_entries[path][k] == v for k,v in pinned.items()),
                  "reviewed large curated blob bytes/mode/hash differ on selected commit: " + path)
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
        "remote_publication_checked_by_this_script": True, "remote_published_main_oid": commit,
        "source_origin": "git ls-tree/cat-file identity plus git archive with committed attributes",
        "archive_worktree_attributes_enabled": False,
        "worktree_bytes_used": False,
        "worktree_status_observed": git("status", "--short", "--untracked-files=no").decode().splitlines(),
        "runtime_changed_paths": sorted(hp.RUNTIME_SOURCES),
        "documentation_paths_allowed": sorted(c.DOCUMENT_PATHS),
        "curated_results_prefix_allowed": c.CURATED_PREFIX,
    }
    payload = {name: path.read_bytes() for name, path in files.items()}
    payload["root-proof.json"] = proof_path.read_bytes()
    payload["source.diff"] = patch
    payload["canonical-selection.json"] = c.json_bytes(selection)
    manifest = {
        "schema": "canonical-t1-hc-v5-source-v1",
        "status": "CANONICAL_SOURCE_SELECTED_NOT_BUILT_NOT_QUALIFIED",
        "commit": commit, "tree": tree, "base_commit": c.BASE_COMMIT, "base_tree": c.BASE_TREE,
        "entries": entries, "changed_paths": changed,
        "payload_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(payload.items())},
        "root_qualification_proof_sha256": args.root_proof_sha256,
        "configure_sha256": c.CONFIGURE_SHA, "expected_ELF": c.EXPECTED_ELF,
        "expected_libraries": c.LIBRARIES, "image": c.IMAGE,
        "source_materialization": "git archive; Git blob hashes also recorded",
        "GPU_qualified": False, "production_promoted": False,
        "candidate_evidence_kind": "isolated CPU build byte identity; hardware gates remain separate",
    }
    payload["manifest.json"] = c.json_bytes(manifest)
    manifest_digest = hashlib.sha256(payload["manifest.json"]).hexdigest()
    for name,data in payload.items():
        c.require(len(data) <= (256 if name == "source.diff" else 32) * 1024 * 1024,
                  "actual packet member exceeds reviewed bound before freeze: " + name)
    c.validate_packet(payload, commit, manifest_digest)
    tool_data = {name: (D / name).read_bytes() for name in c.TOOL_FILES}
    for name in c.TOOL_FILES:
        if name.endswith(".py"):
            compile(tool_data[name], name, "exec", dont_inherit=True)
    tools_manifest = {
        "schema": "canonical-t1-hc-v5-build-tools-v1",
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
    source_archive = out / ("main-t1-hc-v5-" + commit[:12] + "-delta.tar.gz")
    tools_archive = out / ("main-t1-hc-v5-" + commit[:12] + "-tools.tar.gz")
    c.deterministic_tar(source_archive, payload)
    c.deterministic_tar(tools_archive, tool_data)
    c.require(c.read_flat_tar(source_archive, c.PAYLOAD_NAMES) == payload, "source archive readback differs")
    c.require(c.read_flat_tar(tools_archive, set(tool_data)) == tool_data, "tool archive readback differs")
    remote_tools = c.REMOTE_ROOT / ("t1-canonical-hc-v5-" + commit[:12] + "-tools-v1")
    result = {
        "status": "CANONICAL_T1_HC_V5_PACKETS_PREPARED_NOT_BUILT_NOT_QUALIFIED",
        "commit": commit, "tree": tree, "source_directory": str(out),
        "files": len(entries), "changed_paths": changed, "worktree_bytes_used": False,
        "source_archive": str(source_archive), "source_archive_sha256": c.sha(source_archive),
        "source_manifest_sha256": manifest_digest,
        "tools_archive": str(tools_archive), "tools_archive_sha256": c.sha(tools_archive),
        "build_tools_manifest_sha256": tools_digest,
        "remote_source_archive": str(c.REMOTE_ROOT / source_archive.name),
        "remote_tools_directory": str(remote_tools),
        "cpu_build_argv_prefix_for_root_review": [
            "python3", "-B", str(remote_tools / "build_main_hc_v5_delta.py"),
            "--commit", commit, "--archive-sha256", c.sha(source_archive),
            "--manifest-sha256", manifest_digest, "--tools-manifest-sha256", tools_digest,
        ],
        "required_launch_proof_arguments": ["--root-proof", "ABSOLUTE_STAGED_ROOT_PROOF_PATH",
                                           "--root-proof-sha256", "ROOT_PROOF_SHA256"],
        "launch_requires_completed_root_proof": True,
        "expected_ELF": c.EXPECTED_ELF, "expected_libraries": c.LIBRARIES,
        "GPU_qualified": False, "production_promoted": False,
    }
    production_data = {name: (D / name).read_bytes() for name in c.PRODUCTION_TOOL_FILES}
    production_manifest = {"schema":"stock-t1-hc-v5-production-tools-v1", "commit":commit,
        "root_qualification_sha256":args.root_proof_sha256,
        "selected_R1_deployed_sha256":"2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133",
        "files":{name:hashlib.sha256(data).hexdigest() for name,data in sorted(production_data.items())}}
    production_data["production-tools-manifest.json"] = c.json_bytes(production_manifest)
    production_archive = out / ("main-t1-hc-v5-" + commit[:12] + "-production-tools.tar.gz")
    (out / "production-tools").mkdir()
    for name,data in production_data.items(): c.write_bytes(out / "production-tools" / name,data)
    c.deterministic_tar(production_archive,production_data)
    c.require(c.read_flat_tar(production_archive,set(production_data)) == production_data, "production tools readback differs")
    result.update(production_tools_archive=str(production_archive),production_tools_archive_sha256=c.sha(production_archive),
        production_tools_manifest_sha256=hashlib.sha256(production_data["production-tools-manifest.json"]).hexdigest(),
        remote_production_tools_directory=str(c.REMOTE_ROOT / ("t1-hc-production-tools-"+commit[:8]+"-v1")),
        root_qualification_proof_sha256=args.root_proof_sha256,published_origin_main_verified=True,
        selected_R1_binding_required=True,automatic_latest_selection=False)
    c.put(out / "source-inputs.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
