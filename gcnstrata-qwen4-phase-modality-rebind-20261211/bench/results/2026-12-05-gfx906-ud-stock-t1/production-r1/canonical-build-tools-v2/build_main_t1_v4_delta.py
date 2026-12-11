#!/usr/bin/env python3
"""Root-launched canonical T1 v4 CPU build; no GPU devices, inference or production changes."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

import release_contract as c

D = Path(__file__).resolve().parent

# All nine archives are pinned from actual I15, isolated v4 and the failed v1 build.
ALL_STATIC_LIBRARIES = {'libstrata_core.a': '802101f2a0403c7ac2841ca6d18756e555f55ee8f407d2999fa738de1e906a47', 'libstrata_engine.a': 'fc06aa1ef5af20d774c0c9909201b304dc9ccba4b9c9a1cc3d26360174ee65e7', 'libstrata_kernels.a': 'bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1', 'libstrata_kernels_cpu.a': 'cb5853957c7913d551f06a578571b1d32404f036ce9435d781e3c4b1071537bc', 'libstrata_mmq.a': '57a56d013e90c12b75b3507f1212bcb5c4db113b7e7add04b960dc133f3a8966', 'libstrata_mmq_w4a4.a': '210bbf85ff3c5d6c6abedc1d2843b63081fd1ad8cd872c9ba957a610b129fe59', 'libstrata_prefill.a': '683dc2baad5fcbc806d339f66613a4250895c80ed5dd5587692775b45d684349', 'libstrata_qwen35.a': '83fdd69b62b2a5f1794cac6ebd1f3423e760f55cc5e1b86825948054c6dc6891', 'libstrata_spec.a': '5dcd4607589fd6377f7b4f31519abd560549d430ac6596afb1d122a118034452'}


def stopped(number, _frame):
    raise SystemExit(128 + number)


def verify_root_proof(path, digest):
    path = Path(path)
    c.require(path.is_absolute() and path.is_file() and not path.is_symlink(),
              "root proof must be an explicit regular absolute file")
    c.check_sha(path, digest)
    proof = c.read(path)
    c.require(proof.get("status") == "STOCK_T1_PW2_RUNTIME_BASELINE_ROOT_VERIFIED",
              "root qualification proof is not complete")
    c.require(proof.get("serving_elf") == c.EXPECTED_ELF and proof.get("base_elf") == c.BASE_ELF and
              proof.get("candidate_sources") == {c.RUNTIME_PATH: c.CANDIDATE_SOURCE_SHA},
              "root proof does not select this exact v4 candidate")
    c.require(isinstance(proof.get("gates"), dict) and bool(proof["gates"]),
              "root proof has no pinned gates")
    c.require(isinstance(proof.get("analysis"), dict) and
              {"baseline", "abba", "state", "agentops", "heldout"} <= set(proof["analysis"]),
              "root proof lacks required analyses")
    return path.read_bytes()


def verify_tools(commit, source_manifest_digest, tools_digest):
    c.check_sha(D / "build-tools-manifest.json", tools_digest)
    manifest = c.read(D / "build-tools-manifest.json")
    c.require(manifest.get("schema") == "canonical-t1-roleview-v4-build-tools-v1" and
              manifest.get("commit") == commit and manifest.get("source_manifest_sha256") == source_manifest_digest,
              "wrong frozen tool packet")
    c.require(set(manifest["files"]) == set(c.TOOL_FILES), "tool packet file set mismatch")
    for name, digest in manifest["files"].items():
        c.require("/" not in name, "tool packet path must be flat")
        c.check_sha(D / name, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tools-manifest-sha256", required=True)
    parser.add_argument("--root-proof", required=True)
    parser.add_argument("--root-proof-sha256", required=True)
    parser.add_argument("--attempt", default="v1", help="Unique new attempt suffix; existing directories are never reused")
    args = parser.parse_args()
    c.require(not sys.flags.optimize, "do not run with Python -O")
    c.require(os.uname().nodename.split(".")[0] == "amude", "this script is for root launch on amude only")
    c.require(c.is_digest(args.commit, 40), "invalid canonical commit")
    for digest in (args.archive_sha256, args.manifest_sha256, args.tools_manifest_sha256, args.root_proof_sha256):
        c.require(c.is_digest(digest), "invalid SHA256 argument")
    c.require(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", args.attempt) is not None, "unsafe attempt suffix")
    commit = args.commit
    expected_tools = c.REMOTE_ROOT / ("t1-canonical-v4-" + commit[:12] + "-tools-v2")
    c.require(D == expected_tools, "unexpected tool staging directory")
    verify_tools(commit, args.manifest_sha256, args.tools_manifest_sha256)
    proof_data = verify_root_proof(args.root_proof, args.root_proof_sha256)
    archive = c.REMOTE_ROOT / ("main-t1-roleview-v4-" + commit[:12] + "-delta.tar.gz")
    c.require(archive.is_file() and not archive.is_symlink(), "source archive must be a regular file")
    c.check_sha(archive, args.archive_sha256)
    payload = c.read_flat_tar(archive, c.PAYLOAD_NAMES)
    manifest, base_manifest, cfg = c.validate_packet(payload, commit, args.manifest_sha256)

    stem = "main-t1-roleview-v4-" + commit[:12] + "-" + args.attempt
    source = c.REMOTE_ROOT / (stem + "-source")
    delta = c.REMOTE_ROOT / (stem + "-delta")
    build = c.REMOTE_BUILDS / ("ud-t1-roleview-v4-main-" + commit[:12] + "-" + args.attempt + "-build")
    base_source = c.REMOTE_ROOT / "main-i15-source"
    base_build = c.REMOTE_BUILDS / "ud-loopfast-i15-build"
    isolated = c.REMOTE_BUILDS / "ud-t1-roleview-i15-runtime-v4-build"
    for path in (source, delta, build):
        c.require(not path.exists() and not path.is_symlink(), "refusing to reuse path: " + str(path))

    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    lock, build_owned, rc = None, False, 1
    production_before = None
    started = time.monotonic()

    def observe_production(label):
        helper = c.REMOTE_ROOT / "i15-release-tools/verify_selected_i15.py"
        c.check_sha(helper, c.I15_IDENTITY_VERIFIER_SHA)
        c.check_sha(helper.parent / "release_contract.py", c.I15_VERIFIER_CONTRACT_SHA)
        names = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"],
                                        text=True, timeout=20).splitlines()
        c.require(names == ["strata-api"], "CPU build requires sole selected strata-api container")
        out = build / ("production-" + label + ".json")
        subprocess.run([
            "python3", "-B", str(helper), "--release", c.I15_RELEASE,
            "--compose-sha256", c.I15_COMPOSE_SHA,
            "--qualification-sha256", c.I15_QUALIFICATION_SHA,
            "--config-sha256", c.I15_CONFIG_SHA,
            "--frontend-sha256", c.I15_FRONTEND_SHA, "--out", str(out),
        ], check=True, timeout=120)
        identity = c.read(out)
        c.require(identity["status"] == "ACTUAL_SELECTED_NATIVE_AND_PYTHON_IDENTITY_PASS" and
                  identity["actual_elf"] == c.BASE_ELF and identity["release"] == c.I15_RELEASE,
                  "selected production identity verifier returned another release")
        container = json.loads(subprocess.check_output(
            ["docker", "inspect", "strata-api"], text=True, timeout=20))[0]
        c.require(container["State"]["Running"] and container["State"]["Health"]["Status"] == "healthy",
                  "selected production is not healthy after identity check")
        record = {"container_id": container["Id"], "image_id": container["Image"],
                  "running_containers": names, "identity": identity}
        c.put(build / ("production-" + label + "-container.json"), record)
        return record

    try:
        # Same nonblocking exclusive coordination lock as I15 CPU builds.
        # This build never stops/restarts production and never passes GPU devices.
        lock = Path("/home/radneon/strata-rd/gpu.lock").open("rb")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A failed selected-production preflight may leave diagnostics in the
        # new build directory, but never creates the source or delta directory.
        build.mkdir()
        build_owned = True
        production_before = observe_production("before")
        c.check_sha(c.REMOTE_ROOT / "main-i15-delta-v1/manifest.json", c.BASE_MANIFEST_SHA)
        c.check_sha(base_build / "source-receipt.json", c.BASE_SOURCE_RECEIPT_SHA)
        c.check_sha(base_build / "strata", c.BASE_ELF)
        c.check_sha(isolated / "source-receipt.json", c.CANDIDATE_SOURCE_RECEIPT_SHA)
        c.check_sha(isolated / "strata", c.EXPECTED_ELF)
        base_receipt = c.read(base_build / "source-receipt.json")
        isolated_receipt = c.read(isolated / "source-receipt.json")
        c.require(base_receipt["configure"] == cfg == isolated_receipt["configure"] and
                  base_receipt["image"] == c.IMAGE == isolated_receipt["image"],
                  "original/isolated configure or image mismatch")
        for name, digest in c.LIBRARIES.items():
            c.check_sha(base_build / name, digest)
            c.check_sha(isolated / name, digest)
        image_id = subprocess.check_output(["docker", "image", "inspect", c.IMAGE, "--format", "{{.Id}}"],
                                           text=True, timeout=30).strip()
        c.require(image_id == c.IMAGE, "pinned compiler image is not locally available")
        base_parity = c.verify_filesystem_tree(base_source, base_manifest["entries"])
        delta.mkdir()
        for name, data in payload.items():
            c.write_bytes(delta / name, data)
        c.write_bytes(build / "root-proof.json", proof_data)
        shutil.copytree(base_source, source, symlinks=True)
        # No shell, external diff driver, checkout, reset or mutation of the I15 donor.
        apply = ["git", "-c", "core.autocrlf=false", "-c", "apply.whitespace=nowarn", "apply"]
        subprocess.run(apply + ["--check", str(delta / "source.diff")], cwd=source, check=True, timeout=120)
        subprocess.run(apply + [str(delta / "source.diff")], cwd=source, check=True, timeout=120)
        parity = c.verify_filesystem_tree(source, manifest["entries"])
        c.put(build / "source-tree-parity.json", {
            "commit": commit, "tree": manifest["tree"], "manifest_sha256": args.manifest_sha256,
            "base_manifest_sha256": c.BASE_MANIFEST_SHA, "base_tree_parity": base_parity,
            **parity, "all_files_identical_to_canonical_git_archive": True,
            "git_blob_identity_also_recorded_in_manifest": True,
            "Git_modes_include_executable_and_symlink_type": True,
        })
        c.put(build / "source-receipt.json", {
            "commit": commit, "tree": manifest["tree"], "base_commit": c.BASE_COMMIT, "base_tree": c.BASE_TREE,
            "archive_sha256": args.archive_sha256, "manifest_sha256": args.manifest_sha256,
            "base_manifest_sha256": c.BASE_MANIFEST_SHA, "build_tools_manifest_sha256": args.tools_manifest_sha256,
            "root_proof_sha256": args.root_proof_sha256,
            "candidate_source_receipt_sha256": c.CANDIDATE_SOURCE_RECEIPT_SHA,
            "image": c.IMAGE, "configure": cfg, "configure_sha256": c.CONFIGURE_SHA,
            "runtime_changed_paths": [c.RUNTIME_PATH], "changed_paths": manifest["changed_paths"],
            "source_directory": str(source), "build_directory": str(build),
            "GPU_devices_passed": False, "GPU_qualification_performed_by_this_build": False,
        })
        owner = "t1-v4-canonical-" + uuid.uuid4().hex
        docker = [
            "docker", "run", "--rm", "--pull", "never", "--network", "none",
            "--cpus=4", "--cpuset-cpus=16-19", "--memory=10g", "--memory-swap=10g",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", str(source) + ":/src:ro", "-v", str(build) + ":/build",
            "-v", "/home/radneon/strata-rd/q4_0-hybrid-db3a1857/deps/llama.cpp:/llama:ro",
            "-v", str(c.REMOTE_BUILDS / "ccache-tool") + ":/ccache-tool:ro",
            "-v", str(c.REMOTE_BUILDS / "ccache") + ":/ccache",
            "-e", "CCACHE_DIR=/ccache", "-e", "CCACHE_BASEDIR=/src", "-e", "CCACHE_COMPILERCHECK=content",
        ]
        c.require(not any(x == "--privileged" or x.startswith("--device") or "/dev/kfd" in x or "/dev/dri" in x
                          for x in docker), "unexpected GPU device/container permission")
        steps = []

        def cleanup_owned(name):
            probe = subprocess.run(["docker", "inspect", name], capture_output=True, text=True, timeout=20)
            if probe.returncode:
                return
            info = json.loads(probe.stdout)[0]
            c.require(info["Config"].get("Labels", {}).get("gcnstrata.rnd.owner") == owner,
                      "refusing cleanup of a foreign container")
            cid = info["Id"]
            subprocess.run(["docker", "stop", "--time", "15", cid], capture_output=True, timeout=25)
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=20)

        def call(command, index):
            name = owner + "-" + str(index)
            cmd = docker + [
                "--name", name, "--cidfile", str(build / f"build-step-{index}.cid"),
                "--label", "gcnstrata.rnd.owner=" + owner,
                "--entrypoint", command[0], c.IMAGE, *command[1:],
            ]
            c.put(build / f"build-step-{index}-command.json", {"argv": cmd, "GPU_devices_passed": False})
            begin = time.monotonic()
            try:
                subprocess.run(cmd, check=True, timeout=1200)
            except BaseException:
                cleanup_owned(name)
                raise
            steps.append({"index": index, "command": command, "exit": 0,
                          "elapsed_s": time.monotonic() - begin})

        call(cfg, 1)
        call(["cmake", "--build", "/build", "-j3", "--target", "strata"], 2)
        c.check_sha(build / "strata", c.EXPECTED_ELF)
        actual_names = {p.name for p in build.glob("libstrata_*.a")}
        c.require(actual_names == set(ALL_STATIC_LIBRARIES), "static library set differs from actual nine-library I15 inventory")
        complete_libraries = {name: c.sha(build / name) for name in sorted(ALL_STATIC_LIBRARIES)}
        c.require(complete_libraries == ALL_STATIC_LIBRARIES, "canonical archive bytes differ from pinned I15/v4 inventory")
        for donor in (base_build, isolated):
            c.require({p.name for p in donor.glob("libstrata_*.a")} == set(ALL_STATIC_LIBRARIES), "donor archive inventory changed")
            c.require({name: c.sha(donor / name) for name in sorted(ALL_STATIC_LIBRARIES)} == ALL_STATIC_LIBRARIES, "donor archive bytes changed")
        libraries = {name: c.sha(build / name) for name in sorted(c.LIBRARIES)}
        c.require(libraries == c.LIBRARIES, "canonical static libraries differ from I15/isolated v4")
        c.require(c.verify_filesystem_tree(source, manifest["entries"]) == parity,
                  "source tree changed during read-only build")
        production_after = observe_production("after")
        c.require(production_after == production_before,
                  "selected production container/native process/identity changed during CPU build")
        production_evidence = {
            "before_sha256": c.sha(build / "production-before.json"),
            "before_container_sha256": c.sha(build / "production-before-container.json"),
            "after_sha256": c.sha(build / "production-after.json"),
            "after_container_sha256": c.sha(build / "production-after-container.json"),
            "same_container_id": True, "same_kfd_pid": True,
            "same_selected_compose_config_qualification_and_ELF": True,
            "authenticated_health_before_and_after": True,
        }
        result = {
            "status": "CANONICAL_T1_V4_CPU_BUILD_BYTE_PARITY_PASS",
            "built": True, "commit": commit, "tree": manifest["tree"],
            "ELF": c.EXPECTED_ELF, "ELFs": {"strata": c.EXPECTED_ELF}, "libraries": libraries,
            "base_ELF": c.BASE_ELF, "isolated_v4_byte_identical": True,
            "all_four_libraries_byte_identical_to_I15": True,
            "all_nine_static_libraries_byte_identical_to_I15_and_isolated_v4": True,
            "complete_static_libraries": complete_libraries,
            "source_receipt_sha256": c.sha(build / "source-receipt.json"),
            "source_tree_sha256": c.sha(build / "source-tree-parity.json"),
            "source_archive_sha256": args.archive_sha256, "source_manifest_sha256": args.manifest_sha256,
            "build_tools_manifest_sha256": args.tools_manifest_sha256,
            "root_proof_sha256": args.root_proof_sha256,
            "image": c.IMAGE, "configure_sha256": c.CONFIGURE_SHA,
            "source_directory": str(source), "build_directory": str(build), "delta_directory": str(delta),
            "GPU_devices_passed": False, "GPU_qualification_performed_by_this_build": False,
            "production_promoted": False, "production_mutated": False,
            "production_before_after_evidence": production_evidence,
            "steps": steps, "elapsed_s": time.monotonic() - started,
        }
        c.put(build / "build-receipt.json", result)
        c.write_bytes(build / "build.sha256", "".join(
            digest + "  " + name + "\n"
            for name, digest in sorted({"strata": c.EXPECTED_ELF, **complete_libraries}.items())).encode())
        print(json.dumps(result, indent=2), flush=True)
        rc = 0
    except BaseException as exc:
        if isinstance(exc, SystemExit) and isinstance(exc.code, int):
            rc = exc.code
        traceback.print_exc()
        if production_before is not None:
            try:
                after_failure = observe_production("after-failure")
                c.put(build / "failure-production-parity.json", {
                    "same_identity_as_before": after_failure == production_before,
                    "before_sha256": c.sha(build / "production-before-container.json"),
                    "after_failure_sha256": c.sha(build / "production-after-failure-container.json"),
                    "build_failed": True,
                })
            except BaseException:
                traceback.print_exc()
    finally:
        if build_owned:
            c.write_bytes(build / "build.exit", (str(rc) + "\n").encode())
        if lock is not None:
            lock.close()
        print("BUILD_EXIT", rc, "elapsed_s", time.monotonic() - started, flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
