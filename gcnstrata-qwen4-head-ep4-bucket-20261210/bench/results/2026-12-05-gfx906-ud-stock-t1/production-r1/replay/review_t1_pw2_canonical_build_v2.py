#!/usr/bin/env python3
"""NC-only source/packet review. Never launches the builder, stager or hardware."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import tarfile

A = Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
D = A / 't1-pw2-release-preparation-v1/canonical-9b506394674a'
OUT = A / 't1-pw2-canonical-build-v2-independent-source-review.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned(path, digest):
    assert sha(path) == digest, str(path)


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    failure = D / 'failed-build-v1/root-analysis.json'
    builder = D / 'build-tools-v2/build_main_t1_v4_delta.py'
    old_builder = D / 'tools/build_main_t1_v4_delta.py'
    pinned(failure, '844947d8f41b686941cd2769da2af70070711a1cd2f137938499af3169da9ff6')
    pinned(builder, '0607269240ff204b03bbeb8a1b9297cf874acbccf7dab6c6c86d1faabece9e0f')
    pinned(old_builder, 'adf1f53be44f35b7316dc60a0f6b3a2f368edf78dd8509c0e872a374de993c46')
    f = json.loads(failure.read_text())
    assert f['status'] == 'FAILED_CANONICAL_BUILD_V1_PRESERVED_NINE_LIBRARY_INVENTORY_EXACT'
    assert f['original_exit'] == 1 and f['production_unchanged'] is True
    for name, info in f['files'].items():
        p = failure.parent / name
        assert p.stat().st_size == info['bytes'] and sha(p) == info['sha256'], name
    assert (failure.parent / 'build.exit').read_text() == '1\n'
    assert (failure.parent / 'production-before.json').read_bytes() == (failure.parent / 'production-after-failure.json').read_bytes()
    assert (failure.parent / 'production-before-container.json').read_bytes() == (failure.parent / 'production-after-failure-container.json').read_bytes()
    log = (failure.parent / 'launch-job.log').read_text()
    assert 'static library set differs from four-library I15 contract' in log
    inventories = list(f['inventory'].values())
    assert all(v['libraries'] == inventories[0]['libraries'] for v in inventories)
    nine = {n: v['sha256'] for n, v in inventories[0]['libraries'].items()}
    assert len(nine) == 9
    src = builder.read_text()
    tree = ast.parse(src)
    constant = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ALL_STATIC_LIBRARIES' for t in n.targets))
    assert ast.literal_eval(constant.value) == nine
    restored = replace_once(src, '\n# All nine archives are pinned from actual I15, isolated v4 and the failed v1 build.\nALL_STATIC_LIBRARIES = ' + repr(nine) + '\n', '')
    restored = replace_once(restored, 'commit[:12] + "-tools-v2")', 'commit[:12] + "-tools")')
    restored = replace_once(restored,
        '''c.require(actual_names == set(ALL_STATIC_LIBRARIES), "static library set differs from actual nine-library I15 inventory")
        complete_libraries = {name: c.sha(build / name) for name in sorted(ALL_STATIC_LIBRARIES)}
        c.require(complete_libraries == ALL_STATIC_LIBRARIES, "canonical archive bytes differ from pinned I15/v4 inventory")
        for donor in (base_build, isolated):
            c.require({p.name for p in donor.glob("libstrata_*.a")} == set(ALL_STATIC_LIBRARIES), "donor archive inventory changed")
            c.require({name: c.sha(donor / name) for name in sorted(ALL_STATIC_LIBRARIES)} == ALL_STATIC_LIBRARIES, "donor archive bytes changed")''',
        'c.require(actual_names == set(c.LIBRARIES), "static library set differs from four-library I15 contract")')
    restored = replace_once(restored,
        '"all_four_libraries_byte_identical_to_I15": True,\n            "all_nine_static_libraries_byte_identical_to_I15_and_isolated_v4": True,\n            "complete_static_libraries": complete_libraries,',
        '"all_four_libraries_byte_identical_to_I15": True,')
    restored = replace_once(restored, 'sorted({"strata": c.EXPECTED_ELF, **complete_libraries}.items())', 'sorted({"strata": c.EXPECTED_ELF, **libraries}.items())')
    assert restored.encode() == old_builder.read_bytes(), 'unreviewed builder changes'
    manifest_path = D / 'build-tools-v2/build-tools-manifest.json'
    pinned(manifest_path, 'de91d3932b378ad19b4d082b0a0cc9bff84ccd2853afc044d51627ac27915eed')
    manifest = json.loads(manifest_path.read_text())
    old_manifest = json.loads((D / 'tools/build-tools-manifest.json').read_text())
    assert set(manifest['files']) == set(old_manifest['files'])
    changed = []
    for name, digest in manifest['files'].items():
        pinned(D / 'build-tools-v2' / name, digest)
        if (D / 'build-tools-v2' / name).read_bytes() != (D / 'tools' / name).read_bytes():
            changed.append(name)
    assert changed == ['build_main_t1_v4_delta.py']
    inputs = json.loads((D / 'source-inputs-v2.json').read_text())
    prior = json.loads((D / 'source-inputs.json').read_text())
    for key in ('commit', 'tree', 'source_archive', 'source_archive_sha256', 'source_manifest_sha256', 'remote_source_archive', 'expected_ELF', 'expected_libraries'):
        assert inputs[key] == prior[key], key
    assert inputs['complete_static_libraries'] == nine
    assert inputs['attempt'] == 'v2'
    assert inputs['remote_tools_directory'].endswith('/t1-canonical-v4-9b506394674a-tools-v2')
    argv = inputs['cpu_build_argv_prefix_for_root_review']
    assert argv[:3] == ['python3', '-B', inputs['remote_tools_directory'] + '/build_main_t1_v4_delta.py']
    assert argv[argv.index('--attempt') + 1] == 'v2'
    assert argv[argv.index('--tools-manifest-sha256') + 1] == sha(manifest_path)
    pinned(inputs['source_archive'], inputs['source_archive_sha256'])
    archive = Path(inputs['tools_archive'])
    assert archive.stat().st_size == inputs['tools_archive_bytes']
    pinned(archive, inputs['tools_archive_sha256'])
    data = {}
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            assert member.isfile() and '/' not in member.name and member.name not in data and member.mode == 0o644
            data[member.name] = tar.extractfile(member).read()
    assert set(data) == set(manifest['files']) | {'build-tools-manifest.json'}
    assert all(blob == (D / 'build-tools-v2' / name).read_bytes() for name, blob in data.items())
    for p in (A / 'prepare_t1_pw2_canonical_build_v2.py', A / 'stage_t1_pw2_canonical_build_v2.py'):
        ast.parse(p.read_text(), filename=str(p))
    # Staging is reviewed as text only: never import or execute a top-level launcher.
    stage = (A / 'stage_t1_pw2_canonical_build_v2.py').read_text()
    assert "proof_sha='1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2'" in stage
    assert "(old/'job.exit').read_text().strip()=='1'" in stage
    assert 'fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)' in stage
    assert "env.pop('PYTHONOPTIMIZE',None)" in stage
    assert "--device" not in stage and 'stratactl' not in stage
    pins = {str(p): sha(p) for p in (builder, old_builder, manifest_path, failure,
        A / 'prepare_t1_pw2_canonical_build_v2.py', A / 'stage_t1_pw2_canonical_build_v2.py',
        D / 'source-inputs-v2.json', archive, D / 'build-tools-v2/release_contract.py')}
    report = {
        'status': 'CANONICAL_BUILD_V2_SOURCE_AND_PACKET_REVIEW_PASS_NOT_BUILD_EXECUTION',
        'blockers': [], 'source_pins': pins,
        'source_archive_sha256': inputs['source_archive_sha256'],
        'source_manifest_sha256': inputs['source_manifest_sha256'],
        'commit': inputs['commit'], 'expected_ELF': inputs['expected_ELF'],
        'reviewed_builder_change_only': ['versioned tools path', 'exact pinned nine-archive inventory in current and both donors', 'complete library receipt and build.sha256'],
        'other_five_tools_byte_identical': True, 'four_library_ABI_retained': True,
        'all_nine_pins': nine, 'actual_archive_hashes_here_verified_from_collected_root_inventory_only': True,
        'actual_remote_all_nine_hashes_rechecked_by_builder_before_PASS': True,
        'preserved_v1_failed_exit_and_fourteen_raw_files_verified': len(f['files']),
        'old_source_packet_byte_identical': True, 'tar_payloads_verified': len(data),
        'operations_review': {
            'builder_71_96': 'amude-only, Python -O rejected, exact tools/source/proof, new versioned source/delta/build paths',
            'builder_104_154': 'exclusive gpu.lock then actual selected I15 identity/auth/sole container before any source creation; original four donor libraries checked',
            'builder_158_185': 'complete paths/modes/bytes source tree equality; copy/apply to new source only; original source/config immutable',
            'builder_187_231': 'same image/configure, no network/GPU/privileged devices, source read-only, own CPU build containers only',
            'builder_232_279': 'ELF exact; all nine current/I15/v4 archives exact; original four-library receipt retained; source and selected production identity exact after build',
            'builder_282_301': 'failure diagnostics retain original nonzero exit; no selected-production stop/restore; own build cleanup retains label ownership',
            'stager': 'new tools-v2/launch-v2 under lock; exact source/proof; old exit1 preserved; lock released before CPU child reacquires, any competing lease causes fail-closed build admission'
        },
        'scope': {'remote_calls_executed': False, 'build_executed_by_reviewer': False, 'GPU_or_HTTP_executed': False, 'production_or_frozen_files_modified': False, 'qualification_or_deployment_claim': False}
    }
    if args.write:
        with OUT.open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write('\n')
        print(json.dumps({'status': report['status'], 'receipt': str(OUT), 'sha256': sha(OUT)}))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
