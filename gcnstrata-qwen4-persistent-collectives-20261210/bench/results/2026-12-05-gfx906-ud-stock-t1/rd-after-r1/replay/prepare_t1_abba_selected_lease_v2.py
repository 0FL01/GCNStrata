#!/usr/bin/env python3
"""Clone one pinned native ABBA packet onto the actual selected-T1 lease. NC only; no launch."""
from pathlib import Path
import argparse
import ast
import difflib
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile

sys.dont_write_bytecode = True
A = Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
KIT = A / 't1-selected-pw2-lease-r1-v2'
KIT_MANIFEST = '8f55612f3fdd3b1215e92cb9863344ef7023e9620c6ecffcc4128708aca423b0'
KIT_ARCHIVE = 'a2442df16390aab5e55c2d4f71cb6f1bc9108a1d83e380c977acddcb8d8cc8d3'
PINS = '76db772102686997e984d12235c9a66bf9b02fc659a0ebc5c060ed9260fe09c5'
SELECTED_ELF = '404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
DEPLOYED = '2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133'
SPECS = {
    'hc': ('t1-hc-short-pw2-abba-v1', 't1-hc-short-pw2-abba-v2',
           '475e749ced94769812c933f4e4e3393ce22371a00d2196d06df3c6bc5d0fce63',
           'aa9f4c03421f0747c8c28e829b1d1e79fb1ec6982bd074593a1a813d28e99299'),
    'profile': ('t1-profile-transplant-native-v1', 't1-profile-transplant-native-v2',
                '39e46fa117d0f9d2eb2726ef89dccddca14b06cb280cd5a8c1251ac48dcd3fee',
                '1608e2b9e92cc92dc14135e3233a8c932d515d084e6a5546c0c11eb3dc9d956a')
}
AMENDED = {'lease.sh', 'runtime.py', 'driver.py', 'README_RU.md', 'donor-provenance.json', 'source-review.json'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def blob(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()


def read(path):
    return json.loads(Path(path).read_text())


def checked(path, expected):
    assert Path(path).is_file() and not Path(path).is_symlink() and sha(path) == expected, str(path)


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def manifest_files(directory, expected):
    checked(directory / 'manifest.json', expected)
    manifest = read(directory / 'manifest.json')
    assert manifest['frozen'] is True
    for name, digest in manifest['files'].items():
        rel = Path(name)
        assert not rel.is_absolute() and '..' not in rel.parts
        checked(directory / rel, digest)
        assert oct((directory / rel).stat().st_mode & 0o777) == manifest['modes'][name], name
    return manifest


def tar_readback(path, directory, expected_names):
    found = set()
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            assert member.isfile() and member.name not in found and member.name in expected_names
            assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
            found.add(member.name)
            assert archive.extractfile(member).read() == (directory / member.name).read_bytes(), member.name
            assert member.mode == ((directory / member.name).stat().st_mode & 0o777), member.name
    assert found == set(expected_names)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind', required=True, choices=tuple(SPECS))
    args = ap.parse_args()
    assert not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE')
    old_name, name, old_manifest_sha, old_archive_sha = SPECS[args.kind]
    old, out = A / old_name, A / name
    work = A / (name + '-prepare')
    archive = A / (name + '-input.tar.gz')
    receipt_path = A / (name + '-input-receipt.json')
    assert not any(p.exists() or p.is_symlink() for p in (out, work, archive, receipt_path))
    prior = manifest_files(old, old_manifest_sha)
    prior_receipt = read(A / (old_name + '-input-receipt.json'))
    assert prior_receipt['name'] == old_name and prior_receipt['manifest_sha256'] == old_manifest_sha
    checked(A / (old_name + '-input.tar.gz'), old_archive_sha)
    tar_readback(A / (old_name + '-input.tar.gz'), old, set(prior['files']) | {'manifest.json'})
    checked(KIT / 'kit-manifest.json', KIT_MANIFEST)
    checked(KIT / 'lease-kit.tar.gz', KIT_ARCHIVE)
    checked(KIT / 't1-lease-pins.json', PINS)
    kit = read(KIT / 'kit-manifest.json')
    bound = read(KIT / 't1-lease-pins.json')
    assert kit['frozen'] and kit['selected_ELF'] == SELECTED_ELF and kit['deployed_sha256'] == DEPLOYED
    assert set(kit['files']) == {'lease.sh', 'lease-template.sha256', 't1_lease_runtime.py', 't1-lease-pins.json'}
    for member, digest in kit['files'].items():
        checked(KIT / member, digest)
    assert bound['selected']['ELF'] == SELECTED_ELF and bound['automatic_I15_fallback'] is False
    assert bound['deployed_sha256'] == DEPLOYED
    assert bound['protocol']['original_I15_lease_sha256'] == prior['files']['lease.sh']
    assert (KIT / 'lease-template.sha256').read_bytes() == (old / 'lease-template.sha256').read_bytes()
    # Kit tar has canonical 0644 modes. Verify content without changing the bind output modes.
    with tarfile.open(KIT / 'lease-kit.tar.gz', 'r:gz') as tf:
        seen = set()
        for m in tf:
            assert m.isfile() and m.name not in seen and m.name in set(kit['files'])
            seen.add(m.name)
            assert tf.extractfile(m).read() == (KIT / m.name).read_bytes()
        assert seen == set(kit['files'])
    work.mkdir()
    def put(rel, value):
        path = work / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob(value))
    def copy(source, rel):
        path = work / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, path)
    for member in prior['files']:
        copy(old / member, member)
    for member in ('manifest.json', 'driver.py', 'runtime.py', 'lease.sh', 'README_RU.md',
                   'donor-provenance.json', 'source-review.json', 'host-review.json'):
        copy(old / member, 'transport-donor-v1/' + member)
    copy(A / (old_name + '-input-receipt.json'), 'transport-donor-v1/input-receipt.json')
    for member in kit['files']:
        copy(KIT / member, member)
    copy(KIT / 'kit-manifest.json', 'lease-binding/kit-manifest.json')
    copy(KIT / 'lease-inputs.json', 'lease-binding/lease-inputs.json')
    copy(Path(__file__), 'inputs/prepare-selected-lease-v2.py')
    runtime = replace_once((work / 'runtime.py').read_text(), "m['schema']=='" + old_name + "'", "m['schema']=='" + name + "'")
    (work / 'runtime.py').write_text(runtime)
    assert replace_once(runtime, "m['schema']=='" + name + "'", "m['schema']=='" + old_name + "'").encode() == (old / 'runtime.py').read_bytes()
    driver = replace_once((work / 'driver.py').read_text(), 'inherited_I15_recovery_owned_by_lease=True', 'selected_T1_recovery_owned_by_lease=True')
    (work / 'driver.py').write_text(driver)
    assert replace_once(driver, 'selected_T1_recovery_owned_by_lease=True', 'inherited_I15_recovery_owned_by_lease=True').encode() == (old / 'driver.py').read_bytes()
    text = (old / 'README_RU.md').read_text()
    if args.kind == 'hc':
        text = replace_once(text,
            'Root проверяет packet/source/manifest перед staging и lease. Existing exclusive\nlease/idle/KFD/compact0/recovery и owned cleanup не меняются; no GPU/MI50/HTTP\nзапуска при подготовке. NaturalQUIT после последнего запроса, final I15 restore\nостаётся обязанностью прежней lease. Raw данные лежат в каждом arm/00-T1.\n',
            'Root проверяет packet/source/manifest перед staging и lease. Existing exclusive\nlease/idle/KFD/compact0 и owned cleanup сохранены. Versioned recovery возвращает\nфактически выбранный stock T1, описанный ниже. Подготовка не запускает GPU/MI50/HTTP.\nNaturalQUIT после последнего запроса. Raw данные лежат в каждом arm/00-T1.\n')
    else:
        text = replace_once(text, 'idle admission, naturalQUIT, owned cleanup и selected I15 recovery неизменны.',
                            'idle admission, naturalQUIT и owned cleanup сохранены; recovery теперь проверяет selected T1.')
    text += '\n## Version 2: привязка recovery к выбранному T1\n\n'
    text += ('Исходный frozen v1 сохранён. Эта версия меняет только transport/recovery,\n'
             'имя schema и metadata: экспериментальные wire/checks/host_check, все IDs,\n'
             'runtime command/admission, native args/env, build/source pins и oracles\n'
             'побайтно прежние. В driver изменено только имя поля о recovery.\n\n'
             'Четыре файла lease взяты byte-exact из t1-selected-pw2-lease-r1-v2;\n'
             'pins76db7721 / kit manifest8f55612f. Recovery target: commit9b506394674a,\n'
             'ELF404b3d41, qualificationb54a35d8, configb6bc36d5, compose3ca29cf1.\n'
             'Проверяются actual identity и authenticated idle до работы и после восстановления,\n'
             'включая проверку под gpu.lock. I15 остаётся явным ручным rollback;\n'
             'автоматического отката на него эта lease не делает. I15 paths в runtime\n'
             'по-прежнему обозначают immutable assets/build donors и исторические receipts.\n\n'
             'transport-donor-v1/ содержит прежние metadata/source review и lease как историю.\n'
             'host_check.py повторён на NC без изменения; transport-host-review.json\n'
             'проверяет точный delta и новый binding. Старые hardware/state результаты\n'
             'не становятся результатом этого ABBA. Нового аппаратного запуска здесь нет.\n')
    (work / 'README_RU.md').write_text(text)
    for p in work.rglob('*.py'):
        ast.parse(p.read_bytes(), filename=str(p.relative_to(work)))
    # Historical host checker has been read in full: only AST/sh -n, local command
    # construction and existing raw replay. No Docker/HTTP/SSH invocation.
    host = subprocess.run([sys.executable, '-B', str(work / 'host_check.py'), str(A)],
                          capture_output=True, text=True, timeout=60)
    if host.returncode:
        fail = A / (name + '-preparation-failure.json')
        with fail.open('xb') as f:
            f.write(blob({'status': 'NC_HOST_CLONE_PREPARATION_FAIL_NOT_FROZEN', 'stdout': host.stdout,
                          'stderr': host.stderr, 'code': host.returncode, 'GPU_or_remote_started': False}))
        raise RuntimeError(host.stderr or host.stdout)
    host_result = json.loads(host.stdout)
    assert host_result == read(old / 'host-review.json'), 'same host replay produced different evidence'
    # Preserve the old host receipt byte-exact; record the actual rerun separately.
    unchanged = {n: prior['files'][n] for n in prior['files'] if n not in AMENDED}
    for member, digest in unchanged.items():
        checked(work / member, digest)
    mode_changes = {n: {'v1': prior['modes'][n], 'v2': oct((work / n).stat().st_mode & 0o777)}
                    for n in prior['files'] if oct((work / n).stat().st_mode & 0o777) != prior['modes'][n]}
    assert set(mode_changes) <= set(kit['files']), mode_changes
    put('donor-provenance.json', {
        'status': 'VERSIONED_SELECTED_T1_LEASE_CLONE_PROVENANCE',
        'donor_packet': old_name, 'donor_manifest_sha256': old_manifest_sha,
        'donor_archive_sha256': old_archive_sha, 'donor_original_preserved': True,
        'original_donor_provenance_carried_at': 'transport-donor-v1/donor-provenance.json',
        'original_donor_provenance_sha256': prior['files']['donor-provenance.json'],
        'unchanged_original_files': unchanged,
        'original_mode_changes_only_kit_transport_files': mode_changes,
        'lease_kit': {'name': KIT.name, 'manifest_sha256': KIT_MANIFEST, 'archive_sha256': KIT_ARCHIVE,
                      'pins_sha256': PINS, 'files': kit['files']},
        'selected': bound['selected'], 'deployed_sha256': DEPLOYED,
        'runtime_policy_workload_oracles_source_build_unchanged': True,
        'automatic_I15_fallback': False, 'GPU_or_remote_started': False
    })
    put('source-review.json', {
        'status': 'NC_SELECTED_T1_TRANSPORT_CLONE_SOURCE_HOST_PASS', 'root_review_before_lease': True,
        'packet': name, 'donor': old_name, 'donor_manifest_sha256': old_manifest_sha,
        'carried_source_review': 'transport-donor-v1/source-review.json',
        'carried_source_review_sha256': prior['files']['source-review.json'],
        'runtime_py_only_delta': 'frozen manifest schema literal',
        'driver_py_only_delta': 'summary key inherited_I15_recovery_owned_by_lease to selected_T1_recovery_owned_by_lease',
        'wire_checks_command_env_args_input_ids_source_build_oracles_unchanged': True,
        'host_check_byte_identical_and_reexecuted': True,
        'selected_recovery_ELF': SELECTED_ELF, 'lease_pins_sha256': PINS,
        'original_four_lease_kit_files_byte_identical': True,
        'I15_assets_and_build_pins_remain_immutable_donors': True,
        'all_original_files_accounted_for': True,
        'new_kernel_math_model_precision_reserve_or_budget_change': False,
        'experiment_performance_or_quality_claim': False, 'GPU_or_remote_started': False
    })
    changed = {n: {'v1': prior['files'][n], 'v2': sha(work / n)}
               for n in prior['files'] if sha(work / n) != prior['files'][n]}
    assert set(changed) == AMENDED, set(changed)
    for member in ('runtime.py', 'driver.py'):
        diff = ''.join(difflib.unified_diff((old / member).read_text().splitlines(True),
                      (work / member).read_text().splitlines(True), fromfile='v1/' + member, tofile='v2/' + member))
        (work / ('transport-' + member + '.diff')).write_text(diff)
    put('transport-host-review.json', {
        'status': 'NC_VERSIONED_ABBA_SELECTED_T1_LEASE_HOST_PASS',
        'packet': name, 'source_packet_verified_files': len(prior['files']),
        'source_tar_members_verified': len(prior['files']) + 1,
        'unchanged_original_files': unchanged, 'changed_original_files': changed,
        'original_mode_changes_only_kit_transport_files': mode_changes,
        'no_original_payload_deleted': True, 'runtime_schema_only': True, 'driver_metadata_only': True,
        'host_checker_byte_identical': True, 'host_result_exact_to_donor': True, 'host_result': host_result,
        'kit_files_exact': kit['files'], 'kit_manifest_sha256': KIT_MANIFEST,
        'actual_deployment_receipt_sha256': DEPLOYED, 'selected_recovery_ELF': SELECTED_ELF,
        'old_I15_donor_and_new_T1_selected_roles_not_conflated': True,
        'no_model_GPU_MI50_HTTP_Docker_or_build_execution': True,
        'not_a_hardware_qualification_result': True
    })
    files = {str(p.relative_to(work)): sha(p) for p in sorted(work.rglob('*')) if p.is_file()}
    put('manifest.json', {'schema': name, 'frozen': True, 'files': files,
                         'modes': {n: oct((work / n).stat().st_mode & 0o777) for n in files}})
    work.rename(out)
    # Repeat the frozen() schema/file checks without calling preflight or any hardware function.
    snippet = 'import sys;sys.path.insert(0,sys.argv[1]);import runtime;m=runtime.frozen();print(len(m["files"]))'
    result = subprocess.run([sys.executable, '-B', '-c', snippet, str(out)],
                            capture_output=True, text=True, check=True, timeout=20)
    assert int(result.stdout.strip()) == len(files)
    with archive.open('xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as gz, tarfile.open(fileobj=gz, mode='w') as tf:
        for p in sorted(out.rglob('*')):
            if not p.is_file():
                continue
            info = tf.gettarinfo(str(p), arcname=str(p.relative_to(out)))
            info.uid = info.gid = 1000
            info.uname = info.gname = ''
            info.mtime = 0
            with p.open('rb') as stream:
                tf.addfile(info, stream)
    tar_readback(archive, out, set(files) | {'manifest.json'})
    manifest_files(old, old_manifest_sha)
    checked(A / (old_name + '-input.tar.gz'), old_archive_sha)
    for member, digest in kit['files'].items():
        checked(KIT / member, digest)
    receipt = {'name': name, 'sha256': sha(archive), 'bytes': archive.stat().st_size,
               'manifest_sha256': sha(out / 'manifest.json'), 'files': len(files), 'tar_members': len(files) + 1,
               'host_status': 'NC_VERSIONED_ABBA_SELECTED_T1_LEASE_HOST_PASS',
               'inherited_host_status': host_result['status'],
               'selected_recovery_ELF': SELECTED_ELF, 'lease_pins_sha256': PINS,
               'GPU_or_MI50_or_HTTP_started': False, 'root_review_before_lease': True}
    with receipt_path.open('xb') as stream:
        stream.write(blob(receipt))
    with (A / (name + '-frozen-readback.json')).open('xb') as stream:
        stream.write(blob({'status': 'NC_SELECTED_T1_LEASE_ABBA_CLONE_BYTES_MODES_READBACK_PASS', **receipt,
                           'preparer_sha256': sha(Path(__file__)), 'changed_original_files': changed,
                           'original_mode_changes_only_kit_transport_files': mode_changes,
                           'unchanged_original_file_count': len(unchanged), 'original_v1_and_kit_unchanged': True}))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
