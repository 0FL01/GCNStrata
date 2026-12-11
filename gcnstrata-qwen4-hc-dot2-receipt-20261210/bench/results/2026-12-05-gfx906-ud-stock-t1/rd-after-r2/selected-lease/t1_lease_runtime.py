#!/usr/bin/env python3
"""Pinned hooks for the existing exclusive native experiment lease.

No action occurs on import. Hardware commands are available only on amude, in
a frozen t1-* packet bound to an actual successful T1 deployment. This module
does not select a Compose file, change production policy, or fall back to I15.
"""
from pathlib import Path, PurePosixPath
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = Path('/home/radneon/strata-rd/ud-loopfast-20261203')
PROD = Path('/home/radneon/strata')
LAB = Path('/home/radneon/strata-rd/qwen38-looped-20261201')
GPU_LOCK = Path('/home/radneon/strata-rd/gpu.lock')
KFD = Path('/sys/class/kfd/kfd/proc')
GATE = Path('/home/radneon/strata-rd/loop-wave-20261202/policy/release/qual/lease.sh')
ORIGINAL_OUTER = Path('/home/radneon/strata-rd/loop-decode-impl/routes-final/run.sh')
ORIGINAL_INNER = LAB / 'decode-fast64-20261202T181846Z/run_loop_mtp_lab.sh'
ELF = '322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
SOURCE = '029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953'
# Historical template reconstruction pin; never reinterpret as the immediate rollback.
BASE_ELF = 'de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
ROLLBACK_ELF = '404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
ROLLBACK_COMMIT = '9b506394674ac6165c06005c78295221365a50fa'
COMMIT = '982eaa89ca79150e99f795ac1055e745a0afe242'
ROOT_PROOF_SHA = '7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e'
RUNTIME_SOURCES = {
    'src/program/generate.cpp': SOURCE,
    'src/prefill/prefill.cpp': '42c92cb0e442fa228469852bed4b81c4f2860a52057efaafd6fc270843d5fc5f',
    'include/strata/prefill/prefill.hpp': 'ba94250cc7a17c76796fa45def11571f8c36728bfc190717a8051b463a538f15',
}
HC_ENV_DELTA = {'STRATA_HC_BF16_N4_SHORT':'1','STRATA_HC_BF16_N4_DIRECT_SHORT':'1','STRATA_UD_T1_HC_N4_SHORT':'1'}
N4_SHA = '191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c'
TEMPLATE_SHA = 'cbbba773ee77e2dc52def75294392272706d4f5247f00252608c3777fe94f497'
OUTER_SHA = '1386468c926556c423079dd083aa7128a048655395312132719944fb737f9b35'
INNER_SHA = '9e78572d999b483e8c21e01c1e078e86a9868424a8ac75ce193ba6e8074019d2'
GENERATED_OUTER_SHA = '38e967a1ff66e38859208f555ed0aaf16bb9593a372833ff937779511c42ae39'
INTERMEDIATE_INNER_SHA = '21a522367928b763abcadd0c06236f96f680e6d8853cc89d9a8db35261053f7e'
BASELINE_INNER_SHA = '2908a9e8b60b8d29abf984fef2e431748fbf0ffcd662f7348d56b00a3cda9135'
BASELINE_LEASE_SHA = 'f1a7cd62195b77ab2672e38576550b4fbc90bb56250ec131d0c91eba4b617b9b'
OWNER_LABEL = 'strata.mtp-width-screen'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def put(path, value):
    with Path(path).open('x') as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def pinned(path, expected):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'not a regular pinned file: ' + str(path))
    require(sha(path) == expected, 'SHA256 mismatch: ' + str(path))


def replace_once(text, old, new):
    require(text.count(old) == 1, 'source anchor count changed: ' + old[:80])
    return text.replace(old, new, 1)


def baseline_inner(intermediate):
    """The exact existing baseline-v2 three edits; prove historical output SHA."""
    require(digest(intermediate) == INTERMEDIATE_INNER_SHA, 'original template inner materialization changed')
    text = intermediate.decode()
    old = '$(ls -A /sys/class/kfd/kfd/proc)'
    require(text.count(old) == 5, 'KFD read inventory changed')
    text = text.replace(old, '$(ls -A /sys/class/kfd/kfd/proc || echo unreadable-KFD)')
    text = replace_once(text, 'set -- --loop-adapter /loop.safetensors',
                        'set -- --no-prefill-borrow --loop-adapter /loop.safetensors')
    tail = 'cat "$lab/requests.jsonl"\ngrep -E '
    require(text.count(tail) == 1, 'ordinary footer source changed')
    text = text[:text.index(tail)] + 'echo "Stock T1 runs finished; see the lease result directory"\n'
    require(digest(text.encode()) == BASELINE_INNER_SHA, 'baseline-v2 inner not reproduced byte-exact')
    return text


def selected_inner(intermediate):
    """Minimal selected-production hooks; driver CLI/env and fences stay intact."""
    text = baseline_inner(intermediate)
    call = 'python3 -B "$T1_SELECTED_LEASE_SCRIPT" '
    pins = ' "$T1_SELECTED_LEASE_PINS_SHA" "$lab"'
    text = replace_once(text, 'flock -xn 9\ncd "$PROD"',
                        'flock -xn 9\n' + call + 'locked-preflight' + pins + '\ncd "$PROD"')
    text = replace_once(text, '        docker rm -f "$name" >/dev/null 2>&1 || :',
                        '        ' + call + 'cleanup-owned' + pins + ' "$name" || { echo "Owned container cleanup failed" >&2; exit 4; }')
    start = '        ./stratactl start >"$lab/restore.log" 2>&1 || { cat "$lab/restore.log"; exit 5; }'
    text = replace_once(text, start,
                        '        ' + call + 'before-restore' + pins + ' || exit 5\n' + start)
    text = replace_once(text, '        sha256sum -c "$lab/before.sha256"',
                        '        sha256sum -c "$lab/before.sha256"\n' +
                        '        ' + call + 'after-restore' + pins + ' || exit 5')
    stop = '''if ! ./stratactl stop; then
    docker inspect -f '{{.State.Running}}' strata-api | grep -qx true
    docker compose --env-file /home/radneon/llama/.env stop strata
fi
stopped=1'''
    replacement = '''if ! ./stratactl stop; then
    stop_state=0
    python3 -B "$T1_SELECTED_LEASE_SCRIPT" stop-failure "$T1_SELECTED_LEASE_PINS_SHA" "$lab" || stop_state=$?
    case "$stop_state" in
        10) stopped=1 ;; # confirmed fully stopped: the existing EXIT trap restores T1
        20) stopped=0 ;; # same selected production remains active: never force-stop it
        *) echo "STOP failed with an unproven state; no force-stop or experiment" >&2; exit 5 ;;
    esac
    exit 4
fi
stopped=1'''
    text = replace_once(text, stop, replacement)
    require('docker compose --env-file /home/radneon/llama/.env stop strata' not in text,
            'legacy production force-stop remains')
    require(text.count('unreadable-KFD') == 5, 'KFD fail-closed fence changed')
    require(text.count('flock -xn 9') == 1, 'exclusive lock changed')
    require('sha256sum -c "$lab/before.sha256"' in text, 'experiment/compose immutable check missing')
    return text.encode()


def selected_template(original):
    require(digest(original) == TEMPLATE_SHA, 'legacy template changed')
    text = original.decode()
    text = replace_once(text,
        'export BASE_ELF=dbe83a4efd35190b7d74da1b393fdcc373cfeeb73b549ceb16dab7cb4c45230a',
        'export BASE_ELF=' + ELF)
    call = 'exec sh outer.sh wave'
    text = replace_once(text, call,
        'python3 -B "$T1_SELECTED_LEASE_SCRIPT" materialize-generated "$T1_SELECTED_LEASE_PINS_SHA"\n' + call)
    return text.encode()


def lease_wrapper(pins_sha):
    require(re.fullmatch('[0-9a-f]{64}', pins_sha) is not None, 'invalid pins SHA')
    return ('''#!/bin/sh
# Versioned post-promotion T1 lease; existing template/outer/inner remain pinned.
set -eu
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
test "$(hostname -s)" = amude
test -r driver.py; test ! -e lease.exit; test ! -e last-run
export T1_SELECTED_LEASE_SCRIPT="$PWD/t1_lease_runtime.py"
export T1_SELECTED_LEASE_PINS_SHA=''' + pins_sha + '''
python3 -B "$T1_SELECTED_LEASE_SCRIPT" preflight "$T1_SELECTED_LEASE_PINS_SHA"
python3 -B "$T1_SELECTED_LEASE_SCRIPT" render "$T1_SELECTED_LEASE_PINS_SHA"
rc=0; sh run-lease.sh "${1:?build name}" >lease.log 2>&1 || rc=$?
python3 -B "$T1_SELECTED_LEASE_SCRIPT" finish "$T1_SELECTED_LEASE_PINS_SHA" "$rc" || rc=5
printf '%s\\n' "$rc" >lease.exit
exit "$rc"
''').encode()


def load_pins(expected):
    require(os.uname().nodename.split('.')[0] == 'amude', 'runtime hooks are for root launch on amude only')
    require(not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE'), 'Python optimization is forbidden')
    require(os.environ.get('HOME') == '/home/radneon', 'legacy template HOME changed')
    directory = Path(__file__).resolve().parent
    require(directory.parent == ROOT and re.fullmatch('t1-[a-z0-9-]+', directory.name), 'unexpected packet directory')
    pinned(directory / 't1-lease-pins.json', expected)
    pins = read(directory / 't1-lease-pins.json')
    require(pins['schema'] == 'actual-selected-stock-t1-hc-lease-v1', 'wrong lease schema')
    require(pins['selected']['ELF'] == ELF and pins['selected']['source_sha256'] == SOURCE, 'wrong T1 baseline')
    require(pins['automatic_I15_fallback'] is False, 'I15 automatic fallback is forbidden')
    require(pins['automatic_previous_baseline_fallback'] is False, 'automatic R1 rollback is forbidden inside an R2 experiment lease')
    require(pins['selected']['commit'] == COMMIT and pins['root_qualification_bundle_sha256'] == ROOT_PROOF_SHA,
            'wrong reviewed HC runtime/proof')
    for name, value in pins['kit_files'].items():
        require('/' not in name, 'nonflat kit file')
        pinned(directory / name, value)
    require(pins['kit_files']['t1_lease_runtime.py'] == sha(Path(__file__)), 'runtime self pin mismatch')
    require((directory / 'lease-template.sha256').read_text().strip() == TEMPLATE_SHA, 'template pin changed')
    return directory, pins


def check_packet(directory):
    manifest = read(directory / 'manifest.json')
    require(manifest['frozen'] is True, 'experiment packet is not frozen')
    require({'lease.sh', 't1_lease_runtime.py', 't1-lease-pins.json', 'lease-template.sha256', 'driver.py'} <= set(manifest['files']),
            'experiment manifest does not bind the new lease kit')
    for name, value in manifest['files'].items():
        rel = PurePosixPath(name)
        require(not rel.is_absolute() and '..' not in rel.parts and str(rel) == name, 'unsafe packet path')
        pinned(directory / name, value)


def binding_files(pins):
    for path, value in pins['remote_artifacts'].items():
        pinned(Path(path), value)
    selected = pins['selected']
    pinned(PROD / 'compose.yaml', selected['compose_sha256'])
    pinned(PROD / 'stratactl', pins['operator_sha256'])
    tools = Path(pins['production_tools_directory'])
    manifest = read(tools / 'production-tools-manifest.json')
    require(manifest['schema'] == 'stock-t1-hc-v5-production-tools-v1', 'wrong selected production tools schema')
    require(manifest['files'] == pins['production_tool_files'], 'production tools inventory changed')
    require(manifest['commit'] == COMMIT and manifest['root_qualification_sha256'] == ROOT_PROOF_SHA,
            'production tool candidate/proof binding changed')
    for name, value in manifest['files'].items():
        require('/' not in name and name not in ('.', '..'), 'unsafe tool filename')
        pinned(tools / name, value)
    release = Path(selected['release'])
    require(release.parent == PROD / 'releases', 'release escaped production releases')
    pinned(release / 'strata', ELF)
    q = read(release / 'qualification.json')
    require(q['status'] == 'STOCK_T1_HC_RELEASE_PREPARED_NOT_SELECTED' and q['elf'] == ELF,
            'immutable prepared qualification changed')
    require(q['commit'] == selected['commit'] and q['config_sha256'] == selected['config_sha256']
            and q['candidate_compose_sha256'] == selected['compose_sha256'], 'qualification identity mismatch')
    require(q['logical_layers'] == 48 and q['owners'] == 4 and q['loop_adapter'] is False,
            'not stock 48-layer T1')
    require(q['physical_expert_slots'] == [4271, 4026, 4098, 3549], 'selected placement changed')
    require(not q['T2_conversation_snapshots_imported'], 'T2 snapshots imported')
    require(q['base_elf'] == ROLLBACK_ELF and q['base_commit'] == ROLLBACK_COMMIT
            and q['build_base_elf'] == BASE_ELF, 'HC rollback/build-donor identities changed')
    require(q['runtime_sources'] == RUNTIME_SOURCES and q['N4_kernel_object_sha256'] == N4_SHA
            and q['HC_default_OFF'] is True and q['HC_production_opt_in'] == HC_ENV_DELTA,
            'HC runtime/source/opt-in policy changed')
    require(q['qualification_bundle_sha256'] == ROOT_PROOF_SHA,
            'selected HC root qualification changed')
    return selected


def sole_running():
    names = subprocess.check_output(['docker', 'ps', '--format', '{{.Names}}'], text=True, timeout=20).splitlines()
    require(names == ['strata-api'], 'selected production is not the sole running container')


def verify_selected(pins, out, status):
    selected = binding_files(pins)
    sole_running()
    tools = Path(pins['production_tools_directory'])
    argv = ['python3', '-B', str(tools / 'verify_selected_hc.py'),
            '--release', selected['release'], '--compose-sha256', selected['compose_sha256'],
            '--qualification-sha256', selected['qualification_sha256'],
            '--config-sha256', selected['config_sha256'], '--out', str(out)]
    with Path(status).open('x') as f:
        subprocess.run(argv, check=True, stdout=f, stderr=subprocess.STDOUT, timeout=120)
    identity = read(out)
    require(identity['status'] == 'ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS'
            and identity['actual_elf'] == ELF and identity['commit'] == selected['commit'],
            'selected verifier did not confirm this T1 baseline')
    return identity


def held_lock():
    # Descriptor9 is inherited from the pinned inner shell. Reassert the same
    # open-file-description lock, never acquire a second unrelated lease.
    a, b = os.fstat(9), GPU_LOCK.stat()
    require((a.st_dev, a.st_ino) == (b.st_dev, b.st_ino), 'inner descriptor9 is not gpu.lock')
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)


def lab_path(value):
    path = Path(value)
    require(path.parent == LAB and re.fullmatch('mtp-serve-run-[0-9]{8}-[0-9]{6}', path.name)
            and path.is_dir() and not path.is_symlink(), 'unexpected owned experiment directory')
    return path


def inspect_container(name):
    result = subprocess.run(['docker', 'inspect', name], capture_output=True, text=True, timeout=20)
    if result.returncode:
        require('no such object' in result.stderr.lower() or 'no such container' in result.stderr.lower(),
                'container state unavailable')
        return None
    values = json.loads(result.stdout)
    require(len(values) == 1, 'unexpected Docker inspect inventory')
    return values[0]


def cleanup_owned(lab, name):
    require(re.fullmatch('qwen38-loop-mtp-lab-[0-9]+', name), 'unexpected legacy-owned container name')
    state = inspect_container(name)
    if state is None:
        put(lab / 'lease-owned-cleanup.json', dict(container_already_absent=True, name=name))
        return
    matches = []
    for record in lab.rglob('container-owner.json'):
        require(not record.is_symlink(), 'symlinked ownership record')
        owner = read(record)
        if owner.get('name') != name:
            continue
        cidfile = Path(owner['cidfile'])
        require(cidfile == record.parent / 'container.cid' and not cidfile.is_symlink(), 'CID escaped owner directory')
        if not cidfile.is_file():
            continue
        cid = cidfile.read_text().strip()
        require(re.fullmatch('[0-9a-f]{64}', cid), 'invalid owned CID')
        if cid == state['Id'] and state['Name'] == '/' + name and state['Config'].get('Labels', {}).get(OWNER_LABEL) == owner['label']:
            matches.append(dict(cid=cid, owner_record=str(record), label=owner['label']))
    require(len(matches) == 1, 'refusing cleanup without unique CID/name/label proof from this run')
    # Same last-resort removal as the legacy EXIT trap, narrowed to proven CID.
    subprocess.run(['docker', 'rm', '-f', matches[0]['cid']], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=45)
    require(inspect_container(matches[0]['cid']) is None, 'owned container still exists after cleanup')
    put(lab / 'lease-owned-cleanup.json', dict(owned_CID_removed=True, **matches[0]))


def stop_failure(pins, lab):
    binding_files(pins)
    names = subprocess.check_output(['docker', 'ps', '--format', '{{.Names}}'], text=True, timeout=20).splitlines()
    holders = list(KFD.iterdir())  # unreadable is an exception, never an empty GPU
    state = inspect_container('strata-api')
    if names == [] and holders == [] and (state is None or state['State']['Running'] is False):
        put(lab / 'lease-stop-failure.json', dict(status='STOP_FAILED_AFTER_CONFIRMED_QUIESCENCE',
            recovery='existing EXIT trap must restore pinned T1', force_stop=False))
        return 10
    if names == ['strata-api'] and state is not None and state['State']['Running'] and len(holders) == 1:
        pid = holders[0].name
        actual = subprocess.check_output(['sudo', '-n', 'sha256sum', '/proc/' + pid + '/exe'], text=True, timeout=15).split()[0]
        if actual == ELF:
            put(lab / 'lease-stop-failure.json', dict(status='SELECTED_T1_STILL_ACTIVE_PRESERVED',
                actual_ELF=actual, idle_claim=False, recovery='no restart; experiment refused', force_stop=False))
            return 20
    put(lab / 'lease-stop-failure.json', dict(status='STOP_FAILURE_STATE_UNPROVEN',
        recovery='manual review required; no force-stop or experiment', force_stop=False))
    return 21


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('preflight', 'render', 'materialize-generated', 'locked-preflight',
                                     'cleanup-owned', 'stop-failure', 'before-restore', 'after-restore', 'finish'))
    ap.add_argument('pins_sha256')
    ap.add_argument('arguments', nargs='*')
    args = ap.parse_args()
    directory, pins = load_pins(args.pins_sha256)
    action = args.action
    if action == 'preflight':
        require(not args.arguments and Path.cwd() == directory, 'preflight must start in packet directory')
        check_packet(directory)
        require(not (directory / 'lease.exit').exists() and not (directory / 'last-run').exists(), 'lease packet already used')
        require(Path('/proc/sys/vm/compact_unevictable_allowed').read_text().strip() == '0', 'compact0 guard failed')
        verify_selected(pins, directory / 'lease-before-identity.json', directory / 'lease-before-identity-status')
        for root in (Path(pins['selected']['release']), Path(pins['selected']['release']) / 'pack'):
            subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=root, check=True, stdout=subprocess.DEVNULL, timeout=300)
        put(directory / 'lease-selection.json', dict(status='ACTUAL_SELECTED_T1_ADMITTED_NOT_STOPPED',
            selected=pins['selected'], deployed_receipt_sha256=pins['deployed_sha256'],
            T1R1_explicit_rollback=pins['T1R1_explicit_rollback'], automatic_I15_fallback=False, automatic_previous_baseline_fallback=False))
    elif action == 'render':
        require(not args.arguments and Path.cwd() == directory, 'render must run in packet directory')
        pinned(GATE, TEMPLATE_SHA); pinned(ORIGINAL_OUTER, OUTER_SHA); pinned(ORIGINAL_INNER, INNER_SHA)
        data = selected_template(GATE.read_bytes())
        require(digest(data) == pins['generated_scripts']['run-lease.sh'], 'rendered template differs from host review')
        with (directory / 'run-lease.sh').open('xb') as f:
            f.write(data)
    elif action == 'materialize-generated':
        require(not args.arguments and Path.cwd() == directory, 'materializer must run in packet directory')
        pinned(directory / 'outer.sh', GENERATED_OUTER_SHA)
        data = selected_inner((directory / 'inner.sh').read_bytes())
        require(digest(data) == pins['generated_scripts']['inner.sh'], 'selected inner differs from host review')
        (directory / 'inner.sh').write_bytes(data)  # generated scratch only; never original template/donor
        put(directory / 'lease-generated-scripts.json', dict(
            template_sha256=TEMPLATE_SHA, original_outer_sha256=OUTER_SHA, original_inner_sha256=INNER_SHA,
            generated={name: sha(directory / name) for name in ('run-lease.sh', 'outer.sh', 'inner.sh')},
            original_I15_lease_preserved=True, selected_recovery_ELF=ELF))
    elif action == 'finish':
        require(len(args.arguments) == 1 and re.fullmatch('[0-9]{1,3}', args.arguments[0]), 'missing inner exit')
        inner_exit = int(args.arguments[0])
        last = directory / 'last-run'
        if last.exists():
            lab = lab_path(last.read_text().strip())
            require('Running engine SHA256: ' + ELF in (lab / 'restored').read_text(), 'restored status has wrong ELF')
            require('health: healthy' in (lab / 'restored').read_text(), 'restored status unhealthy')
            require('Authenticated text smoke passed' in (lab / 'restore.log').read_text(), 'restore auth smoke missing')
            under_lock = read(lab / 'lease-restored-under-lock.json')
            require(under_lock['status'] == 'ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS' and under_lock['actual_elf'] == ELF,
                    'under-lock T1 recovery identity missing')
        verify_selected(pins, directory / 'lease-restored-identity.json', directory / 'lease-restored-identity-status')
        put(directory / 'lease-recovery.json', dict(status='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT',
            actual_ELF=ELF, inner_exit=inner_exit, experiment_success=inner_exit == 0,
            automatic_I15_fallback=False, automatic_previous_baseline_fallback=False, selected_compose_sha256=sha(PROD / 'compose.yaml')))
    else:
        require(len(args.arguments) == (2 if action == 'cleanup-owned' else 1), 'wrong inner hook arguments')
        held_lock()
        lab = lab_path(args.arguments[0])
        if action == 'locked-preflight':
            require(Path('/proc/sys/vm/compact_unevictable_allowed').read_text().strip() == '0', 'compact0 changed')
            verify_selected(pins, lab / 'lease-before-under-lock.json', lab / 'lease-before-under-lock-status')
            put(directory / 'lease-locked-run.json', dict(run=str(lab), selected_ELF=ELF, model_started=False))
        elif action == 'cleanup-owned':
            cleanup_owned(lab, args.arguments[1])
        elif action == 'stop-failure':
            return stop_failure(pins, lab)
        elif action == 'before-restore':
            binding_files(pins)
            require(not list(KFD.iterdir()), 'KFD not empty before selected T1 restore')
            put(lab / 'lease-restore-selection.json', dict(selected_ELF=ELF,
                compose_sha256=sha(PROD / 'compose.yaml'), automatic_I15_fallback=False, automatic_previous_baseline_fallback=False,
                selection_unchanged=True, empty_KFD=True))
        elif action == 'after-restore':
            verify_selected(pins, lab / 'lease-restored-under-lock.json', lab / 'lease-restored-under-lock-status')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
