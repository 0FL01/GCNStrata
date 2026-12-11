"""Admission for disjoint jobs inside one already admitted GPU campaign.

This module does not acquire a lease or manage production. The pool registry
is an ownership witness, not a sandbox for untrusted commands. Native children
must keep the scheduler's physical mask (or an explicitly equal subset).
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proc_identity(pid, root=Path('/proc')):
    try:
        fields = (root / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': int(pid), 'ppid': int(fields[1]), 'pgrp': int(fields[2]),
                'state': fields[0], 'start_ticks': int(fields[19])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def is_descendant(pid, ancestor, start_ticks, root=Path('/proc')):
    visited = set()
    while pid > 0 and pid not in visited:
        visited.add(pid)
        item = proc_identity(pid, root)
        if item is None:
            return False
        if pid == ancestor:
            return item['start_ticks'] == start_ticks
        pid = item['ppid']
    return False


def validate_lease(base, plan_path, expected_sha):
    """Same inherited-lock and selected-binding contract as run_ep_window."""
    base, plan_path = Path(base).resolve(), Path(plan_path).resolve()
    need(sha(plan_path) == expected_sha, 'Installed lease plan hash differs')
    plan = json.loads(plan_path.read_text())
    need(plan.get('schema') == 'qwen4.ep-window.lease.v1' and
         Path(plan['base']).resolve() == base, 'Lease campaign/schema differs')
    binding_path = base / 'binding.private.json'
    binding = json.loads(binding_path.read_text())
    identity = plan['identity']
    need(set(identity) == {'source_commit', 'elf_sha256', 'config_sha256'} and
         re.fullmatch('[0-9a-f]{40}', identity['source_commit']) and
         all(re.fullmatch('[0-9a-f]{64}', identity[k]) for k in ('elf_sha256', 'config_sha256')),
         'Declared source/ELF/config identity required')
    need(binding['status'] == plan['binding_status'] and binding['identity'] == identity and
         sha(base / 'lease.sh') == binding['lease_sha256'], 'Selected binding/lease changed')
    need(len(binding['selected_pins']) >= 3 and identity['elf_sha256'] in binding['selected_pins'].values() and
         identity['config_sha256'] in binding['selected_pins'].values(), 'Selected pins differ')
    locks = plan['locks']
    need(len(locks) == 2 and {row['fd'] for row in locks} == {8, 9}, 'Both installed lock descriptors required')
    for row in locks:
        current, expected = os.fstat(row['fd']), Path(row['path']).stat()
        need((current.st_dev, current.st_ino) == (expected.st_dev, expected.st_ino), 'Inherited lock inode differs')
        info = Path('/proc/self/fdinfo/' + str(row['fd'])).read_text()
        need(re.search(r'^lock:\s+\d+:\s+FLOCK\s+ADVISORY\s+WRITE\s+', info, re.M),
             'Installed exclusive flock not held')
    owner = os.environ.get('QWEN4_LAB_NAME', '')
    need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', owner), 'Admitted lease owner required')
    return {'owner': owner, 'binding_sha256': sha(binding_path), 'lease_plan_sha256': expected_sha}


def resource_keys(resources):
    return {f'gpu:{x}' for x in resources['gpus']} | {f'label:{x}' for x in resources.get('labels', [])}


def read_registry(base):
    path = Path(base) / 'worker.active.json'
    need(stat.S_ISREG(path.lstat().st_mode), 'Regular pool registry required')
    record = json.loads(path.read_text())
    need(record.get('schema') == 'qwen4.campaign.pool.v1', 'Pool registry schema differs')
    process = proc_identity(record['pid'])
    need(process is not None and process['start_ticks'] == record['start_ticks'], 'Pool worker identity expired')
    need(record['owner'] == os.environ.get('QWEN4_LAB_NAME'), 'Pool owner differs')
    used = set()
    for row in record['jobs']:
        keys = resource_keys(row['resources'])
        need(not keys & used, 'Pool resource overlap')
        need(not row['resources']['exclusive'] or len(record['jobs']) == 1, 'Exclusive job overlaps pool')
        used |= keys
    return record


def kfd_owners(record, root=Path('/sys/class/kfd/kfd/proc')):
    need(stat.S_ISDIR(root.stat().st_mode), 'KFD process observer unavailable')
    result = []
    for path in sorted(root.iterdir()):
        need(re.fullmatch('[0-9]+', path.name), 'Unknown KFD observer entry')
        pid = int(path.name)
        matches = [row for row in record['jobs']
                   if is_descendant(pid, row['pid'], row['start_ticks'])]
        need(len(matches) == 1, 'Unowned KFD holder: ' + path.name)
        row = matches[0]
        need(row['resources']['gpus'], 'CPU-only job opened KFD: ' + row['job'])
        result.append({'pid': pid, 'job': row['job'], 'gpus': row['resources']['gpus']})
    return result


def campaign_kfd(expected_devices=None, timeout=0):
    """Return None outside the pool; otherwise require this job's KFD empty.

    Other holders must be live descendants of active disjoint jobs in this
    worker. A missing/stale identity or unknown holder fails closed. Waiting
    never kills a holder, and never requires a different job to become idle.
    """
    base = os.environ.get('QWEN4_CAMPAIGN_BASE')
    job = os.environ.get('QWEN4_CAMPAIGN_JOB')
    if not base and not job:
        return None
    need(base and job, 'Incomplete campaign resource environment')
    started = time.monotonic()
    last_error = None
    while True:
        try:
            record = read_registry(base)
            own = [row for row in record['jobs'] if row['job'] == job]
            need(len(own) == 1, 'Current job absent from active pool')
            own = own[0]
            need(is_descendant(os.getpid(), own['pid'], own['start_ticks']), 'Caller is not the admitted job descendant')
            if expected_devices is not None:
                need(sorted(expected_devices) == own['resources']['gpus'], 'Component device set differs from reservation')
            holders = kfd_owners(record)
            need(not any(row['job'] == job for row in holders), 'Current job KFD holders have not drained')
            return {'status': 'OWN_DEVICES_EMPTY', 'observer': '/sys/class/kfd/kfd/proc',
                    'job': job, 'physical_devices': own['resources']['gpus'],
                    'other_owned_holders': holders, 'wait_seconds': time.monotonic() - started,
                    'registry_generation': record['generation']}
        except RuntimeError as error:
            last_error = error
        if time.monotonic() - started >= timeout:
            raise last_error
        time.sleep(0.1)
