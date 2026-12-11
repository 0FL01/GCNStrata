#!/usr/bin/env python3
"""Bounded resource pool inside an installed, hash-bound four-GPU lease.

Legacy jobs reserve all devices exclusively. Explicit disjoint device sets
can overlap. This worker never stops/selects/restarts production or acquires
the outer lease. The owner must use a fresh campaign and immutable job JSON.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from campaign_resources import (is_descendant, kfd_owners, need, proc_identity,
                                resource_keys, validate_lease)


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def parse_job(path, base):
    raw = path.read_bytes()
    job = json.loads(raw)
    argv = job['argv']
    need(isinstance(argv, list) and argv and all(isinstance(x, str) and '\0' not in x for x in argv),
         'Nonempty string argv required')
    cwd = Path(job.get('cwd', base)).resolve(strict=True)
    need(cwd == base or base in cwd.parents, 'Job cwd is outside campaign')
    timeout = job.get('timeout_seconds', 1200)
    need(type(timeout) in (float, int) and 0 < timeout <= 86400, 'Invalid bounded timeout')
    resources = job.get('resources', {'gpus': [0, 1, 2, 3], 'exclusive': True})
    need(isinstance(resources, dict), 'Resource mapping required')
    gpus = resources.get('gpus')
    need(isinstance(gpus, list) and all(type(x) is int and 0 <= x < 4 for x in gpus) and
         len(set(gpus)) == len(gpus), 'Explicit unique physical gpus 0..3 required')
    exclusive = resources.get('exclusive', False)
    labels = resources.get('labels', [])
    need(type(exclusive) is bool and isinstance(labels, list) and
         all(isinstance(x, str) and re.fullmatch('[A-Za-z0-9_.-]+', x) for x in labels) and
         len(set(labels)) == len(labels), 'Invalid exclusive/labels resource control')
    need(not exclusive or sorted(gpus) == [0, 1, 2, 3], 'Exclusive job must reserve all four devices')
    dependencies = job.get('depends_on', [])
    need(isinstance(dependencies, list) and len(set(dependencies)) == len(dependencies) and
         all(isinstance(x, str) and re.fullmatch('[A-Za-z0-9_-]+', x) and x != path.stem
             for x in dependencies), 'Invalid dependency names')
    env = job.get('env', {})
    need(isinstance(env, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()),
         'String environment required')
    need(not any(k.startswith('QWEN4_') or k in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES',
                  'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL') for k in env), 'Reserved resource environment override')
    pins = dict(job.get('pins', {}))
    if 'script_sha256' in job:
        script = job.get('script')
        if script is None:
            if Path(argv[0]).name.startswith('python'):
                script = next((x for x in argv[1:] if not x.startswith('-')), None)
            else:
                script = argv[0]
        need(isinstance(script, str) and script, 'Explicit script path required for script_sha256')
        if script in pins:
            need(pins[script] == job['script_sha256'], 'Conflicting script pins')
        pins[script] = job['script_sha256']
    need(all(isinstance(k, str) and isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v)
             for k, v in pins.items()), 'Invalid immutable file pins')
    return {'path': path, 'job': path.stem, 'argv': argv, 'cwd': cwd, 'timeout_seconds': timeout,
            'resources': {'gpus': sorted(gpus), 'exclusive': exclusive, 'labels': sorted(labels)},
            'depends_on': dependencies, 'env': env, 'pins': pins,
            'job_sha256': hashlib.sha256(raw).hexdigest()}


class Worker:
    def __init__(self, base, guard, *, duration=3300, max_parallel=8, grace=45,
                 poll_interval=0.1, pass_fds=(8, 9), observe_kfd=True):
        self.base = Path(base).resolve(strict=True)
        self.jobs = self.base / 'jobs'
        self.jobs.mkdir(mode=0o700, exist_ok=True)
        self.guard, self.duration, self.max_parallel = guard, duration, max_parallel
        self.grace, self.poll_interval, self.pass_fds = grace, poll_interval, pass_fds
        self.observe_kfd = observe_kfd
        self.active, self.completed = {}, []
        self.generation, self.stop_reason = 0, None
        self.owner = os.environ.get('QWEN4_LAB_NAME', '')
        self.identity = proc_identity(os.getpid())
        self.deadline = time.monotonic() + duration
        self.start_ns = time.time_ns()

    def registry(self):
        return {'schema': 'qwen4.campaign.pool.v1', 'pid': os.getpid(),
                'start_ticks': self.identity['start_ticks'], 'owner': self.owner,
                'generation': self.generation, 'jobs': [
                    {k: row[k] for k in ('job', 'pid', 'start_ticks', 'job_sha256', 'resources')}
                    for row in self.active.values()]}

    def publish(self):
        self.generation += 1
        write(self.base / 'worker.active.json', self.registry())

    def request_stop(self, reason):
        self.stop_reason = self.stop_reason or reason

    def pending(self):
        return [p for p in sorted(self.jobs.glob('*.json'))
                if not p.name.endswith(('.started.json', '.result.json')) and
                p.stem not in self.active and not p.with_suffix('.result.json').exists()]

    def result(self, row, code, **extra):
        record = {'job': row['job'], 'returncode': code, 'timed_out': False,
                  'start_ns': row.get('start_ns'), 'end_ns': time.time_ns(),
                  'job_sha256': row['job_sha256'], 'resources': row['resources'], **extra}
        write(row['path'].with_suffix('.result.json'), record)
        self.completed.append(record)
        print(json.dumps(record), flush=True)

    def start(self, row):
        self.guard()
        for value, digest in row['pins'].items():
            path = Path(value)
            path = path if path.is_absolute() else row['cwd']/path
            need(hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'Job file pin changed: '+value)
        if self.observe_kfd:
            kfd_owners(self.registry())
        limit = min(row['timeout_seconds'], self.deadline - time.monotonic())
        need(limit > 0, 'Campaign deadline reached')
        env = {**os.environ, **row['env'], 'QWEN4_CAMPAIGN_BASE': str(self.base),
               'QWEN4_CAMPAIGN_JOB': row['job'],
               'ROCR_VISIBLE_DEVICES': ','.join(map(str, row['resources']['gpus'])),
               'HIP_VISIBLE_DEVICES': ','.join(map(str, range(len(row['resources']['gpus']))))}
        env.pop('CUDA_VISIBLE_DEVICES', None)
        env.pop('GPU_DEVICE_ORDINAL', None)
        read_fd, write_fd = os.pipe()
        log = row['path'].with_suffix('.log').open('xb')
        try:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                        '--child-gate-fd', str(read_fd), '--', *row['argv']],
                                       cwd=row['cwd'], env=env, stdout=log, stderr=subprocess.STDOUT,
                                       pass_fds=(*self.pass_fds, read_fd), start_new_session=True)
            os.close(read_fd)
            identity = proc_identity(process.pid)
            need(identity is not None, 'Gated child disappeared before publication')
            row.update(process=process, log=log, pid=process.pid, start_ticks=identity['start_ticks'],
                       start_ns=time.time_ns(), deadline=time.monotonic()+limit,
                       terminate_at=None, timed_out=False, descendants={})
            self.active[row['job']] = row
            write(row['path'].with_suffix('.started.json'), {
                k: row[k] for k in ('job', 'argv', 'job_sha256', 'resources', 'pid', 'start_ticks', 'start_ns')})
            self.publish()
            os.write(write_fd, b'1')
        except BaseException:
            log.close()
            raise
        finally:
            os.close(write_fd)

    def track_descendants(self, row):
        for path in Path('/proc').iterdir():
            if path.name.isdecimal():
                pid = int(path.name)
                if pid != row['pid'] and is_descendant(pid, row['pid'], row['start_ticks']):
                    identity = proc_identity(pid)
                    if identity is not None:
                        row['descendants'][pid] = identity['start_ticks']

    def signal_owned(self, row, signum):
        # A non-reaped Popen child pins its group identity. Descendants that
        # create another session are signalled through a validated pidfd.
        if row['process'].returncode is None:
            try:
                os.killpg(row['pid'], signum)
            except ProcessLookupError:
                pass
        for pid, ticks in row['descendants'].items():
            identity = proc_identity(pid)
            if identity is None or identity['start_ticks'] != ticks:
                continue
            try:
                fd = os.pidfd_open(pid)
                try:
                    current = proc_identity(pid)
                    if current is not None and current['start_ticks'] == ticks:
                        signal.pidfd_send_signal(fd, signum)
                finally:
                    os.close(fd)
            except ProcessLookupError:
                pass

    def update(self):
        for name, row in list(self.active.items()):
            self.track_descendants(row)
            now = time.monotonic()
            if row['process'].poll() is None:
                if self.stop_reason or now >= row['deadline']:
                    row['timed_out'] = row['timed_out'] or now >= row['deadline']
                    if row['terminate_at'] is None:
                        row['terminate_at'] = now
                        self.signal_owned(row, signal.SIGTERM)
                    elif now - row['terminate_at'] >= self.grace:
                        self.signal_owned(row, signal.SIGKILL)
                        need(now - row['terminate_at'] < self.grace + 10,
                             'Owned command did not exit after bounded SIGKILL cleanup')
                continue
            leftovers = []
            for pid, ticks in row['descendants'].items():
                current = proc_identity(pid)
                if current is not None and current['start_ticks'] == ticks and current['state'] != 'Z':
                    leftovers.append(pid)
            if leftovers:
                row['cleanup_error'] = 'Owned descendants remained after command exit'
                if row['terminate_at'] is None:
                    row['terminate_at'] = now
                self.signal_owned(row, signal.SIGKILL if now-row['terminate_at'] >= self.grace else signal.SIGTERM)
                need(now-row['terminate_at'] < self.grace + 10,
                     'Owned descendants did not exit after bounded cleanup')
                continue
            row['log'].close()
            self.result(row, row['process'].returncode, timed_out=row['timed_out'],
                        stop_reason=self.stop_reason, cleanup_error=row.get('cleanup_error'))
            del self.active[name]
            self.publish()

    def schedule(self):
        blocked = set()
        for path in self.pending():
            if len(self.active) >= self.max_parallel:
                break
            try:
                row = parse_job(path, self.base)
                need(not path.with_suffix('.started.json').exists(), 'Unfinished prior job requires owner reconciliation')
            except (ValueError, KeyError, TypeError, RuntimeError) as error:
                row = {'path': path, 'job': path.stem, 'job_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'resources': {'gpus': [], 'exclusive': False, 'labels': []}}
                self.result(row, None, status='INVALID', error=str(error))
                continue
            waiting = False
            for dep in row['depends_on']:
                result_path = self.jobs / (dep + '.result.json')
                if not result_path.exists():
                    waiting = True
                    continue
                result = json.loads(result_path.read_text())
                if result.get('returncode') != 0 or result.get('timed_out') or result.get('cleanup_error'):
                    self.result(row, None, status='DEPENDENCY_FAILED', dependency=dep)
                    waiting = True
                    break
            if waiting:
                continue
            keys = resource_keys(row['resources'])
            used = set().union(*(resource_keys(x['resources']) for x in self.active.values()))
            exclusive_active = any(x['resources']['exclusive'] for x in self.active.values())
            if exclusive_active:
                break
            if keys & (used | blocked) or (row['resources']['exclusive'] and self.active):
                blocked |= keys
                if row['resources']['exclusive']:
                    break
                continue
            self.start(row)
            if row['resources']['exclusive']:
                break

    def run(self):
        need(not (self.base/'worker.started.json').exists(), 'Fresh campaign required; do not overwrite prior receipts')
        self.guard()
        if self.observe_kfd:
            need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()), 'KFD must be empty before pool startup')
        write(self.base/'worker.started.json', {'schema': 'qwen4.campaign.worker.v1',
              'pid': os.getpid(), 'start_ticks': self.identity['start_ticks'], 'started_ns': self.start_ns,
              'owner': self.owner, 'deadline_seconds': self.duration, 'max_parallel': self.max_parallel,
              'worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        self.publish()
        error = None
        try:
            while True:
                if time.monotonic() >= self.deadline:
                    self.request_stop('campaign_deadline')
                self.update()
                closing = self.stop_reason is not None or (self.base/'finish').exists()
                if closing and not self.active:
                    break
                if not closing:
                    self.schedule()
                time.sleep(self.poll_interval)
        except BaseException as exc:
            error = exc
            self.request_stop('worker_error')
        finally:
            drain_deadline = time.monotonic() + self.grace + 15
            while self.active and time.monotonic() < drain_deadline:
                try:
                    self.update()
                except BaseException as exc:
                    error = error or exc
                    break
                time.sleep(self.poll_interval)
            if self.active:
                error = error or RuntimeError('Owned processes remain after bounded cleanup')
            if self.observe_kfd:
                until = time.monotonic()+self.grace
                while list(Path('/sys/class/kfd/kfd/proc').iterdir()) and time.monotonic() < until:
                    time.sleep(self.poll_interval)
                if list(Path('/sys/class/kfd/kfd/proc').iterdir()):
                    error = error or RuntimeError('KFD holders remain; outer lease must refuse recovery')
            self.publish()
            write(self.base/'worker.finished.json', {'finished_ns': time.time_ns(),
                  'stopping': self.stop_reason is not None, 'stop_reason': self.stop_reason,
                  'error': repr(error) if error else None, 'jobs_completed': len(self.completed),
                  'unresolved_jobs': sorted(self.active),
                  'pending_jobs': [p.name for p in self.pending()],
                  'wall_seconds': (time.time_ns()-self.start_ns)/1e9})
        if error:
            raise error


def main():
    if sys.argv[1:2] == ['--child-gate-fd']:
        fd = int(sys.argv[2])
        need(sys.argv[3] == '--' and os.read(fd, 1) == b'1', 'Parent did not publish child admission')
        os.close(fd)
        os.execvpe(sys.argv[4], sys.argv[4:], os.environ)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--lease-plan', type=Path, required=True)
    parser.add_argument('--lease-plan-sha256', required=True)
    parser.add_argument('--deadline-seconds', type=int, default=3300)
    parser.add_argument('--max-parallel', type=int, default=8)
    parser.add_argument('--terminate-grace-seconds', type=int, default=45)
    args = parser.parse_args()
    need(1 <= args.deadline_seconds <= 86400 and 1 <= args.max_parallel <= 64 and
         1 <= args.terminate_grace_seconds <= 120, 'Invalid bounded worker controls')
    os.umask(0o077)
    base = args.base.resolve(strict=True)
    guard = lambda: validate_lease(base, args.lease_plan, args.lease_plan_sha256)
    worker = Worker(base, guard, duration=args.deadline_seconds, max_parallel=args.max_parallel,
                    grace=args.terminate_grace_seconds)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda signum, frame: worker.request_stop('signal:'+str(signum)))
    worker.run()


if __name__ == '__main__':
    main()
