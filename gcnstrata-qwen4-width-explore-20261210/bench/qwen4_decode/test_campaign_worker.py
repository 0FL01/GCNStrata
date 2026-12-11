#!/usr/bin/env python3
"""CPU process/scheduling tests. These do not establish device overlap."""
import json
import hashlib
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import campaign_resources as resources
from campaign_worker import Worker, parse_job


def run_worker(base, duration=12):
    os.environ['QWEN4_LAB_NAME'] = 'qwen4-prefill-frontier-host-test'
    worker = Worker(base, lambda: None, duration=duration, grace=.2,
                    poll_interval=.02, pass_fds=(), observe_kfd=False)
    signal.signal(signal.SIGTERM, lambda *_: worker.request_stop('test_signal'))
    worker.run()


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='qwen4-pool-test-')
        self.base = Path(self.temp.name)
        (self.base/'jobs').mkdir()
        self.worker = None

    def tearDown(self):
        if self.worker is not None and self.worker.is_alive():
            self.worker.terminate()
            self.worker.join(5)
        self.temp.cleanup()

    def job(self, name, gpus=None, delay=.35, *, exclusive=False, code=0, deps=(), command=None):
        program = ('import json,os,time; from pathlib import Path; '
                   'Path("'+name+'.env.json").write_text(json.dumps({k:os.environ.get(k) '
                   'for k in ("ROCR_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","QWEN4_CAMPAIGN_JOB")})); '
                   f'time.sleep({delay}); raise SystemExit({code})')
        item = {'argv': command or [sys.executable, '-c', program], 'timeout_seconds': 5}
        if gpus is not None:
            item['resources'] = {'gpus': gpus, 'exclusive': exclusive}
        if deps:
            item['depends_on'] = list(deps)
        (self.base/'jobs'/f'{name}.json').write_text(json.dumps(item))

    def start(self, duration=12):
        self.worker = multiprocessing.Process(target=run_worker, args=(self.base, duration))
        self.worker.start()

    def wait_result(self, name, timeout=8):
        path = self.base/'jobs'/f'{name}.result.json'
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            if path.exists():
                return json.loads(path.read_text())
            time.sleep(.02)
        self.fail('Missing result: '+name)

    def finish(self):
        (self.base/'finish').touch()
        self.worker.join(5)
        self.assertEqual(self.worker.exitcode, 0)
        return json.loads((self.base/'worker.finished.json').read_text())

    def test_four_disjoint_processes_overlap_and_masks_are_physical(self):
        for i in range(4):
            self.job(f'00{i}', [i], delay=.7)
        started = time.monotonic()
        self.start()
        rows = [self.wait_result(f'00{i}') for i in range(4)]
        self.assertLess(max(x['start_ns'] for x in rows), min(x['end_ns'] for x in rows))
        self.assertLess(time.monotonic()-started, 2.4)
        for i, row in enumerate(rows):
            self.assertEqual(row['returncode'], 0)
            env = json.loads((self.base/f'00{i}.env.json').read_text())
            self.assertEqual(env['ROCR_VISIBLE_DEVICES'], str(i))
            self.assertEqual(env['HIP_VISIBLE_DEVICES'], '0')
        self.finish()

    def test_conflict_pair_partition_and_legacy_exclusive_barrier(self):
        self.job('001', [0, 1])
        self.job('002', [2, 3])
        self.job('003', [0], delay=.1)
        self.job('004', delay=.1)  # Legacy job is all-device exclusive.
        self.job('005', [3], delay=.1)
        self.start()
        rows = [self.wait_result(f'00{i}') for i in range(1, 6)]
        a,b,c,d,e = rows
        self.assertLess(max(a['start_ns'], b['start_ns']), min(a['end_ns'], b['end_ns']))
        self.assertGreaterEqual(c['start_ns'], a['end_ns'])
        self.assertGreaterEqual(d['start_ns'], max(x['end_ns'] for x in (a,b,c)))
        self.assertGreaterEqual(e['start_ns'], d['end_ns'])
        self.finish()

    def test_failed_dependency_skips_but_disjoint_work_continues(self):
        self.job('001', [0], delay=.1, code=7)
        self.job('002', [0], deps=['001'])
        self.job('003', [1], delay=.2)
        self.start()
        self.assertEqual(self.wait_result('001')['returncode'], 7)
        self.assertEqual(self.wait_result('002')['status'], 'DEPENDENCY_FAILED')
        self.assertEqual(self.wait_result('003')['returncode'], 0)
        self.assertFalse((self.base/'002.env.json').exists())
        self.finish()

    def test_timeout_cleans_detached_descendant_before_resource_reuse(self):
        child = 'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(20)'
        parent = ('import subprocess,sys,time; from pathlib import Path; '
                  f'p=subprocess.Popen([sys.executable,"-c",{child!r}],start_new_session=True); '
                  'Path("descendant.pid").write_text(str(p.pid)); time.sleep(20)')
        self.job('001', [0], command=[sys.executable,'-c',parent])
        p=self.base/'jobs/001.json'
        job=json.loads(p.read_text());job['timeout_seconds']=.3;p.write_text(json.dumps(job))
        self.job('002', [0], delay=.1)
        self.start()
        a,b=self.wait_result('001'),self.wait_result('002')
        self.assertTrue(a['timed_out'])
        self.assertGreaterEqual(b['start_ns'], a['end_ns'])
        pid=int((self.base/'descendant.pid').read_text())
        state=resources.proc_identity(pid)
        self.assertTrue(state is None or state['state']=='Z')
        self.finish()

    def test_finish_drains_active_without_launching_pending(self):
        self.job('001', [0], delay=.5)
        self.job('002', [0], delay=.1)
        self.start()
        deadline=time.monotonic()+3
        while not (self.base/'jobs/001.started.json').exists() and time.monotonic()<deadline:
            time.sleep(.02)
        report=self.finish()
        self.assertEqual(self.wait_result('001')['returncode'],0)
        self.assertEqual(report['pending_jobs'], ['002.json'])
        self.assertFalse((self.base/'jobs/002.started.json').exists())

    def test_campaign_deadline_terminates_running_jobs(self):
        self.job('001', [0], delay=20)
        self.job('002', [1], delay=20)
        self.start(duration=.25)
        a,b=self.wait_result('001'),self.wait_result('002')
        self.assertTrue(a['timed_out'] and b['timed_out'])
        self.worker.join(4)
        self.assertEqual(self.worker.exitcode,0)
        self.assertEqual(json.loads((self.base/'worker.finished.json').read_text())['stop_reason'],'campaign_deadline')

    def test_invalid_resources_and_environment_cannot_be_admitted(self):
        self.job('001', [0,0])
        self.start()
        self.assertEqual(self.wait_result('001')['status'],'INVALID')
        self.finish()
        p=self.base/'jobs/override.json'
        p.write_text(json.dumps({'argv':['true'],'env':{'ROCR_VISIBLE_DEVICES':'0,1,2,3'}}))
        with self.assertRaises(RuntimeError):parse_job(p,self.base)

    def test_pinned_script_change_fails_before_launch(self):
        script=self.base/'probe.py';script.write_text('pass\n')
        path=self.base/'jobs/pin.json'
        path.write_text(json.dumps({'argv':[sys.executable,'-u',str(script)],
                                   'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest()}))
        row=parse_job(path,self.base)
        self.assertEqual(list(row['pins']),[str(script)])
        script.write_text('raise SystemExit(7)\n')
        worker=Worker(self.base,lambda:None,pass_fds=(),observe_kfd=False)
        with self.assertRaisesRegex(RuntimeError,'Job file pin changed'):
            worker.start(row)
        self.assertFalse((self.base/'jobs/pin.started.json').exists())


class OwnershipTests(unittest.TestCase):
    def test_unknown_holder_and_cpu_only_holder_fail_closed(self):
        identity=resources.proc_identity(os.getpid())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/str(os.getpid())).mkdir()
            with self.assertRaisesRegex(RuntimeError,'Unowned KFD'):
                resources.kfd_owners({'jobs':[]},root)
            row={'job':'test','pid':os.getpid(),'start_ticks':identity['start_ticks'],
                 'resources':{'gpus':[]}}
            with self.assertRaisesRegex(RuntimeError,'CPU-only'):
                resources.kfd_owners({'jobs':[row]},root)
            row['resources']['gpus']=[2]
            self.assertEqual(resources.kfd_owners({'jobs':[row]},root)[0]['gpus'],[2])
            row['start_ticks']+=1
            with self.assertRaisesRegex(RuntimeError,'Unowned KFD'):
                resources.kfd_owners({'jobs':[row]},root)

    def test_incomplete_pool_environment_does_not_fall_back_to_empty(self):
        with mock.patch.dict(os.environ, {'QWEN4_CAMPAIGN_BASE':'/missing'},clear=True):
            with self.assertRaisesRegex(RuntimeError,'Incomplete'):
                resources.campaign_kfd([0])


if __name__ == '__main__':
    unittest.main()
