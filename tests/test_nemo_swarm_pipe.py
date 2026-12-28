"""Exercise the multiplexed control pipe with distinct request seeds and out-of-order EOF."""
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from serve.nemo.engine import Cancelled, EngineError
from serve.nemo.swarm import Coordinator


class Pipe:
    ram_enabled, profile, _lite, ctx = True, 'off', True, 500000
    identity, ram_stats, visual = {}, {}, ()
    position = drafts_offered = drafts_accepted = 0

    def __init__(self):
        self.proc = SimpleNamespace(kill=Mock())
        self.lock = threading.Lock()
        self.ops = []
        self.engram_stats=Mock()
        self.rows = {}
        self.bad_fence = False
        self.splits = 0
        self.more = {}
        self.args_token = None
        self.queue = []

    def namespace(self, space):
        return space

    def bind_space(self, space):
        self._space = space

    def prefill(self, ids, check, progress):
        check()
        self.position = len(ids)
        self.rows[0] = list(ids)
        return 0

    def sample(self, t, p, k, seed, floor):
        self.rows[0].append(seed)
        self.position += 1
        return seed

    def _reset_prompt(self):
        self.position = 0

    def _round_trip(self, data, timeout):
        command, *args = data.decode().split()
        self.ops.append(command)
        if command in ('W','W3','WX'):
            return 'OK\n'
        if command == 'WN':
            i = int(args[0]); self.rows[i] = list(map(int,args[2:]))
            self.more[i] = self.splits
        if command in ('WN','WC'):
            i = int(args[0])
            if self.more[i]:
                self.more[i] -= 1
                return f'MORE {len(self.rows[i])-self.more[i]-1}\n'
            return 'OK 0\n'
        if command == 'WL':
            if self.bad_fence:
                return 'ERR\n'
            self.rows = {0:self.rows[int(args[0])]}
            return f'OK {len(self.rows[0])}\n'
        if command == 'WS':
            i = 0
            while args:
                n = int(args.pop(0))
                if n:
                    self.queue.append((i,n,int(args.pop(0))))
                i += 1
        elif command != '-':
            assert self.left > 0
            self.queue.append((self.index,self.left,int(command)))
        if not self.queue:
            return 'OK\n'
        i,n,token = self.queue.pop(0)
        self.index,self.left = i,n-1
        self.rows[i].append(token)
        tag = 'A' if token == self.args_token else 'T'
        return f'{tag} {i} {token}\n'


class SwarmPipe(unittest.TestCase):
    def setUp(self):
        self.e = Pipe()
        self.co = Coordinator(self.e)

    def test_promote_and_reenter(self):
        # Park a parent, then two children. Drain the parent and the older
        # child first; the survivor must be promoted, including its cursor.
        with ThreadPoolExecutor(3) as pool:
            started = [threading.Event() for _ in range(3)]
            release = [threading.Event() for _ in range(3)]
            sent = [threading.Event() for _ in range(3)]
            def run(j):
                with self.co.session(lambda: None, bytes([j+1])*32) as lane:
                    lane.prefill([10+j],lambda: None)
                    started[j].set()
                    self.assertTrue(started[-1].wait(4))
                    for i in range(35):
                        t = 100*(j+1)+i
                        self.assertEqual(lane.sample(1.,1.,0,t,.005),t)
                    sent[j].set()
                    self.assertTrue(release[j].wait(4))
                    if j==2:
                        self.assertEqual(lane.sample(1.,1.,0,335,.005),335)
            fs=[]
            for i in range(3):
                fs.append(pool.submit(run,i))
                self.assertTrue(started[i].wait(4))
            for sig in sent:self.assertTrue(sig.wait(4))
            for i in range(3):
                release[i].set();fs[i].result(timeout=4)
        self.co.close()
        self.e.engram_stats.assert_called_once()
        self.assertEqual(self.e.rows[0],[12]+list(range(300,336)))
        self.assertEqual(self.e._space, bytes([3])*32)
        self.assertEqual((self.e.ops.count('W'),self.e.ops.count('W3'),self.e.ops.count('WL')),(1,1,1))
        self.assertGreater(self.co.parallel_rows,0)

    def test_cancel_prefill_preserves_parent(self):
        self.e.splits = 2
        with self.co.session(lambda: None,b'a'*32) as parent:
            parent.prefill([4],lambda: None)
            def cancel():raise Cancelled()
            with self.assertRaises(Cancelled), self.co.session(lambda: None,b'b'*32) as child:
                child.prefill([1,2,3],lambda:None,lambda n:cancel())
            self.assertEqual(parent.sample(1.,1.,0,888,.005),888)
        self.assertIn('WX',self.e.ops)
        self.co.close()

    def test_collapse_error_not_success(self):
        self.e.bad_fence=True
        with self.assertRaises(EngineError), self.co.session(lambda:None,b'a'*32) as a:
            a.prefill([1],lambda:None)
            with self.assertRaises(EngineError), self.co.session(lambda:None,b'b'*32) as b:
                b.prefill([2],lambda:None)
        self.e.proc.kill.assert_called_once()
        with self.assertRaises(EngineError): self.co.close()

    def test_args_fences_only_this_window(self):
        self.e.args_token = 42
        with self.co.session(lambda: None,b'a'*32) as a:
            a.prefill([1],lambda: None)
            with self.co.session(lambda: None,b'b'*32) as b:
                b.prefill([2],lambda: None)
                for seed in (42,43):
                    self.assertEqual(b.sample(1.,1.,0,seed,.005),seed)
                self.assertEqual(self.e.rows[1],[2,42,43])
        self.assertEqual(self.e.ops[2:6],['WS','-','WS','-'])
        self.co.close()

    def test_depart_and_refill_while_parked(self):
        # Force the parent out at MORE, then join on its freed slot while
        # the child still owns a WC cursor. No premature WL or lost P.
        first, second, resume, joined = [threading.Event() for _ in range(4)]
        def progress(n):
            if n==1:
                first.set()
                self.assertTrue(resume.wait(4))
            elif n==2:
                second.set()
                with self.co.cv:
                    self.assertTrue(self.co.cv.wait_for(lambda: any(
                        l.space==b'c'*32 and l.call for l in self.co.clients),4))
            elif n==3:
                self.assertTrue(joined.wait(4))
        def child():
            with self.co.session(lambda: None,b'b'*32) as b:
                b.prefill([2]*4,lambda: None,progress)
                self.assertEqual(b.sample(1.,1.,0,44,.005),44)
        def parent():
            with self.co.session(lambda: None,b'a'*32) as a:
                a.prefill([1],lambda: None)
                self.e.splits=3
                future=pool.submit(child)
                self.assertTrue(first.wait(4))
            return future
        with ThreadPoolExecutor(2) as pool:
            f=pool.submit(parent)
            self.assertTrue(first.wait(4))
            with self.co.cv:
                self.assertTrue(self.co.cv.wait_for(lambda: not self.co.slot[0].alive,4))
            resume.set()
            child_job=f.result(4)
            self.assertTrue(second.wait(4))
            self.assertNotIn('WL',self.e.ops)
            self.e.splits=0
            with self.co.session(lambda: None,b'c'*32) as c:
                c.prefill([3],lambda: None)
                joined.set()
                self.assertEqual(self.e.rows[0],[3])
                child_job.result(4)
        self.assertEqual(self.e.ops.count('WC'),3)
        self.co.close()

    def test_cancel_between_chunks_and_before_draw(self):
        stopped=threading.Event()
        def check():
            if stopped.is_set(): raise Cancelled()
        with self.co.session(check,b'a'*32) as a:
            a.prefill([1],check)
            self.e.splits=2
            with self.co.session(check,b'b'*32) as b:
                with self.assertRaises(Cancelled):
                    b.prefill([2,3,4],check,lambda n: stopped.set())
                with self.assertRaises(Cancelled):
                    a.sample(1.,1.,0,55,.005)
            self.assertNotIn('WC',self.e.ops)
            self.assertNotIn('WS',self.e.ops)
            self.assertEqual(self.e.ops.count('WX'),1)
        self.co.close()
