"""Exercise the multiplexed control pipe with distinct request seeds and out-of-order EOF."""
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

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
        self.engram_stats=Mock(return_value={})
        self.rows = {}
        self.bad_fence = False
        self.splits = 0
        self.donor = {}
        self.spaces = {}
        self.cursor = {}
        self.more = {}
        self.args_token = None
        self.queue = []
        self.clock = 0
        self.cancelled = set()

    def namespace(self, space):
        return space

    def bind_space(self, space):
        self._space = space

    def prefill(self, ids, check, progress):
        check()
        self._reset_prompt()
        self.position = len(ids)
        self.rows[0] = list(ids)
        return self.donor.get(0,0)

    def sample(self, t, p, k, seed, floor):
        if self.draws:
            self.drafts_offered += 1
            self.drafts_accepted += seed % 2
        self.draws += 1
        self.rows[0].append(seed)
        self.position += 1
        return seed

    def _reset_prompt(self):
        self.position = self.draws = self.drafts_offered = self.drafts_accepted = 0

    def _round_trip(self, data, timeout):
        command, *args = data.decode().split()
        self.ops.append(command)
        if command == 'WX':
            self.cancelled.add(int(args[0]))
        if command in ('W','W3','WX'):
            return 'OK\n'
        if command == 'WB':
            i = int(args[0])
            self.spaces[i] = bytes.fromhex(args[1])
            self.rows[i] = list(map(int,args[2:]))
            self.more[i] = 0
            self.cursor[i] = self.donor.get(i,0)
            return f'BASE {self.cursor[i]}\n'
        if command == 'WF':
            fifo = [i for pos in range(0,16384,256) for i in (1,2) if pos<len(self.rows[i])]
            self.clock += 2
            for i in fifo[max(0,self.clock-8):max(0,self.clock-6)]:
                assert not self.donor.get(i)
                if i not in self.cancelled:
                    self.cursor[i] = min(self.cursor[i]+256,len(self.rows[i]))
            return f'PAIR {self.cursor[1]} {self.cursor[2]}\n'
        if command == 'WN':
            i = int(args[0]); self.rows[i] = list(map(int,args[2:]))
            self.more[i] = self.splits
        if command in ('WN','WC'):
            i = int(args[0])
            if self.more[i]:
                self.more[i] -= 1
                return f'MORE {len(self.rows[i])-self.more[i]-1}\n'
            return f'OK {self.donor.get(i,0)}\n'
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

    def cohort(self, cancel=None, lengths=(8192,8192,8192), draws=False):
        # Submit both siblings *during* the first P, not before admission.
        entered = threading.Event()
        original = self.e.prefill
        def prefill(*args):
            entered.set()
            with self.co.cv:
                self.assertTrue(self.co.cv.wait_for(lambda: b.call and c.call,4))
            return original(*args)
        seen = [[],[],[]]
        def run(j,lane):
            def progress(n):
                seen[j].append(n)
                if j==cancel:
                    raise Cancelled()
            reused=lane.prefill([10+j]*lengths[j],lambda: None,progress)
            if draws and not j:
                for seed in range(101,107):
                    self.assertEqual(lane.sample(1.,1.,0,seed,.005),seed)
            return reused
        original_pipe=self.e._round_trip
        def reply(data, timeout):
            if draws and data==b'WF\n' and self.e.clock<4:
                # Model a ready HTTP consumer during the native advance.
                with self.co.cv:
                    self.assertTrue(self.co.cv.wait_for(lambda: a.call,4))
            return original_pipe(data, timeout)
        with patch.object(self.e,'_round_trip',reply), patch.object(self.e,'prefill',prefill), ThreadPoolExecutor(3) as pool, \
                self.co.session(lambda: None,b'a'*32) as a, self.co.session(lambda: None,b'b'*32) as b, \
                self.co.session(lambda: None,b'c'*32) as c:
            fs=[pool.submit(run,0,a)]
            self.assertTrue(entered.wait(4))
            fs.extend([pool.submit(run,1,b),pool.submit(run,2,c)])
            for j,f in enumerate(fs):
                if j==cancel:
                    self.assertIsInstance(f.exception(4),Cancelled)
                else:
                    self.assertEqual(f.result(4),self.e.donor.get(j,0))
                    self.assertEqual(self.e.rows[j][:lengths[j]],[10+j]*lengths[j])
            self.assertEqual(c.sample(1.,1.,0,123,.005),123)
        self.co.close()
        return seen

    def test_joint_cold_arrivals(self):
        ticks=list(range(256,8192,256))
        self.assertEqual(self.cohort(),[[],ticks,ticks])
        self.assertEqual(self.e.spaces,{1:b'b'*32,2:b'c'*32})
        self.assertEqual(self.e.ops[:3],['W','WB','WB'])
        self.assertEqual(self.e.ops.count('WF'),35)

    def test_longest_cold_pair_drains_at_clock_limit(self):
        # A partial final tile still needs a clock. Even when one peer
        # leaves, the already issued FIFO must drain the survivor.
        seen = self.cohort(lengths=(16384,16383,16384), draws=True, cancel=1)
        self.assertEqual(self.e.ops.count('WF'),67)
        self.assertEqual(seen[2],list(range(256,16384,256)))
        self.assertEqual(self.e.ops.count('WX'),1)

    def test_primary_draws_during_diagonal(self):
        self.cohort(draws=True)
        first=self.e.ops.index('WS')
        self.assertLessEqual(first,4)
        self.assertIn('WF',self.e.ops[first+1:])
        self.assertEqual(self.e.rows[0][-6:],list(range(101,107)))

    def test_warm_primary_skips_group(self):
        self.e.donor={0:1024}
        self.cohort()
        self.assertNotIn('WB',self.e.ops)
        self.assertEqual(self.e.ops.count('WN'),2)

    def test_donors_resume_without_cold_replay(self):
        self.e.donor={1:8192,2:3072}
        self.cohort()
        self.assertEqual(self.e.ops[:5],['W','WB','WB','WC','WC'])
        self.assertNotIn('WF',self.e.ops)

    def test_cancel_one_wave_survivor_resumes(self):
        self.assertEqual(self.cohort(cancel=1),[[],[256],list(range(256,8192,256))])
        self.assertEqual(self.e.ops.count('WX'),1)
        self.assertIn('WF',self.e.ops[self.e.ops.index('WX')+1:])
        self.assertNotIn('WC',self.e.ops)

    def test_shorter_peer_finishes_without_drain(self):
        seen=self.cohort(lengths=(6144,4097,8192))
        self.assertEqual(seen[1][-1],4096)
        self.assertEqual(seen[2][-1],7936)
        self.assertNotIn('WC',self.e.ops)

    def test_unbalanced_prompts_use_fair_path(self):
        self.cohort(lengths=(8192,8192,32768))
        self.assertNotIn('WB',self.e.ops)
        self.assertEqual(self.e.ops.count('WN'),2)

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
        self.assertEqual(self.e.engram_stats.call_count, 2)
        self.assertEqual(self.e.rows[0],[12]+list(range(300,336)))
        self.assertEqual(self.e._space, bytes([3])*32)
        self.assertEqual((self.e.ops.count('W'),self.e.ops.count('W3'),self.e.ops.count('WL')),(1,1,1))
        self.assertGreater(self.co.parallel_rows,0)

    def test_fair_busy_yields_before_child_cancel(self):
        # BUSY is a clock, not committed progress. Give the primary its
        # first draw while the child is parked, then cancel at the next WC.
        original=self.e._round_trip
        stopped=threading.Event()
        progress=Mock()
        def check():
            if stopped.is_set(): raise Cancelled()
        def reply(data, timeout):
            if data.startswith(b'WN '):
                original(data, timeout)
                with self.co.cv:
                    self.assertTrue(self.co.cv.wait_for(lambda: a.call,4))
                return 'BUSY 0\n'
            if data==b'WC 1\n':
                stopped.set()
                return 'BUSY 0\n'
            if data.startswith(b'WS '):
                self.assertEqual(data,b'WS 4 77 0\n')
            return original(data, timeout)
        with patch.object(self.e,'_round_trip',reply), ThreadPoolExecutor(1) as pool, \
                self.co.session(lambda: None,b'a'*32) as a, self.co.session(check,b'b'*32) as b:
            a.prefill([1],lambda: None)
            with self.e.lock:
                child=pool.submit(b.prefill,[2]*2048,check,progress)
                with self.co.cv:
                    self.assertTrue(self.co.cv.wait_for(lambda: b.call,4))
            self.assertEqual(a.sample(1.,1.,0,77,.005),77)
            self.assertIsInstance(child.exception(4),Cancelled)
            progress.assert_not_called()
            self.assertEqual(self.e.ops,['W','WN','WS','-','WX'])
        self.co.close()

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
                with self.assertRaises(EngineError):
                    b.sample(1.,1.,0,54,.005)  # MORE followed by WX is not a ready prompt.
                with self.assertRaises(Cancelled):
                    a.sample(1.,1.,0,55,.005)
            self.assertNotIn('WC',self.e.ops)
            self.assertNotIn('WS',self.e.ops)
            self.assertEqual(self.e.ops.count('WX'),1)
        self.co.close()

    def test_promoted_counters_and_shared_engram(self):
        for _ in range(2):
            with self.co.session(lambda: None, b'a'*32) as a:
                a.prefill([1], lambda: None)
                for seed in (2, 3, 4):
                    a.sample(1., 1., 0, seed, .005)
                with self.co.session(lambda: None, b'b'*32) as b:
                    b.prefill([2], lambda: None)
                    a.sample(1., 1., 0, 5, .005)
                self.assertEqual((a.drafts_offered, a.drafts_accepted), (2, 1))
                for seed in (6, 7):
                    a.sample(1., 1., 0, seed, .005)
                self.assertEqual((a.drafts_offered, a.drafts_accepted), (3, 2))
            self.assertIsNone(a.engram_delta)
            self.assertIsNone(b.engram_delta)
        self.assertEqual(self.co.metrics(), dict(swarm_epochs=2, swarm_joint_rounds=0, swarm_peak_width=1))
        self.co.close()

    def joint(self, swap=False):
        original = self.e._round_trip
        def reply(data, timeout):
            token = original(data, timeout)
            return 'T 1 98\n' if swap and data.startswith(b'WS ') else token
        with patch.object(self.e, '_round_trip', reply), ThreadPoolExecutor(2) as pool, \
                self.co.session(lambda: None, b'a'*32) as a, self.co.session(lambda: None, b'b'*32) as b:
            a.prefill([1], lambda: None)
            b.prefill([2], lambda: None)
            with self.e.lock:
                futures = [pool.submit(l.sample, 1., 1., 0, seed, .005) for l,seed in ((a,97), (b,98))]
                with self.co.cv:
                    self.assertTrue(self.co.cv.wait_for(lambda: a.call and b.call, 4))
            for i, f in enumerate(futures):
                if swap:
                    self.assertIsInstance(f.exception(4), EngineError)
                else:
                    self.assertEqual(f.result(4), 97+i)

    def test_joint_round(self):
        self.joint()
        self.assertEqual(self.co.metrics(), dict(swarm_epochs=1, swarm_joint_rounds=1, swarm_peak_width=2))
        self.co.close()

    def test_dynamic_order_ticket(self):
        self.co.multi=2
        a,b=(Mock(call=('S',(k,0),None),position=0) for k in (97,98))
        self.co.slot[:2]=[a,b]
        # Lane 1 supplies its next seed before lane 0 finishes its first draw.
        b.complete.side_effect=lambda token: setattr(b,'call',('S',(99,0),None))
        with patch.object(self.e,'_round_trip',side_effect=[
                'T 1 98 0 98','A 1 99 1 99','T 0 97 0 97','OK']) as pipe:
            self.co._round()
            self.assertEqual([c.args[0] for c in pipe.call_args_list],
                             [b'WS 128 97 128 98\n',b'99\n',b'-\n',b'-\n'])
            a.complete.assert_called_once_with(97)
            self.assertEqual([c.args[0] for c in b.complete.call_args_list],[98,99])
            self.assertEqual(self.co.metrics()['swarm_joint_rounds'],1)
            for invalid in [['T 0 97 1 97'],['T 0 97 0 98'],['T 1 98'],
                            ['A 0 97','T 1 99 0 99'],['A 0 97 0 97','T 1 99']]:
                pipe.side_effect=invalid
                with self.assertRaises(EngineError): self.co._round()
            self.assertEqual(self.co.metrics()['swarm_joint_rounds'],1)
        self.co.close()

    def test_wrong_order_fails_before_delivery(self):
        with self.assertRaises(EngineError):
            self.joint(swap=True)
        self.e.proc.kill.assert_called_once()
        self.assertEqual(self.co.joint_rounds, 0)
        with self.assertRaises(EngineError):
            self.co.close()

    def test_bad_prompt_and_handback(self):
        self.co.close()
        for op, value in [('WN', -1), ('WN', 2), ('WL', -1), ('WL', 0), ('WL', 500001)]:
            e = Pipe()
            co = Coordinator(e)
            original = e._round_trip
            def reply(data, timeout):
                if data.startswith(op.encode() + b' '):
                    return f'OK {value}\n'
                return original(data, timeout)
            with self.subTest(op=op, value=value), patch.object(e, '_round_trip', reply), \
                    self.assertRaises(EngineError), co.session(lambda: None, b'a'*32) as a:
                a.prefill([1], lambda: None)
                with co.session(lambda: None, b'b'*32) as b:
                    b.prefill([2], lambda: None)
            e.proc.kill.assert_called_once()
            with self.assertRaises(EngineError):
                co.close()

    def test_cancel_last_parked_prompt_after_parent_left(self):
        # Parent exits during WN, then the only remaining client cancels
        # between MORE and WC. A vacant slot zero is not a ready survivor.
        first = threading.Event()
        original = self.e._round_trip
        def reply(data, timeout):
            if data == b'WL 0\n':
                self.e.ops.append('WL')
                return 'OK 0\n'
            return original(data, timeout)
        def progress(n):
            first.set()
            with self.co.cv:
                self.assertTrue(self.co.cv.wait_for(lambda: not self.co.slot[0].alive, 4))
            raise Cancelled()
        def run():
            with self.assertRaises(Cancelled), self.co.session(lambda: None, b'b'*32) as b:
                b.prefill([2, 3], lambda: None, progress)
        self.e.splits = 1
        with patch.object(self.e, '_round_trip', reply), ThreadPoolExecutor(1) as pool:
            with self.co.session(lambda: None, b'a'*32) as a:
                a.prefill([1], lambda: None)
                f = pool.submit(run)
                self.assertTrue(first.wait(4))
            f.result(4)
        self.assertIsNone(self.e._space)
        self.assertEqual(self.e.ops[-2:], ['WX', 'WL'])
        with self.co.session(lambda: None, b'c'*32) as c:
            c.prefill([4], lambda: None)
            self.assertEqual(c.sample(1.,1.,0,8,.005), 8)
        self.co.close()
