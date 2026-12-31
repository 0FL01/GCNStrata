"""One pipe owner, three HTTP consumers. Never guess a client's seed."""
from concurrent.futures import Future
from contextlib import contextmanager
import threading

from .engine import COMMAND_TIMEOUT_S, Cancelled, EngineError, ProtocolError


def require(ok):
    if not ok:
        raise EngineError()


class Lane:
    ram_stats = None
    profile = 'off'
    drafts_accepted = drafts_offered = 0
    position = previous = 0
    offered = accepted = 0
    baseline = engram_delta = None
    call = None
    alive = True
    ready = False

    def __init__(self, owner, space):
        self.owner, self.space = owner, space
        self.identity = owner.e.identity
        self.domain = owner.e.namespace(space)

    def submit(self, op, *args):
        done = Future()
        with self.owner.cv:
            require(self.alive and self.call is None and not self.owner.failed)
            self.call = (op, args, done)
            self.owner.cv.notify_all()
        return done.result()

    def complete(self, result=None, exc=None):
        with self.owner.cv:
            done = self.call[-1]
            self.call = None
            if exc is not None:
                done.set_exception(exc)
            else:
                done.set_result(result)

    def prefill(self, ids, check, progress=None):
        require(not self.position and 0 < len(ids) < self.owner.e.ctx)
        return self.submit('P', ids, check, progress)

    def memory(self, flags):
        require(self.ready and self.owner.e.memory23)
        return self.submit('M', flags)

    def sample(self, temperature, p, k, seed, min_p, *, head=0):
        require(self.ready and self.position < self.owner.e.ctx and (temperature,p,k,min_p)==(1,1,0,.005))
        return self.submit('S', seed, head)


class Coordinator:
    capacity = 3

    def __init__(self, engine):
        require(engine.ram_enabled and engine.profile=='off' and engine._lite and engine.ctx==500000)
        self.e = engine
        if getattr(engine, 'solo_depth', False):
            self.capacity = 1
        self.pair = []
        self.cv = threading.Condition()
        self.clients = []
        self.waiting = 0
        self.exclusive = self.failed = self.closed = self.multi = False
        self.slot = [None]*3
        self.epochs = self.parallel_rows = self.joint_rounds = self.peak_width = 0
        self.worker = threading.Thread(target=self._serve, daemon=True)
        self.worker.start()

    def metrics(self):
        with self.cv:
            return dict(swarm_epochs=self.epochs, swarm_joint_rounds=self.joint_rounds,
                        swarm_peak_width=self.peak_width)

    @contextmanager
    def session(self, check, space, *, exclusive=False):
        with self.cv:
            self.waiting += int(exclusive)
            try:
                while True:
                    require(not self.failed and not self.closed)
                    check()
                    if not self.exclusive and (not self.clients if exclusive else
                                               not self.waiting and len(self.clients)<self.capacity):
                        break
                    self.cv.wait(.1)
            finally:
                self.waiting -= int(exclusive)
                self.cv.notify_all()
            lane = Lane(self,space)
            self.exclusive = exclusive
            lane.check = check
            if not exclusive:
                self.clients.append(lane)
        try:
            if exclusive:
                try:
                    with self.e.session(check) as engine:
                        engine.bind_space(space)
                        yield engine
                except ProtocolError:
                    with self.cv:
                        self.failed = True
                        self.e.proc.kill()
                    raise
            else:
                yield lane
        finally:
            with self.cv:
                self.exclusive = False
                lane.alive = False
                self.cv.notify_all()
                self.cv.wait_for(lambda: self.failed or lane not in self.clients)
        require(not self.failed)

    def close(self):
        with self.cv:
            require(not self.exclusive and (not self.clients or self.failed))
            self.closed = True
            self.cv.notify_all()
        self.worker.join()
        require(not self.failed)

    def _line(self, line):
        return self.e._round_trip((line+'\n').encode('ascii'), COMMAND_TIMEOUT_S).strip()

    def _leave(self):
        keep = next((i for i,l in enumerate(self.slot) if l and l.alive),0)
        lane = self.slot[keep]
        reply = self._line(f'WL {keep}').split()
        require(len(reply)==2 and reply[0]=='OK')
        self.e._reset_prompt()
        require(reply[1].isdigit() and int(reply[1]) <= self.e.ctx)
        self.e.position = int(reply[1])
        self.e._space = None
        # With no survivor, a drained WX can leave an empty or partial
        # slot zero. Forget its binding; only a new N/P can resume serving.
        if lane and lane.alive:
            lane.offered=lane.accepted=0
            require(0 < lane.position == self.e.position)
            self.e._space = lane.domain
            # The next S has no pending proposal; its native counts start at zero.
            self.slot[0] = lane
        else:
            self.slot[0] = None
        self.slot[1:] = [None,None]
        self.multi = False

    def _cancel_prompt(self,l,exc):
        if l in self.slot:
            j=self.slot.index(l)
            require(self._line(f'WX {j}')=='OK')
            self.slot[j]=None
        l.complete(exc=exc)

    def _cold_peers(self,primary):
        # Only at the initial P fence, never after a draw or on a warm
        # primary. No batching timer: collect arrivals during real C1 work.
        with self.cv:
            peers=[l for l in self.clients if l is not primary and l.call and l.call[0]=='P']
        if len(peers)!=2:
            return
        sizes=[len(l.call[1][0]) for l in [primary,*peers]]
        # At most one checkpoint interval, with similar TTFT budgets. A
        # short request or a context rebuild belongs on the fair path.
        if min(sizes)<2048 or max(sizes)>min(16384,2*min(sizes)):
            return
        for l in peers:
            try:
                l.call[1][1]()
            except (Cancelled,OSError) as exc:
                self._cancel_prompt(l,exc)
                return
        require(self._line('W 3')=='OK')
        self.multi=3
        primary.baseline=None
        with self.cv:
            self.epochs+=1
        cold=True
        for j,l in enumerate(peers,1):
            ids=l.call[1][0]
            tag,n=self._line(f'WB {j} {l.domain.hex()} '+' '.join(map(str,ids))).split()
            require(tag=='BASE' and n.isdigit() and int(n)<=len(ids))
            self.slot[j]=l
            cold &= int(n)==0
        # Both WB calls retain their RAM views. Even a partial hit on
        # either side sends both clients back through ordinary WC.
        if cold:
            self.pair=peers
            self.pair_ticks=0

    def _advance_pair(self):
        # Before the first clock a survivor can still use WC. Afterwards
        # its in-flight edges belong to WF until completion or WX.
        for l in self.pair[:]:
            try:
                l.call[1][1]()
            except (Cancelled,OSError) as exc:
                self._cancel_prompt(l,exc)
                self.pair.remove(l)
        if not self.pair_ticks and len(self.pair)<2:
            self.pair.clear()
        if not self.pair:
            return
        # Two 16K inputs at 256 rows, six pipeline edges, two clocks/WF.
        # Reject a stuck BUSY cursor rather than polling the pipe forever.
        self.pair_ticks+=1
        require(self.pair_ticks<=67)
        tag,*counts=self._line('WF').split()
        require(tag=='PAIR' and len(counts)==2 and all(n.isdigit() for n in counts))
        for l in self.pair:
            n=int(counts[self.slot.index(l)-1])
            require(l.position<=n<=len(l.call[1][0]))
        for l in self.pair[:]:
            ids,check,progress=l.call[1]
            n=int(counts[self.slot.index(l)-1])
            try:
                check()
                if n==l.position:
                    continue
                l.position=n
                if n==len(ids):
                    self.pair.remove(l)
                    l.ready=True
                    l.complete(0)
                elif progress:
                    progress(n)
            except (Cancelled,OSError) as exc:
                self._cancel_prompt(l,exc)
                self.pair.remove(l)
        # A newly admitted third prompt gets turns too.
        with self.cv:
            for l in self.pair:
                self.clients.remove(l)
                self.clients.append(l)

    def _prompt(self,l):
        ids,check,progress = l.call[1]
        e=self.e
        check()
        if not any(self.slot) and not self.multi:
            l.baseline = e.engram_stats()
            e.bind_space(l.space)
            if e.visual:
                e.bind_visual((), b'V 0\n', 0)
            l.previous = e.position
            reused=e.prefill(ids,check,progress)
            self.slot[0]=l
            l.ram_stats=e.ram_stats
            if not reused and len(ids)>=2048:
                self._cold_peers(l)
        else:
            if not self.multi:
                require(self._line('W 2')=='OK')
                self.multi=2
                # Even a subsequently cancelled WN can change process counters.
                self.slot[0].baseline = None
                with self.cv:
                    self.epochs += 1
            # A parked P owns its slot until OK or a drained WX. Yield after
            # each chunk so departures, new prompts and draws can all run.
            if l in self.slot:
                j=self.slot.index(l)
                cmd=f'WC {j}'
            else:
                j=self.slot.index(None)
                if j==2 and self.multi==2:
                    require(self._line('W3')=='OK')
                    self.multi=3
                check()
                cmd=f'WN {j} {l.domain.hex()} '+' '.join(map(str,ids))
            kind,n=self._line(cmd).split()
            require(n.isdigit() and int(n) <= len(ids))
            self.slot[j]=l
            if kind=='BUSY':
                require(l.position<=int(n)<len(ids))
                check()
                with self.cv:
                    self.clients.remove(l)
                    self.clients.append(l)
                return
            if kind=='MORE':
                require(l.position<int(n)<len(ids))
                l.position=int(n)
                check()
                if progress: progress(l.position)
                with self.cv:
                    self.clients.remove(l)
                    self.clients.append(l)
                return
            require(kind=='OK')
            reused=int(n)
        l.position=len(ids)
        l.ready = True
        l.complete(reused)

    @staticmethod
    def _draw(l):
        if not l or not l.call or l.call[0]!='S':
            return False
        try:
            l.check()
        except (Cancelled,OSError) as exc:
            l.complete(exc=exc)
            return False
        return True

    def _round(self):
        # End a window at the next ACK if membership changes. The HTTP parser
        # approves every next token. No draws beyond EOS, disconnect or STOP.
        width=[0]*3
        fields=[]
        quota=2 if self.pair else (4 if any(p and not p.ready for p in self.slot) else 128)
        # A corrected draw needs full logits. Drain WS at its preceding ACK;
        # execute just one row for each ready participant, then resume WS.
        with self.cv:
            memory = any(l and l.call and l.call[0]=='S' and l.call[1][1] for l in self.slot)
        if memory:
            quota = 1
        for j,l in enumerate(self.slot[:self.multi]):
            if not self._draw(l):
                fields.append('0')
                continue
            if l.call[1][1] and not memory:  # arrived after the snapshot
                fields.append('0')
                continue
            width[j]=min(quota,self.e.ctx-l.position)
            require(width[j]>0)
            mode = f'{l.call[1][1]} ' if memory else ''
            fields.append(f'{width[j]} {mode}{l.call[1][0]}')
        if not any(width):
            return
        participants = sum(n > 0 for n in width)
        active={l for l,w in zip(self.slot,width) if w}
        draining=False
        cursor = 0
        # Native may decline Duo even with two draws (e.g. long context).
        # The first reply selects ticketed Duo or ordered fallback for all WS rows.
        flow = self.multi == 2 and participants == 2
        received = [0,0]
        cmd=('WM23 ' if memory else 'WS ')+' '.join(fields)
        while True:
            reply=self._line(cmd)
            if reply=='OK':
                # A nonzero width cannot drain without at least one T/A for
                # that lane. Count only complete, natively acknowledged WS.
                require(not any(width))
                with self.cv:
                    self.joint_rounds += int(participants >= 2)
                    self.peak_width = max(self.peak_width, participants)
                break
            tag,index,token,*stamp=reply.split()
            require(index.isdigit() and token.isdigit())
            j=int(index)
            # Reject a misrouted reply before waking any consumer.
            require(any(width))
            require(tag in ('T','A') and 0 <= j < self.multi and width[j] and int(token)<262144)
            if stamp:
                require(flow and stamp==[str(received[j]),str(self.slot[j].call[1][0])])
                received[j]+=1
            else:
                while not width[cursor]:
                    cursor = (cursor + 1) % self.multi
                require(not any(received) and j==cursor)
                flow=False
                cursor=(cursor+1)%self.multi
            self.parallel_rows+=1
            l=self.slot[j]
            l.position+=1
            l.complete(int(token))
            width[j]=0 if tag=='A' else width[j]-1
            cmd='-'
            if not width[j]:
                draining=True
            else:
                with self.cv:
                    self.cv.wait_for(lambda: l.call or not l.alive,timeout=.002)
                    # Never tie admission or C1 hand-back to all 128 steps.
                    draining |= (any(not x.alive for x in self.clients) or
                                 any(x.call and x not in active and (x.ready or quota>4)
                                     for x in self.clients))
                if not draining and self._draw(l) and not l.call[1][1]:
                    cmd=str(l.call[1][0])
                else:
                    width[j]=0
                    draining=True

    def _serve(self):
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.closed or any(l.call or not l.alive for l in self.clients))
                    if self.closed:
                        return
                    leaving=[l for l in self.clients if not l.alive]
                    incoming=[l for l in self.clients if l.call and l.call[0]=='P']
                with self.e.lock:
                    if leaving:
                        active=[l for l in self.slot if l and l.alive]
                        parked=any(l.call and l.call[0]=='P' for l in active)
                        if self.multi and len(active)<=1 and not parked:
                            self._leave()
                        elif not self.multi and self.slot[0] in leaving:
                            # Zenith's T precedes completion of its last GPU
                            # step. As on ordinary HTTP, fence before success.
                            lane = self.slot[0]
                            after = self.e.engram_stats()
                            if lane.baseline is not None:
                                lane.engram_delta = {k: v - lane.baseline[k] for k, v in after.items()}
                        with self.cv:
                            for l in leaving:
                                if l in self.slot:
                                    self.slot[self.slot.index(l)]=None
                                self.clients.remove(l)
                            self.cv.notify_all()
                        continue
                    if incoming and incoming[0] in self.pair:
                        self._advance_pair()
                    elif incoming:
                        l=incoming[0]
                        try:
                            self._prompt(l)
                        except (Cancelled,OSError) as exc:
                            self._cancel_prompt(l,exc)
                    for j,l in enumerate(self.slot):
                        if l and l.call and l.call[0]=='M':
                            reply=self._line(f'M23 {j} {l.call[1][0]}')
                            require(reply in ('M 0','M 1','M 2'))
                            l.complete(int(reply[-1]))
                    # A departure can leave just a parked prompt. Promote it
                    # only after the final WC, before its first solo draw.
                    if self.multi and len(self.clients)==1 and any(
                            l and l.call and l.call[0]=='S' for l in self.slot):
                        self._leave()
                    if self.multi:
                        self._round()
                    elif self._draw(self.slot[0]):
                        l=self.slot[0]
                        seed,head=l.call[1]
                        token=(self.e.sample(1.,1.,0,seed,.005,head=head) if head else
                               self.e.sample(1.,1.,0,seed,.005))
                        l.position+=1
                        l.drafts_offered+=self.e.drafts_offered-l.offered
                        l.drafts_accepted+=self.e.drafts_accepted-l.accepted
                        l.offered=self.e.drafts_offered
                        l.accepted=self.e.drafts_accepted
                        l.complete(token)
        except BaseException:
            with self.cv:
                self.failed=True
                self.e.proc.kill()
                for l in self.clients:
                    if l.call: l.complete(exc=EngineError())
                self.cv.notify_all()
