"""Lab only. One pipe owner, three HTTP consumers. Never guess a client's seed."""
from concurrent.futures import Future
from contextlib import contextmanager
import threading

from .engine import COMMAND_TIMEOUT_S, Cancelled, EngineError


def require(ok):
    if not ok:
        raise EngineError()


class Lane:
    ram_stats = None
    profile = 'off'
    drafts_accepted = drafts_offered = 0
    position = 0
    call = None
    alive = True

    def __init__(self, owner, space):
        self.owner, self.space = owner, space
        self.identity = owner.e.identity
        self.domain = owner.e.namespace(space)

    def engram_stats(self):
        # Never charge another stream's reads to this request.
        return {}

    def submit(self, op, *args):
        done = Future()
        with self.owner.cv:
            require(self.call is None and not self.owner.failed)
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
        return self.submit('P', ids, check, progress)

    def sample(self, temperature, p, k, seed, min_p):
        require((temperature,p,k,min_p)==(1,1,0,.005))
        return self.submit('S', seed)


class Coordinator:
    capacity = 3

    def __init__(self, engine):
        require(engine.ram_enabled and engine.profile=='off' and engine._lite and engine.ctx==500000)
        self.e = engine
        self.cv = threading.Condition()
        self.clients = []
        self.waiting = 0
        self.exclusive = self.failed = self.closed = self.multi = False
        self.slot = [None]*3
        self.epochs = self.parallel_rows = 0
        self.worker = threading.Thread(target=self._serve, daemon=True)
        self.worker.start()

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
            self.exclusive = exclusive
            lane = Lane(self,space)
            lane.check = check
            if not exclusive:
                self.clients.append(lane)
        try:
            if exclusive:
                with self.e.session(check) as engine:
                    engine.bind_space(space)
                    yield engine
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
            require(not self.clients or self.failed)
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
        self.e.position = int(reply[1])
        self.e._space = None
        if lane:
            lane.offered=lane.accepted=0
            require(lane.position == self.e.position)
            self.e._space = lane.domain
            # The next S has no pending proposal; its native counts start at zero.
            self.slot[0] = lane
        self.slot[1:] = [None,None]
        self.multi = False

    def _prompt(self,l):
        ids,check,progress = l.call[1]
        e=self.e
        check()
        if not any(self.slot) and not self.multi:
            e.bind_space(l.space)
            if e.visual:
                e.bind_visual((), b'V 0\n', 0)
            reused=e.prefill(ids,check,progress)
            self.slot[0]=l
            l.ram_stats=e.ram_stats
        else:
            if not self.multi:
                require(self._line('W 2')=='OK')
                self.multi=2
                self.epochs+=1
            j=self.slot.index(None)
            if j==2 and self.multi==2:
                require(self._line('W3')=='OK')
                self.multi=3
            cmd=f'WN {j} {l.domain.hex()} '+' '.join(map(str,ids))
            while True:
                kind,n=self._line(cmd).split()
                if kind=='OK':
                    reused=int(n)
                    break
                require(kind=='MORE' and int(n)<len(ids))
                try:
                    check()
                    if progress: progress(int(n))
                except BaseException:
                    require(self._line(f'WX {j}')=='OK')
                    raise
                # An admitted long prompt must not hold every SSE stream
                # through its entire prefill. The dormant lane's GDP, KV,
                # checkpoint list and pending cursor remain its own.
                if any(peer and peer.call for peer in self.slot):
                    self._round()
                cmd=f'WC {j}'
            self.slot[j]=l
        l.position=len(ids)
        l.complete(reused)

    def _round(self):
        # Fixed-size rendezvous windows bound admission delay. The HTTP parser
        # approves every next token. No draws beyond EOS, disconnect or STOP.
        width=[0]*3
        fields=[]
        for j,l in enumerate(self.slot[:self.multi]):
            if not l or not l.call:
                fields.append('0')
                continue
            require(l.call[0]=='S')
            width[j]=min(16,self.e.ctx-l.position)
            require(width[j]>0)
            fields.append(f'{width[j]} {l.call[1][0]}')
        cmd='WS '+' '.join(fields)
        while True:
            reply=self._line(cmd)
            if reply=='OK':
                require(not any(width))
                break
            tag,index,token=reply.split()
            j=int(index)
            require(tag=='T' and 0<=j<3 and width[j] and 0<=int(token)<262144)
            self.parallel_rows+=1
            l=self.slot[j]
            l.position+=1
            l.complete(int(token))
            width[j]-=1
            cmd='-'
            if width[j]:
                with self.cv:
                    self.cv.wait_for(lambda: l.call or not l.alive,timeout=.002)
                    if l.call:
                        require(l.call[0]=='S')
                        cmd=str(l.call[1][0])
                    else:
                        width[j]=0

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
                        if self.multi and len(active)<=1:
                            self._leave()
                        elif not self.multi and self.slot[0] in leaving:
                            # Zenith's T precedes completion of its last GPU
                            # step. As on ordinary HTTP, fence before success.
                            self.e.engram_stats()
                        with self.cv:
                            for l in leaving:
                                if l in self.slot:
                                    self.slot[self.slot.index(l)]=None
                                self.clients.remove(l)
                            self.cv.notify_all()
                        continue
                    if incoming:
                        l=incoming[0]
                        try:
                            self._prompt(l)
                        except (Cancelled,OSError) as exc:
                            l.complete(exc=exc)
                        continue
                    for client in self.slot:
                        if client and client.call:
                            try:
                                client.check()
                            except (Cancelled,OSError) as exc:
                                client.complete(exc=exc)
                    if not any(client and client.call for client in self.slot):
                        continue
                    if self.multi:
                        self._round()
                    else:
                        l=self.slot[0]
                        token=self.e.sample(1.,1.,0,l.call[1][0],.005)
                        l.position+=1
                        l.drafts_offered+=self.e.drafts_offered-getattr(l,'offered',0)
                        l.drafts_accepted+=self.e.drafts_accepted-getattr(l,'accepted',0)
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
