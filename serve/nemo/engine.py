"""One persistent, serialized ASCII protocol connection."""

import os
import select
import sys
import zlib
from array import array
import subprocess
import threading
import time
from contextlib import contextmanager

from .chat import EngineError


STARTUP_TIMEOUT_S = 600
COMMAND_TIMEOUT_S = 300
# Below this common prefix a full P is cheap enough; above it, K sends only the
# suffix with checksums of the kept prefix (verified natively, else STALE).
DELTA_MIN_KEEP = 4096


def common_prefix(a, b):
    """Length of the common prefix of two int32 arrays (memcmp-speed slices)."""
    n = min(len(a), len(b))
    x, y = memoryview(a)[:n], memoryview(b)[:n]
    if x == y:
        return n
    lo, hi = 0, n          # x[:lo] == y[:lo], x[:hi] != y[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if x[:mid] == y[:mid]:
            lo = mid
        else:
            hi = mid
    return lo


class Cancelled(Exception):
    pass


class Engine:
    _mirror = None  # see __init__; also the default for instances built without it
    def __init__(self, binary, model, ctx):
        self.ctx = ctx
        self.position = 0
        self.drafts_offered = self.drafts_accepted = 0
        self._stats_reply = None
        # The engine's committed token list as far as this process knows it:
        # the last completed prompt plus every sampled (and therefore decoded)
        # token. None whenever that knowledge is uncertain.
        self._mirror = None
        self.lock = threading.Lock()
        env = os.environ.copy()
        self.ram_enabled = bool(int(env.get('NEMO_RAM_MIB', '0')))
        env.pop('STRATA_API_KEY', None)
        env['NEMO_DRAFT_STATS'] = '1'
        self.proc = subprocess.Popen([binary, model, str(ctx)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=0, env=env)
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            if self._round_trip(b'', STARTUP_TIMEOUT_S) != 'READY\n':
                raise EngineError()
        except BaseException:
            self.proc.kill()
            self.close()
            raise

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.communicate(b'Q\n', timeout=5)
        except (OSError, UnicodeError, subprocess.TimeoutExpired):
            self.proc.kill()
        finally:
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()

    def _round_trip(self, command, timeout):
        # One deadline includes pipe backpressure and partial replies. No timer
        # thread per sampled token, and no late timeout can hit a later request.
        deadline = time.monotonic() + timeout
        poller = select.poll()

        def wait():
            left = deadline - time.monotonic()
            if left <= 0 or not poller.poll(left * 1000):
                raise TimeoutError()

        try:
            if command:
                fd = self.proc.stdin.fileno()
                poller.register(fd, select.POLLOUT)
                pending = memoryview(command)
                while pending:
                    wait()
                    pending = pending[os.write(fd, pending):]
                poller.unregister(fd)
            fd = self.proc.stdout.fileno()
            poller.register(fd, select.POLLIN)
            reply = bytearray()
            while True:
                wait()
                chunk = os.read(fd, 128 - len(reply))
                if not chunk:
                    raise EOFError()
                reply.extend(chunk)
                if b'\n' in chunk:
                    if reply.index(b'\n') != len(reply) - 1:
                        raise EngineError()
                    return reply.decode('ascii')
                if len(reply) == 128:
                    raise EngineError()
        except (OSError, EOFError, UnicodeError, EngineError) as exc:
            # Never reuse a possibly desynchronized pipe. Standalone service_actions
            # observes the exit and returns failure to the external supervisor.
            self.proc.kill()
            raise EngineError() from exc

    def _exchange(self, line):
        # Native counters are relative to P, including manually stepped P/C/X.
        if line.startswith(('P ', 'K ')):
            self.drafts_offered = self.drafts_accepted = 0
            self._stats_reply = None
        answer = self._round_trip((line + '\n').encode('ascii'), COMMAND_TIMEOUT_S)
        fields = answer.split()
        # Legacy engines and non-MTP sessions reply with just T <token>.
        extended = len(fields) == 4 and fields[0] == 'T' and line.startswith('S ')
        if (len(fields) != 2 and not extended) or any(not f.isdigit() or len(f) > 10 for f in fields[1:]):
            raise EngineError()
        if fields[0] == 'T':
            # None = first sample, False = legacy, True = stats (even 0 0).
            # P discards any proposal, so only later samples can verify one.
            first = self._stats_reply is None
            if not line.startswith('S ') or (not first and extended != self._stats_reply):
                raise EngineError()
            if extended:
                offered, accepted = map(int, fields[2:])
                if not 0 <= accepted - self.drafts_accepted <= offered - self.drafts_offered <= (0 if first else 1):
                    raise EngineError()
                self.drafts_offered, self.drafts_accepted = offered, accepted
            self._stats_reply = extended
        return fields[0], int(fields[1])

    @contextmanager
    def session(self, check):
        while not self.lock.acquire(timeout=0.1):
            check()
        try:
            check()
            yield self
        finally:
            # Always consume a command's response before checking cancellation.
            # The next P supplies a full prompt, allowing safe native prefix reuse.
            self.lock.release()

    _space = None

    def bind_space(self, space):
        if self._space == space:
            return False
        if not isinstance(space, bytes) or len(space) != 32:
            raise EngineError()
        self._mirror = None
        self.position = 0
        self._visual = ()
        if self._round_trip(b'N ' + space.hex().encode('ascii') + b'\n', COMMAND_TIMEOUT_S) != 'OK 0\n':
            self.proc.kill()
            raise EngineError()
        self._space = space
        return True

    def bind_visual(self, identity, payload, count):
        # Only called inside session(). A changed digest or position invalidates
        # both mirrors, even when every placeholder ID is identical.
        self._mirror = None
        self.position = 0
        if self._round_trip(payload, COMMAND_TIMEOUT_S) != f'OK {count}\n':
            self.proc.kill()
            raise EngineError()
        self._visual = identity

    def _begin(self, ids):
        # Send only the suffix when most of the prompt is already the engine's
        # token list; the engine checks both checksums of what it keeps.
        mirror, self._mirror = self._mirror, None
        target = array('i', ids)
        if mirror is not None and len(mirror) >= DELTA_MIN_KEEP:
            keep = common_prefix(mirror, target)
            if keep >= DELTA_MIN_KEEP:
                kept = memoryview(target)[:keep].tobytes()
                head = f'K {keep} {zlib.crc32(kept)} {zlib.adler32(kept)}'
                tail = ids[keep:]
                kind, value = self._exchange(head + (' ' + ' '.join(map(str, tail)) if tail else ''))
                if kind != 'STALE':
                    return kind, value, target
        kind, value = self._exchange('P ' + ' '.join(map(str, ids)))
        return kind, value, target

    def prefill(self, ids, check, progress=None):
        kind, value, target = self._begin(ids)
        while kind == 'MORE':
            # Native is parked waiting for C or X. Drain the reset reply before
            # releasing the session, including on disconnect or shutdown.
            try:
                self.position = value
                if progress is not None:
                    progress(value)
                check()
            except BaseException:
                if self._exchange('X') != ('OK', 0):
                    raise EngineError()
                raise
            kind, value = self._exchange('C')
        if kind != 'OK' or value > len(ids):
            raise EngineError()
        if getattr(self, 'ram_enabled', False):
            fields = self._round_trip(b'M\n', COMMAND_TIMEOUT_S).split()
            names = ('source', 'lcp', 'installed', 'computed', 'save_us', 'restore_us', 'replay_us',
                     'bytes', 'budget_evictions', 'expired', 'pressure', 'allocation_failures')
            if len(fields) != len(names)+1 or fields[0] != 'RAM' or not all(v.isdigit() for v in fields[1:]):
                raise EngineError()
            self.cache_source = int(fields[1])
            print('nemo_ram', *(f'{k}={v}' for k, v in zip(names, fields[1:])), file=sys.stderr, flush=True)
        self.position = len(ids)
        self._mirror = target
        return value

    def sample(self, temperature, top_p, top_k, seed, min_p=0.0):
        command = f'S {temperature} {top_p} {top_k} {seed}'
        if min_p:
            command += f' {min_p}'
        mirror, self._mirror = self._mirror, None
        kind, token = self._exchange(command)
        if kind != 'T':
            raise EngineError()
        self.position += 1
        if mirror is not None:
            mirror.append(token)
            self._mirror = mirror
        return token
