"""One persistent, serialized ASCII protocol connection."""

import hashlib
import os
import select
import zlib
from array import array
import subprocess
import threading
import time
from contextlib import contextmanager

from .chat import EngineError


# On ROCr this is also a per-process, per-GPU eager reserve (default
# 140 MiB). Keep hot queue scratch resident: 1 MiB forces transient
# backing on each update_norm, 8 MiB covers the MI50 graph.
MI50_SCRATCH = str(8 << 20)
DEFAULT_MIN_P = 0.005
H5_SHA256 = 'c2fd1d7ac804df54ec06fb0dc3c4aa2d73ee53dd14fef1ab7f7447064fd6214d'
STEERING_SHA256 = '37dd65586cabc3ec7a2d6c5d51fc6c65943be8c729ec8393b782c8e755fe161b'
BRIDGE_SHA256 = '68bb3af115f267b5b52b15a65757abd4de91806c0d54a1351b192a0be265ef12'
PREDICTOR_SHA256 = '044092a3f0513cc3273f90f59dbb3bfe0941dac749d4783842dad8a0df8c1db8'
ENGRAM_ROOT = '/home/radneon/models-nvme/nemo-engram-l1-20261224'
ENGRAM_SHA256 = '54b3559a5707dc7275b308f986b340caa843ac30bc17045e56b8f583d097641a'
ENGRAM_SCOPE = 'content-v3'
ENGRAM_FIELDS = ('evaluations', 'fired', 'reads', 'bytes', 'cache_hits', 'masked')
DECODE_PLANS = ('stock', 'mi50')
STARTUP_TIMEOUT_S = 600
COMMAND_TIMEOUT_S = 300
RAM_FIELDS = ('source', 'lcp', 'installed', 'computed', 'save_us', 'restore_us', 'replay_us',
              'bytes', 'budget_evictions', 'expired', 'pressure', 'allocation_failures')
# Below this common prefix a full P is cheap enough; above it, K sends only the
# suffix with checksums of the kept prefix (verified natively, else STALE).
DELTA_MIN_KEEP = 4096


def verify_engram(root, profile, decode_plan):
    if root != ENGRAM_ROOT or profile != 'off' or decode_plan != 'mi50':
        raise ValueError('invalid Engram configuration')
    # The control plane verifies the large payload under read leases. Pin only
    # the small manifest here and require the loaded native identity after READY.
    with open(os.path.join(root, 'SHA256SUMS'), 'rb') as manifest:
        data = manifest.read(4097)
        if len(data) > 4096 or hashlib.sha256(data).hexdigest() != ENGRAM_SHA256:
            raise ValueError('unqualified Engram manifest')
    return ENGRAM_SHA256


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


class ProtocolError(EngineError):
    """Invalid native response, distinct from a request-local output error."""


class Cancelled(Exception):
    pass


class Engine:
    """Within a session: [N] [V] (P | K [STALE → P]) C* [M] ([Y] S)*.

    MORE parks native prefill until C or X. Only complete prompts and sampled
    tokens can seed K; X abandons the pending suffix, not the native prefix.
    """

    def __init__(self, binary, model, ctx, *, profile='off', steering=None, decode_plan='stock', engram=None):
        if profile not in ('off', 't1', 't2', 't2-think') or (profile == 'off') != (steering is None):
            raise ValueError('invalid engine profile')
        if decode_plan not in DECODE_PLANS:
            raise ValueError('invalid decode plan')
        self._engram_sha256 = verify_engram(engram, profile, decode_plan) if engram is not None else None
        self._engram_stats = {}
        self._decode_plan = decode_plan
        self._profile = profile
        self._lite = False
        self.ctx = ctx
        self._space = None
        self.visual = ()
        self._reset_prompt()
        self.lock = threading.Lock()
        env = os.environ.copy()
        self.ram_mib = int(env.get('NEMO_RAM_MIB', '0'))
        self.ram_enabled = bool(self.ram_mib)
        for key in ('STRATA_API_KEY', 'NEMO_PROFILE', 'NEMO_STEER', 'NEMO_DECODE_PLAN', 'NEMO_ENGRAM'):
            env.pop(key, None)
        if profile != 'off':
            env.update(NEMO_PROFILE=profile, NEMO_STEER=steering)
        if decode_plan != 'stock':
            env['NEMO_DECODE_PLAN'] = decode_plan
            env['HSA_SCRATCH_SINGLE_LIMIT'] = MI50_SCRATCH
        if engram is not None:
            env['NEMO_ENGRAM'] = engram
        env['NEMO_DRAFT_STATS'] = '1'
        self.proc = subprocess.Popen([binary, model, str(ctx)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=0, env=env)
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            ready = 'READY' if profile == 'off' else f'READY {profile}'
            if decode_plan != 'stock':
                ready += f' {decode_plan} h5mx1'
            actual = self._round_trip(b'', STARTUP_TIMEOUT_S)
            if self._engram_sha256 and actual == f'{ready} lite {BRIDGE_SHA256} {PREDICTOR_SHA256}\n':
                self._lite = True
            elif actual != ready + '\n':
                raise EngineError()
            self.engram_stats()
            # Both READY and E have attested the loaded graph and scope. No
            # diagnostic protocol or ambient Engram selector is required.
            self.swarm_eligible = (self._lite and self.ctx == 500000 and self.ram_mib == 32768
                                   and env.get('NEMO_MTP') == '1')
            self.require_draft_stats = False
        except BaseException:
            self.proc.kill()
            self.close()
            raise

    def verify_swarm(self):
        # Probe only when starting the standalone service, not for serial
        # replays of older Lite releases with the same READY identity.
        with self.lock:
            reply = self._round_trip(b'W?\n', COMMAND_TIMEOUT_S)
            self.solo_depth = reply == 'SWARM 1 FLOW M31\n' and bool(os.getenv('NEMO_D26'))
            self.memory23 = self.solo_depth or reply == 'SWARM 3 FLOW M31\n'
            if not self.memory23 and reply != 'SWARM 3 FLOW\n':
                self.proc.kill()
                raise EngineError()
            self.require_draft_stats = True

    @property
    def profile(self):
        return self._profile

    @property
    def identity(self):
        identity = {'profile': self.profile}
        if self.profile != 'off':
            identity.update(model_sha256=H5_SHA256, steering_sha256=STEERING_SHA256)
        if self._decode_plan != 'stock':
            identity['decode_plan'] = self._decode_plan
            identity['weight_layout'] = 'h5mx1'
            identity['model_sha256'] = H5_SHA256
        if self._engram_sha256:
            identity['engram_sha256'] = self._engram_sha256
            identity['engram_scope'] = ENGRAM_SCOPE
        if self._lite:
            identity.update(hyperloop='lite', bridge_sha256=BRIDGE_SHA256, predictor_sha256=PREDICTOR_SHA256)
        return identity

    def _reset_prompt(self):
        self.position = 0
        self._mirror = None
        self.ram_stats = None
        self.drafts_offered = self.drafts_accepted = 0
        self._stats_reply = None

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.communicate(b'Q\n', timeout=5)
        except (OSError, UnicodeError, subprocess.TimeoutExpired):
            self.proc.kill()
        finally:
            self._reset_prompt()
            self._space = None
            self.visual = ()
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
            # READY may carry two SHA256 pins; M and E include 64-bit counters.
            limit = 256 if command in (b'', b'M\n', b'E\n') else 128
            while True:
                wait()
                chunk = os.read(fd, limit - len(reply))
                if not chunk:
                    raise EOFError()
                reply.extend(chunk)
                if b'\n' in chunk:
                    if reply.index(b'\n') != len(reply) - 1:
                        raise ProtocolError()
                    return reply.decode('ascii')
                if len(reply) == limit:
                    raise ProtocolError()
        except (OSError, EOFError, UnicodeError, EngineError) as exc:
            # Never reuse a possibly desynchronized pipe. Standalone service_actions
            # observes the exit and returns failure to the external supervisor.
            self.proc.kill()
            raise ProtocolError() from exc

    def _exchange(self, line):
        # Native counters are relative to P, including manually stepped P/C/X.
        if line.startswith(('P ', 'K ')):
            self._reset_prompt()
        answer = self._round_trip((line + '\n').encode('ascii'), COMMAND_TIMEOUT_S)
        fields = answer.split()
        # Legacy engines and non-MTP sessions reply with just T <token>.
        extended = len(fields) == 4 and fields[0] == 'T' and line.startswith(('S ', 'H ', 'B23 '))
        if (len(fields) != 2 and not extended) or any(not f.isdigit() or len(f) > 10 for f in fields[1:]):
            raise ProtocolError()
        if fields[0] == 'T':
            # None = first sample, False = legacy, True = stats (even 0 0).
            # P discards any proposal, so only later samples can verify one.
            first = self._stats_reply is None
            if not line.startswith(('S ', 'H ', 'B23 ')) or (not first and extended != self._stats_reply):
                raise ProtocolError()
            if self.require_draft_stats and not extended:
                raise ProtocolError()
            if extended:
                offered, accepted = map(int, fields[2:])
                if not 0 <= accepted - self.drafts_accepted <= offered - self.drafts_offered <= (0 if first else 1):
                    raise ProtocolError()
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
            # A parked prefill has already been drained by _abort_prefill.
            self.lock.release()

    def _abort_prefill(self):
        # X retains the committed cursor and binding, never the pending suffix.
        try:
            if self._exchange('X') != ('OK', 0):
                raise ProtocolError()
        except EngineError:
            self.proc.kill()
            raise

    def _replace_binding(self, payload, count):
        # N and V both discard the outgoing prompt, not just its token mirror.
        self._reset_prompt()
        if self._round_trip(payload, COMMAND_TIMEOUT_S) != f'OK {count}\n':
            self.proc.kill()
            raise ProtocolError()

    def namespace(self, space):
        if not isinstance(space, bytes) or len(space) != 32:
            raise EngineError()
        if self.profile != 'off':
            domain = f'nemo:{self.profile}:{H5_SHA256}:{STEERING_SHA256}'.encode('ascii')
            space = hashlib.sha256(domain + space).digest()
        elif self._engram_sha256:
            domain = f'nemo:off:{H5_SHA256}:engram:{ENGRAM_SCOPE}:{self._engram_sha256}'.encode('ascii')
            if self._lite:
                domain += f':lite:{BRIDGE_SHA256}:{PREDICTOR_SHA256}'.encode('ascii')
            space = hashlib.sha256(domain + space).digest()
        return space

    def bind_space(self, space):
        space = self.namespace(space)
        if self._space == space:
            return False
        self._replace_binding(b'N ' + space.hex().encode('ascii') + b'\n', 0)
        self._space = space
        self.visual = ()
        return True

    def bind_visual(self, identity, payload, count):
        self._replace_binding(payload, count)
        self.visual = identity

    def engram_stats(self):
        """Process counters; only query at startup or inside the exclusive session."""
        if not self._engram_sha256:
            return {}
        fields = self._round_trip(b'E\n', COMMAND_TIMEOUT_S).split()
        if (len(fields) != 3 + len(ENGRAM_FIELDS) or
                fields[:3] != ['E', self._engram_sha256, ENGRAM_SCOPE] or
                not all(v.isdigit() for v in fields[3:])):
            self.proc.kill()
            raise ProtocolError()
        stats = dict(zip(ENGRAM_FIELDS, map(int, fields[3:])))
        if any(not self._engram_stats.get(k, 0) <= v < 2**64 for k, v in stats.items()):
            self.proc.kill()
            raise ProtocolError()
        self._engram_stats = stats
        return stats

    def _read_ram(self, reused, size):
        fields = self._round_trip(b'M\n', COMMAND_TIMEOUT_S).split()
        if (len(fields) != len(RAM_FIELDS) + 1 or fields[0] != 'RAM' or
                not all(v.isdigit() for v in fields[1:])):
            raise ProtocolError()
        stats = dict(zip(RAM_FIELDS, map(int, fields[1:])))
        if (stats['source'] not in (0, 1, 2) or stats['installed'] != reused or
                stats['computed'] != size - reused):
            raise ProtocolError()
        return stats

    def _begin(self, ids):
        # Send only the suffix when most of the prompt is already the engine's
        # token list; the engine checks both checksums of what it keeps.
        mirror = self._mirror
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
                if not self.position < value < len(ids):
                    raise ProtocolError()
                self.position = value
                if progress is not None:
                    progress(value)
                check()
            except BaseException:
                self._abort_prefill()
                raise
            kind, value = self._exchange('C')
        if kind != 'OK' or value > len(ids):
            raise ProtocolError()
        if self.ram_enabled:
            self.ram_stats = self._read_ram(value, len(ids))
        self.position = len(ids)
        self._mirror = target
        return value

    def set_think(self, enabled):
        command = b'Y 0.5\n' if enabled else b'Y -1\n'
        if self._round_trip(command, 60) != f'OK {self.position}\n':
            self.proc.kill()
            raise ProtocolError()

    def sample(self, temperature, top_p, top_k, seed, min_p=DEFAULT_MIN_P, hints=None, *, head=0):
        command = f'S {temperature} {top_p} {top_k} {seed}'
        if head:
            if head not in (1,2) or (temperature, top_p, top_k, min_p, hints) != (1,1,0,.005,None):
                raise ValueError('unsupported memory draw')
            command = f'B23 {head} {seed}'
        elif hints is not None:
            if (temperature, top_p, top_k, min_p) != (1,1,0,0):
                raise ValueError('unsupported draft hint')
            command = f'H {seed} {hints[0]} {hints[1]}'
        else:
            # Always spell out the cutoff: legacy four-field S means unfiltered.
            command += f' {min_p}'
        mirror, self._mirror = self._mirror, None
        kind, token = self._exchange(command)
        if kind != 'T' or token >= 262144:
            raise ProtocolError()
        self.position += 1
        if mirror is not None:
            mirror.append(token)
            self._mirror = mirror
        return token
