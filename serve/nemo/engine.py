"""One persistent, serialized ASCII protocol connection."""

import hashlib
import math
import os
import re
import select
import struct
import zlib
from array import array
import subprocess
import threading
import time
from contextlib import contextmanager

from .chat import EngineError


H5_SHA256 = 'c2fd1d7ac804df54ec06fb0dc3c4aa2d73ee53dd14fef1ab7f7447064fd6214d'
STEERING_SHA256 = '37dd65586cabc3ec7a2d6c5d51fc6c65943be8c729ec8393b782c8e755fe161b'
DECODE_PLANS = ('stock', 'mi50')
PROFILES = ('off', 't1', 't2', 't2-think', 't2-credit')
# Never in PROFILES: production configuration must not be able to name it.
LAB_PROFILE = 'evidence'
EVIDENCE_ZERO = struct.pack('<8s13d', b'D13EVI02', 1.0, *[0.0] * 12)
CREDIT_BYTES = 12336
CREDIT_FIELDS = ('choices', 'positive', 'flipped', 'late')
STARTUP_TIMEOUT_S = 600
COMMAND_TIMEOUT_S = 300
RAM_FIELDS = ('source', 'lcp', 'installed', 'computed', 'save_us', 'restore_us', 'replay_us',
              'bytes', 'budget_evictions', 'expired', 'pressure', 'allocation_failures')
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


def verify_credit(path, pin):
    """Reject anything but the pinned D13OPT02 policy (layout: src/nemo/credit.hpp).

    The engine repeats both checks on the bytes it loads and returns their hash.
    """
    if not isinstance(pin, str) or not re.fullmatch('[0-9a-f]{64}', pin):
        raise ValueError('invalid credit pin')
    if not isinstance(path, (str, os.PathLike)) or not os.path.isfile(path):
        raise ValueError('missing credit policy')
    with open(path, 'rb') as file:
        raw = file.read(CREDIT_BYTES + 1)
    if len(raw) != CREDIT_BYTES or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('unqualified credit policy')
    magic, strength, zero = struct.unpack_from('<8sfI', raw)
    offset, limit = struct.unpack_from('<2d', raw, 32)
    direction = struct.unpack_from('<3072f', raw, 48)
    if (magic != b'D13OPT02' or strength != 0.5 or zero or not math.isfinite(offset) or
            not 0 < limit <= 32 or not all(map(math.isfinite, direction)) or not any(direction)):
        raise ValueError('invalid credit policy')


def verify_evidence(path, pin):
    """Pinned D13EVI02 policy (layout: src/nemo/evidence.hpp). No path is the null."""
    if path is None and pin is None:
        return hashlib.sha256(EVIDENCE_ZERO).hexdigest()
    if not isinstance(pin, str) or not isinstance(path, (str, os.PathLike)) or not os.path.isfile(path):
        raise ValueError('missing evidence policy or pin')
    with open(path, 'rb') as file:
        raw = file.read(len(EVIDENCE_ZERO) + 1)
    if len(raw) != len(EVIDENCE_ZERO) or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('unqualified evidence policy')
    magic, limit, *weights = struct.unpack('<8s13d', raw)
    if magic != b'D13EVI02' or not 0 < limit <= 2 or not all(map(math.isfinite, weights)):
        raise ValueError('invalid evidence policy')
    return pin


def evidence_plan(actions, ctx):
    """[{row, lambda: [4], sham?}] in ascending rows, as sent by the lab runner."""
    if not isinstance(actions, list) or len(actions) > 64:
        raise ValueError('invalid evidence plan')
    plan = []
    for item in actions:
        if not isinstance(item, dict) or item.keys() - {'sham'} != {'row', 'lambda'}:
            raise ValueError('invalid evidence action')
        row, strength, sham = item['row'], item['lambda'], item.get('sham', False)
        if (type(row) is not int or not (plan[-1][0] if plan else 0) < row < ctx or type(sham) is not bool or
                not isinstance(strength, list) or len(strength) != 4 or
                not all(type(v) in (int, float) and abs(v) <= 2 for v in strength)):
            raise ValueError('invalid evidence action')
        plan.append((row, sham, tuple(map(float, strength))))
    return tuple(plan)


class Cancelled(Exception):
    pass


class Engine:
    """Within a session: [N] [V] (P | K [STALE → P]) C* [M] [OA] ([Y] S)* [OA].

    MORE parks native prefill until C or X. Only complete prompts and sampled
    tokens can seed K; X abandons the pending suffix, not the native prefix.
    """

    def __init__(self, binary, model, ctx, *, profile='off', steering=None, decode_plan='stock',
                 credit=None, credit_sha256=None, evidence=None, evidence_sha256=None):
        if (profile not in (*PROFILES, LAB_PROFILE) or
                (profile in ('off', LAB_PROFILE)) != (steering is None)):
            raise ValueError('invalid engine profile')
        if profile == LAB_PROFILE:
            if decode_plan != 'mi50':
                raise ValueError('evidence requires the mi50 decode plan')
            self._evidence_sha256 = verify_evidence(evidence, evidence_sha256)
        elif evidence is not None or evidence_sha256 is not None:
            raise ValueError('an evidence policy requires the evidence profile')
        self._evidence_plan = ()
        if decode_plan not in DECODE_PLANS:
            raise ValueError('invalid decode plan')
        if profile == 't2-credit':
            if decode_plan != 'mi50':
                raise ValueError('t2-credit requires the mi50 decode plan')
            verify_credit(credit, credit_sha256)
        elif credit is not None or credit_sha256 is not None:
            raise ValueError('a credit policy requires the t2-credit profile')
        self._credit_sha256 = credit_sha256
        # Lifetime counters, as of the last OA. Never of prompts or proposals.
        self.credit_stats = dict.fromkeys(CREDIT_FIELDS, 0) if profile == 't2-credit' else None
        self._decode_plan = decode_plan
        self._profile = profile
        self.ctx = ctx
        self._space = None
        self.visual = ()
        self._reset_prompt()
        self.lock = threading.Lock()
        env = os.environ.copy()
        self.ram_enabled = bool(int(env.get('NEMO_RAM_MIB', '0')))
        for key in ('STRATA_API_KEY', 'NEMO_PROFILE', 'NEMO_STEER', 'NEMO_DECODE_PLAN',
                    'NEMO_CREDIT', 'NEMO_CREDIT_SHA256', 'NEMO_EVIDENCE', 'NEMO_EVIDENCE_SHA256'):
            env.pop(key, None)
        if profile == LAB_PROFILE:
            env['NEMO_PROFILE'] = profile
            if evidence is not None:
                env.update(NEMO_EVIDENCE=str(evidence), NEMO_EVIDENCE_SHA256=evidence_sha256)
        elif profile != 'off':
            env.update(NEMO_PROFILE=profile, NEMO_STEER=steering)
        if profile == 't2-credit':
            env.update(NEMO_CREDIT=credit, NEMO_CREDIT_SHA256=credit_sha256)
        if decode_plan != 'stock':
            env['NEMO_DECODE_PLAN'] = decode_plan
        env['NEMO_DRAFT_STATS'] = '1'
        self.proc = subprocess.Popen([binary, model, str(ctx)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=0, env=env)
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            ready = 'READY' if profile == 'off' else f'READY {profile}'
            if profile == 't2-credit':
                ready += f' {credit_sha256} {STEERING_SHA256}'
            if profile == LAB_PROFILE:
                ready += f' {self._evidence_sha256}'
            if decode_plan != 'stock':
                ready += f' {decode_plan} h5mx1'
            if self._round_trip(b'', STARTUP_TIMEOUT_S) != ready + '\n':
                raise EngineError()
        except BaseException:
            self.proc.kill()
            self.close()
            raise

    @property
    def profile(self):
        return self._profile

    @property
    def identity(self):
        identity = {'profile': self.profile}
        if self.profile == LAB_PROFILE:
            identity['evidence_sha256'] = self._evidence_sha256
        elif self.profile != 'off':
            identity.update(model_sha256=H5_SHA256, steering_sha256=STEERING_SHA256)
        if self._decode_plan != 'stock':
            identity['decode_plan'] = self._decode_plan
            identity['weight_layout'] = 'h5mx1'
            identity['model_sha256'] = H5_SHA256
        if self.profile == 't2-credit':
            identity['credit_sha256'] = self._credit_sha256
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
            # M has 64-bit counters; the Credit READY line has two full hashes.
            limit = 512 if command == b'EA\n' else 256 if command in (b'', b'M\n') else 128
            while True:
                wait()
                chunk = os.read(fd, limit - len(reply))
                if not chunk:
                    raise EOFError()
                reply.extend(chunk)
                if b'\n' in chunk:
                    if reply.index(b'\n') != len(reply) - 1:
                        raise EngineError()
                    return reply.decode('ascii')
                if len(reply) == limit:
                    raise EngineError()
        except (OSError, EOFError, UnicodeError, EngineError) as exc:
            # Never reuse a possibly desynchronized pipe. Standalone service_actions
            # observes the exit and returns failure to the external supervisor.
            self.proc.kill()
            raise EngineError() from exc

    def _exchange(self, line):
        # Native counters are relative to P, including manually stepped P/C/X.
        if line.startswith(('P ', 'K ')):
            self._reset_prompt()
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
            # A parked prefill has already been drained by _abort_prefill.
            self.lock.release()

    def _abort_prefill(self):
        # X retains the committed cursor and binding, never the pending suffix.
        try:
            if self._exchange('X') != ('OK', 0):
                raise EngineError()
        except EngineError:
            self.proc.kill()
            raise

    def _replace_binding(self, payload, count):
        # N and V both discard the outgoing prompt, not just its token mirror.
        self._reset_prompt()
        if self._round_trip(payload, COMMAND_TIMEOUT_S) != f'OK {count}\n':
            self.proc.kill()
            raise EngineError()

    def bind_space(self, space):
        if not isinstance(space, bytes) or len(space) != 32:
            raise EngineError()
        if self.profile == LAB_PROFILE:
            domain = f'nemo:{LAB_PROFILE}:{H5_SHA256}:{self._evidence_sha256}'.encode('ascii')
            space = hashlib.sha256(domain + space).digest()
        elif self.profile != 'off':
            domain = f'nemo:{self.profile}:{H5_SHA256}:{STEERING_SHA256}'.encode('ascii')
            if self.profile == 't2-credit':
                domain += b':' + self._credit_sha256.encode('ascii')
            space = hashlib.sha256(domain + space).digest()
        if self._space == space:
            return False
        self._replace_binding(b'N ' + space.hex().encode('ascii') + b'\n', 0)
        self._space = space
        self.visual = ()
        return True

    def bind_visual(self, identity, payload, count):
        self._replace_binding(payload, count)
        self.visual = identity

    def set_evidence(self, plan):
        """Evidence only, before a prompt. Native keeps the rows both plans share."""
        if plan == self._evidence_plan:
            return
        fields = [str(len(plan))]
        for row, sham, strength in plan:
            fields += [str(row), str(int(sham)), *map(repr, strength)]
        self._replace_binding(f'E {" ".join(fields)}\n'.encode('ascii'), len(plan))
        self._evidence_plan = plan

    def read_evidence(self):
        """Last decision executed, replays included. Also waits for the last token."""
        fields = self._round_trip(b'EA\n', COMMAND_TIMEOUT_S).split()
        try:
            if len(fields) != 22 or fields[0] != 'EA':
                raise ValueError()
            applied, row, rows, planned, sham = map(int, fields[1:6])
            values = list(map(float, fields[6:]))
            if not all(map(math.isfinite, values)) or planned not in (0, 1) or sham not in (0, 1):
                raise ValueError()
        except ValueError as exc:
            self.proc.kill()
            raise EngineError() from exc
        return {'applied': applied, 'row': row, 'rows': rows, 'planned': bool(planned), 'sham': bool(sham),
                'lambda': values[:4], 'novelty': values[4:8], 'turn': values[8:12], 'inverted': values[12:]}

    def _read_ram(self, reused, size):
        fields = self._round_trip(b'M\n', COMMAND_TIMEOUT_S).split()
        if (len(fields) != len(RAM_FIELDS) + 1 or fields[0] != 'RAM' or
                not all(v.isdigit() for v in fields[1:])):
            raise EngineError()
        stats = dict(zip(RAM_FIELDS, map(int, fields[1:])))
        if (stats['source'] not in (0, 1, 2) or stats['installed'] != reused or
                stats['computed'] != size - reused):
            raise EngineError()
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
                    raise EngineError()
                self.position = value
                if progress is not None:
                    progress(value)
                check()
            except BaseException:
                self._abort_prefill()
                raise
            kind, value = self._exchange('C')
        if kind != 'OK' or value > len(ids):
            raise EngineError()
        if self.ram_enabled:
            self.ram_stats = self._read_ram(value, len(ids))
        self.position = len(ids)
        self._mirror = target
        return value

    def set_think(self, enabled):
        command = b'Y 0.5\n' if enabled else b'Y -1\n'
        if self._round_trip(command, 60) != f'OK {self.position}\n':
            self.proc.kill()
            raise EngineError()

    def read_credit(self):
        """t2-credit only. Also waits for the last sampled token to be decoded."""
        fields = self._round_trip(b'OA\n', COMMAND_TIMEOUT_S).split()
        if (len(fields) != len(CREDIT_FIELDS) + 1 or fields[0] != 'OA' or
                not all(v.isdigit() for v in fields[1:])):
            self.proc.kill()
            raise EngineError()
        stats = dict(zip(CREDIT_FIELDS, map(int, fields[1:])))
        if (any(stats[k] < v for k, v in self.credit_stats.items()) or
                not max(stats['positive'], stats['flipped']) <= stats['choices'] <= stats['late']):
            self.proc.kill()
            raise EngineError()
        self.credit_stats = stats
        return stats

    def sample(self, temperature, top_p, top_k, seed, min_p=0.0):
        command = f'S {temperature} {top_p} {top_k} {seed}'
        if min_p:
            command += f' {min_p}'
        mirror, self._mirror = self._mirror, None
        kind, token = self._exchange(command)
        if kind != 'T' or token >= 262144:
            raise EngineError()
        self.position += 1
        if mirror is not None:
            mirror.append(token)
            self._mirror = mirror
        return token
