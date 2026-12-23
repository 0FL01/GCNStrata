"""One persistent, serialized ASCII protocol connection."""

import hashlib
import os
import re
import select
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
STARTUP_TIMEOUT_S = 600
COMMAND_TIMEOUT_S = 300
RAM_FIELDS = ('source', 'lcp', 'installed', 'computed', 'save_us', 'restore_us', 'replay_us',
              'bytes', 'budget_evictions', 'expired', 'pressure', 'allocation_failures')
# Research only (src/nemo/loop.hpp): ambient NEMO_LOOP on a standalone t2 process.
# production_policy already rejects it for --config. Ratios are parts per million.
LOOPS = ('shadow', 'replay', 'reroute', 'fixed', 'exit', 'memory', 'deep', 'steady', 'reread',
         'ready', 'ready-shadow', 'circuit', 'ground', 'finish', 'outset', 'adrift',
         'outset-returns', 'renew', 'retrace', 'firm', 'broad', 'asked', 'hindsight')
ADAPTER_BYTES = (2 * 9216 + 1) * 4  # hindsight's learned file, FP32
LOOP_FIELDS = ('rows', 'output_rows', 'open', 'capped', 'switched', 'mismatched',
               'rel_p50_ppm', 'rel_p90_ppm', 'dose_mean_ppm', 'switch_energy_ppm')
EXIT_FIELDS = ('familiar_p10_ppm', 'familiar_p50_ppm', 'familiar_p90_ppm', 'familiar_head_ppm',
               'familiar_tail_ppm', 'decisive_p10_ppm', 'decisive_p50_ppm', 'held_gain_ppm', 'route_gain_ppm',
               'activation_rms_ppm', 'routing_rms_ppm', 'total_rms_ppm')
# ready and ready-shadow (src/nemo/proposal.hpp) act in the sampler and report these instead.
READY_FIELDS = ('think_draws', 'proposals', 'supported', 'accepted', 'after_support',
                'compared', 'same_tool', 'same_action', 'second_pass_rows', 'second_pass_us')
# So does firm (src/nemo/firm.hpp), outside THINK.
FIRM_FIELDS = ('action_draws', 'second_draws', 'changed', 'changed_through_args', 'second_draw_us')
# NEMO_LOOP_EXIT, required by exit alone. Native parses the numbers; READY echoes it.
EXIT_SPEC = re.compile(r'(?=.{1,80}\Z)(?:zero|live|witness|[0-9.e+-]+(?:,[0-9.e+-]+){7})')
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
    """Within a session: [N] [V] (P | K [STALE → P]) C* [M] ([Y] S)* [L].

    MORE parks native prefill until C or X. Only complete prompts and sampled
    tokens can seed K; X abandons the pending suffix, not the native prefix.
    """

    loop = loop_exit = adapter_sha256 = None
    steering_sha256 = STEERING_SHA256

    def __init__(self, binary, model, ctx, *, profile='off', steering=None, decode_plan='stock'):
        if profile not in ('off', 't1', 't2', 't2-think') or (profile == 'off') != (steering is None):
            raise ValueError('invalid engine profile')
        if decode_plan not in DECODE_PLANS:
            raise ValueError('invalid decode plan')
        self._decode_plan = decode_plan
        self._profile = profile
        self.ctx = ctx
        self._space = None
        self.visual = ()
        self._reset_prompt()
        self.lock = threading.Lock()
        env = os.environ.copy()
        self.loop = env.get('NEMO_LOOP')
        if self.loop is not None and (self.loop not in LOOPS or profile != 't2'):
            raise ValueError('invalid research loop')
        self.loop_exit = env.get('NEMO_LOOP_EXIT')
        if ((self.loop == 'exit') != (self.loop_exit is not None) or
                self.loop_exit is not None and not EXIT_SPEC.fullmatch(self.loop_exit)):
            raise ValueError('invalid research exit')
        # hindsight alone, which needs both: a learned file and its hash.
        adapter, declared = env.get('NEMO_LOOP_ADAPTER'), env.pop('NEMO_LOOP_ADAPTER_SHA256', None)
        if [adapter is not None, declared is not None] != [self.loop == 'hindsight'] * 2:
            raise ValueError('invalid research adapter')
        if adapter is not None:
            with open(adapter, 'rb') as src:
                learned = src.read(ADAPTER_BYTES + 1)
            if len(learned) != ADAPTER_BYTES or hashlib.sha256(learned).hexdigest() != declared:
                raise ValueError('research adapter digest mismatch')
            self.adapter_sha256 = declared
        # Research only, like NEMO_LOOP: the hash of a learned vector, verified by __main__.
        research = env.pop('NEMO_STEER_SHA256', None)
        if research is not None:
            if profile == 'off' or not re.fullmatch('[0-9a-f]{64}', research):
                raise ValueError('invalid research steering')
            with open(steering, 'rb') as src:
                delta = src.read(9216 * 4 + 1)
            if len(delta) != 9216 * 4 or hashlib.sha256(delta).hexdigest() != research:
                raise ValueError('research steering digest mismatch')
            self.steering_sha256 = research
        self.ram_enabled = bool(int(env.get('NEMO_RAM_MIB', '0')))
        for key in ('STRATA_API_KEY', 'NEMO_PROFILE', 'NEMO_STEER', 'NEMO_DECODE_PLAN'):
            env.pop(key, None)
        if profile != 'off':
            env.update(NEMO_PROFILE=profile, NEMO_STEER=steering)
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
            if decode_plan != 'stock':
                ready += f' {decode_plan} h5mx1'
            if self.loop:
                ready += f' loop-{self._loop_name}'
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
    def _loop_name(self):
        return self.loop if self.loop_exit is None else f'{self.loop}={self.loop_exit}'

    @property
    def identity(self):
        identity = {'profile': self.profile}
        if self.profile != 'off':
            identity.update(model_sha256=H5_SHA256, steering_sha256=self.steering_sha256)
        if self._decode_plan != 'stock':
            identity['decode_plan'] = self._decode_plan
            identity['weight_layout'] = 'h5mx1'
            identity['model_sha256'] = H5_SHA256
        if self.loop:
            identity['loop'] = self.loop
        if self.loop_exit is not None:
            identity['loop_exit'] = self.loop_exit
        if self.adapter_sha256 is not None:
            identity['loop_adapter_sha256'] = self.adapter_sha256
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
            # M can contain twelve 64-bit counters, L twenty-two small ones; other replies are short.
            limit = 256 if command in (b'M\n', b'L\n') else 128
            if command.startswith(b'U '):
                limit = 192 * 1024  # state-test only: 9216 finite %.9g coordinates
            if command[:2] in (b'G ', b'G\n') or command == b'A\n' and self.loop == 'hindsight':
                limit = 1024 * 1024  # state-test only: up to six such means, or a record per turn
            if command.startswith((b"H ", b"B ")) and self.loop in ("ready", "ready-shadow"):
                limit = 512  # single measured thought or 16-ID branch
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
        if self.profile != 'off':
            profile = f'{self.profile}+{self._loop_name}' if self.loop else self.profile
            if self.adapter_sha256 is not None:
                profile += f'={self.adapter_sha256}'
            domain = f'nemo:{profile}:{H5_SHA256}:{self.steering_sha256}'.encode('ascii')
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

    def read_loop(self):
        """Second visits of the committed rows computed since P/K. Once per request."""
        names = LOOP_FIELDS + (EXIT_FIELDS if self.loop == 'exit' else ())
        if self.loop in ('ready', 'ready-shadow'):
            names = READY_FIELDS
        elif self.loop == 'firm':
            names = FIRM_FIELDS
        fields = self._round_trip(b'L\n', COMMAND_TIMEOUT_S).split()
        if (len(fields) != len(names) + 2 or fields[:2] != ['LOOP', self.loop] or
                not all(v.isdigit() for v in fields[2:])):
            self.proc.kill()
            raise EngineError()
        return dict(zip(names, map(int, fields[2:])))

    def set_think(self, enabled):
        command = b'Y 0.5\n' if enabled else b'Y -1\n'
        if self._round_trip(command, 60) != f'OK {self.position}\n':
            self.proc.kill()
            raise EngineError()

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
