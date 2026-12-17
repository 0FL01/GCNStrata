"""One persistent, serialized ASCII protocol connection."""

import os
import subprocess
import threading
from contextlib import contextmanager

from .chat import EngineError


class Cancelled(Exception):
    pass


class Engine:
    def __init__(self, binary, model, ctx):
        self.ctx = ctx
        self.drafts_offered = self.drafts_accepted = 0
        self.lock = threading.Lock()
        env = os.environ.copy()
        env.pop('STRATA_API_KEY', None)
        env['NEMO_DRAFT_STATS'] = '1'
        self.proc = subprocess.Popen([binary, model, str(ctx)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding='ascii', env=env)
        try:
            if self.proc.stdout.readline(128) != 'READY\n':
                raise EngineError()
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.communicate('Q\n', timeout=5)
        except (OSError, UnicodeError, subprocess.TimeoutExpired):
            self.proc.kill()
        finally:
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()

    def _exchange(self, line):
        # Native counters are relative to P, including manually stepped P/C/X.
        if line.startswith('P '):
            self.drafts_offered = self.drafts_accepted = 0
        try:
            self.proc.stdin.write(line + '\n')
            self.proc.stdin.flush()
            answer = self.proc.stdout.readline()
        except (OSError, UnicodeError) as exc:
            raise EngineError() from exc
        fields = answer.split()
        # Legacy engines and non-MTP sessions reply with just T <token>.
        extended = len(fields) == 4 and fields[0] == 'T' and line.startswith('S ')
        if (len(fields) != 2 and not extended) or any(not f.isdigit() or len(f) > 10 for f in fields[1:]):
            raise EngineError()
        if extended:
            offered, accepted = map(int, fields[2:])
            if not 0 <= accepted - self.drafts_accepted <= offered - self.drafts_offered <= 1:
                raise EngineError()
            self.drafts_offered, self.drafts_accepted = offered, accepted
        elif fields[0] == 'T' and self.drafts_offered:
            raise EngineError()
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

    def prefill(self, ids, check):
        kind, value = self._exchange('P ' + ' '.join(map(str, ids)))
        while kind == 'MORE':
            # Native is parked waiting for C or X. Drain the reset reply before
            # releasing the session, including on disconnect or shutdown.
            try:
                check()
            except BaseException:
                if self._exchange('X') != ('OK', 0):
                    raise EngineError()
                raise
            kind, value = self._exchange('C')
        if kind != 'OK' or value > len(ids):
            raise EngineError()
        return value

    def sample(self, temperature, top_p, top_k, seed, min_p=0.0):
        command = f'S {temperature} {top_p} {top_k} {seed}'
        if min_p:
            command += f' {min_p}'
        kind, token = self._exchange(command)
        if kind != 'T':
            raise EngineError()
        return token
