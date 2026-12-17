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
        self.lock = threading.Lock()
        env = os.environ.copy()
        env.pop('STRATA_API_KEY', None)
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

    def _exchange(self, line, expected):
        try:
            self.proc.stdin.write(line + '\n')
            self.proc.stdin.flush()
            answer = self.proc.stdout.readline()
        except (OSError, UnicodeError) as exc:
            raise EngineError() from exc
        fields = answer.split()
        if len(fields) != 2 or fields[0] != expected or not fields[1].isdigit() or len(fields[1]) > 10:
            raise EngineError()
        return int(fields[1])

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

    def prefill(self, ids):
        reused = self._exchange('P ' + ' '.join(map(str, ids)), 'OK')
        if reused > len(ids):
            raise EngineError()
        return reused

    def sample(self, temperature, top_p, top_k, seed):
        return self._exchange(f'S {temperature} {top_p} {top_k} {seed}', 'T')
