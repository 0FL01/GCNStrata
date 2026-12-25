"""System BLAKE3 for local model artifacts. Pass whole files by path for mmap."""
from contextlib import contextmanager
from pathlib import Path
import re
import subprocess


CMD = ['b3sum', '--num-threads', '0', '--no-names']


def checked(raw):
    value = raw.decode('ascii').strip()
    if not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('invalid BLAKE3 output')
    return value


def blake3_bytes(data):
    return checked(subprocess.check_output(CMD, input=data))


@contextmanager
def stream():
    with subprocess.Popen(CMD, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
            raw = proc.stdout.read()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, CMD)
        proc.digest = checked(raw)


def blake3(path, first=0, size=None):
    if first == 0 and size is None:
        return checked(subprocess.check_output([*CMD, '--', Path(path).absolute()]))
    if first < 0 or (size is not None and size < 0):
        raise ValueError('negative hash range')
    with Path(path).open('rb') as f, stream() as h:
        f.seek(first)
        while size is None or size:
            block = f.read(4 << 20 if size is None else min(4 << 20, size))
            if not block:
                if size:
                    raise ValueError('short input while hashing')
                break
            h.stdin.write(block)
            if size is not None:
                size -= len(block)
    return h.digest
