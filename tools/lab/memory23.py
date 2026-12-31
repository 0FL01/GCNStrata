"""Generate private host constants: memory23.py HEADS BUILD/generated.inc."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

# D25 train25.jsonl, stage=fit: new writer only. SELECT remains D23 RC2.
STORE = '8ce5d0fc0a7c11d4cea828ec97e8cca80b4347e48667e2979a7d20cfd80a57ae'
REVISION = '6b61f5ec17d4c7ec437a217af1f5566bcf9e37ce6f2d811bf4ba1e606d035d06'
SELECT = '32fcc06b29c402ec02ee81dd28f9733ad1b18ff0d9ad3e746a04b88e7f987a06'


def verified(folder, tmp, name, pin):
    # Parse the same private snapshot that b3sum verified, never reopen the source.
    path = tmp / name
    shutil.copyfile(folder / name, path)
    digest = subprocess.check_output(['b3sum', '--num-threads', '0', '--no-names', path], text=True)
    if digest.strip() != pin:
        raise ValueError(f'D23 BLAKE3 mismatch: {name}')
    return np.load(path, allow_pickle=False)


def emit(out, name, array, shape, dtype):
    if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
        raise ValueError(f'invalid D23 array: {name}')
    if dtype == np.int64:
        if array[0] < 0 or array[-1] >= 262144 or not np.all(array[1:] > array[:-1]):
            raise ValueError(f'invalid D23 tokens: {name}')
        kind, fmt = 'int', '%d'
    elif dtype == np.float32:
        kind, fmt = 'float', '%.8ef'  # nine significant digits round-trip fp32
    else:
        kind, fmt = 'double', '%.16e'
    print(f'inline constexpr {kind} {name}[] = {{', file=out)
    values = array.ravel()
    for i in range(0, len(values), 12):
        print(','.join(fmt % v for v in values[i:i+12]) + ',', file=out)
    print('};', file=out)


def generate(folder, output):
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory)
        inc = tmp / 'generated.inc'
        with verified(folder, tmp, 'store1.npz', STORE) as store, \
             verified(folder, tmp, 'select2.npz', SELECT) as late, \
             verified(folder.parent, tmp, 'revision25.npz', REVISION) as revision, inc.open('w') as out:
            emit(out, 'router', store['router'], (3076, 3), np.float64)
            emit(out, 'center', late['center'], (3072,), np.float64)
            emit(out, 'direction', late['direction'], (3072,), np.float64)
            emit(out, 'revision_center', revision['center'], (3072,), np.float64)
            emit(out, 'revision_direction', revision['direction'], (3072,), np.float64)
            emit(out, 'write_ids', store['write_ids'], (142,), np.int64)
            emit(out, 'write_weights', store['write'], (3072, 142), np.float32)
            emit(out, 'recall_ids', late['ids'], (42,), np.int64)
            emit(out, 'recall_weights', late['readout'], (3072, 42), np.float32)
        inc.chmod(0o600)
        inc.replace(output)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
