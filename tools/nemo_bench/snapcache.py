"""Private single-writer lab snapshot cache. Never used by production."""
from array import array
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


H5 = 'c2fd1d7ac804df54ec06fb0dc3c4aa2d73ee53dd14fef1ab7f7447064fd6214d'
H5_BLAKE3 = '33ecce5fa50d36773f943c65431e5db0e8aab91f6d023817ce741e464fd7eb4b'
MC_BLAKE3 = '0deb0ec985ad75b6b03712cc872e6b29dbdfff8b479b396b1a1f7d30bf3c92ee'
MC = 'dd96f7cb789fe9096604dbefa5b8efb31926c3746e04facdc7b254f126d34fd0'


def pinned_weight(model, expected):
    # The receipt is a closed legacy protocol: map only verified pins, never
    # write the BLAKE3 digest itself into the sha field.
    actual = subprocess.check_output(['b3sum', '--num-threads', '0', '--no-names', '--',
                                      Path(model).absolute()], text=True).strip()
    if not re.fullmatch('[0-9a-f]{64}', actual) or file_identity(model) != expected:
        raise ValueError('model changed or invalid BLAKE3 output')
    if actual == H5_BLAKE3:
        return H5
    if actual == MC_BLAKE3:
        return MC
    raise ValueError('unknown weights: expected pinned H5 or MC')


def file_identity(model):
    info = os.stat(model)
    return [info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns]


def engine_options(model):
    # env.sh clears ambient NEMO_* before the wrappers apply per-arm flags.
    if 'NEMO_PROFILE' in os.environ or 'NEMO_STEER' in os.environ:
        raise ValueError('benchmark requires profile off without steering')
    plan = os.getenv('NEMO_DECODE_PLAN', 'stock')
    if plan == 'stock':
        return {}  # D9/D10 adapters have no decode_plan keyword
    if plan != 'mi50':
        raise ValueError('invalid NEMO_DECODE_PLAN')
    receipt = os.getenv('STRATA_WEIGHTS_RECEIPT')
    if (os.getenv('STRATA_MODEL_SHA256') != H5 or not receipt or
            json.loads(Path(receipt).read_text()) != dict(identity=file_identity(model), sha=H5)):
        raise ValueError('mi50 requires a matching H5 receipt')
    return dict(decode_plan=plan)


def negotiated(engine, decode_plan='stock'):
    actual = getattr(engine, 'identity', None)
    if actual is None and decode_plan == 'stock':
        return None  # legacy adapter; do not invent attestation
    if (not isinstance(actual, dict) or actual.get('profile') != 'off' or
            actual.get('decode_plan', 'stock') != decode_plan or
            (decode_plan == 'mi50' and actual.get('model_sha256') != H5)):
        raise RuntimeError('unexpected benchmark engine identity')
    return actual


def identity():
    # Engine always enables the extended draft-stat reply, including on SL.
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith('NEMO_')}
    if env.get('NEMO_DECODE_PLAN') == 'stock':
        del env['NEMO_DECODE_PLAN']
    env['NEMO_DRAFT_STATS'] = '1'
    return dict(policy=os.getenv('STRATA_POLICY', 'custom'),
                chunk=int(env.get('NEMO_CHUNK', 8192)), micro=int(env.get('NEMO_MICRO', 256)),
                ram_cache_mib=int(env.get('NEMO_RAM_MIB', 0)), env=env)


class Cache:
    def __init__(self, path, model, elf, ctx, prepare=False):
        self.root = Path(path).absolute()
        if self.root.is_symlink():
            raise ValueError('use a private directory in declared scratch')
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = self.root.stat()
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise ValueError('snapshot directory must be private')
        self.cap = int(os.getenv('SNAP_GIB', '9')) << 30
        self.ctx = ctx
        # Only reuse a receipt for the same immutable GGUF inode/version.
        file_id = file_identity(model)
        receipt = self.root / 'weights.json'
        try:
            rec = json.loads(receipt.read_text())
        except (OSError, ValueError):
            rec = {}
        if rec.get('identity') != file_id:
            if not prepare:
                raise RuntimeError("prepare weights receipt outside lease: python3 snapcache.py DIR MODEL")
            sha = pinned_weight(model, file_id)
            rec = dict(identity=file_id, sha=sha)
            tmp = receipt.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec))
            tmp.replace(receipt)
        self.model = rec['sha']
        if not prepare and self.model != os.getenv('STRATA_MODEL_SHA256', self.model):
            raise ValueError('snapshot weights do not match lab policy')
        self.arith = os.getenv('NEMO_SNAP_ARITH', elf)
        for digest in (self.model, self.arith):
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('expected lowercase sha256')
        os.environ.update(NEMO_STATE_TEST='1', NEMO_SNAP_DIR=str(self.root),
                          NEMO_SNAP_MODEL=self.model, NEMO_SNAP_ARITH=self.arith)
        policy = identity()
        self.plan = policy['env'].get('NEMO_DECODE_PLAN', 'stock')
        policy['env'] = {k: v for k, v in policy['env'].items() if not k.startswith('NEMO_SNAP_')}
        self.namespace = json.dumps([ctx, self.arith, self.model, policy], sort_keys=True).encode()
        for tmp in self.root.glob('.publish-[0-9]*'):
            tmp.unlink()

    def identify(self, seq, engine=None):
        namespace = self.namespace
        actual = negotiated(engine, self.plan)
        if self.plan != 'stock':
            # Bind the READY-attested layout even with a shared arithmetic tag.
            namespace += json.dumps(actual, sort_keys=True).encode()
        digest = hashlib.sha256(array('i', seq)).hexdigest()
        key = hashlib.sha256(namespace + b'prompt' + digest.encode()).hexdigest()
        return key, digest

    def room(self, n):
        need = (320 << 20) + n * 8000
        if need > self.cap:
            return False
        files = sorted((f for f in self.root.iterdir() if len(f.name) == 64 and
                        all(c in '0123456789abcdef' for c in f.name) and not f.is_symlink()),
                       key=lambda f: f.stat().st_mtime_ns)
        used = sum(f.stat().st_size for f in files)
        while True:
            stat = os.statvfs(self.root)
            available = int(next(x for x in Path('/proc/meminfo').read_text().splitlines()
                                 if x.startswith('MemAvailable:')).split()[1]) * 1024
            if available < (80 << 30) + need:
                return False
            if used + need <= self.cap and stat.f_bavail * stat.f_frsize >= (40 << 30) + need:
                return True
            if not files:
                return False
            victim = files.pop(0)
            used -= victim.stat().st_size
            victim.unlink()

    def transfer(self, engine, seq, save=False):
        key, digest = self.identify(seq, engine)
        if save and not self.room(len(seq)):
            return False
        cmd = f'{"SW" if save else "SL"} {key} {digest}\n'.encode()
        reply = engine._round_trip(cmd, 300).strip()
        if reply.startswith(('MISS ', 'ERR ')):
            return False
        if reply != f'OK {len(seq)}':
            raise RuntimeError(reply)
        if not save:
            engine._mirror = array('i', seq)
            engine.position = len(seq)
            engine.drafts_offered = engine.drafts_accepted = 0
            engine._stats_reply = True
            os.utime(self.root / key, None)
        return True


if __name__ == '__main__':
    import sys
    Cache(sys.argv[1], sys.argv[2], '0' * 64, 0, prepare=True)
