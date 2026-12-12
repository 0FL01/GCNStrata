"""amude only: clean adaptive Swift corpus, two real drafters, no timing claims."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys

RD = Path('/home/radneon/strata-rd')
HOME = RD / 'swift18-earlyaudit'
ELF = '709461b359e53613e96417a3f6d564cee9bc36f6667912dc83cb8c5c0012eed0'
ARMS = {
    'd16': ('10e5abdfb575e818eb6b07a9a4db9702295e65393b6e26d74192ac1d03b99c01',
            '89282031f49476e02d004559fad160a18e222f79d3306cf66e3f1818ba25ac7e'),
    'mix18': ('caa75915ed9f01a3f8a7301e39e271797ce4247c82e42015c5fd4b70d4e4a792',
              '463c19a1b6fc0aa78602d0286e6e1d0022855ea951504a759eda2ad4393afb9c'),
}


def need(ok, what):
    if not ok:
        raise ValueError(what)


def pin(path, digest):
    with path.open('rb') as f:
        need(hashlib.file_digest(f, 'sha256').hexdigest() == digest, path.name)
    return path


def markers(log, results):
    need('mlock of pinned host memory failed' not in log, 'host lock')
    need(log.count('target TP4: native Q8_0 4x62080 T2/4/6/8 check=0') == 1, 'TP4')
    hits = []
    requests = []
    for line in log.splitlines():
        if 'SWIFT_RESIDUAL ' in line:
            m = re.fullmatch(r'SWIFT_RESIDUAL first=(\d+) p=(\d+) cells=16384 bad=0', line)
            need(m, 'invalid residual')
            first, p = map(int, m.groups())
            need(0 < p-first < 2048 and (not hits or hits[-1][1] < p), 'invalid hit position')
            hits.append((first, p))
        if 'SWIFT_EARLY ' in line:
            m = re.fullmatch(r'SWIFT_EARLY active=1 pairs=(\d+) rejects=(\d+) launches=(\d+) ready=(\d+) bad=0 used=(\d+)', line)
            need(m, 'invalid early summary')
            pairs, rejects, launches, ready, used = map(int, m.groups())
            row = results[len(requests)]['diagnostics']
            need(row['widths']['cost_mode'] == 'micro4-median' and row['dflash']['capacity'] == 0, 'not adaptive')
            need(sum(row['widths']['noninitial_counts'][3::2]) == pairs >= rejects >= launches >= ready >= used == len(hits),
                 'audit coverage')
            # Visible committed keys on both sides of a physical ring boundary.
            requests.append(dict(used=used, wrapped=sum(a//2048 != (b-1)//2048 for a, b in hits)))
            hits = []
    need(not hits and len(requests) == len(results) == 4, 'request coverage')
    need(any(r['wrapped'] for r in requests[1:]), 'no warm wrapped hit')
    return requests


def main(name):
    need(__debug__ and re.fullmatch('[a-zA-Z0-9_-]+', name), 'expected OUT or --check')
    os.umask(0o077)
    readers = RD / 'swift13-fixed/source/bench/qwen4_decode'
    pin(readers / 'profile_native.py', '2bf284e92e15deead1929b51f6594776f95bd392cca8ef6563751754fec10077')
    pin(RD / 'warm-oracle/warm_oracle.py', 'f3123d5354eb653c4eda182521b442bee0e0ed2b05498160a53b2e0148a4ab89')
    sys.path[:0] = [str(readers), str(RD / 'warm-oracle')]
    import profile_native as profile
    import warm_oracle as w
    w.READERS = readers
    rows, _, _, _ = w.pinned_inputs()
    ref = w.jsonl(pin(RD / 'swift13-phase/captured/release/requests.private.jsonl',
                      'eb870877e1603663d60152f083fa9e68f5ff457fd35cdd685f962d6de85521ba'))
    for r, z in zip(rows, ref, strict=True):
        need(z['input_sha256'] == profile.q.ids_sha(r['ids']), 'Swift input')
        r['expected_observation'] = dict(engine_generated=z['generated'], reused_tokens=z['reused'],
                                         fresh_tokens=z['read_n'], finish=z['finish'], output_ids_sha256=z['output_sha256'])
        r['frozen_generated_cap'] = z['generated']
    w.ELF = pin(HOME / 'build/strata', ELF)
    mounts = w.MOUNTS + (RD.parent / 'models-nvme/swift-qwen4-derived-r12-20261212',)
    configs = {}
    for label, (config_sha, model_sha) in ARMS.items():
        cfg = json.loads(pin(RD / f'pp-screen-r1/{label}.json', config_sha).read_bytes())
        env = cfg['env']
        profile.validate_cache_policy(cfg['args'], True)
        need(env['STRATA_DFLASH2_QWEN_PROFILE'] == 'native' and env['STRATA_SWIFT_EARLY'] == env['STRATA_DYMOO'] == '1', label)
        need(not any(re.search('RECORD|REPLAY|WIDTH_DIAGNOSTIC|SECRET|PASSWORD|API_KEY|ACCESS_TOKEN', k) for k in env), label)
        draft = pin(Path(env['STRATA_DFLASH2']), model_sha)
        configs[label] = (cfg['args'], dict(env, **profile.MODE_ENV['clean']), draft)
    if name == '--check':
        print('Pinned ELF, Swift corpus, both configs and GGUFs OK')
        return
    for fd, lock in ((9, RD/'gpu.lock'), (8, RD.parent/'gpu.lock')):
        need(os.path.samestat(os.fstat(fd), lock.stat()), 'wrong lease')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out = HOME / name
    out.mkdir(mode=0o700)
    summary = {}
    for label, (args, env, draft) in configs.items():
        w.gpu_guard(9)
        w.MOUNTS = mounts + (draft,)  # one_arm binds each path :ro
        arm = out / label
        result, _ = w.one_arm(arm, 'clean', 0, args, env, rows)
        profile.compare(ref, result, warm=True)
        checks = markers((arm / 'native.private.log').read_text(), result)
        summary[label] = checks
        print(label, checks, flush=True)
        if label == 'd16':
            baseline = result
        else:
            summary['comparison'] = profile.compare(baseline, result, warm=True)
    profile.q.dump(out / 'audit.private.json', dict(elf=ELF, **summary))
    print('PASS: both arms exact on every hit, including wrap; outputs and prefix counters matched')


if __name__ == '__main__':
    need(len(sys.argv) == 2, 'earlyaudit.py OUT | --check')
    main(sys.argv[1])
