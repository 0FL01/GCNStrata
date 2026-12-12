"""amude only: clean adaptive Swift corpus, two real drafters, warm clean ABBA or untimed late-only audit."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

RD = Path('/home/radneon/strata-rd')
HOME = RD / 'swift19-drain'
ELF = '29f26098c83bad54f414606ea757cd3a32cf7ce7b25075f6f25ee0dc5eafa224'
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


def markers(log, mode, results=None):
    need('mlock of pinned host memory failed' not in log, 'host lock')
    need('target TP4: native Q8_0 4x62080 T2/4/6/8 check=0' in log, 'TP4')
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
            m = re.fullmatch(r'SWIFT_EARLY active=1 pairs=(\d+) rejects=(\d+) launches=(\d+) ready=(\d+) '
                             r'bad=0 used=(\d+) predrain=(\d+) late_used=(\d+) drain=(\d+)', line)
            need(m, 'invalid early summary')
            pairs, rejects, launches, ready, used, pre, late, flag = map(int, m.groups())
            need(flag == mode and pairs >= rejects >= launches >= ready >= used >= late, 'activation')
            need(ready == (launches if mode else pre) and 0 <= used-late <= pre <= launches and
                 late <= ready-pre and len(hits) == (late if mode == 2 else 0), 'late accounting')
            if results is not None:
                row = results[len(requests)]['diagnostics']
                need(row['widths']['cost_mode'] == 'micro4-median' and row['dflash']['capacity'] == 0, 'not adaptive')
                counts = row['widths']['noninitial_counts']
                d = row['dflash']
                need(sum(counts[3::2]) == pairs and len(counts) == 8 and
                     d['asks'] == d['windows']-1 == sum(counts) and
                     d['offered'] == sum(i*n for i, n in enumerate(counts)), 'pair coverage')
            requests.append(dict(pairs=pairs, launches=launches, predrain=pre, ready=ready, used=used,
                                 late_used=late, wrapped=sum(a//2048 != (b-1)//2048 for a, b in hits)))
            hits = []
    need(not hits and requests, 'request coverage')
    if results is not None:
        need(len(requests) == len(results) == 4, 'native request coverage')
    return requests


def rates(rows):
    n = sum(r['generated'] for r in rows)
    tg = sum(r['tg_ms'] for r in rows)
    wall = sum(r['wall_ms'] for r in rows)
    d = [r['diagnostics']['dflash'] for r in rows]
    asks = sum(v['asks'] for v in d)
    ms = sum(v['asks'] * v['ask_mean_ms'] for v in d)
    need(all(math.isfinite(x) and x > 0 for x in (tg, wall, asks, ms)), 'invalid timing')
    return dict(asks=asks, rounded_ask_ms=ms, ask_ms_per_generated=ms/n, generated=n, tg_ms=tg, wall_ms=wall, decode_tps=1000*n/tg,
                wall_tps=1000*n/wall, after_first_tps=1000*(n-len(rows))/tg)


def main(name, task):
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
        w.MOUNTS = mounts + (draft,)
        pooled = {}
        summary[label] = {}
        for i, mode in enumerate([2] if task == 'audit' else [0, 1, 1, 0]):
            w.gpu_guard(9)
            arm = out / f'{label}-{i}'
            actual = dict(env, STRATA_SWIFT_DRAIN=('0', '1', 'audit')[mode])
            result, _ = w.one_arm(arm, 'clean', 0, args, actual, rows)
            cmd = json.loads((arm / 'resolved.private.json').read_bytes())['argv']
            flags = [cmd[j+1] for j, x in enumerate(cmd) if x == '-e']
            need(flags == [f'{k}={v}' for k, v in sorted(dict(actual, STRATA_DFLASH2_T='0').items())] and
                 cmd[cmd.index('--entrypoint'):] == ['--entrypoint', '/qualified-strata', w.IMAGE, '--serve', *args] and
                 f'{w.ELF}:/qualified-strata:ro' in cmd and all(f'{p}:{p}:ro' in cmd for p in w.MOUNTS), 'launch')
            comparison = profile.compare(ref, result, warm=True)
            checks = markers((arm / 'native.private.log').read_text(), mode, result)
            warm = result[1:]
            need(all(r['reused'] for r in warm) and sum(r['generated'] for r in warm) == 1235, 'warm trajectory')
            late = sum(c['late_used'] for c in checks[1:])
            info = dict(mode=mode, checks=checks, comparison=comparison)
            if task == 'price':
                info.update(warm=rates(warm), turns=[rates([r]) for r in warm])
                pooled.setdefault(mode, []).extend(warm)
            summary[label][str(i)] = info
            print(arm.name, mode, 'late', late, info.get('warm', ''), flush=True)
        summary[label]['pooled'] = {str(k): rates(v) for k, v in pooled.items()}
        print(label, summary[label]['pooled'], flush=True)
    profile.q.dump(out / 'summary.private.json', dict(elf=ELF, **summary))
    for label in configs:
        arms = [v for k, v in summary[label].items() if k != 'pooled' and v['mode']]
        if not all(sum(c['late_used'] for c in v['checks'][1:]) for v in arms):
            print(label, 'INCONCLUSIVE: enabled warm arm without late hits; keep all samples, use wide audit')
    print('Matched outputs and warm prefix counters; check late coverage before interpretation')


if __name__ == '__main__':
    need(len(sys.argv) == 3 and sys.argv[1] in ('price', 'audit'), 'drain.py price|audit OUT|--check')
    main(sys.argv[2], sys.argv[1])
