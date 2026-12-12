"""amude only: pinned pp10 ten.json, existing native warm oracle; no arguments = CPU preflight."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

RD = Path('/home/radneon/strata-rd')
LAB = RD / 'pp11-cliff'
READERS = LAB / 'source/bench/qwen4_decode'
sys.path[:0] = [str(READERS), str(RD / 'warm-oracle')]
import profile_native as profile
import warm_oracle as w

q = profile.q
SOURCE = '53f46509cf78d407fe078175782557c776295692'
ELF = 'c97cf721bf342ec4fa5133224f1cf61997a955d2e33e35f165e9b73d7150c6b7'
TEN = '7196f3880e536078b4b3b5725d8121bddb34eb27db248d1ad7b2adbf4acbd517'
# m0 = HC only; m1 QKV, m2 index, m4 gate (add bits); m7 = ten.
ARMS = {f'm{i}': (i, 'both', 'off', 0) for i in range(8)}
ARMS.update(ten=ARMS['m7'], first=(7, 'both', 'off', 1), qsa=(7, 'none', 'off', 0),
            attn=(7, 'attn', 'off', 0), ffn=(7, 'ffn', 'off', 0))
ARMS.update({k: (7, 'both', k, 0) for k in ('same', 'pad', 'late')})


def settings(name):
    mask, half, rq, first = ARMS[name]
    if name == 'ten':
        return {}
    if half == 'none':
        return {'STRATA_HC5_Q8': '0'}
    return dict(STRATA_HC5_HALF=half, STRATA_CLIFF_MASK=str(mask),
                STRATA_CLIFF_RQ=rq, STRATA_CLIFF_INDEX_FIRST=str(first))


def markers(log, name):
    mask, half, rq, first = ARMS[name]
    q.need('PP4_GPU_CKPT fatal' not in log and 'reserve_failed' not in log, 'checkpoint failure')
    post = re.findall(r'PP4_GPU_CKPT post_graph owner=([0-3]) windows=[0-9]+ free=([0-9]+) floor=([0-9]+)', log)
    q.need({d for d, _, _ in post} == set('0123') and all(int(f) >= int(l) for _, f, l in post), 'reserve check')
    for i in range(4):
        q.need(f'PP4_GPU_CKPT ready owner={i} cache=6 slots=8' in log, 'checkpoint not ready')
        q.need(f'STRATA_GFX906_QSA_ROW=1 active on device{i} G8 INT8 nq=2' in log, 'missing row')
        q.need((f'device{i} HC5 tile32 T2 parity=PASS' in log) == (half != 'none'), 'HC parity')
        for t in (2, 4, 6, 8):
            qsa = (f'QSA_FRONT capture dev={i} T={t} groups={t//2} qkv={mask&1} '
                   f'index={(mask>>1)&1} gate={mask>>2} rq={rq} first={first}')
            q.need(qsa in log, 'missing ' + qsa)
            if half != 'none':
                hc = (f'device{i} HC5 tile32 record T{t} groups={t//2} attn={0 if half == "ffn" else 5*t} '
                      f'ffn={0 if half == "attn" else 5*t} n2_groups={t//2} layers=10')
                q.need(hc in log, 'missing ' + hc)


def main(argv):
    os.umask(0o077)
    w.READERS = READERS
    rows, refs, _, _ = w.pinned_inputs()
    w.ELF = LAB / 'build/strata'
    profile.pinned(w.ELF, ELF, 'cliff ELF')
    profile.pinned(LAB / 'source/src/core/verify.cpp',
                   'bbf06ba21a56cce1fcbd6c375892ef170b2533db7564f725cee2cf82c2a564ad', 'verifier')
    path = RD / 'pp-screen-r1/ten.json'
    profile.pinned(path, TEN, 'ten config')
    cfg = json.loads(path.read_bytes())
    profile.validate_cache_policy(cfg['args'], True)
    q.need(w.profile is profile and cfg['exe'] == '/qualified-strata' and '--vision' not in cfg['args']
           and 'vision' not in cfg and not any(re.search('API_KEY|SECRET|PASSWORD|ACCESS_TOKEN', k)
                                              for k in cfg['env']), 'unexpected launch config')
    for name in ARMS:
        profile.clean_profile_environment(dict(cfg['env'], **settings(name)))
    if not argv:
        print('CPU pins OK; usage: matched_cliff.py OUT ARM ...; arms:', *ARMS)
        return
    q.need(len(argv) > 1 and re.fullmatch('[a-zA-Z0-9_-]+', argv[0]) and set(argv[1:]) <= ARMS.keys(), 'bad arms/output')
    w.gpu_guard(9)
    out = LAB / argv[0]
    out.mkdir(mode=0o700)
    baseline = None
    for i, name in enumerate(argv[1:]):
        arm = out / f'{i:02d}-{name}'
        delta = settings(name)
        env = dict(cfg['env'], **delta)
        print(arm.name, 'starting', flush=True)
        result, startup = w.one_arm(arm, 'clean', 0, cfg['args'], env, rows)
        markers((arm / 'native.private.log').read_text(), name)
        warm = profile.summarize(result[1:])
        t4 = warm['dflash_noninitial_widths']['4']
        q.need(warm['generated'] == 1556 and t4['windows'] > 0, 'unexpected matched sample')
        stats = dict(source_commit=SOURCE, elf_sha256=ELF, image=w.IMAGE, base_config_sha256=TEN, overrides=delta,
                     effective_config_sha256=hashlib.sha256(json.dumps(dict(cfg, env=env), sort_keys=True).encode()).hexdigest(),
                     e12_input_corpus=w.PIN[w.CORPUS], startup_s=startup, seed=profile.summarize(result[:1]), warm=warm,
                     parity=profile.compare(refs['00-clean'], result, warm=True), markers='PASS',
                     input_scope='adaptive warm e12 stream-usage, not fixed widths, state or TTCR')
        if baseline is None:
            baseline = warm
        dt = t4['verify_commit_mean_ms'] - baseline['dflash_noninitial_widths']['4']['verify_commit_mean_ms']
        stats['delta_t4_ms_vs_first'] = dt
        q.dump(arm / 'matched.private.json', stats)
        print(f"{arm.name} PASS {warm['pooled_tg_tps']:.2f} t/s T4={t4['verify_commit_mean_ms']:.3f} ms "
              f"n={t4['windows']} delta={dt:+.3f} ms", flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
