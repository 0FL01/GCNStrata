"""amude only, after idle GPU admission. Inherit both exclusive locks (fd 9/8).
Run from swift16-verdict-r1; private files stay in the lab.
"""
import hashlib
import os
import re
import sys
from pathlib import Path

ELF = 'd151a2b3fc0d5ffc5aecc7437cf1a293f52a5379e26d006977c30703e0505fea'
DONOR = 'e82e0052a9e75fdb482d29e0de1c2ada1e2e99e78c3829950b7483507b1fe075'
PLANS = {'audit': ['clean', 'sham', 'head', 'audit'],
         'head': ['clean', 'sham', 'head', 'head', 'sham', 'clean'],
         'body': ['clean', 'head', 'mirror', 'run', 'run', 'mirror', 'head', 'clean']}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def markers(log, label, timeline):
    """No IDs, prompts, draft data or model outputs leave this reducer."""
    def events(prefix, fields):
        pattern = re.compile(prefix + ''.join(' ' + f + r'=(-?\d+)' for f in fields))
        for line in log.splitlines():
            if line.startswith(prefix + ' '):
                m = pattern.fullmatch(line)
                require(m, 'malformed ' + prefix)
                yield dict(zip(fields, map(int, m.groups()), strict=True))

    expected = [(i, t, j+1 < len(timeline) and timeline[j+1][0] == i)
                for j, (i, _, t) in enumerate(timeline) if t in (4, 6, 8)]
    head = list(events('VERDICT16', 'seq T checked reject pub_to_tp_us ready_us lead_us merge_us'.split()))
    bodies = list(events('VERDICT16_BODY', 'seq rows ready elapsed_us exposed_us'.split()))
    exact = list(events('VERDICT16_BODY_EXACT', ['rows', 'floats']))
    hc = re.findall(r'^VERDICT16_HC T=([468]) path=(bf16-multi|bf16-row|q8-multi) rows=([2468]) private=1$', log, re.M)
    require(len(hc) == log.count('VERDICT16_HC '), 'invalid HC capture marker')
    if label == 'clean':
        require(not hc and not head and not bodies and not exact and 'VERDICT16_READY ' not in log, 'probe in control')
        return {}
    arm = 'sham' if label == 'sham' else 'head'
    require(log.count('VERDICT16_READY ') == log.count(f'VERDICT16_READY arm={arm} ') == 1, 'head admission')
    body = label in ('audit', 'run', 'mirror')
    require(log.count('VERDICT16_BODY_READY ') == log.count(f'VERDICT16_BODY_READY mode={label} ') == int(body),
            'body admission')
    require(len(head) == len(expected) > 0, 'verdict coverage')
    require({int(t) for t, _, _ in hc} == {t for _, t, _ in expected}, 'missing PP3 HC capture')
    require(len({path for _, path, _ in hc}) == 1 and
            all(n == ('2' if path == 'bf16-row' else t) for t, path, n in hc), 'inconsistent HC dispatch')
    reserve = [(int(free)-int(floor)-int(pending)) for free, floor, pending in re.findall(
        r'target TP4: GPU0 free=(\d+) floor=(\d+) pending=(\d+)', log)]
    require(reserve and min(reserve) >= 0, 'missing or insufficient PP0 headroom')
    launched, audited, warm = [], [], []
    for seq, (h, (request, width, successor)) in enumerate(zip(head, expected), 1):
        require((h['seq'], h['T'], h['checked']) == (seq, width, 0 if arm == 'sham' else 2), 'verdict order')
        require(h['reject'] in (0, 1, 2) and h['pub_to_tp_us'] >= 0 and h['merge_us'] >= 0, 'verdict domain')
        if request:
            warm.append(h)
        if label in ('run', 'audit') and h['reject'] and h['ready_us'] >= 0:
            launched.append((seq, h['reject']))
            if successor and label == 'audit':
                audited.append((h['reject'], 16384))
    require([(r['seq'], r['rows']) for r in bodies] == launched, 'body coverage')
    require([(r['rows'], r['floats']) for r in exact] == audited, 'residual audit coverage')
    if label in ('run', 'audit'):
        require(bodies and (label != 'audit' or exact), 'no corrected work')
    ids = {h['seq'] for h in warm}
    active = [r for r in bodies if r['seq'] in ids]
    return dict(hc_path=hc[0][1], min_pp0_headroom=min(reserve), warm_pairs=len(warm), early_rejects=sum(bool(h['reject']) for h in warm),
                warm_bodies=len(active), observed_ready=sum(r['ready'] for r in active),
                checked_including_seed=len(exact),
                warm_lead_us=sum(max(0, h['lead_us']) for h in warm if h['reject']))


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 3 or sys.argv[2] not in PLANS:
        raise SystemExit('verdict16.py OUT audit|head|body')
    home = Path(__file__).resolve().parents[3]
    require(home == Path('/home/radneon/strata-rd/swift16-verdict-r1'), 'wrong lab')
    for fd, lock in ((9, home.parent/'gpu.lock'), (8, home.parent.parent/'gpu.lock')):
        require(os.path.samestat(os.fstat(fd), lock.stat()), 'wrong lease')
    plan = PLANS[sys.argv[2]]
    sys.argv[2] = 'svc13'
    # Same private bindings, launch mounts, guard and schedule checks as swift15-fixed.
    donor = (home.parent/'swift13-fixed/bound-fd.py').read_bytes()
    require(hashlib.sha256(donor).hexdigest() == DONOR, 'unexpected donor')
    __file__ = str(home/'verdict16.py')
    exec(donor.decode().split('for ordinal, mode in enumerate((')[0])
    mode = 'clean'
    w.ELF = home/'build/strata'
    for index, label in enumerate(plan):
        schedule = out/f'schedule-{index}'
        schedule.mkdir(mode=0o700)
        arm = out/f'{index}-{label}'
        env = dict(cfg['env'], STRATA_Q4_WIDTH_DIAGNOSTIC='match', STRATA_GDN_FRONT_DPP='1',
                   STRATA_Q4_GU_SLICE='1', STRATA_EXPERT_DOWN_DPP='1', STRATA_EXPERT_GU_DPP='1',
                   STRATA_Q4_HC_SHORT_INJECT='1', **profile.MODE_ENV[mode])
        if label != 'clean':
            env['STRATA_VERDICT16'] = 'sham' if label == 'sham' else 'head'
        if label in ('mirror', 'run', 'audit'):
            env['STRATA_VERDICT16_BODY'] = label
        profile.pinned(w.ELF, ELF, 'verdict binary')
        w.gpu_guard(9)
        result, startup = w.one_arm(arm, 'clean', 0, cfg['args'], env, rows)
        timeline, digests = check_schedule(result)
        match = profile.compare(old_rows, result, warm=True)
        require(not match['raw_adaptive_differences'] and match['output_ids_and_spec_counters_equal'], 'matched parity')
        log = (arm/'native.private.log').read_text()
        require(len(set(re.findall(r'GDN_FRONT_DPP gpu=(\d+) cols=2', log))) == 4, 'GDN admission')
        require(len(set(re.findall(r'STRATA_Q4_GU_SLICE=1 layer=(\d+) T2 Q4_K down5=1', log))) == 24, 'slice admission')
        require(len(set(re.findall(r'EXPERT_DPP gpu=(\d+) T=2 GU=12 Down=13 gu_dpp=0 down_dpp=1', log))) == 4,
                'expert admission')
        summary = markers(log, label, timeline)
        z = profile.summarize(result[1:])
        require((z['generated'], z['read_n'], z['reused']) == (1235, 2761, 4126), 'wrong warm scope')
        q.dump(arm/'matched.private.json', dict(elf=ELF, arm=label, schedule=digests, matched=match, stats=z, probe=summary))
        print('RESULT', index, label, z['pooled_tg_tps'], summary, flush=True)
