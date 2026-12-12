"""amude only. Adapted from pp-screen-r1/matched-pp8.py. No args: CPU preflight."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

import score_census as scorer

RD = Path('/home/radneon/strata-rd')
HERE = RD/'pp9-census'
BASE = RD/'pp8-compose'
CONFIG = RD/'pp-screen-r1/eight.json'
PINS = {CONFIG: 'ae18a6048a9fd432721a1a92566d8ea5d3813cc347b48f97a701a980fc012a32',
        BASE/'build/strata': '917211589697895f8066935cff493fad5aa3aa711798063c959ede7a2ebf4862',
        HERE/'build/strata': 'b1ecde2cefa3fcc7958471634d59bf5ab43cfabef32871af2b8dcc65edcf4567'}
sys.path[:0] = [str(BASE/'source/bench/qwen4_decode'), str(RD/'warm-oracle')]
import profile_native as profile
import warm_oracle as w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', help='fresh private output basename; requires inherited gpu.lock fd 9')
    parser.add_argument('--fill', action='store_true', help='additional clean fixed-T arms for unobserved prices')
    args = parser.parse_args()
    os.umask(0o077)
    w.READERS = BASE/'source/bench/qwen4_decode'
    corpus, refs, _, _ = w.pinned_inputs()
    for path, digest in PINS.items():
        profile.pinned(path, digest, path.name)
    cfg = json.loads(CONFIG.read_bytes())
    flags, env = cfg['args'], cfg['env']
    profile.validate_cache_policy(flags, True)
    profile.clean_profile_environment(env)
    scorer.need(w.profile is profile and cfg['exe'] == '/qualified-strata' and '--vision' not in flags and
                'vision' not in cfg and env['STRATA_DFLASH2_T'] == '0' and
                not any(re.search('API_KEY|SECRET|PASSWORD|ACCESS_TOKEN|REPLAY|RECORD|ALL_ANCHORS', k) for k in env),
                'unexpected R8 setup')
    if not args.run:
        print('R8, diagnostic ELF, warm corpus and cache policy pins OK')
        return
    scorer.need(re.fullmatch('[a-zA-Z0-9_-]+', args.run), 'invalid output name')
    w.gpu_guard(9)
    root = HERE/args.run
    root.mkdir(mode=0o700)
    profile.q.dump(root/'pins.private.json', dict(image=w.IMAGE, corpus=w.PIN[w.CORPUS],
                                                 files={str(p): h for p, h in PINS.items()}))
    w.ELF = BASE/'build/strata'
    clean, _ = w.one_arm(root/'clean', 'clean', 0, flags, env, corpus)
    profile.compare(refs['00-clean'], clean, warm=True)
    w.ELF = HERE/'build/strata'
    capture = dict(env, STRATA_DFLASH2_ALL_ANCHORS='/warm-oracle-out/anchors.private.bin')
    obs, _ = w.one_arm(root/'census', 'census', 0, flags, capture, corpus)
    profile.compare(clean, obs, warm=True)
    if args.fill:
        # Stock fixed-T mode requires both adaptive pricing switches off. Only
        # verify+commit timings are used; ask costs still come from adaptive B8.
        w.ELF = BASE/'build/strata'
        fixed = dict(env, STRATA_DFLASH2_COST_BY_WIDTH='0', STRATA_DFLASH2_R6_PRIOR='0')
        for t in scorer.WIDTHS:
            if not any(scorer.timings(r)[0][t-1] for r in clean[1:]):
                rows, _ = w.one_arm(root/f'fixed{t}', 'clean', t, flags, fixed, corpus)
                profile.compare(clean, rows, warm=True)
    print(json.dumps(scorer.score(scorer.join(root)), indent=2))


if __name__ == '__main__':
    main()
