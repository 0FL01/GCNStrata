"""One PP10 observation arm; no reference outputs mounted or sent to inference."""
import argparse
import json
import os
import re

import matched_pp9 as p
import score_edges as edges

HERE = p.RD/'pp10-edges'
ELF = HERE/'build/strata'
SHA = edges.ELF_SHA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', help='fresh private basename; inherited gpu.lock fd 9 required')
    args = parser.parse_args()
    os.umask(0o077)
    w, profile = p.w, p.profile
    w.READERS = p.BASE/'source/bench/qwen4_decode'
    corpus, _, _, _ = w.pinned_inputs()
    _, clock = edges.retained()
    pins = json.loads((edges.BASE/'pins.private.json').read_bytes())
    edges.c.need(pins['image'] == w.IMAGE and pins['corpus'] == w.PIN[w.CORPUS] and
                 pins['files'] == {str(path): sha for path, sha in p.PINS.items()}, 'pp9 pins differ')
    profile.pinned(p.CONFIG, p.PINS[p.CONFIG], 'R8 config')
    profile.pinned(ELF, SHA, 'edge observer')
    cfg = json.loads(p.CONFIG.read_bytes())
    env, flags = cfg['env'], cfg['args']
    profile.validate_cache_policy(flags, True)
    profile.clean_profile_environment(env)
    edges.c.need(w.profile is profile and cfg['exe'] == '/qualified-strata' and '--vision' not in flags and
                 env['STRATA_DFLASH2_T'] == '0' and not any(re.search(
                     'API_KEY|SECRET|PASSWORD|ACCESS_TOKEN|REPLAY|RECORD|ALL_ANCHORS|EDGE_CENSUS', k)
                     for k in env), 'unexpected R8 setup')
    if not args.run:
        print('pp9 identities, R8, edge ELF and measured T1..8 pins OK', clock['samples'])
        return
    edges.c.need(re.fullmatch('[a-zA-Z0-9_-]+', args.run), 'invalid output name')
    w.gpu_guard(9)
    root = HERE/args.run
    root.mkdir(mode=0o700)
    profile.q.dump(root/'pins.private.json', dict(elf=SHA, retained=edges.PINS))
    w.ELF = ELF
    capture = dict(env, STRATA_DFLASH2_ALL_ANCHORS='/warm-oracle-out/anchors.private.bin',
                   STRATA_DFLASH2_EDGE_CENSUS='/warm-oracle-out/edges.private.bin')
    # Only the existing PP9 observer arm; no clean, fixed-width or oracle arm.
    w.one_arm(root/'census', 'census', 0, flags, capture, corpus)
    print('observation complete; run score_edges.py on the private output directory')


if __name__ == '__main__':
    main()
