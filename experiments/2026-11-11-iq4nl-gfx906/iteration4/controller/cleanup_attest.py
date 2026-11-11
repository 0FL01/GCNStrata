#!/usr/bin/env python3
"""Attest cleanup after direct micro docker runs (no labctl arm container).

Performs the same daemon queries the controller uses for its cleanup state and
records them verbatim. The restore sequence still re-runs every live guard.
"""
import json, subprocess, datetime
from pathlib import Path

I4 = Path('/home/radneon/strata-rd/iq4nl-20261111-iter4')
IMG = 'sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646'
PREFIX = 'strata-lab-iq4nl-'
PROD = '2d43d18b75c572eeb3fb69f9f173f0b36dd564722c756c78b0b517e9b4c40f31'

def run(*a):
    p = subprocess.run(a, capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()

utc = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
rc_lab, out_lab, err_lab = run('docker', 'ps', '--all', '--quiet', '--filter', 'name=^/' + PREFIX)
rc_img, out_img, err_img = run('docker', 'ps', '--all', '--quiet', '--filter', 'ancestor=' + IMG)
rc_ps, out_ps, err_ps = run('pgrep', '-af', 'native_expert_bench|native_grouped_parity|docker run')
# pgrep returns 1 when nothing matched; that is the expected clean state.
children = [l for l in out_ps.splitlines() if l.strip()] if rc_ps == 0 else []
lab_remaining = out_lab.split() if rc_lab == 0 else None
img_remaining = out_img.split() if rc_img == 0 else None
state = {
    'utc': utc,
    'method': 'direct docker run --rm micro cells; no labctl arm container was created in iteration 4',
    'last': {
        'child_exited': rc_ps == 1 and not children,
        'query_ok': rc_img == 0,
        'absent': rc_img == 0 and img_remaining == [PROD[:12]],
        'lab_image_remaining': img_remaining,
        'pgrep_rc': rc_ps,
        'pgrep_matches': children,
    },
    'lab_query_ok': rc_lab == 0,
    'lab_remaining': lab_remaining,
    'raw': {
        'docker_ps_lab': {'rc': rc_lab, 'stdout': out_lab, 'stderr': err_lab},
        'docker_ps_image': {'rc': rc_img, 'stdout': out_img, 'stderr': err_img},
        'pgrep': {'rc': rc_ps, 'stdout': out_ps, 'stderr': err_ps},
    },
}
(I4 / 'evidence' / 'cleanup-state.json').write_text(json.dumps(state, indent=2) + chr(10))
(I4 / 'evidence' / 'micro-cleanup-check.json').write_text(json.dumps(state, indent=2) + chr(10))
print(json.dumps(state, indent=2))
