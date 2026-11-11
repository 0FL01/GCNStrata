import json, sys
from pathlib import Path
L = Path('/home/radneon/strata-rd/iq4nl-20261111-iter2')
tags = ['p16-1', 'b16-1', 'b16-2', 'p16-2']
r = {t: json.loads((L / 'runs' / t / 'result.json').read_text()) for t in tags}
def spread(a, b):
    return abs(a - b) / ((a + b) / 2) if (a + b) else 0.0
def arm(ts, key):
    vals = [r[t][key] for t in ts]
    return sum(vals) / len(vals), spread(*vals), vals
P, B = ('p16-1', 'p16-2'), ('b16-1', 'b16-2')
out = {'ids_sha256': {t: r[t]['output_ids_sha256'] for t in tags}}
out['ids_exact'] = len(set(out['ids_sha256'].values())) == 1
for key in ('pp_tok_s', 'tg_tok_s'):
    pm, ps, pv = arm(P, key)
    bm, bs, bv = arm(B, key)
    delta = bm / pm - 1.0
    out[key] = {'P': pv, 'B': bv, 'P_mean': pm, 'B_mean': bm, 'P_spread': ps, 'B_spread': bs,
                'delta_vs_P': delta, 'abs_delta_vs_P': abs(delta), 'gate_spread': max(ps, bs)}
out['formulas'] = {
    'between_arm_delta': 'meanB/meanP - 1 (P is the qualification baseline)',
    'qualification_abs_delta': 'abs(meanB/meanP - 1)',
    'within_arm_spread': 'abs(X1-X2)/mean(X1,X2)',
    'candidate_long_gain': 'mean(B mode17)/mean(A mode16) - 1 (not used; no candidate long run)',
}
out['pp_within_spread'] = out['pp_tok_s']['abs_delta_vs_P'] <= out['pp_tok_s']['gate_spread']
out['tg_within_spread'] = out['tg_tok_s']['abs_delta_vs_P'] <= out['tg_tok_s']['gate_spread']
out['placement_same'] = all(r[t]['placement_lines'][:1] == r[tags[0]]['placement_lines'][:1] for t in tags)
out['pass'] = out['ids_exact'] and out['pp_within_spread'] and out['tg_within_spread'] and out['placement_same']
out['runs'] = {t: {k: r[t][k] for k in ('generated', 'prompt_tokens', 'prompt_ms', 'decode_ms', 'finish',
                                        'drafts_accepted', 'drafts_offered', 'hits', 'lookups',
                                        'pp_tok_s', 'tg_tok_s', 'output_ids_sha256', 'mode', 'tag')} for t in tags}
(L / 'evidence' / 'qualification.json').write_text(json.dumps(out, indent=2) + chr(10))
print(json.dumps(out, indent=2))
sys.exit(0 if out['pass'] else 1)
