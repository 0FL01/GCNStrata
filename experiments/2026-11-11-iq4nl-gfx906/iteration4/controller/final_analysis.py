import json, sys
from pathlib import Path
L = Path('/home/radneon/strata-rd/iq4nl-20261111-iter4')
tags = ['p16-1', 'c17-1', 'c17-2', 'p16-2']
KNOWN_SHA = '0ed356d9edb2f2a0734a84fda72f227785894adf6dd4b03ae5bce8e6b8572ffd'
r = {t: json.loads((L / 'runs' / t / 'result.json').read_text()) for t in tags}

def spread(a, b):
    return abs(a - b) / ((a + b) / 2) if (a + b) else 0.0

def arm(ts, key):
    vals = [r[t][key] for t in ts]
    return sum(vals) / len(vals), spread(*vals), vals

P, C = ('p16-1', 'p16-2'), ('c17-1', 'c17-2')
out = {'tags': tags, 'order': 'P16 / C17 / C17 / P16',
       'ids_sha256': {t: r[t]['output_ids_sha256'] for t in tags},
       'known_p_sha256': KNOWN_SHA}
out['ids_exact'] = all(v == KNOWN_SHA for v in out['ids_sha256'].values())
out['counts_ok'] = all(r[t].get('generated') == 13000 and r[t].get('prompt_tokens') == 22107
                       and r[t].get('prompt_read') == 22107 and r[t].get('reused') == 0
                       and r[t].get('finish') == 'length' and r[t].get('output_count') == 13000 for t in tags)
out['finite_positive'] = all(r[t].get('prompt_ms', 0) > 0 and r[t].get('decode_ms', 0) > 0
                             and isinstance(r[t].get('pp_tok_s'), float) and isinstance(r[t].get('tg_tok_s'), float)
                             for t in tags)
out['placement'] = {t: r[t].get('placement_lines', []) for t in tags}
out['placement_same'] = len({tuple(r[t].get('placement_lines', [])) for t in tags}) == 1
out['mtp'] = {t: {'accepted': r[t].get('drafts_accepted'), 'offered': r[t].get('drafts_offered')} for t in tags}
out['cache'] = {t: {'hits': r[t].get('hits'), 'lookups': r[t].get('lookups')} for t in tags}
for key in ('pp_tok_s', 'tg_tok_s'):
    pm, ps, pv = arm(P, key)
    cm, cs, cv = arm(C, key)
    delta = cm / pm - 1.0
    out[key] = {'P': pv, 'C': cv, 'P_mean': pm, 'C_mean': cm, 'P_spread': ps, 'C_spread': cs,
                'delta_C_vs_P': delta, 'abs_delta_C_vs_P': abs(delta), 'gate_spread': max(ps, cs)}
out['tg_pairs'] = {'pair1_C1_vs_P1': r['c17-1']['tg_tok_s'] - r['p16-1']['tg_tok_s'],
                   'pair2_C2_vs_P2': r['c17-2']['tg_tok_s'] - r['p16-2']['tg_tok_s']}
out['formulas'] = {
    'within_arm_spread': 'abs(X1-X2)/mean(X1,X2)',
    'tg_gain': 'mean(C)/mean(P) - 1; must exceed max(P_spread,C_spread) and be positive in both ordered pairs',
    'pp_gate': 'abs(mean(C)/mean(P)-1) <= max(P_spread,C_spread)',
    'ids': 'all four output_ids_sha256 equal the known P 13000-token SHA',
}
out['tg_gate'] = (out['tg_tok_s']['delta_C_vs_P'] > out['tg_tok_s']['gate_spread']
                  and out['tg_pairs']['pair1_C1_vs_P1'] > 0 and out['tg_pairs']['pair2_C2_vs_P2'] > 0)
out['pp_gate'] = out['pp_tok_s']['abs_delta_C_vs_P'] <= out['pp_tok_s']['gate_spread']
out['pass'] = bool(out['ids_exact'] and out['counts_ok'] and out['finite_positive']
                   and out['placement_same'] and out['tg_gate'] and out['pp_gate'])
out['runs'] = {t: {k: r[t].get(k) for k in ('generated', 'prompt_tokens', 'prompt_ms', 'decode_ms', 'finish',
                                            'drafts_accepted', 'drafts_offered', 'hits', 'lookups',
                                            'pp_tok_s', 'tg_tok_s', 'output_ids_sha256', 'mode', 'tag')}
               for t in tags}
(L / 'evidence' / 'final-comparison.json').write_text(json.dumps(out, indent=2) + chr(10))
print(json.dumps(out, indent=2))
sys.exit(0 if out['pass'] else 1)
