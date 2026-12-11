#!/usr/bin/env python3
"""Causal prompt-lookup probe on actual frozen input/output token IDs.

Only already available prompt/generated tokens form proposals. Future target
tokens are used only to score them. This does not simulate DFlash anchor
selection or establish device throughput.
"""
import argparse
import hashlib
import json
from pathlib import Path

WIDTHS = (4, 8, 12, 16, 24, 32)
PROPOSALS = 7


class CausalLookup:
    def __init__(self, prompt):
        self.history = list(prompt)
        self.index = {width: {} for width in WIDTHS}
        for width in WIDTHS:
            for start in range(len(self.history) - width - PROPOSALS + 1):
                self.index[width][tuple(self.history[start:start + width])] = start

    def append(self, token):
        self.history.append(token)
        for width in WIDTHS:
            start = len(self.history) - width - PROPOSALS
            if start >= 0:
                self.index[width][tuple(self.history[start:start + width])] = start

    def propose(self):
        for width in reversed(WIDTHS):
            if len(self.history) < width:
                continue
            start = self.index[width].get(tuple(self.history[-width:]))
            if start is not None:
                assert start + width + PROPOSALS <= len(self.history)
                proposal = self.history[start + width:start + width + PROPOSALS]
                assert len(proposal) == PROPOSALS
                return width, proposal
        return 0, []


def score(prompt, output):
    lookup = CausalLookup(prompt)
    observed = []
    for at, token in enumerate(output):
        lookup.append(token)
        width, proposal = lookup.propose()
        future = output[at + 1:at + 1 + PROPOSALS]
        accepted = 0
        for predicted, actual in zip(proposal, future):
            if predicted != actual:
                break
            accepted += 1
        observed.append((width, accepted, len(future)))
    results = {}
    for threshold in WIDTHS:
        eligible = [x for x in observed if x[2] > 0 and x[0] >= threshold]
        uncensored = [x for x in eligible if x[2] == PROPOSALS]
        histogram = [sum(x[1] == depth for x in uncensored) for depth in range(PROPOSALS + 1)]
        # Start after the initial target T1 emission. A verifier round emits
        # the accepted drafts plus one target correction/bonus token.
        at = 0
        windows = int(bool(output))
        lookup_windows = lookup_output = 0
        while at < len(output) - 1:
            width, accepted, _ = observed[at]
            use_lookup = width >= threshold
            emitted = min((accepted + 1) if use_lookup else 1, len(output) - 1 - at)
            assert emitted > 0
            windows += 1
            lookup_windows += int(use_lookup)
            lookup_output += emitted if use_lookup else 0
            at += emitted
        results[str(threshold)] = {
            'eligible_positions': len(eligible), 'uncensored_positions': len(uncensored),
            'accepted_prefix_histogram_uncensored': histogram,
            'lookup_plus_target_t1_windows': windows,
            'lookup_windows': lookup_windows, 'lookup_emitted': lookup_output,
            'lookup_window_mean_emitted': lookup_output / lookup_windows if lookup_windows else 0,
        }
    return results


def analyse(corpus_path, replay_path, corpus_sha256, replay_sha256):
    def checked(path, expected):
        data = Path(path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected, 'Input identity differs'
        return data
    corpus = json.loads(checked(corpus_path, corpus_sha256))
    replay = [json.loads(x) for x in checked(replay_path, replay_sha256).splitlines() if x]
    assert len(corpus['rows']) == len(replay) == 28
    rows = []
    for i, (source, target) in enumerate(zip(corpus['rows'], replay)):
        assert target['corpus_index'] == i
        assert source['token_ids_sha256'] == target['input_sha256']
        assert source['request_sha256'] == target['request_sha256']
        assert len(source['ids']) == target['prompt'] == target['read_n']
        assert target['reused'] == 0 and len(target['tokens']) == target['generated']
        rows.append({'index': i, 'generated': target['generated'], 'policy': score(source['ids'], target['tokens'])})
    generated = sum(x['generated'] for x in rows)
    assert generated == 12993
    pooled = {}
    for threshold in map(str, WIDTHS):
        values = [r['policy'][threshold] for r in rows]
        p = {key: sum(v[key] for v in values) for key in (
            'eligible_positions', 'uncensored_positions', 'lookup_plus_target_t1_windows',
            'lookup_windows', 'lookup_emitted')}
        p['accepted_prefix_histogram_uncensored'] = [sum(v['accepted_prefix_histogram_uncensored'][d] for v in values)
                                                    for d in range(PROPOSALS + 1)]
        p['eligible_position_fraction'] = p['eligible_positions'] / (generated - len(rows))
        p['lookup_window_mean_emitted'] = p['lookup_emitted'] / p['lookup_windows'] if p['lookup_windows'] else 0
        p['lookup_plus_target_t1_mean_emitted'] = generated / p['lookup_plus_target_t1_windows']
        pooled[threshold] = p
    return {'status': 'CAUSAL_CPU_PROPOSAL_PROBE', 'generated': generated, 'requests': len(rows),
            'corpus_sha256': corpus_sha256, 'replay_sha256': replay_sha256,
            'source_rule': 'Latest fully known seven-token continuation of longest matching suffix in widths4,8,12,16,24,32.',
            'future_target_used_for_selection': False, 'pooled': pooled, 'per_request': rows,
            'limitations': ['Lookup plus T1 fallback is a CPU schedule, not DFlash combination or measured TG.',
                            'All-position scores have different anchors from DFlash; no counterfactual acceptance claim.',
                            'Output-budget tails are excluded from the uncensored seven-proposal histogram.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'replay', 'corpus-sha256', 'replay-sha256', 'out'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    result = analyse(args.corpus, args.replay, args.corpus_sha256, args.replay_sha256)
    with Path(args.out).open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps({'status': result['status'], 'generated': result['generated'], 'pooled': result['pooled']}))
