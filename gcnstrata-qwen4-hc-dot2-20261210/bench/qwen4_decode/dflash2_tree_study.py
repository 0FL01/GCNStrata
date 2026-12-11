#!/usr/bin/env python3
"""Causal candidate-only tree discriminator on retained actual DFlash2 outputs.

The proposal algorithm receives the current anchor, draft candidates and their
selector scores. Target future tokens are used only after topology is frozen.
Budgets count target verifier rows including the root anchor. This is a CPU
mechanism test, not a target-tree implementation or an E2E throughput claim.
"""
import argparse
import heapq
import importlib.util
import json
import math
from pathlib import Path
import time

BUDGETS = (4, 8, 12, 16)


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def load_study_module():
    path = Path(__file__).with_name('dflash2_accept_study.py')
    spec = importlib.util.spec_from_file_location('actual_dflash_study', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_numpy()
    return module


def log_probabilities(scores):
    """Fixed temperature1, conditional softmax over the existing16 candidates."""
    values = [float(x) for x in scores]
    need(values and all(math.isfinite(x) for x in values), 'Finite candidate scores required')
    peak = max(values)
    normalizer = math.log(sum(math.exp(x - peak) for x in values))
    return [(x - peak) - normalizer for x in values]


def propose_tree(anchor, candidates, edge_scores, budget):
    """Highest prefix-probability frontier; no target future tokens in this API.

    Each node's probability is its parent's probability times the conditional
    probability of that edge. It cannot exceed its parent's, so repeatedly
    taking the maximum frontier selects a prefix-closed set of nodes. This
    maximizes sum(node_probability) under this finite Markov score model.
    These probabilities are an allocation heuristic, not a calibration claim.
    """
    need(2 <= budget <= 64 and candidates and all(len(x) == len(candidates[0]) for x in candidates), 'Tree bounds')
    nodes = [{'parent': -1, 'token': int(anchor), 'depth': 0, 'log_probability': 0.0, 'ancestor_mask': 1}]
    heap = []

    def expand(parent):
        node = nodes[parent]
        depth = node['depth']
        if depth == len(candidates):
            return
        scores = edge_scores(depth, node['token'])
        need(len(scores) == len(candidates[depth]), 'Candidate/score shape differs')
        for slot, value in enumerate(log_probabilities(scores)):
            probability = node['log_probability'] + value
            heapq.heappush(heap, (-probability, depth + 1, parent, slot, int(candidates[depth][slot])))

    expand(0)
    while len(nodes) < budget and heap:
        negative, depth, parent, slot, token = heapq.heappop(heap)
        index = len(nodes)
        need(0 <= parent < index and depth == nodes[parent]['depth'] + 1, 'Noncausal tree parent')
        nodes.append({'parent': parent, 'token': token, 'depth': depth,
                      'log_probability': -negative,
                      'ancestor_mask': nodes[parent]['ancestor_mask'] | (1 << index),
                      'candidate_slot': slot})
        expand(index)
    need(len(nodes) == budget, 'Tree did not fill its declared node budget')
    edges = [(node['parent'], node['token']) for node in nodes[1:]]
    need(len(set(edges)) == len(edges), 'Duplicate tree edge')
    for index, node in enumerate(nodes):
        need(node['ancestor_mask'] < (1 << (index + 1)), 'Attention mask includes future tree rows')
        mask, cur = 0, index
        while cur >= 0:
            mask |= 1 << cur
            cur = nodes[cur]['parent']
        need(mask == node['ancestor_mask'], 'Attention mask includes a sibling or misses an ancestor')
    return nodes


def score_tree(nodes, future):
    """Only this post-proposal function reads the target future sequence."""
    edges = {(node['parent'], node['token']): i for i, node in enumerate(nodes) if i}
    parent, accepted = 0, []
    for token in future:
        child = edges.get((parent, int(token)))
        if child is None:
            break
        accepted.append(child)
        parent = child
    return len(accepted), [0] + accepted


def main(a):
    started = time.monotonic()
    S = load_study_module()
    np = S.np
    capture = json.loads(Path(a.capture).read_text())
    need(S.sha(a.capture) == a.capture_sha256 and capture['status'] == 'PASS_NATIVE_CAPTURE', 'Frozen capture differs')
    item = next(x for x in capture['arms'] if x['name'] == 'mixed_q4_q8head')
    need(item['env'] == {'ROCR_VISIBLE_DEVICES': '0', 'STRATA_DFLASH2_QWEN_FAST': '1',
                         'STRATA_DFLASH2_QWEN_HEAD': 'q8', 'STRATA_DFLASH2_QWEN_PROFILE': 'mixed'},
         'Current mixed profile differs')
    need(S.sha(a.study) == item['sha256'] and Path(a.study).stat().st_size == item['bytes'], 'Frozen native study differs')
    need(S.sha(a.books) == capture['artifacts']['BF16']['sha256'] == S.ARTIFACTS['BF16'][1], 'Reference selector codebooks differ')
    study = S.read_study(a.study)
    need(study['count'] == 64 and not study.get('frozen'), 'The predeclared64 original anchors are required')
    records = study['records']
    # Only current anchors and native draft candidates are used to load books.
    # No gold future token is needed for proposal construction or first-miss scores.
    all_ids = np.unique(np.concatenate([np.concatenate((r['truth'][:1], r['top_ids'][:, :16].reshape(-1))) for r in records]))
    books = S.GGUF(a.books)
    need(books.shape('selector_predecessor.weight') == books.shape('selector_successor.weight') == (248320, 256), 'Codebook geometry')
    pred = books.f32('selector_predecessor.weight', all_ids)
    succ = books.f32('selector_successor.weight', all_ids)
    need(np.isfinite(pred).all() and np.isfinite(succ).all(), 'Nonfinite codebooks')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cases, first_miss_ranks, margins, raw_ranks = [], [], [], []
    summaries = {str(b): {'prefixes': [], 'linear_prefixes': [], 'longer': 0, 'shorter': 0,
                           'unchanged': 0, 'node_depths': [0] * 8} for b in BUDGETS}
    complete = 0
    for r in records:
        anchor = int(r['truth'][0])
        candidates = r['top_ids'][:, :16].tolist()
        cache = {}

        def scores(depth, previous):
            key = (depth, previous)
            if key not in cache:
                at = int(np.searchsorted(all_ids, previous))
                need(at < len(all_ids) and int(all_ids[at]) == previous, 'Predecessor not a draft candidate/anchor')
                cache[key] = S.selector_scores(r['projected'][depth], pred[at],
                    succ[np.searchsorted(all_ids, r['top_ids'][depth, :16])], r['unary'][depth, :16])
            return cache[key]

        native, previous = [], anchor
        for depth in range(7):
            previous = int(candidates[depth][int(np.argmax(scores(depth, previous)))])
            native.append(previous)
        need(np.array_equal(native, r['tokens']), 'Independent native walk differs')
        # Freeze all topologies before accessing future gold labels for this case.
        trees = {str(b): propose_tree(anchor, candidates, scores, b) for b in BUDGETS}
        target = r['truth'][1:].tolist()
        native_prefix = S.prefix(np.asarray(native), r['truth'])
        case = {'position': r['position'], 'native_prefix': native_prefix, 'trees': {}}
        if native_prefix == 7:
            complete += 1
        else:
            d = native_prefix
            raw_rank = int(r['gold_rank'][d])
            raw_ranks.append(raw_rank)
            found = [i for i, token in enumerate(candidates[d]) if token == int(target[d])]
            rank, margin = None, None
            if found:
                previous = anchor if not d else native[d - 1]
                value = scores(d, previous)
                order = sorted(range(16), key=lambda i: (-float(value[i]), i))
                rank = order.index(found[0]) + 1
                margin = float(value[order[0]]) - float(value[found[0]])
                need(rank >= 2 and margin >= 0, 'First-rejection rank contradicts exact native walk')
                margins.append(margin)
            first_miss_ranks.append(rank)
            case['first_rejection'] = {'head_rank': raw_rank, 'selector_rank_within16': rank,
                                       'selector_winner_minus_gold': margin}
        for budget in BUDGETS:
            key = str(budget)
            nodes = trees[key]
            got, path = score_tree(nodes, target)
            linear = min(native_prefix, budget - 1, 7)
            stats = summaries[key]
            stats['prefixes'].append(got)
            stats['linear_prefixes'].append(linear)
            stats['longer' if got > linear else 'shorter' if got < linear else 'unchanged'] += 1
            for node in nodes:
                stats['node_depths'][node['depth']] += 1
            # Selected target commit inputs are root plus the accepted path.
            need([nodes[i]['token'] for i in path] == [anchor] + target[:got], 'Accepted path commit order')
            need([nodes[i]['depth'] for i in path] == list(range(got + 1)), 'Accepted path logical positions')
            case['trees'][key] = {'accepted_prefix': got, 'linear_prefix': linear, 'accepted_input_rows': path,
                                  'nodes': nodes}
        cases.append(case)
    result = {'status': 'CPU_CANDIDATE_TREE_DISCRIMINATOR_PASS', 'gpu_execution': False,
      'capture_sha256': S.sha(a.capture), 'study_sha256': S.sha(a.study), 'books_sha256': S.sha(a.books),
      'script_sha256': S.sha(__file__), 'native_parser_sha256': S.sha(Path(__file__).with_name('dflash2_accept_study.py')),
      'anchors': len(records), 'independent_native_walk_tokens': 7 * len(records),
      'scope': 'One actual AgentOps row18 trajectory with64 overlapping teacher-forced anchors; no independent heldout request, no corpus or E2E claim',
      'allocation': 'Fixed-temperature1 conditional softmax over existing16 candidates; maximum draft-prefix probability frontier; no target future tokens or fitted parameters',
      'node_budget': 'Total verifier rows including root anchor; DFlash depth remains7. Linear reference uses at most8 rows, so12/16 trees spend extra unmeasured target work.',
      'state_scope': 'Parent indices, ancestor-only masks, logical positions and selected-path commit are structural proofs; actual GDN/QSA tree kernels and runtime are not implemented',
      'first_rejections': len(first_miss_ranks), 'complete_native7': complete,
      'first_rejection_head_rank_histogram': {str(k): sum(x == k for x in raw_ranks) for k in sorted(set(raw_ranks))},
      'first_rejection_selector_rank_histogram': {str(k): first_miss_ranks.count(k) for k in range(2, 17)},
      'first_rejection_outside16': first_miss_ranks.count(None),
      'first_rejection_selector_recall': {str(k): sum(x is not None and x <= k for x in first_miss_ranks) for k in (2, 4, 8, 16)},
      'first_rejection_score_margin': S.distribution(margins) if margins else None, 'budgets': {}}
    for key, item in summaries.items():
        prefixes, baseline = item.pop('prefixes'), item.pop('linear_prefixes')
        result['budgets'][key] = {**item, 'prefix_histogram': S.histogram(prefixes),
          'linear_prefix_histogram': S.histogram(baseline), 'mean_accepted_prefix': float(np.mean(prefixes)),
          'mean_output_proxy': 1 + float(np.mean(prefixes)), 'linear_mean_output_proxy': 1 + float(np.mean(baseline)),
          'net_accepted_tokens': sum(prefixes) - sum(baseline)}
    S.dump(out / 'cases.private.json', cases)
    result.update(cases_sha256=S.sha(out / 'cases.private.json'), seconds=time.monotonic() - started)
    S.dump(out / 'result.private.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', required=True);p.add_argument('--capture-sha256', required=True)
    p.add_argument('--study', required=True);p.add_argument('--books', required=True);p.add_argument('--out', required=True)
    main(p.parse_args())
