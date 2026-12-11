#!/usr/bin/env python3
import copy
import importlib.util
import itertools
import math
from pathlib import Path
import unittest

path = Path(__file__).with_name('dflash2_tree_study.py')
spec = importlib.util.spec_from_file_location('tree_study', path)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


class TreeTests(unittest.TestCase):
    def test_frontier_matches_exhaustive_prefix_closed_utility(self):
        candidates = [[10, 11], [20, 21], [30, 31]]
        for variant in range(4):
            def score(depth, previous):
                probability = .1 + .1 * ((previous + depth * 3 + variant * 7) % 8)
                return [math.log(probability), math.log1p(-probability)]
            full = T.propose_tree(1, candidates, score, 15)
            for budget in range(2, 6):
                actual = T.propose_tree(1, candidates, score, budget)
                self.assertEqual(actual, full[:budget])
                utility = sum(math.exp(x['log_probability']) for x in actual[1:])
                best = -1.0
                for selected in itertools.combinations(range(1, 15), budget - 1):
                    subset = set(selected) | {0}
                    if any(full[i]['parent'] not in subset for i in selected):
                        continue
                    best = max(best, sum(math.exp(full[i]['log_probability']) for i in selected))
                self.assertAlmostEqual(utility, best, places=13)

    def test_future_labels_only_score_frozen_tree(self):
        candidates = [[10, 11], [20, 21], [30, 31]]
        def score(depth, previous):
            return [3.0 if previous % 2 else 1.0, 2.0 + depth]
        tree = T.propose_tree(9, candidates, score, 8)
        before = copy.deepcopy(tree)
        for labels in ([10, 20, 30], [11, 21, 31], [999, 999, 999], []):
            count, path = T.score_tree(tree, labels)
            self.assertEqual([tree[i]['token'] for i in path], [9] + list(labels[:count]))
            self.assertEqual([tree[i]['depth'] for i in path], list(range(count + 1)))
            self.assertEqual(tree, before)
        self.assertEqual(tree, T.propose_tree(9, candidates, score, 8))

    def test_ancestor_masks_exclude_same_position_siblings(self):
        tree = T.propose_tree(9, [[10, 11], [20, 21]], lambda _d, _p: [0., 0.], 7)
        self.assertEqual(tree[1]['depth'], tree[2]['depth'])
        self.assertFalse(tree[2]['ancestor_mask'] & (1 << 1))
        for i, node in enumerate(tree):
            path, current = [], i
            while current != -1:
                path.append(current)
                current = tree[current]['parent']
            self.assertEqual(node['ancestor_mask'], sum(1 << x for x in path))

    def test_stable_extreme_scores_and_declared_budget(self):
        probabilities = T.log_probabilities([1000., -1000., 999.])
        self.assertTrue(all(math.isfinite(x) and x <= 0 for x in probabilities))
        self.assertAlmostEqual(sum(math.exp(x) for x in probabilities), 1.)
        with self.assertRaises(RuntimeError):
            T.propose_tree(1, [[2, 3]], lambda _d, _p: [0., 0.], 4)
        with self.assertRaises(RuntimeError):
            T.log_probabilities([float('nan')])


if __name__ == '__main__':
    unittest.main()
