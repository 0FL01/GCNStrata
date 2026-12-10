#!/usr/bin/env python3
"""CPU protocol falsifiers for the opt-in full canonical GDN witness."""
import copy
import unittest
import full_gdn_state as g


def request():
    return {'finish': 'length', 'read_n': 256, 'n': 256, 'reused': 0, 'generated': 32}


def lines():
    result = []
    for owner in range(4):
        result += [g.OWNER + 'owner=' + str(owner), g.STATE + 'L=287']
        for expected in g.inventory():
            if expected['owner'] == str(owner):
                row = dict(expected, L='287', hash=f'{int(expected["layer"]):016x}')
                result.append(g.LAYER + ' '.join(k + '=' + row[k] for k in g.FIELDS))
    result += [g.COMPLETE + 'version=1 owners=4 rows=30 L=287']
    return result


def observe(source=None, row=None):
    observer = g.Observer()
    for line in lines() if source is None else source:
        observer.feed(line)
    return observer.finish(request() if row is None else row)


class FullStateTests(unittest.TestCase):
    def test_all_thirty_complete_extents(self):
        row = observe()
        self.assertEqual(len(row['full_gdn_state']['layers']), 30)
        self.assertEqual(sum(int(x['bytes']) for x in row['full_gdn_state']['layers']), 65863680)
        self.assertTrue(g.compare(row, copy.deepcopy(row)))

    def test_prefill_stop_has_no_canonical_claim(self):
        row = observe([], dict(request(), finish='cancel', read_n=64, generated=0))
        self.assertFalse(g.compare(row, copy.deepcopy(row)))
        with self.assertRaises(RuntimeError):
            observe(lines(), dict(request(), finish='cancel', read_n=64, generated=0))

    def test_missing_extra_and_duplicate_rows_fail(self):
        source = lines()
        at = next(i for i, line in enumerate(source) if line.startswith(g.LAYER))
        for changed in (source[:at] + source[at + 1:], source[:at] + [source[at]] + source[at:],
                        source[:-1], [source[-1]] + source[:-1]):
            with self.subTest(changed=changed[-1]), self.assertRaises(RuntimeError):
                observe(changed)

    def test_extent_owner_ordinal_frontier_and_full_hash_are_bound(self):
        source = lines()
        at = next(i for i, line in enumerate(source) if line.startswith(g.LAYER))
        for old, new in [('owner=0', 'owner=1'), ('layer=0', 'layer=1'),
                         ('ordinal=0', 'ordinal=1'), ('L=287', 'L=286'),
                         ('bytes=2195456', 'bytes=2195455'),
                         ('hash=0000000000000000', 'hash=00000000'),
                         ('version=1', 'version=2')]:
            changed = list(source); changed[at] = changed[at].replace(old, new)
            with self.subTest(field=old), self.assertRaises(RuntimeError):
                observe(changed)

    def test_field_duplicates_unknown_and_after_completion_fail(self):
        source = lines()
        at = next(i for i, line in enumerate(source) if line.startswith(g.LAYER))
        for line in (source[at] + ' L=287', source[at] + ' extra=1'):
            changed = list(source); changed[at] = line
            with self.assertRaises(RuntimeError):
                observe(changed)
        for changed in (source + [source[0]], ['strata serve: STATE_HASH_UNKNOWN x=1'],
                        ['strata serve: prompt 256 tokens = '] + source):
            with self.assertRaises(RuntimeError):
                observe(changed)

    def test_layer_before_state_and_wrong_completion_fail(self):
        source = lines()
        source[1], source[2] = source[2], source[1]
        with self.assertRaises(RuntimeError):
            observe(source)
        source = lines(); source[-1] = source[-1].replace('L=287', 'L=288')
        with self.assertRaises(RuntimeError):
            observe(source)

    def test_comparison_requires_both_observers_and_every_hash(self):
        row = observe()
        with self.assertRaises(RuntimeError):
            g.compare(row, request())
        other = copy.deepcopy(row)
        other['full_gdn_state']['layers'][27]['hash'] = 'fedcba9876543210'
        with self.assertRaises(RuntimeError):
            g.compare(row, other)
        self.assertFalse(g.compare(request(), request()))


if __name__ == '__main__':
    unittest.main()
