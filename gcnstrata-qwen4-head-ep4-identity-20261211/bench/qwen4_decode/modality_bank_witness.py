#!/usr/bin/env python3
"""Closed, ordered resident-bank witness for the image-original numerical policy.

This parser does not admit any other numerical profile or infer task quality.
Generation zero is the initial phase bank. Every subsequent generation replaces
all 10240 experts, is read back, and is recaptured before its first request.
"""
import math
import re

POLICY = 'qwen4-expert-phase-image-original-v1'
CONTROL = 'g16-g32pp-image-original'
PHASE = 'qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3'
ORIGINAL = 'qwen4-original-native-experts-v1'
EXTRA = 2818572288
TOTAL = {PHASE: 22968008704, ORIGINAL: 20149436416}
PREFIX = 'QWEN4_MODALITY_'


def need(ok, reason):
    if not ok:
        raise RuntimeError('Modality witness: ' + reason)


def fields(line, prefix, expected):
    pairs = []
    for word in line[len(prefix):].split():
        match = re.fullmatch(r'([a-z_]+)=([^\s=]+)', word)
        need(match is not None, 'malformed field')
        pairs.append(match.groups())
    need(len(pairs) == len(expected) and {key for key, _ in pairs} == set(expected),
         'missing, additional or duplicate field in ' + prefix)
    return dict(pairs)


def integer(value):
    need(re.fullmatch(r'0|[1-9][0-9]*', value) is not None, 'noncanonical unsigned integer')
    return int(value)


class Witness:
    def __init__(self):
        self.profile = None
        self.banks = []
        self.complete = []
        self.transitions = []
        self.requests = []
        self.partial = []

    def feed(self, raw, at=0):
        line = raw.rstrip('\r\n')
        if not line.startswith(PREFIX):
            return None
        prefix, _, _ = line.partition(' ')
        prefix += ' '
        if prefix == PREFIX + 'PROFILE ':
            row = fields(line, prefix, ('policy', 'text_leaf', 'image_leaf', 'signal', 'sticky',
                'transition', 'storage', 'owners', 'disk_sessions'))
            need(self.profile is None and not self.banks and not self.requests, 'duplicate or late profile')
            need(row == {'policy': POLICY, 'text_leaf': PHASE, 'image_leaf': ORIGINAL,
                'signal': 'validated_GENI', 'sticky': 'compatible_prefix',
                'transition': 'full_cache_flush', 'storage': 'resident_rebind',
                'owners': '4', 'disk_sessions': 'refused'}, 'policy declaration differs')
            self.profile = row
            return {'kind': 'profile', 'at': at, **row}
        need(self.profile is not None, 'record before profile declaration')
        if prefix == PREFIX + 'BANK ':
            row = fields(line, prefix, ('generation', 'leaf', 'dev', 'layer', 'experts', 'gu_type',
                'down_type', 'source_bytes', 'slot_payload_bytes', 'active_payload_bytes',
                'down_offset', 'verified_bytes', 'full_payload_fnv'))
            for key in set(row) - {'leaf', 'full_payload_fnv'}:
                row[key] = integer(row[key])
            gen, layer = row['generation'], row['layer']
            need(gen == len(self.complete) and layer == len(self.partial) and layer < 40,
                 'generation/layer ordering or whole-bank inventory differs')
            leaf = PHASE if gen % 2 == 0 else ORIGINAL
            need(row['leaf'] == leaf and row['dev'] == layer // 10 and row['experts'] == 256,
                 'leaf or owner expert inventory differs')
            need(re.fullmatch(r'[0-9a-f]{16}', row['full_payload_fnv']) is not None,
                 'full 64-bit payload fingerprint required')
            source, slot, active = (row[k] for k in ('source_bytes', 'slot_payload_bytes', 'active_payload_bytes'))
            need(0 < row['down_offset'] < active <= slot and source > 0 and
                 row['verified_bytes'] == 256 * active, 'payload extent/readback differs')
            if 8 <= layer < 32:
                need((row['gu_type'], row['down_type'], source, slot) == (12, 13, 1900544, 2359296),
                     'eligible original format or fixed slot extent differs')
                need((active, row['down_offset']) == ((2359296, 1572864) if leaf == PHASE else (1900544, 1179648)),
                     'active leaf payload/layout differs')
            else:
                need(source == slot == active, 'noneligible layer was repacked')
                expected_original = (23, 13, 1835008, 1114112) if layer < 8 else (13, 14, 2301952, 1441792)
                need((row['gu_type'], row['down_type'], source, row['down_offset']) == expected_original,
                     'noneligible original weight inventory differs')
            if gen:
                initial = self.banks[0][layer]
                keys = ('dev', 'layer', 'experts', 'gu_type', 'down_type', 'source_bytes', 'slot_payload_bytes')
                need(all(row[key] == initial[key] for key in keys), 'source/fixed storage changed during rebind')
                previous_same_leaf = gen - 2 if gen >= 2 else None
                if previous_same_leaf is not None:
                    old = self.banks[previous_same_leaf][layer]
                    need({k: v for k, v in row.items() if k != 'generation'} ==
                         {k: v for k, v in old.items() if k != 'generation'},
                         'repeated leaf has different payload/layout fingerprint')
                if not 8 <= layer < 32:
                    need(row['full_payload_fnv'] == initial['full_payload_fnv'] and
                         row['down_offset'] == initial['down_offset'], 'unmodified original layer changed')
            self.partial.append(row)
            return {'kind': 'bank', 'at': at, **row}
        if prefix == PREFIX + 'BANKS_COMPLETE ':
            row = fields(line, prefix, ('policy', 'generation', 'leaf', 'owners', 'layers', 'experts',
                'packed_experts', 'storage_extra_bytes', 'active_extra_bytes', 'verified_bytes', 'full_byte_readback'))
            for key in set(row) - {'policy', 'leaf'}:
                row[key] = integer(row[key])
            gen = len(self.complete)
            leaf = PHASE if gen % 2 == 0 else ORIGINAL
            expected = {'policy': POLICY, 'generation': gen, 'leaf': leaf, 'owners': 4, 'layers': 40,
                'experts': 10240, 'packed_experts': 6144 if leaf == PHASE else 0,
                'storage_extra_bytes': EXTRA, 'active_extra_bytes': EXTRA if leaf == PHASE else 0,
                'verified_bytes': TOTAL[leaf], 'full_byte_readback': 1}
            need(len(self.partial) == 40 and row == expected, 'incomplete/incorrect bank footer')
            need(sum(x['verified_bytes'] for x in self.partial) == row['verified_bytes'] and
                 sum(256 * (x['slot_payload_bytes'] - x['source_bytes']) for x in self.partial) == EXTRA and
                 sum(256 * (x['active_payload_bytes'] - x['source_bytes']) for x in self.partial) == row['active_extra_bytes'],
                 'per-layer bytes do not recompute whole-bank footer')
            self.banks.append(self.partial)
            self.partial = []
            self.complete.append({'at': at, **row})
            return {'kind': 'complete', 'at': at, **row}
        if prefix == PREFIX + 'TRANSITION ':
            row = fields(line, prefix, ('policy', 'generation', 'from', 'to', 'owners', 'experts',
                'graphs', 'cache', 'checkpoints', 'parked', 'ms', 'request_prefill_accounted'))
            for key in ('generation', 'owners', 'experts', 'checkpoints', 'parked', 'request_prefill_accounted'):
                row[key] = integer(row[key])
            row['ms'] = float(row['ms'])
            gen = row['generation']
            need(not self.partial and gen == len(self.complete) - 1 == len(self.transitions) + 1,
                 'transition before complete rebind or repeated generation')
            need(row['policy'] == POLICY and row['from'] == self.complete[gen - 1]['leaf'] and
                 row['to'] == self.complete[gen]['leaf'] and row['from'] != row['to'] and
                 (row['owners'], row['experts'], row['graphs'], row['cache'], row['request_prefill_accounted']) ==
                 (4, 10240, 'recaptured', 'flushed', 1) and math.isfinite(row['ms']) and row['ms'] > 0,
                 'transition contract differs')
            self.transitions.append({'at': at, **row})
            return {'kind': 'transition', 'at': at, **row}
        if prefix == PREFIX + 'REQUEST ':
            row = fields(line, prefix, ('policy', 'generation', 'leaf', 'images', 'compatible_prefix'))
            for key in ('generation', 'images', 'compatible_prefix'):
                row[key] = integer(row[key])
            need(not self.partial and bool(self.complete), 'request before complete bank')
            gen = row['generation']
            need(gen == len(self.complete) - 1 == len(self.transitions) and
                 row['policy'] == POLICY and row['leaf'] == self.complete[gen]['leaf'] and
                 row['images'] in (0, 1) and row['compatible_prefix'] in (0, 1), 'request generation/identity differs')
            need(not row['images'] or row['leaf'] == ORIGINAL, 'image request used phase arithmetic')
            need(row['images'] or row['compatible_prefix'] or row['leaf'] == PHASE,
                 'cold image-free request stayed on original leaf')
            self.requests.append({'at': at, **row})
            return {'kind': 'request', 'at': at, **row}
        raise RuntimeError('Modality witness: unknown record ' + prefix)

    def result(self):
        need(self.profile is not None and not self.partial and bool(self.complete) and
             len(self.transitions) == len(self.complete) - 1, 'unfinished bank transition')
        return {'policy': POLICY, 'profile': self.profile, 'banks': self.banks,
                'complete': self.complete, 'transitions': self.transitions, 'requests': self.requests}
