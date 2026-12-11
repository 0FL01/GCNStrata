#!/usr/bin/env python3
"""Opt-in full canonical GDN observer layered around the native PP4 reader.

This collector never replaces the existing token/STOP/owner-state parser. Its
feed method sees the same complete native lines before that parser, and finish
binds all 30 full recurrent+conv fingerprints to the completed request. No raw
MTP or spare-cell equality is implied.
"""
import re
import native_protocol as q

OWNER = 'strata serve: STATE_HASH_OWNER '
STATE = 'strata serve: STATE_HASH '
LAYER = 'strata serve: STATE_HASH_GDN_LAYER '
COMPLETE = 'strata serve: STATE_HASH_GDN_COMPLETE '
FIELDS = ('version', 'owner', 'device', 'layers', 'layer', 'ordinal', 'L',
          'recurrent_bytes', 'conv_bytes', 'bytes', 'hash')
PROTOCOL = 'qwen4.full-canonical-gdn-state.v1'


def need(condition, reason):
    if not condition:
        raise RuntimeError('Full GDN observer: ' + reason)


def fields(line, prefix, keys):
    pairs = []
    for token in line[len(prefix):].split():
        match = re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*)=([^\s=]+)', token)
        need(match is not None, 'malformed field')
        pairs.append(match.groups())
    need(len(pairs) == len(keys) and {x[0] for x in pairs} == set(keys),
         'missing, extra or duplicate field')
    return dict(pairs)


def inventory():
    rows = []
    for owner in range(4):
        for layer in range(owner * 10, (owner + 1) * 10):
            if layer % 4 == 3:
                continue
            rows.append({'version': '1', 'owner': str(owner), 'device': str(owner),
                'layers': f'{owner * 10}:{(owner + 1) * 10}', 'layer': str(layer),
                'ordinal': str(layer - layer // 4), 'recurrent_bytes': '2097152',
                'conv_bytes': '98304', 'bytes': '2195456'})
    return rows


class Observer:
    def __init__(self):
        self.layers, self.complete = [], None
        self.owner, self.paired, self.next_owner = None, False, 0
        self.summary = False

    def feed(self, raw):
        line = raw.rstrip('\r\n')
        if line.startswith('strata serve: prompt '):
            self.summary = True
        if 'STATE_HASH' not in line:
            return
        need(not self.summary and self.complete is None,
             'state record after summary or completion')
        if line.startswith(OWNER):
            need(self.next_owner < 4 and (self.owner is None or self.paired),
                 'extra or unpaired owner')
            wanted_count = sum(int(x['owner']) < self.next_owner for x in inventory())
            need(len(self.layers) == wanted_count, 'owner advanced before all its layers')
            match = re.search(r'(?:^| )owner=([0-3])(?: |$)', line[len(OWNER):])
            need(match is not None and int(match.group(1)) == self.next_owner,
                 'owner ordering differs')
            self.owner, self.paired = str(self.next_owner), False
            self.next_owner += 1
        elif line.startswith(STATE):
            need(self.owner is not None and not self.paired, 'unpaired state frame')
            self.paired = True
        elif line.startswith(LAYER):
            need(self.owner is not None and self.paired, 'layer before paired state')
            row = fields(line, LAYER, FIELDS)
            need(row['owner'] == self.owner, 'layer belongs to another owner')
            need(len(self.layers) < 30, 'extra layer')
            self.layers.append(row)
        elif line.startswith(COMPLETE):
            need(self.next_owner == 4 and self.paired and len(self.layers) == 30,
                 'premature completion')
            self.complete = fields(line, COMPLETE, ('version', 'owners', 'rows', 'L'))
        else:
            raise RuntimeError('Full GDN observer: unknown state record')

    def finish(self, row):
        prefill_cancel = row['finish'] == 'cancel' and row['read_n'] < row['n'] - row['reused']
        if prefill_cancel:
            need(self.next_owner == 0 and not self.layers and self.complete is None,
                 'prefill STOP reported a completed state')
        else:
            wanted = inventory()
            length = str(row['n'] - 1 + row['generated'])
            need(len(self.layers) == len(wanted), 'exactly 30 layers required')
            for actual, expected in zip(self.layers, wanted):
                need({k: actual[k] for k in expected} == expected,
                     'global layer, ordinal, owner or byte extent differs')
                need(actual['L'] == length, 'committed frontier differs')
                need(re.fullmatch(r'[0-9a-f]{16}', actual['hash']) is not None,
                     'fingerprint must contain all 64 bits')
            need(self.complete == {'version': '1', 'owners': '4', 'rows': '30', 'L': length},
                 'completion marker missing or frontier differs')
        row['full_gdn_state'] = {'protocol': PROTOCOL, 'split': '10,20,30',
                                 'layers': self.layers, 'complete': self.complete}
        return row


def compare(a, b):
    """Called only when the token/state protocol established an equal frontier."""
    present = ['full_gdn_state' in row for row in (a, b)]
    if not any(present):
        return False
    need(all(present), 'comparison arm omitted its declared observer')
    need(a['full_gdn_state'] == b['full_gdn_state'], 'full canonical state differs')
    return bool(a['full_gdn_state']['layers'])


class FullGdnNative(q.Native):
    """Explicit observer adapter; q.Native and q.receive remain unchanged."""
    def request(self, ids, cap, ckpt, pipe, case, state_mode, timeout=240, stop=None):
        q.need(state_mode, 'Full GDN observer requires state mode')
        started = q.time.monotonic_ns()
        self.send(q.native_request_line(ids, cap, ckpt, pipe))
        until = q.time.monotonic() + timeout
        observer = Observer()
        def take():
            item = self.take(until)
            observer.feed(item[1])
            return item
        return observer.finish(q.receive(take, self.send, ids, cap, case, state_mode, stop, started))
