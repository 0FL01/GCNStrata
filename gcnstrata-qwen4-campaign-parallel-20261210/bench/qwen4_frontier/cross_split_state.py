#!/usr/bin/env python3
"""Strict PP4 state protocol/comparison for the two declared Qwen4 partitions.

No device access. QSA identity is the unchanged ordered per-owner ordinal set;
there is no claim that the existing runtime emits individual QSA-layer hashes.
"""
import hashlib
import math
import re
import struct
import time

OLD_SPLIT = '10,20,30'
NEW_SPLIT = '10,20,31'
SPLITS = (OLD_SPLIT, NEW_SPLIT)
SEED = f'{1469598103934665603:016x}'
OWNER = ('owner', 'device', 'layers', 'qsa', 'gdn_rows')
COMMITTED = ('L', 'gdn', 'ple', 'tail', 'pooled', 'kv', 'dead', 'ple_prev')
RAW_OWNER = ('block_pos', 'residual')
RAW_STATE = ('mtp', 'stale', 'pooled_full')
LOGICAL_NON_GDN = tuple(k for k in COMMITTED if k != 'gdn')
COUNTERS = ('tokens', 'generated', 'finish', 'prompt', 'reused', 'read_n', 'accept', 'offered',
            'hits', 'lookups', 'ram_blobs', 'file_blobs', 'file_mb', 'offloaded', 'tail')
SUMMARY_RE = re.compile(r'^strata serve: prompt \d+ tokens = ')
SUMMARY_COUNTS_RE = re.compile(r'^strata serve: prompt ([0-9]+) tokens = ([0-9]+) reused \+ '
                               r'([0-9]+)(?: of ([0-9]+))? read in ')
OWNER_PREFIX = 'strata serve: STATE_HASH_OWNER '
STATE_PREFIX = 'strata serve: STATE_HASH '
LAYER_PREFIX = 'strata serve: STATE_HASH_GDN_LAYER '
COMPLETE_PREFIX = 'strata serve: STATE_HASH_GDN_COMPLETE '
HEX = re.compile(r'[0-9a-f]{16}')
UINT = re.compile(r'0|[1-9][0-9]*')
GDN_FIELDS = ('version', 'owner', 'device', 'layers', 'layer', 'ordinal', 'L',
              'recurrent_bytes', 'conv_bytes', 'bytes', 'hash')


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def ids_sha(ids):
    need(isinstance(ids, list) and all(type(x) is int and 0 <= x < 2**31 for x in ids), 'invalid token IDs')
    return hashlib.sha256(struct.pack('<%di' % len(ids), *ids)).hexdigest()


def owner_map(split):
    need(split in SPLITS, 'unsupported declared split; moving QSA ownership needs another witness contract')
    bounds = (0, *map(int, split.split(',')), 40)
    return [{'owner': str(i), 'device': str(i), 'layers': f'{lo}:{hi}',
             'qsa': str(hi // 4 - lo // 4), 'gdn_rows': str(hi - lo - (hi // 4 - lo // 4))}
            for i, (lo, hi) in enumerate(zip(bounds, bounds[1:]))]


def qsa_sets(split):
    return [[l for l in range(*map(int, x['layers'].split(':'))) if l % 4 == 3]
            for x in owner_map(split)]


def gdn_records(split):
    result = []
    for owner in owner_map(split):
        for layer in range(*map(int, owner['layers'].split(':'))):
            if layer % 4 != 3:
                result.append({'version': '1', **{k: owner[k] for k in ('owner', 'device', 'layers')},
                    'layer': str(layer), 'ordinal': str(layer - layer // 4),
                    'recurrent_bytes': '2097152', 'conv_bytes': '98304', 'bytes': '2195456'})
    need(len(result) == 30, 'canonical GDN inventory')
    return result


def fields(line, prefix, keys):
    need(line.startswith(prefix), 'record prefix mismatch')
    pairs = []
    for token in line[len(prefix):].split():
        match = re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*)=([^\s=]+)', token)
        need(match is not None, 'malformed state field')
        pairs.append(match.groups())
    need(len(pairs) == len(keys) and {p[0] for p in pairs} == set(keys),
         'missing, extra or duplicate state field')
    return dict(pairs)


def validate_state(row, split, canonical):
    expected = owner_map(split)
    need(type(canonical) is bool, 'canonical must be an explicit boolean')
    need(row['declared_split'] == split and row['canonical_enabled'] is canonical, 'declared state scope differs')
    need(type(row['n']) is int and row['n'] >= 2 and type(row['cap']) is int and row['cap'] > 0 and
         type(row['generated']) is int and row['generated'] == len(row['tokens']) <= row['cap'], 'invalid row token accounting')
    need(re.fullmatch(r'[0-9a-f]{64}', row['input_sha256']) is not None and
         row['output_sha256'] == ids_sha(row['tokens']), 'row token digest binding differs')
    need(type(row['reused']) is int and 0 <= row['reused'] <= row['n'] and type(row['read_n']) is int and
         0 <= row['read_n'] <= row['n'] - row['reused'] and row['prompt'] == row['n'], 'invalid read/reuse frontier')
    need(row['finish'] in ('length', 'stop', 'cancel'), 'invalid final state finish')
    need(row['finish'] == 'cancel' or row['read_n'] == row['n'] - row['reused'], 'incomplete non-cancel state')
    prefill_stop = row['finish'] == 'cancel' and row['read_n'] < row['n'] - row['reused']
    if prefill_stop:
        need(not row['states'] and not row['gdn_layers'] and row['gdn_complete'] is None,
             'prefill STOP must not claim a completed state')
        return
    need(len(row['states']) == 4, 'exactly four owner/state frames required')
    length = str(row['n'] - 1 + row['generated'])
    for frame, wanted in zip(row['states'], expected):
        owner, state = frame['owner'], frame['state']
        need(set(owner) == set(OWNER + RAW_OWNER), 'owner frame fields differ')
        need(set(state) == set(COMMITTED + RAW_STATE), 'state frame fields differ')
        need({k: owner[k] for k in OWNER} == wanted, 'actual owner map differs from declared split')
        need(state['L'] == length, 'committed frontier differs from token accounting')
        for key in RAW_OWNER:
            need(HEX.fullmatch(owner[key]) is not None, 'invalid owner hash width')
        for key in COMMITTED + RAW_STATE:
            if key not in ('L', 'ple_prev'):
                need(HEX.fullmatch(state[key]) is not None, 'invalid state hash width: ' + key)
        need(re.fullmatch(r'(?:-1|0|[1-9][0-9]*),(?:-1|0|[1-9][0-9]*)', state['ple_prev']) is not None,
             'invalid PLE token history')
    need(all(frame['state']['mtp'] == SEED for frame in row['states'][:3]) and
         row['states'][3]['state']['mtp'] != SEED, 'raw MTP token-prefix hash must belong to physical owner3')
    if canonical:
        wanted = gdn_records(split)
        need(len(row['gdn_layers']) == len(wanted), 'exactly 30 canonical GDN rows required')
        for actual, logical in zip(row['gdn_layers'], wanted):
            need(set(actual) == set(GDN_FIELDS), 'canonical row fields differ')
            need({k: actual[k] for k in logical} == logical and actual['L'] == length,
                 'canonical global layer/ordinal/owner/frontier/byte binding differs')
            need(HEX.fullmatch(actual['hash']) is not None, 'canonical GDN hash is not full64')
        need(row['gdn_complete'] == {'version': '1', 'owners': '4', 'rows': '30', 'L': length},
             'canonical completion marker missing or mismatched')
    else:
        need(not row['gdn_layers'] and row['gdn_complete'] is None,
             'canonical observer appeared in an explicit legacy arm')


def receive(take, send, ids, cap, case, split, canonical, stop=None, started=None):
    """A separate declared-map protocol, never a monkeypatch of qualify.py's map."""
    owner_map(split)
    need(type(canonical) is bool and type(cap) is int and cap > 0, 'invalid request contract')
    need(stop in (None, 'decode', 'prefill'), 'invalid STOP phase')
    started = started or time.monotonic_ns()
    row = {'case': case, 'n': len(ids), 'cap': cap, 'input_sha256': ids_sha(ids), 'tokens': [],
           'states': [], 'gdn_layers': [], 'gdn_complete': None, 'progress': [], 'events': [], 'stop': None,
           'declared_split': split, 'canonical_enabled': canonical}
    pending = first = done_at = None
    while True:
        at, raw = take()
        line = raw.rstrip('\r\n')
        need(not line.startswith(('ERR', 'FATAL', 'SERR')), case + ': native error: ' + line)
        if 'STATE_HASH' in line:
            need('stderr_summary' not in row, 'state record arrived after its stderr summary')
            need(row['gdn_complete'] is None, 'state record after canonical completion')
            if line.startswith(OWNER_PREFIX):
                need(pending is None and len(row['states']) < 4, 'duplicate/unpaired owner')
                if canonical:
                    count = sum(int(o['gdn_rows']) for o in owner_map(split)[:len(row['states'])])
                    need(len(row['gdn_layers']) == count, 'owner advanced before its canonical rows')
                pending = fields(line, OWNER_PREFIX, OWNER + RAW_OWNER)
            elif line.startswith(STATE_PREFIX):
                need(pending is not None, 'state without its owner')
                row['states'].append({'owner': pending, 'state': fields(line, STATE_PREFIX, COMMITTED + RAW_STATE)})
                pending = None
            elif line.startswith(LAYER_PREFIX):
                need(canonical and pending is None and row['states'], 'unexpected canonical layer record')
                layer = fields(line, LAYER_PREFIX, GDN_FIELDS)
                need(layer['owner'] == row['states'][-1]['owner']['owner'], 'canonical row attached to another owner')
                need(len(row['gdn_layers']) < 30, 'extra canonical GDN row')
                row['gdn_layers'].append(layer)
            elif line.startswith(COMPLETE_PREFIX):
                need(canonical and pending is None and len(row['states']) == 4 and len(row['gdn_layers']) == 30,
                     'premature canonical completion')
                row['gdn_complete'] = fields(line, COMPLETE_PREFIX, ('version', 'owners', 'rows', 'L'))
            else:
                raise RuntimeError('malformed/unsupported state diagnostic record')
        elif line.startswith('T '):
            need(done_at is None and re.fullmatch(r'T (0|[1-9][0-9]*)', line) is not None, 'invalid token framing')
            row['tokens'].append(int(line.split()[1])); first = first or at
            if stop == 'decode' and row['stop'] is None and len(row['tokens']) >= 8:
                send('STOP'); row['stop'] = {'trigger': 'decode', 'tokens_received': len(row['tokens'])}
        elif line.startswith('PP '):
            values = line.split()
            need(len(values) >= 2 and UINT.fullmatch(values[1]) is not None, 'invalid prefill progress')
            row['progress'].append(values[1:])
            if stop == 'prefill' and row['stop'] is None and 0 < int(values[1]) < len(ids):
                send('STOP'); row['stop'] = {'trigger': 'prefill', 'position': int(values[1])}
        elif line.startswith('RESUME '):
            need('resume' not in row and re.fullmatch(r'RESUME (0|[1-9][0-9]*)', line) is not None, 'invalid RESUME')
            row['resume'] = int(line.split()[1])
        elif line.startswith('DONE '):
            need(done_at is None, 'duplicate DONE')
            values = line.split()
            need(len(values) == 18, 'unexpected DONE contract; lookup-chain is outside this scope')
            for i in (1, 2, 6, 7, 8, 9, 10, 11, 12, 14, 15):
                need(UINT.fullmatch(values[i]) is not None, 'invalid DONE integer')
            row.update(generated=int(values[1]), prompt=int(values[2]), pp_ms=float(values[3]), tg_ms=float(values[4]),
                       finish=values[5], accept=int(values[6]), offered=int(values[7]), reused=int(values[8]),
                       hits=int(values[9]), lookups=int(values[10]), ram_blobs=int(values[11]), file_blobs=int(values[12]),
                       file_mb=float(values[13]), read_n=int(values[14]), offloaded=int(values[15]), done=line,
                       tail=fields(' '.join(values[16:]), '', ('chunk', 'experts_streamed')))
            need(all(math.isfinite(row[k]) and row[k] >= 0 for k in ('pp_ms', 'tg_ms', 'file_mb')), 'nonfinite DONE metric')
            need(all(UINT.fullmatch(row['tail'][k]) is not None for k in row['tail']), 'invalid DONE tail')
            done_at = at
        elif SUMMARY_RE.match(line):
            need('stderr_summary' not in row and pending is None, 'duplicate summary or missing paired state')
            row['stderr_summary'] = line
        if any(text in line for text in ('conversation cache:', 'PP4_SNAPSHOT_VERIFY ', 'SNAPSHOT_VERIFY ')):
            row['events'].append(line)
        if done_at is not None and 'stderr_summary' in row:
            row['drain_ms'] = (at - started) / 1e6
            break
    need(pending is None, 'unpaired owner at completion')
    need(row['generated'] == len(row['tokens']) <= cap and row['prompt'] == len(ids), 'native token accounting')
    need(row['finish'] in ('length', 'stop', 'cancel'), 'nonfinite or unknown finish')
    need(0 <= row['reused'] <= len(ids) and row.get('resume', row['reused']) == row['reused'], 'RESUME/reuse mismatch')
    counts = SUMMARY_COUNTS_RE.match(row['stderr_summary'])
    # The serving summary adds "read of planned" only for an interrupted
    # prompt read. Decode STOP has finish=cancel with a completed prompt read.
    incomplete_read = row['read_n'] < row['n'] - row['reused']
    need(counts is not None and tuple(map(int, counts.groups()[:3])) == (row['n'], row['reused'], row['read_n']) and
         counts[4] == (str(row['n'] - row['reused']) if row['finish'] == 'cancel' and incomplete_read else None),
         'stderr summary is not bound to this request frontier')
    need(0 <= row['accept'] <= row['offered'], 'MTP counter range')
    need(row['hits'] == row['lookups'], 'full-resident decode cache missed')
    need(all(row[k] == 0 for k in ('ram_blobs', 'file_blobs', 'file_mb', 'offloaded')) and
         row['tail']['experts_streamed'] == '0', 'expert residency/zero-offload invariant lost')
    need(int(row['tail']['chunk']) <= 4096, 'prefill cap changed')
    if stop:
        need(row['stop'] is not None and row['finish'] == 'cancel', 'STOP did not cancel')
        if stop == 'prefill':
            need(row['generated'] == 0 and 0 < row['read_n'] < len(ids) - row['reused'], 'STOP missed prefill')
        else:
            need(8 <= row['generated'] < cap and row['read_n'] == len(ids) - row['reused'], 'STOP missed decode')
    else:
        need(row['finish'] != 'cancel' and row['read_n'] == len(ids) - row['reused'], 'incomplete/unsolicited cancellation')
    row.update(output_sha256=ids_sha(row['tokens']), wall_ms=(done_at - started) / 1e6,
               first_ms=(first - started) / 1e6 if first else None)
    validate_state(row, split, canonical)
    return row


def raw_differences(a, b):
    differences = []
    for x, y in zip(a['states'], b['states']):
        for scope, keys in (('owner', RAW_OWNER), ('state', ('stale', 'pooled_full'))):
            for key in keys:
                if x[scope][key] != y[scope][key]:
                    differences.append({'owner': x['owner']['owner'], 'field': key,
                                        'reference': x[scope][key], 'candidate': y[scope][key]})
    return differences


def _compare(a, b, require_canonical=False, *, mtp_observation=None):
    """Internal comparison; only the two history-bound wrappers admit observations."""
    need(mtp_observation in (None, 'different_reset_history', 'unproven_after_stop'),
         'invalid internal MTP observation scope')
    need(a['case'] == b['case'] and a['n'] == b['n'] and a['cap'] == b['cap'] and
         a['input_sha256'] == b['input_sha256'], 'matched request identity differs')
    for row in (a, b):
        validate_state(row, row['declared_split'], row['canonical_enabled'])
    split_changed = a['declared_split'] != b['declared_split']
    need(qsa_sets(a['declared_split']) == qsa_sets(b['declared_split']), 'QSA logical coverage moved')
    if a['finish'] == 'cancel' or b['finish'] == 'cancel':
        need(a['finish'] == b['finish'] == 'cancel', 'cancellation differs')
        common = min(len(a['tokens']), len(b['tokens']))
        need(a['tokens'][:common] == b['tokens'][:common], 'STOP common token prefix differs')
        same = all(a[k] == b[k] for k in ('generated', 'read_n', 'reused'))
        if not same or not a['states'] or not b['states']:
            return {'case': a['case'], 'equal_frontier': same, 'common_output_tokens': common,
                    'logical_state_compared': False, 'raw_mtp_compared': False,
                    'raw_mtp_scope': 'unproven_stop_frontier',
                    'reason': 'asynchronous STOP frontier or prefill STOP without state; reset gates remain required'}
    for key in COUNTERS:
        need(a[key] == b[key], a['case'] + ': deterministic mismatch in ' + key)
    for owner, (x, y) in enumerate(zip(a['states'], b['states'])):
        keys = LOGICAL_NON_GDN if split_changed else COMMITTED
        need(all(x['state'][k] == y['state'][k] for k in keys), 'committed logical owner state differs')
        if not split_changed or owner in (0, 1):
            need(x['state']['gdn'] == y['state']['gdn'], 'unchanged GDN owner aggregate differs')
        if mtp_observation is None:
            need(x['state']['mtp'] == y['state']['mtp'], 'raw MTP KV hash differs at matched request history')
    canonical = split_changed or require_canonical or (a['canonical_enabled'] and b['canonical_enabled'])
    if canonical:
        need(a['canonical_enabled'] and b['canonical_enabled'], 'comparison requires canonical witnesses on both sides')
        logical = lambda row: [{k: x[k] for k in ('layer', 'ordinal', 'L', 'recurrent_bytes', 'conv_bytes', 'bytes', 'hash')}
                               for x in row['gdn_layers']]
        need(logical(a) == logical(b), 'canonical GDN logical state differs')
    result = {'case': a['case'], 'equal_frontier': True, 'logical_state_compared': True,
              'canonical_gdn_compared': canonical, 'raw_mtp_compared': mtp_observation is None,
              'raw_mtp_scope': mtp_observation or 'matched_request_history',
              'qsa_scope': 'same ordered global QSA ordinal sets per owner',
              'raw_observation_differences': raw_differences(a, b)}
    if mtp_observation is not None:
        result['raw_mtp_observations'] = [
            {'owner': x['owner']['owner'], 'reference': x['state']['mtp'],
             'candidate': y['state']['mtp'], 'equal': x['state']['mtp'] == y['state']['mtp']}
            for x, y in zip(a['states'], b['states'])]
    return result


def compare(a, b, require_canonical=False):
    """Strict raw-MTP comparison: caller supplies the same ordered request history."""
    return _compare(a, b, require_canonical)


def compare_reset_recovery(control, recovered):
    """Only the workload's four self reset/follow checks have different histories.

    Cold target reset does not clear the separate MTP cache. Its final target
    commit can exceed the final MTP writer; keep raw hashes as observations.
    All counters, output and committed GDN/QSA/PLE comparisons remain exact.
    """
    family = control['case'].split('/')[0]
    need(family in ('reset', 'follow') and control['case'] == family + '/control' and
         recovered['case'] in (family + '/after-decode', family + '/after-prefill'),
         'only declared reset/follow recovery pairs have different-history scope')
    need(control['declared_split'] == recovered['declared_split'] and
         control['canonical_enabled'] is recovered['canonical_enabled'] and
         control['finish'] != 'cancel' and recovered['finish'] != 'cancel' and
         control['reused'] == recovered['reused'] == 0,
         'reset recovery requires one arm and completed cold requests')
    result = _compare(control, {**recovered, 'case': control['case']},
                      mtp_observation='different_reset_history')
    result.update(case=recovered['case'], control_case=control['case'],
                  comparison='reset_recovery')
    return result


STOP_CASES = ('stop/decode', 'stop/prefill')
AFTER_STOP_CASES = ('reset/after-decode', 'follow/after-decode',
                    'reset/after-prefill', 'follow/after-prefill')


def compare_histories(reference, candidate, require_canonical=False):
    """Derive raw-MTP scope from complete fresh-process request sequences.

    There is no skip flag or caller-supplied history status. A differing STOP
    frontier, or a prefill STOP without a completed state witness, makes later
    raw history unproven. Cold target resets cannot re-establish it. Only the
    fixed workload's recovery cases may then report MTP observations.
    """
    cases = [row['case'] for row in reference]
    need(cases and len(set(cases)) == len(cases) and
         cases == [row['case'] for row in candidate], 'ordered unique request histories differ')
    results, unproven_at = [], None
    for a, b in zip(reference, candidate):
        case = a['case']
        cancelled = a['finish'] == 'cancel' or b['finish'] == 'cancel'
        if cancelled:
            need(case in STOP_CASES and a['finish'] == b['finish'] == 'cancel',
                 'unexpected cancellation in matched request history')
        else:
            need(case not in STOP_CASES, 'declared STOP did not cancel')
        if unproven_at is not None:
            need(case in STOP_CASES + AFTER_STOP_CASES,
                 'unproven STOP history escaped its declared recovery suffix')
        result = _compare(a, b, require_canonical,
                          mtp_observation='unproven_after_stop' if unproven_at else None)
        if cancelled and not result['logical_state_compared'] and unproven_at is None:
            unproven_at = {'case': case, 'reason': result['reason'],
                           'reference_frontier': {k: a[k] for k in ('generated', 'read_n', 'reused')},
                           'candidate_frontier': {k: b[k] for k in ('generated', 'read_n', 'reused')}}
        result['raw_history'] = 'unproven_after_stop' if unproven_at else 'matched'
        if unproven_at:
            result['raw_history_unproven_at'] = dict(unproven_at)
        results.append(result)
    return results


def snapshot_readbacks(row, split):
    """Keep every existing restore readback gate, with the declared exact map."""
    expected = {o['layers'] for o in owner_map(split)}
    observations = []
    for line in row['events']:
        if 'PP4_SNAPSHOT_VERIFY ' in line:
            fields_ = fields(line, 'strata serve: PP4_SNAPSHOT_VERIFY ', ('layers', 'tokens', 'readback', 'draft'))
            draft_owner = owner_map(split)[3]['layers']
            need(fields_['layers'] in expected and fields_['readback'] == 'ok' and
                 fields_['draft'] == ('1' if fields_['layers'] == draft_owner else '0') and
                 UINT.fullmatch(fields_['tokens']) is not None and int(fields_['tokens']) == row['reused'],
                 'invalid PP4 snapshot readback binding')
            observations.append(fields_)
    need(len(observations) == 4 and {r['layers'] for r in observations} == expected,
         'all four distinct snapshot owner readbacks required')
    drafts = [fields(line, 'strata serve: SNAPSHOT_VERIFY ', ('draft', 'cells', 'mode', 'source', 'resident'))
              for line in row['events'] if ' SNAPSHOT_VERIFY ' in line]
    need(len(drafts) == 1, 'exactly one MTP snapshot readback required')
    draft = drafts[0]
    need(HEX.fullmatch(draft['draft']) is not None and draft['source'] == 'ram' and draft['mode'] in ('0', '1', '2') and
         UINT.fullmatch(draft['cells']) is not None and int(draft['cells']) == (row['reused'] + 3) // 4 * 4 and
         UINT.fullmatch(draft['resident']) is not None and int(draft['resident']) > 0,
         'MTP snapshot readback binding differs')
    return {'owners': observations, 'draft': draft}
