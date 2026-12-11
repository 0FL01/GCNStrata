#!/usr/bin/env python3
"""Strict full-bank and immutable-host-image witness for the new rebind dataflow.

The original numerical policy and bank parser remain unchanged. This module
requires the additional host ownership, strict RAM admission and joined-owner
evidence; it cannot admit the earlier repacking runtime by omitting those rows.
This reader validates the ordered log, not the emitting source/ELF or request
wall clocks: qualification drivers must bind those independently.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import modality_bank_witness as B

POLICY, CONTROL, PHASE, ORIGINAL = B.POLICY, B.CONTROL, B.PHASE, B.ORIGINAL
EXTRA, TOTAL, PREFIX = B.EXTRA, B.TOTAL, B.PREFIX
IMPLEMENTATION = 'qwen4-modality-immutable-host-images-parallel-owners-v1'
BASE_WITNESS_SHA256 = '9d7eb828265916a25a742c4782a11788f07717fe5cdfbea8d42b36c2a24e56f5'
ORIGINAL_BYTES = 20149436416
EXTRA_PHASE_BYTES = 14495514624
HOST_BYTES = ORIGINAL_BYTES + EXTRA_PHASE_BYTES
need, fields = B.need, B.fields
SETUP_SLACK_BYTES = 2 << 30


def integer(value):
    need(len(value) <= 20, 'unsigned 64-bit integer required')
    value = B.integer(value)
    need(value < 1 << 64, 'unsigned 64-bit integer required')
    return value


def positive_time(value):
    need(re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', value) is not None, 'finite positive host duration required')
    result = float(value)
    need(math.isfinite(result) and result > 0, 'finite positive host duration required')
    return result


class Witness(B.Witness):
    def __init__(self):
        super().__init__()
        base_sha = hashlib.sha256(Path(B.__file__).read_bytes()).hexdigest()
        need(base_sha == BASE_WITNESS_SHA256, 'frozen base witness SHA-256 differs')
        self.host_admission = None
        self.host_complete = None
        self.host_memory = []
        self.rebind_owners = {}
        self.pending_request = None

    def memory(self, row):
        need(row['rss_mib'] > 0 and row['peak_rss_mib'] >= row['rss_mib'],
             'missing or inconsistent actual process RSS/peak')
        previous = (self.host_memory[-1] if self.host_memory else self.host_complete)
        floor = previous['peak_rss_mib'] if previous else self.host_admission['baseline_peak_rss_mib']
        need(row['peak_rss_mib'] >= floor, 'process peak RSS regressed')
        need(row['bytes'] == HOST_BYTES and row['gpu_extra_bytes'] == 0,
             'immutable host inventory or added GPU allocation differs')

    def feed(self, raw, at=0):
        line = raw.rstrip('\r\n')
        if not line.startswith(PREFIX):
            return None
        prefix = line.partition(' ')[0] + ' '
        if prefix == PREFIX + 'PROFILE ':
            return super().feed(raw, at)
        need(self.profile is not None, 'host evidence before policy declaration')
        if prefix == PREFIX + 'HOST_IMAGES_ADMISSION ':
            row = fields(line, prefix, ('bytes', 'original_bytes', 'extra_phase_bytes',
                'available_bytes', 'floor_bytes', 'memory_source', 'limit_bytes',
                'charged_bytes', 'reclaimable_bytes', 'baseline_rss_mib',
                'baseline_peak_rss_mib', 'peak_reserve_mib', 'cgroup_strict', 'gpu_extra_bytes'))
            row = {k: v if k == 'memory_source' else integer(v) for k, v in row.items()}
            need(self.host_admission is None and not self.banks and not self.partial and not self.requests,
                 'duplicate or late immutable-image admission')
            need((row['bytes'], row['original_bytes'], row['extra_phase_bytes']) ==
                 (HOST_BYTES, ORIGINAL_BYTES, EXTRA_PHASE_BYTES), 'host payload/alias inventory differs')
            need(row['memory_source'] in ('meminfo', 'cgroup', 'flag') and
                 row['cgroup_strict'] == 1 and row['gpu_extra_bytes'] == 0,
                 'strict cgroup admission and zero extra VRAM required')
            need(row['baseline_rss_mib'] > 0 and row['baseline_peak_rss_mib'] >= row['baseline_rss_mib'] and
                 row['peak_reserve_mib'] == row['baseline_peak_rss_mib'] - row['baseline_rss_mib'],
                 'startup RSS/peak reserve differs')
            need(row['floor_bytes'] == SETUP_SLACK_BYTES + (row['peak_reserve_mib'] << 20) and
                 row['available_bytes'] >= row['floor_bytes'] + HOST_BYTES,
                 'immutable images exceed effective RAM after setup/peak reserve')
            need(row['limit_bytes'] > 0 and row['reclaimable_bytes'] <= row['charged_bytes'] and
                 row['available_bytes'] == max(0, row['limit_bytes'] -
                     (row['charged_bytes'] - row['reclaimable_bytes'])),
                 'effective available memory does not recompute from the selected limiting scope')
            need(row['memory_source'] != 'meminfo' or row['reclaimable_bytes'] == 0,
                 'MemAvailable already includes reclaimable memory')
            self.host_admission = {'at': at, **row}
            return {'kind': 'host_admission', **self.host_admission}
        if prefix == PREFIX + 'HOST_IMAGES_COMPLETE ':
            row = fields(line, prefix, ('owners', 'layers', 'experts', 'bytes', 'original_bytes',
                'extra_phase_bytes', 'readonly', 'fixed_slot_map', 'phase_full_readback',
                'original_source_equal', 'gpu_extra_bytes', 'rss_mib', 'peak_rss_mib',
                'swap_mib', 'startup_ms'))
            row = {k: positive_time(v) if k == 'startup_ms' else integer(v) for k, v in row.items()}
            need(self.host_admission is not None and self.host_complete is None and
                 len(self.complete) == 1 and not self.partial and not self.requests,
                 'host seal before full initial phase bank or duplicate/late seal')
            need((row['owners'], row['layers'], row['experts'], row['original_bytes'], row['extra_phase_bytes']) ==
                 (4, 40, 10240, ORIGINAL_BYTES, EXTRA_PHASE_BYTES), 'sealed image identity census differs')
            need(all(row[k] == 1 for k in ('readonly', 'fixed_slot_map', 'phase_full_readback', 'original_source_equal')),
                 'owned, read-only full-image provenance is incomplete')
            # Changed phase layers need a second FULL image, not just extra
            # bytes over original. The unchanged layers alias their original.
            bank = self.banks[0]
            need(row['original_bytes'] == sum(x['experts'] * x['source_bytes'] for x in bank) and
                 row['extra_phase_bytes'] == sum(x['verified_bytes'] for x in bank
                                                if x['active_payload_bytes'] != x['source_bytes']),
                 'host image bytes do not recompute from the initial bank')
            self.memory(row)
            self.host_complete = {'at': at, **row}
            return {'kind': 'host_complete', **self.host_complete}
        if prefix == PREFIX + 'REBIND_OWNER ':
            row = fields(line, prefix, ('generation', 'dev', 'leaf', 'experts', 'immutable_source',
                'cached_digest_proven_by_memcmp', 'full_byte_readback', 'host_ms'))
            row = {k: v if k == 'leaf' else positive_time(v) if k == 'host_ms' else integer(v)
                   for k, v in row.items()}
            gen = row['generation']
            need(self.host_complete is not None and gen == len(self.complete) > 0,
                 'joined-owner proof outside a fresh transition')
            owners = self.rebind_owners.get(gen, [])
            need(row['dev'] == len(owners) < 4 and len(self.partial) == (row['dev'] + 1) * 10 and
                 row['leaf'] == (PHASE if gen % 2 == 0 else ORIGINAL) and row['experts'] == 2560,
                 'owner proof not after its canonical ten complete bank rows')
            need(all(row[k] == 1 for k in ('immutable_source', 'cached_digest_proven_by_memcmp', 'full_byte_readback')),
                 'actual full memcmp cannot be replaced with a cached digest')
            owners.append({'at': at, **row})
            self.rebind_owners[gen] = owners
            return {'kind': 'rebind_owner', **owners[-1]}
        if prefix == PREFIX + 'HOST_IMAGES_MEMORY ':
            row = fields(line, prefix, ('generation', 'bytes', 'rss_mib', 'peak_rss_mib',
                'swap_mib', 'gpu_extra_bytes', 'owners_joined'))
            row = {k: integer(v) for k, v in row.items()}
            gen = row['generation']
            need(self.host_complete is not None and not self.partial and
                 gen == len(self.complete) - 1 == len(self.host_memory) + 1 == len(self.transitions) + 1 and
                 row['owners_joined'] == 4 and len(self.rebind_owners.get(gen, [])) == 4,
                 'memory/owner join witness must follow the complete new bank before transition publication')
            self.memory(row)
            self.host_memory.append({'at': at, **row})
            return {'kind': 'host_memory', **self.host_memory[-1]}
        if prefix == PREFIX + 'BANK ':
            need(self.host_admission is not None, 'GPU bank emitted before immutable-image RAM admission')
            if self.complete:
                need(self.host_complete is not None and len(self.complete) == len(self.transitions) + 1 and
                     self.pending_request is None, 'new rebind before prior host seal/transition/request')
                need(len(self.rebind_owners.get(len(self.complete), [])) == len(self.partial) // 10,
                     'next owner bank rows precede prior joined-owner proof')
        elif prefix == PREFIX + 'BANKS_COMPLETE ' and self.complete:
            need(len(self.rebind_owners.get(len(self.complete), [])) == 4,
                 'whole bank footer precedes four joined-owner proofs')
        elif prefix == PREFIX + 'TRANSITION ':
            need(self.host_complete is not None and len(self.host_memory) == len(self.transitions) + 1,
                 'transition lacks exact host-memory/join evidence')
        elif prefix == PREFIX + 'REQUEST ':
            need(self.host_complete is not None, 'request before immutable host image sealing')
        try:
            event = super().feed(raw, at)
        except ValueError as exc:
            # The frozen reader can emit ValueError for unparseable numbers.
            raise RuntimeError('Modality witness: malformed base record number') from exc
        if event and event['kind'] == 'transition':
            need(self.host_memory[-1]['generation'] == event['generation'] and
                 all(x['host_ms'] <= event['ms'] for x in self.rebind_owners[event['generation']]),
                 'transition duration omits an actual owner fill/readback')
            self.pending_request = event
        if event and event['kind'] == 'request' and self.pending_request is not None:
            transition = self.pending_request
            chosen = ORIGINAL if event['images'] else transition['from'] if event['compatible_prefix'] else PHASE
            need(chosen == transition['to'], 'transition disagrees with triggering image/prefix decision')
            self.pending_request = None
        return event

    def result(self):
        result = super().result()
        need(self.host_admission is not None and self.host_complete is not None and
             len(self.host_memory) == len(self.transitions) and
             self.pending_request is None and
             set(self.rebind_owners) == set(range(1, len(self.complete))),
             'missing immutable host image, joined-owner witness or triggering request')
        return {**result, 'implementation': IMPLEMENTATION,
                'host_images': {'admission': self.host_admission, 'complete': self.host_complete,
                                'memory': self.host_memory},
                'rebind_owners': self.rebind_owners}


def parse_lines(lines):
    """Parse one process's retained log; ordinals are ordering evidence, not clocks."""
    witness = Witness()
    for ordinal, raw in enumerate(lines, 1):
        witness.feed(raw, ordinal)
    return witness.result()


def parse(text):
    return parse_lines(text.splitlines())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', help="one process's complete native log, or '-' for stdin")
    args = parser.parse_args(argv)
    try:
        if args.log == '-':
            result = parse_lines(sys.stdin)
        else:
            with Path(args.log).open(encoding='utf-8') as log:
                result = parse_lines(log)
    except (OSError, UnicodeError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
