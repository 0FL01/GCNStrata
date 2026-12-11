#!/usr/bin/env python3
"""Compare a frozen gfx906 modality build pair without executing either ELF."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct
import sys


MAGIC = b'__CLANG_OFFLOAD_BUNDLE__'
LEGACY = b'QWEN4_MODALITY_PROFILE policy='
IMMUTABLE = (
    b'QWEN4_MODALITY_HOST_IMAGES_ADMISSION bytes=',
    b'QWEN4_MODALITY_HOST_IMAGES_COMPLETE owners=',
    b'QWEN4_MODALITY_REBIND_OWNER generation=',
    b'QWEN4_MODALITY_HOST_IMAGES_MEMORY generation=',
)
ELF_HEADER = struct.Struct('<16sHHIQQQIHHHHHH')
PHDR = struct.Struct('<IIQQQQQQ')
SHDR = struct.Struct('<IIQQQQIIQQ')
RELA = struct.Struct('<QQq')
WRAPPER = struct.Struct('<IIQQ')


class Invalid(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise Invalid(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def hex_id(value, size):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{%d}' % size, value) is not None


def unique_object(items):
    result = {}
    for key, value in items:
        need(key not in result, 'Duplicate JSON key: ' + key)
        result[key] = value
    return result


def file_key(name):
    need(isinstance(name, str) and not re.search(r'[\x00-\x1f\x7f\\]', name), 'Invalid file path')
    p = PurePosixPath(name)
    need(p.parts and not p.is_absolute() and '..' not in p.parts, 'Unsafe file path: ' + name)
    return p.as_posix()


def packet_file(root, name):
    key = file_key(name)
    path = (root / key).resolve(strict=True)
    need(path.is_relative_to(root) and path.is_file(), 'File escapes packet or is not regular: ' + key)
    return path


def parse_inventory(raw):
    """Accept sha256sum text or a plain JSON path -> digest table."""
    text = raw.decode('utf-8')
    if text.lstrip().startswith('{'):
        entries = json.loads(text, object_pairs_hook=unique_object).items()
    else:
        rows = [re.fullmatch(r'([0-9a-f]{64}) [ *](.+)', line) for line in text.splitlines()]
        need(all(rows), 'Invalid sha256sum inventory row')
        entries = ((row[2], row[1]) for row in rows)
    out = {}
    for name, value in entries:
        key = file_key(name)
        need(hex_id(value, 64) and key not in out, 'Invalid or duplicate inventory entry: ' + key)
        out[key] = value
    need(any(name.endswith('.o') for name in out), 'Missing object inventory')
    return out


def unpack(layout, data, pos, label):
    need(0 <= pos <= len(data) - layout.size, 'Truncated ' + label)
    return layout.unpack_from(data, pos)


def region(data, start, size, label):
    need(0 <= start <= len(data) and 0 <= size <= len(data) - start, 'Out-of-file ' + label)
    return data[start:start + size]


def c_string(data, offset, label):
    need(0 <= offset < len(data), 'Out-of-table ' + label)
    end = data.find(b'\0', offset)
    need(end >= 0, 'Unterminated ' + label)
    return data[offset:end].decode('ascii')


@dataclass(frozen=True)
class Section:
    kind: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    entsize: int


def header(raw, machine):
    fields = unpack(ELF_HEADER, raw, 0, 'ELF header')
    ident, kind, actual, version, *_ = fields
    need(ident[:7] == b'\x7fELF\x02\x01\x01' and actual == machine and version == 1 and
         kind in (2, 3) and fields[8] == ELF_HEADER.size, 'Not the supported little-endian ELF executable')
    return fields


def hip_bundles(fatbin):
    """Validate complete uncompressed clang bundle coverage, including padding."""
    start = 0
    offsets = []
    code = []
    u64 = struct.Struct('<Q')
    entry = struct.Struct('<QQQ')
    while start < len(fatbin):
        need(fatbin[start:start + len(MAGIC)] == MAGIC, 'Unsupported or missing clang HIP bundle')
        offsets.append(start)
        pos = start + len(MAGIC)
        count, = unpack(u64, fatbin, pos, 'HIP bundle count')
        need(1 <= count <= 64, 'Invalid HIP bundle entry count')
        pos += u64.size
        table = []
        targets = set()
        for _ in range(count):
            off, size, target_size = unpack(entry, fatbin, pos, 'HIP bundle entry')
            pos += entry.size
            need(1 <= target_size <= 256, 'Invalid HIP target length')
            target = region(fatbin, pos, target_size, 'HIP bundle target').decode('ascii')
            pos += target_size
            need(target not in targets, 'Duplicate HIP bundle target')
            targets.add(target)
            if target == 'host-x86_64-unknown-linux-gnu-' and size == 0:
                continue
            need(re.fullmatch(r'hip(?:v4)?-amdgcn-amd-amdhsa--gfx906(?::[a-z0-9_]+[+-])*', target),
                 'Unexpected HIP target: ' + target)
            table.append((start + off, size, target))
        need(table, 'HIP bundle does not carry a gfx906 code object')
        for off, size, target in sorted(table):
            need(off >= pos and not any(fatbin[pos:off]), 'Overlapping HIP entry or nonzero padding')
            payload = region(fatbin, off, size, 'HIP code object')
            fields = header(payload, 224)  # EM_AMDGPU
            need(fields[1] == 3 and fields[7] & 0xff == 0x2f, 'HIP payload is not gfx906 ET_DYN')
            code.append({'target': target, 'bytes': size, 'sha256': digest(payload)})
            pos = off + size
        following = fatbin.find(MAGIC, pos)
        end = len(fatbin) if following < 0 else following
        need(not any(fatbin[pos:end]), 'Unaccounted bytes outside HIP bundle payloads')
        start = end
    need(offsets, 'Empty HIP bundle section')
    return offsets, code


def elf_inventory(raw):
    _, kind, _, _, entry, phoff, shoff, _, _, phe, phn, she, shn, shstr = header(raw, 62)
    need(phe == PHDR.size and she == SHDR.size and phn > 0 and 0 < shstr < shn,
         'Unsupported ELF program/section table')
    region(raw, phoff, phn * phe, 'program headers')
    region(raw, shoff, shn * she, 'section headers')
    loads = []
    dynamic_segments = []
    for pos in range(phoff, phoff + phn * phe, phe):
        segment, flags, off, addr, _, size, mem, _ = PHDR.unpack_from(raw, pos)
        if segment == 1:  # PT_LOAD
            need(size <= mem, 'Invalid PT_LOAD sizes')
            region(raw, off, size, 'PT_LOAD')
            loads.append((flags, off, addr, size))
        elif segment == 2:  # PT_DYNAMIC
            dynamic_segments.append((off, addr, size))
    need(any(flags & 1 and addr <= entry < addr + size for flags, _, addr, size in loads),
         'ELF entry is not in an executable PT_LOAD')

    records = []
    for pos in range(shoff, shoff + shn * she, she):
        name, tag, flags, addr, off, size, link, _, _, entsize = SHDR.unpack_from(raw, pos)
        records.append((name, Section(tag, flags, addr, off, size, link, entsize)))

    def data(s):
        need(s.kind != 8, 'Required section cannot be NOBITS')
        return region(raw, s.offset, s.size, 'ELF section')

    names = data(records[shstr][1])
    sections = {}
    for name, sec in records:
        key = c_string(names, name, 'section name')
        need(key not in sections, 'Duplicate ELF section: ' + key)
        sections[key] = sec

    def allocated(name, write):
        sec = sections.get(name)
        need(sec is not None and sec.kind == 1 and sec.size > 0 and sec.flags & 7 == (3 if write else 2),
             'Missing, empty or incorrectly typed section: ' + name)
        need(any(not flags & 1 and bool(flags & 2) == write and
                 0 <= sec.offset - off == sec.addr - addr <= size - sec.size
                 for flags, off, addr, size in loads), 'Section is not mapped: ' + name)
        return sec

    fat = allocated('.hip_fatbin', False)
    wrappers = allocated('.hipFatBinSegment', True)
    rodata = data(allocated('.rodata', False))
    offsets, code = hip_bundles(data(fat))
    need(wrappers.size == len(offsets) * WRAPPER.size, 'HIP wrapper count does not match bundle count')
    addends = {}
    for sec in sections.values():
        if sec.kind != 4 or not sec.flags & 2:  # allocated SHT_RELA only
            continue
        need(sec.entsize == RELA.size and sec.size % RELA.size == 0, 'Invalid ELF RELA table')
        for addr, info, addend in RELA.iter_unpack(data(sec)):
            if wrappers.addr <= addr < wrappers.addr + wrappers.size:
                need(info == 8 and (addr - wrappers.addr) % WRAPPER.size == 8 and addr not in addends,
                     'Unexpected HIP registration relocation')
                addends[addr] = addend  # R_X86_64_RELATIVE, no symbol
    mapped = []
    for index, (magic, version, addr, reserved) in enumerate(WRAPPER.iter_unpack(data(wrappers))):
        need(magic == 0x48495046 and version == 1 and reserved == 0, 'Unrecognized HIP wrapper')
        reloc = addends.get(wrappers.addr + index * WRAPPER.size + 8)
        need(kind != 3 or reloc is not None, 'PIE HIP wrapper has no supported relocation')
        need(reloc is None or addr in (0, reloc), 'Conflicting HIP bundle pointer/relocation')
        mapped.append((addr if reloc is None else reloc) - fat.addr)
    need(Counter(mapped) == Counter(offsets), 'HIP wrappers do not reference every bundle exactly once')

    dyn = sections.get('.dynamic')
    need(dyn is not None and dyn.kind == 6 and 0 < dyn.link < len(records) and
         records[dyn.link][1].kind == 3 and dyn.entsize == 16 and dyn.size % 16 == 0,
         'Missing ELF dynamic linkage table')
    need(dynamic_segments == [(dyn.offset, dyn.addr, dyn.size)], 'ELF section and PT_DYNAMIC differ')
    strings = data(records[dyn.link][1])
    linkage = []
    for tag, val in struct.iter_unpack('<qQ', data(dyn)):
        if tag == 0:  # DT_NULL
            break
        if tag in (1, 15, 29):  # DT_NEEDED, DT_RPATH, DT_RUNPATH
            linkage.append((tag, c_string(strings, val, 'dynamic string')))
    else:
        raise Invalid('Unterminated dynamic table')
    need(any(tag == 1 and name.startswith('libamdhip64.so.') for tag, name in linkage),
         'Missing dynamically linked AMD HIP runtime')
    marker_count = sum(marker in rodata for marker in IMMUTABLE)
    legacy_marker = LEGACY in rodata
    need(not marker_count or (legacy_marker and marker_count == len(IMMUTABLE)),
         'Missing/partial modality implementation markers')
    marker_class = 'immutable-host-images' if marker_count else 'serial-repack' if legacy_marker else 'unmarked'
    return {'sha256': digest(raw), 'bytes': len(raw), 'marker_class': marker_class,
            'hip_fatbin_sha256': digest(data(fat)), 'hip_fatbin_bytes': fat.size,
            'hip_bundle_offsets': offsets, 'hip_registration_offsets': mapped,
            'gfx906_code_objects': code, 'dynamic_linkage_strings': linkage}


def verify_arm(spec, root, rehash):
    need(isinstance(spec, dict) and
         set(spec) == {'source_commit', 'elf', 'elf_sha256', 'inventory', 'inventory_sha256'} and
         hex_id(spec['source_commit'], 40) and hex_id(spec['elf_sha256'], 64) and
         hex_id(spec['inventory_sha256'], 64), 'Incomplete build identity')
    root = root.resolve(strict=True)
    raw = packet_file(root, spec['inventory']).read_bytes()
    need(digest(raw) == spec['inventory_sha256'], 'Inventory SHA256 mismatch')
    paths = parse_inventory(raw)
    elf = elf_inventory(packet_file(root, spec['elf']).read_bytes())
    need(elf['sha256'] == spec['elf_sha256'], 'ELF SHA256 mismatch')
    elf_key = file_key(spec['elf'])
    need(elf_key not in paths or paths[elf_key] == elf['sha256'], 'Inventory and ELF pins differ')
    if rehash:
        files = set()
        for name, value in paths.items():
            path = packet_file(root, name)
            need(path not in files and sha_file(path) == value, 'Inventory object SHA256 mismatch/alias: ' + name)
            files.add(path)
    return {**elf, 'source_commit': spec['source_commit'], 'inventory_sha256': spec['inventory_sha256'],
            'inventory_entries': len(paths), 'inventory_entries_rehashed': len(paths) if rehash else 0}, paths


def verify(plan, plan_sha256, baseline_root, candidate_root, rehash=False):
    need(hex_id(plan_sha256, 64) and digest(plan) == plan_sha256, 'Build pair plan SHA256 mismatch')
    spec = json.loads(plan, object_pairs_hook=unique_object)
    need(isinstance(spec, dict) and set(spec) == {'schema', 'baseline', 'candidate', 'expected_changed_objects'} and
         spec['schema'] == 'qwen4.modality-build-pair.v1', 'Unsupported build pair plan')
    expected = spec['expected_changed_objects']
    need(isinstance(expected, list) and expected and all(file_key(name) == name for name in expected) and
         len(set(expected)) == len(expected), 'Expected changed path set must be explicit and unique')
    base, before = verify_arm(spec['baseline'], baseline_root, rehash)
    cand, after = verify_arm(spec['candidate'], candidate_root, rehash)
    added, removed = sorted(after.keys() - before.keys()), sorted(before.keys() - after.keys())
    changed = sorted(name for name in before.keys() & after.keys() if before[name] != after[name])
    checks = {
        'distinct_builds': cand['source_commit'] != base['source_commit'] and cand['sha256'] != base['sha256'],
        'expected_host_markers': (base['marker_class'], cand['marker_class']) == ('serial-repack', 'immutable-host-images'),
        'hip_fatbin_byte_equal': (cand['hip_fatbin_bytes'], cand['hip_fatbin_sha256']) ==
                                 (base['hip_fatbin_bytes'], base['hip_fatbin_sha256']),
        'hip_registration_order_equal': cand['hip_registration_offsets'] == base['hip_registration_offsets'],
        'dynamic_linkage_strings_equal': cand['dynamic_linkage_strings'] == base['dynamic_linkage_strings'],
        'exact_object_delta': not added and not removed and changed == sorted(expected),
    }
    return {'schema': 'qwen4.modality-build-witness.v1', 'plan_sha256': plan_sha256,
            'status': 'PASS_STATIC_HOST_REBIND_CLASSIFICATION' if all(checks.values()) else 'MISMATCH',
            'checks': checks, 'baseline': base, 'candidate': cand,
            'inventory': {'added': added, 'removed': removed, 'changed': changed,
                          'expected_changed': sorted(expected), 'expected_missing': sorted(set(expected) - set(changed)),
                          'unexpected_changed': sorted(set(changed) - set(expected))},
            'runtime_qualified': False, 'production_qualified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--candidate-root', type=Path, required=True)
    parser.add_argument('--rehash-objects', action='store_true', help='Also verify every inventoried file, not just the two manifests')
    a = parser.parse_args()
    try:
        result = verify(a.plan.read_bytes(), a.plan_sha256, a.baseline_root, a.candidate_root, a.rehash_objects)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(json.dumps({'status': 'INVALID_EVIDENCE', 'error': str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result['status'].startswith('PASS_') else 1


if __name__ == '__main__':
    sys.exit(main())
