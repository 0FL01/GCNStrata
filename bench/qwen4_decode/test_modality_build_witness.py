import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import modality_build_witness as w


GENERATE = 'CMakeFiles/strata.dir/src/program/generate.cpp.o'
MEMORY = 'CMakeFiles/strata_core.dir/src/core/conversation_memory.cpp.o'
DEVICE = 'CMakeFiles/strata_kernels.dir/other.cu.o'


def elf_header(kind, machine, entry=0, phoff=0, shoff=0, flags=0, phn=0, shn=0):
    return w.ELF_HEADER.pack(b'\x7fELF\x02\x01\x01', kind, machine, 1, entry, phoff, shoff,
                             flags, 64, 56, phn, 64, shn, shn - 1 if shn else 0)


def bundle(suffix=b'device', machine=224, gfx=0x2f, target=b'hipv4-amdgcn-amd-amdhsa--gfx906'):
    payload = elf_header(3, machine, flags=gfx) + suffix
    prefix = w.MAGIC + struct.pack('<Q', 1)
    off = len(prefix) + 24 + len(target)
    return prefix + struct.pack('<QQQ', off, len(payload), len(target)) + target + payload


def host_elf(*, immutable=True, payload=None, wrapper_order=(0, 1), include_fatbin=True,
             relocate=True, partial_markers=False, runtime=b'libamdhip64.so.7'):
    """Minimal deterministic ELF64 shape; not an executable program."""
    first = bundle() if payload is None else payload
    fat = first + bundle(b'second')
    rodata = b'\x00'.join((w.LEGACY,) + (w.IMMUTABLE[:1] if partial_markers else w.IMMUTABLE if immutable else ()))
    relocs = b''.join(w.RELA.pack(0x3500 + i * w.WRAPPER.size + 8, 8, 0x2300 + (len(first) if j else 0))
                       for i, j in enumerate(wrapper_order)) if relocate else b''
    wrappers = w.WRAPPER.pack(0x48495046, 1, 0, 0) * len(wrapper_order)
    dynamic = struct.pack('<qQqQ', 1, 1, 0, 0)
    table = [('', 0, 0, 0, b'', 0, 0), ('.rodata', 1, 2, 0x200, rodata, 0, 0),
             ('.hip_fatbin' if include_fatbin else '.unrelated', 1, 2, 0x300, fat, 0, 0),
             ('.hipFatBinSegment', 1, 3, 0x500, wrappers, 0, 0),
             ('.rela.dyn', 4, 2, 0x540, relocs, 0, w.RELA.size),
             ('.dynamic', 6, 3, 0x580, dynamic, 6, 16),
             ('.dynstr', 3, 2, 0x5c0, b'\0' + runtime + b'\0', 0, 0)]
    names = b''.join(name.encode() + b'\0' for name, *_ in table) + b'.shstrtab\0'
    table.append(('.shstrtab', 3, 0, 0x600, names, 0, 0))
    raw = bytearray(0x900)
    raw[:64] = elf_header(3, 62, 0x1180, 64, 0x700, phn=4, shn=len(table))
    for i, segment in enumerate(((1, 5, 0, 0x1000, 0, 0x200, 0x200, 0x100),
                                 (1, 4, 0x200, 0x2200, 0, 0x300, 0x300, 0x100),
                                 (1, 6, 0x500, 0x3500, 0, 0x100, 0x100, 0x100),
                                 (2, 6, 0x580, 0x3580, 0, len(dynamic), len(dynamic), 8))):
        w.PHDR.pack_into(raw, 64 + i * w.PHDR.size, *segment)
    for i, (name, kind, flags, off, data, link, entsize) in enumerate(table):
        addr = (0x3000 if off >= 0x500 else 0x2000) + off if flags & 2 else 0
        w.SHDR.pack_into(raw, 0x700 + i * w.SHDR.size,
                         names.index(name.encode() + b'\0'), kind, flags, addr, off, len(data), link, 0, 0, entsize)
        raw[off:off + len(data)] = data
    return bytes(raw)


class BuildWitnessTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.roots = [Path(root.name) / x for x in ('baseline', 'candidate')]
        for path in self.roots:
            path.mkdir()
        self.spec = {'schema': 'qwen4.modality-build-pair.v1',
                     'expected_changed_objects': [GENERATE, MEMORY]}
        self.arm('baseline', host_elf(immutable=False), b'base')
        self.arm('candidate', host_elf(), b'cand')

    def arm(self, name, elf, host, device=b'unchanged', extra=None):
        i = ('baseline', 'candidate').index(name)
        root = self.roots[i]
        (root / 'strata').write_bytes(elf)
        files = {GENERATE: b'generate-' + host, MEMORY: b'memory-' + host, DEVICE: device}
        files.update(extra or {})
        lines = []
        for rel, data in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)
            lines.append(f'{w.digest(data)}  ./{rel}\n')
        inv = ''.join(lines).encode()
        (root / 'objects.sha256').write_bytes(inv)
        self.spec[name] = {'source_commit': str(i + 1) * 40, 'elf': 'strata', 'elf_sha256': w.digest(elf),
                           'inventory': 'objects.sha256', 'inventory_sha256': w.digest(inv)}

    def verify(self, rehash=False):
        plan = json.dumps(self.spec).encode()
        return w.verify(plan, w.digest(plan), *self.roots, rehash=rehash)

    def test_static_classification_only(self):
        result = self.verify(rehash=True)
        self.assertEqual(result['status'], 'PASS_STATIC_HOST_REBIND_CLASSIFICATION')
        self.assertEqual(result['inventory']['changed'], sorted((GENERATE, MEMORY)))
        self.assertEqual(result['candidate']['inventory_entries_rehashed'], 3)
        self.assertEqual(len(result['candidate']['gfx906_code_objects']), 2)
        self.assertFalse(result['runtime_qualified'])
        self.assertFalse(result['production_qualified'])
        self.assertEqual(self.verify()['candidate']['inventory_entries_rehashed'], 0)

    def test_swapped_host_markers(self):
        self.arm('candidate', host_elf(immutable=False), b'cand')
        result = self.verify()
        self.assertEqual(result['status'], 'MISMATCH')
        self.assertFalse(result['checks']['expected_host_markers'])

    def test_changed_fatbin(self):
        self.arm('candidate', host_elf(payload=bundle(b'altered')), b'cand')
        result = self.verify()
        self.assertEqual(result['status'], 'MISMATCH')
        self.assertFalse(result['checks']['hip_fatbin_byte_equal'])
        self.assertTrue(result['checks']['exact_object_delta'])

    def test_changed_registration_or_dynamic_linkage(self):
        self.arm('candidate', host_elf(wrapper_order=(1, 0), runtime=b'libamdhip64.so.8'), b'cand')
        result = self.verify()
        self.assertTrue(result['checks']['hip_fatbin_byte_equal'])
        self.assertFalse(result['checks']['hip_registration_order_equal'])
        self.assertFalse(result['checks']['dynamic_linkage_strings_equal'])

    def test_incomplete_or_unexpected_delta(self):
        self.arm('candidate', host_elf(), b'cand', device=b'mutated', extra={'new.o': b'new'})
        self.spec['expected_changed_objects'].append('missing.o')
        result = self.verify()
        self.assertFalse(result['checks']['exact_object_delta'])
        self.assertEqual(result['inventory']['unexpected_changed'], [DEVICE])
        self.assertEqual(result['inventory']['expected_missing'], ['missing.o'])
        self.assertEqual(result['inventory']['added'], ['new.o'])

    def test_reject_bad_evidence(self):
        cases = (host_elf(include_fatbin=False), host_elf(relocate=False), host_elf(wrapper_order=(0, 0)),
                 host_elf(payload=bundle(machine=62)), host_elf(payload=bundle(gfx=0x30)),
                 host_elf(payload=bundle(target=b'hipv4-amdgcn-amd-amdhsa--gfx90a')),
                 host_elf(payload=bundle() + b'not-padding'), host_elf(partial_markers=True),
                 b'\x7fELF')
        for i, elf in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(w.Invalid):
                w.elf_inventory(elf)

    def test_tampering_and_path_escapes(self):
        root = self.roots[1]
        (root / MEMORY).write_bytes(b'tampered')
        with self.assertRaisesRegex(w.Invalid, 'Inventory object SHA256'):
            self.verify(rehash=True)
        (root / 'strata').write_bytes(host_elf(immutable=False))
        with self.assertRaisesRegex(w.Invalid, 'ELF SHA256'):
            self.verify()
        with self.assertRaisesRegex(w.Invalid, 'plan SHA256'):
            w.verify(b'{}', '0' * 64, *self.roots)
        link = root / 'escape'
        link.symlink_to(self.roots[0] / 'strata')
        with self.assertRaisesRegex(w.Invalid, 'escapes packet'):
            w.packet_file(root, str(link.name))

    def test_inventory_formats_and_duplicate_aliases(self):
        h = '0' * 64
        self.assertEqual(w.parse_inventory(json.dumps({DEVICE: h}).encode()), {DEVICE: h})
        for text in (f'{h}  ../x.o\n', f'{h} *x.o\n{h}  ./x.o\n',
                     '{"x.o":"' + h + '","x.o":"' + h + '"}', f'{h}  NOT_OBJECT'):
            with self.subTest(text=text), self.assertRaises(w.Invalid):
                w.parse_inventory(text.encode())

    def test_cli_exit_codes(self):
        plan = json.dumps(self.spec).encode()
        path = self.roots[0] / 'plan.json'
        path.write_bytes(plan)
        args = ['modality_build_witness.py', '--plan', str(path), '--plan-sha256', w.digest(plan),
                '--baseline-root', str(self.roots[0]), '--candidate-root', str(self.roots[1])]
        with patch('sys.argv', args), patch('builtins.print'):
            self.assertEqual(w.main(), 0)
            self.arm('candidate', host_elf(wrapper_order=(1, 0)), b'cand')
            path.write_bytes(plan := json.dumps(self.spec).encode())
            args[4] = w.digest(plan)
            self.assertEqual(w.main(), 1)
            args[4] = '0' * 64
            self.assertEqual(w.main(), 2)


if __name__ == '__main__':
    unittest.main()
