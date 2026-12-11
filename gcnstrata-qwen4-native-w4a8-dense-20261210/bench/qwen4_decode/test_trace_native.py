"""CPU negatives for provider replacement and trace clock/observer admission."""
import copy
import unittest
import trace_loader as l
import trace_native as t


def providers():
    base = {name: {'resolved': '/image/' + name, 'sha256': 'a' * 64, 'bytes': 128, 'soname': name}
            for name in l.REQUIRED}
    traced = copy.deepcopy(base)
    files = {}
    for path in (l.TOOL, l.CORE):
        name = path.rsplit('/', 1)[-1]
        traced[name] = {'resolved': path, 'sha256': 'b' * 64, 'bytes': 256, 'soname': name}
        files[path[len(l.SDK) + 1:]] = {'sha256': 'b' * 64, 'bytes': 256}
    return base, traced, {'files': files}


class TraceContract(unittest.TestCase):
    def test_existing_providers_preserved_and_additions_allowed(self):
        base, traced, sdk = providers()
        traced['libatomic.so.1'] = {'resolved': '/image/libatomic.so.1', 'sha256': 'c' * 64,
                                   'bytes': 64, 'soname': 'libatomic.so.1'}
        l.compare(base, traced, sdk)

    def test_each_required_provider_path_and_bytes_are_closed(self):
        for name in l.REQUIRED:
            for key, value in [('resolved', '/host/' + name), ('sha256', 'd' * 64), ('bytes', 129)]:
                base, traced, sdk = providers()
                traced[name][key] = value
                with self.subTest(name=name, key=key), self.assertRaises(RuntimeError):
                    l.compare(base, traced, sdk)

    def test_unpinned_or_missing_sdk_library(self):
        base, traced, sdk = providers()
        sdk['files']['lib/librocprofiler-sdk.so']['sha256'] = 'e' * 64
        with self.assertRaises(RuntimeError):
            l.compare(base, traced, sdk)
        base, traced, sdk = providers()
        del traced['librocprofiler-sdk.so']
        with self.assertRaises(RuntimeError):
            l.compare(base, traced, sdk)

    def test_private_search_order(self):
        parent, final = l.profiler_paths(None)
        self.assertEqual(parent, '/qsa-trace-sdk/lib/rocm_sysdeps/lib:/opt/rocm/lib/rocm_sysdeps/lib')
        self.assertEqual(final, parent + ':/qsa-trace-sdk/lib')
        self.assertEqual(l.profiler_paths('/image/original')[1], '/image/original:' + final)

    def test_clock_interval_intersection(self):
        result = t.clock_mapping([[{'offset_min_ns': 3, 'offset_max_ns': 8}],
                                  [{'offset_min_ns': 5, 'offset_max_ns': 9}]])
        self.assertEqual((result['boottime_minus_monotonic_min_ns'], result['boottime_minus_monotonic_max_ns']), (5, 8))
        with self.assertRaises(RuntimeError):
            t.clock_mapping([[{'offset_min_ns': 3, 'offset_max_ns': 8}, {'offset_min_ns': 9, 'offset_max_ns': 10}]])

    def test_profiler_and_serialization_not_inherited(self):
        t.no_profiler_injection({'ROCR_VISIBLE_DEVICES': '0,1,2,3'})
        for key in ('LD_PRELOAD', 'HSA_TOOLS_LIB', 'ROCPROF_KERNEL_TRACE', 'AMD_SERIALIZE_KERNEL'):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                t.no_profiler_injection({key: '0'})


if __name__ == '__main__':
    unittest.main()
