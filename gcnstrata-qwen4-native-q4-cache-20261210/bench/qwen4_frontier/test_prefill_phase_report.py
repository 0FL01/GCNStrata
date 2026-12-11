#!/usr/bin/env python3
"""CPU checks; optional retained logs test the actual native emitter protocol."""
import argparse
import copy
import json
from pathlib import Path
import unittest

import gdn_column_geometry as geometry
import prefill_phase_report as report


class Geometry(unittest.TestCase):
    def test_exact_column_coverage_and_shared_geometry(self):
        expected = {(256,16):(32,53504),(128,4):(64,11328),
                    (128,8):(64,22656),(128,16):(64,45312)}
        for (threads,tokens),(ctas,lds) in expected.items():
            got = geometry.prove(threads,tokens)
            self.assertEqual((got['ctas'],got['declared_shared_bytes']), (ctas,lds))
            self.assertEqual(got['total_physical_wave64'],128)
            self.assertEqual(got['state_row_groups_owned_exactly_once'],16384)
            self.assertEqual(got['output_columns_owned_exactly_once'],4096)


class RetainedProtocol(unittest.TestCase):
    timed = control = None

    def setUp(self):
        if self.timed is None:
            self.skipTest('supply frozen retained log/rows; no synthetic performance evidence')

    def reject(self,text,rows=None,timing=True):
        with self.assertRaises((RuntimeError,KeyError,TypeError,ValueError)):
            report.analyze(text, rows if rows is not None else self.timed[1], timing)

    def test_actual_formatter_and_complete_extents(self):
        result=report.analyze(*self.timed)
        self.assertEqual(result['status'],'PHASE_COVERAGE_PASS')
        self.assertFalse(result['cross_owner_event_sum_used_as_wall'])
        self.assertFalse(result['actual_gdn_or_blas_launch_names_observed'])
        for req in result['requests']:
            self.assertEqual(len(req['owners']),4)
            for owner in req['owners']:
                self.assertGreater(owner['phase_records'],0)
                closed=owner['fill_ms']+owner['chunk_wall_ms']+owner['between_chunks_ms']+owner['after_last_chunk_ms']
                self.assertAlmostEqual(closed,req['shared_host_wall_ms'],places=6)

    def test_actual_r2_control_has_no_timers(self):
        self.assertIsNotNone(self.control)
        self.assertEqual(report.analyze(*self.control,timing=False)['status'],'CONTROL_TRACE_PASS')
        self.reject(self.control[0],self.control[1],True)
        self.reject(*self.timed,timing=False)

    def test_missing_duplicate_and_bad_extent_phase(self):
        text,rows=self.timed
        line=next(l for l in text.splitlines() if report.TIMING.fullmatch(l))
        self.reject(text.replace(line+'\n','',1))
        self.reject(text.replace(line,line+'\n'+line,1))
        self.reject(text.replace(line,line.replace(' pos 0:',' pos 1:'),1))

    def test_malformed_phase_and_control_leak(self):
        text,_=self.timed
        line=next(l for l in text.splitlines() if report.TIMING.fullmatch(l))
        for replacement in (line+' trailing',line.replace(' gdn ', ' unknown ',1),
                            line.replace('(', '(nan',1),'prefix '+line):
            self.reject(text.replace(line,replacement,1))

    def test_trace_timestamps_and_owner_order(self):
        text,_=self.timed
        chunks=[l for l in text.splitlines() if l.startswith('PFTRACE chunk ') and 'device=1 ' in l]
        first,second=chunks[:2]
        import re
        for replacement in (re.sub(r'work_end_us=\d+', 'work_end_us=0',first),
                            re.sub(r'end_us=\d+$','end_us=999999999999999',first),
                            re.sub(r' pos=\d+',' pos=1',first)):
            self.reject(text.replace(first,replacement,1))
        self.reject(text.replace(first,'UNIQUE_SWAP_MARKER',1).replace(second,first,1).replace('UNIQUE_SWAP_MARKER',second,1))

    def test_missing_route_and_summary(self):
        text,rows=self.timed
        route=next(l for l in text.splitlines() if l.startswith('PFTRACE route '))
        self.reject(text.replace(route+'\n','',1))
        self.reject(text.replace(rows[-1]['stderr_summary'],'',1))
        wrong=copy.deepcopy(rows);wrong[0]['prompt']+=1
        self.reject(text,wrong)

    def test_phase_print_completion_order(self):
        text,rows=self.timed
        line=next(l for l in text.splitlines() if report.TIMING.fullmatch(l))
        host=next(l for l in text.splitlines() if report.HOST.fullmatch(l))
        # Complete valid payload and extent, but placed after the root span.
        moved=text.replace(line+'\n','',1).replace(host+'\n','',1)
        moved=moved.replace(rows[0]['stderr_summary'],line+'\n'+host+'\n'+rows[0]['stderr_summary'],1)
        with self.assertRaisesRegex(RuntimeError,'Phase print follows root completion'):
            report.analyze(moved,rows)

    def test_host_companion_grammar_and_per_request_scope(self):
        text,rows=self.timed
        line=next(l for l in text.splitlines() if report.HOST.fullmatch(l))
        self.reject(text.replace(line,'strata prefill timing: host: malformed',1))
        # Global count stays unchanged. A request loses its companion and the
        # next request acquires a duplicate: both individual scopes must fail.
        moved=text.replace(line+'\n','',1).replace(rows[1]['stderr_summary'],line+'\n'+rows[1]['stderr_summary'],1)
        self.reject(moved)


def load_rows(path):
    value=json.loads(path.read_text())
    return value['rows'] if isinstance(value,dict) else value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('log','requests','control-log','control-requests'):
        p.add_argument('--'+key,type=Path)
    a,rest=p.parse_known_args()
    if any((a.log,a.requests,a.control_log,a.control_requests)):
        p.error('all four retained inputs are required') if not all((a.log,a.requests,a.control_log,a.control_requests)) else None
        RetainedProtocol.timed=(a.log.read_text(),load_rows(a.requests))
        RetainedProtocol.control=(a.control_log.read_text(),load_rows(a.control_requests))
    unittest.main(argv=[__file__,*rest])
