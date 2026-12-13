"""Exercise the private host-only width matcher, including refusal paths."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class WidthSchedule(unittest.TestCase):
    def test_schedule(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path/'ref').mkdir()
            (path/'seen').mkdir()
            (path/'probe').mkdir()
            (path/'test.cpp').write_text(r'''
#include "phase_widths.hpp"
#include <cassert>
using strata::spec::PhaseWidths;
int main() {
    PhaseWidths clean;
    assert(clean.begin("record", true, true, 0, "ref", "ref"));
    assert(clean.verify(10,11,1));
    int k = 5;
    assert(clean.choose(11,12,8,7,k) && k == 5 && clean.verify(11,12,6));
    k = 0;
    assert(clean.choose(13,17,8,7,k) && clean.verify(13,17,1) && clean.finish());
    PhaseWidths m;
    assert(!m.begin("match",false,true,0,"ref","seen"));
    assert(!m.begin("match",true,false,0,"ref","seen"));
    assert(!m.begin("match",true,true,1,"ref","seen"));
    assert(m.begin("match",true,true,0,"ref","seen"));
    assert(!m.verify(10,12,1) && m.verify(10,11,1));
    assert(!m.finish());
    k = 2;
    assert(!m.choose(12,12,8,7,k) && !m.choose(11,13,8,7,k));
    assert(!m.choose(11,12,7,6,k) && !m.choose(11,12,8,6,k) && k == 2);
    assert(!m.choose(11,12,8,7,k,true)); // T1 cannot license reuse
    assert(m.choose(11,12,8,7,k) && k == 5);
    assert(!m.verify(11,12,3) && m.verify(11,12,6));
    assert(m.choose(13,17,8,7,k,true) && k == 0 && !m.finish());
    assert(m.verify(13,17,1) && !m.choose(14,18,8,7,k) && m.finish());
    assert(!m.finish()); // exclusive output
    PhaseWidths probe;
    assert(probe.begin("prefer",true,true,0,"ref","probe"));
    assert(probe.verify(10,11,1));
    k = 2;
    assert(!probe.choose(11,13,8,7,k)); // wrong anchor cannot trigger fallback
    assert(!probe.choose(11,12,8,6,k)); // nor a shorter proposal
    assert(probe.choose(11,12,8,7,k) && k == 5 && probe.verify(11,12,6));
    k = 3;
    assert(probe.choose(14,18,8,7,k) && k == 3 && probe.verify(14,18,4));
    assert(probe.finish());
    auto* f = std::fopen("ref/0.private.bin", "ab");
    std::fputc(1,f); std::fclose(f);
    PhaseWidths broken;
    assert(!broken.begin("match",true,true,0,"ref","seen"));
}
''')
            subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-I',str(ROOT/'src/program'),
                            'test.cpp','-o','test'],cwd=d,check=True)
            run = subprocess.run(['./test'],cwd=d,check=True,capture_output=True)
            self.assertEqual(run.stderr.count(b'Q4_WIDTH_DIVERGED'), 1)
            self.assertEqual(run.stderr.count(b'Q4_WIDTH_CARRY'), 3)
            self.assertEqual((path/'seen/0.private.bin').read_bytes(),(path/'ref/0.private.bin').read_bytes()[:-1])

    def test_order(self):
        source = (ROOT/'src/program/generate.cpp').read_text()
        tokens = ['schedule.begin(', 'schedule.verify(', 'ver.picks_only(true)', 'ver.run(T, window.data()', 'ver.picks_only(false)',
                  'df2->ask(anchor, np, B, nullptr, nullptr, residual)', 'valid_proposal(r)',
                  'df2->ask(anchor, np, B)', 'if (!reused_body && !retried) df2_fresh_price = df2_ask_last;',
                  'df2_pol.choose(df2_margin, steps, df2_fresh_price)', 'schedule.choose(', 'schedule.finish()']
        start = 0
        for token in tokens:
            start = source.index(token,start)+len(token)
