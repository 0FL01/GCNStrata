"""Exercise the runtime reader and committed-position policy without HIP."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class Head4(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as work:
            subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', root/'src/core',
                            '-x', 'c++', '-', '-o', 'check'], cwd=work, input=r'''
#include "swift_head4.hpp"
#include <cassert>
#include <numeric>
using namespace strata::core::swift;
int main() {
    HeadPolicy p;
    p.choose(true, 100);
    assert(p.sparse);
    p.choose(false, 107);
    p.choose(false, 107); // early retry
    p.choose(true, 138);
    assert(!p.sparse && p.full == 2 && p.misses == 1);
    p.choose(true, 139);
    assert(p.sparse && p.compact == 2);
    p.choose(false, 145);
    p.choose(false, 172);
    p.choose(true, 177);
    assert(!p.sparse && p.misses == 3);
    p.choose(true, 204);
    assert(p.sparse);
    p = {};
    p.choose(true, 0);
    assert(p.sparse && p.compact == 1 && !p.full && !p.misses);
    std::vector<int> ids(shortlist_size);
    std::iota(ids.begin(), ids.end(), 0);
    ids.back() = 248319;
    auto valid = [&](int delta = 0) {
        std::ofstream out("ids", std::ios::binary);
        out.write(reinterpret_cast<char*>(ids.data()), ids.size()*4 + (delta < 0 ? delta : 0));
        if (delta > 0) out.put('x');
        out.close();
        try { return load_shortlist("ids", 248320) == ids; }
        catch (const std::runtime_error&) { return false; }
    };
    assert(valid() && !valid(-1) && !valid(1));
    ids.back()++; assert(!valid()); ids.back()--;
    ids.front()--; assert(!valid()); ids.front()++;
    ids[24576]--; assert(!valid()); ids[24576]--; assert(!valid());
}
''', text=True, check=True)
            subprocess.run(['./check'], cwd=work, check=True)


if __name__ == '__main__':
    unittest.main()
