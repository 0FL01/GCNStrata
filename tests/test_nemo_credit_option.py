"""CPU checks of per-thought random write credit with invented IDs and outcomes."""

import contextlib
import io
import itertools
import json
import math
import os
import random
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'tools/nemo_oracle')]
import credit
import credit_option as option
from test_nemo_credit import CLOSE, CONTROLS, OPEN, TOOLS, rollout


def with_options(row, *found):
    """found: (turn, sign, x), each with later sampled IDs."""
    row.update(policy=f"{row['root']}/{row['rollout']}", strength=0.5, options=[
        dict(turn=t, opening=100 * i, sign=s, after=5, x=x) for i, (t, s, x) in enumerate(found)])
    return row


def world(reverse=(), projects=2):
    """The rollout whose signs follow x[0] wins; its sibling does the opposite."""
    rows = []
    for p in range(projects):
        for name, side in (('a', 1), ('b', -1)):
            won = (side > 0) != (p in reverse)
            rows.append(with_options(rollout(f'p{p}', f'r{p}', name, won=won, turns=4),
                                     *[(t, side * x, [float(x)]) for t, x in enumerate((1, -1, 1, -1))]))
    return rows


class Policy(unittest.TestCase):
    def test_file_and_prf(self):
        salt = bytes(range(16))
        # Reference SipHash-2-4 vector, also asserted when the engine compiles.
        self.assertEqual(option.prf(salt, 0x0706050403020100), 0x93f5f5799a932462)
        data = option.pack(0.5, salt)
        self.assertEqual((len(data), option.unpack(data)), (32, (0.5, salt)))
        for bad in (data[:-1], data + b'0', b'X' + data[1:], data[:12] + b'\1' + data[13:],
                    data[:8] + struct.pack('<f', math.nan) + data[12:], data[:8] + struct.pack('<f', -0.0) + data[12:]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                option.unpack(bad)
        signs = [option.sign(salt, i) for i in range(1000)]
        self.assertEqual(set(signs), {-1, 1})
        self.assertLess(abs(sum(signs)), 200)

    def test_learned_draw(self):
        # At z=0 the learned rule is the highest bit, also next to the boundary.
        for h in (0, (1 << 63) - 1, 1 << 63, option.MASK):
            with patch.object(option, 'prf', lambda *_: h):
                self.assertEqual(option.sign(bytes(16), 0), 1 if h >> 63 else -1)
        salt, keys = bytes(range(16)), range(4000)
        zero = [option.sign(salt, i) for i in keys]
        self.assertEqual(zero, [1 if option.prf(salt, i) >> 63 else -1 for i in keys])
        for z in (-1.0, 0.7):
            signs = [option.sign(salt, i, z) for i in keys]
            self.assertAlmostEqual(signs.count(1) / len(keys), option.chance(z), delta=0.05)
            # Common random numbers: a shift only ever moves signs its own way.
            self.assertTrue(all((a - b) * z >= 0 for a, b in zip(signs, zero)))


# Drives the engine's own header as Stage::adapt does, with an invented input
# that, like x, depends on every ID through the decision row and on no other.
HOST = r'''
#include "credit_option.hpp"
#include <cstdio>
#include <random>
using namespace nemo::credit_option;
using Ids=std::vector<int>;
#define CHECK(x) do { if(!(x)) { std::printf("failed: %s\n",#x); return 1; } } while(0)
// ThinkTokens::age with [THINK]=3, [/THINK]=4, [TOOL_CALLS]=5.
int age(int a,int id) { return id==3 ? 1 : a && id!=4 && id!=5 && id!=2 ? a+1 : 0; }
std::array<float,inputs> input(const Ids& ids,int end) {
    uint64_t h=0;
    for(int i=0;i<end;++i) h=prf(h,1,uint64_t(ids[i]));
    std::array<float,inputs> x;
    for(int j=0;j<inputs;++j) x[j]=float(int64_t(prf(h,2,uint64_t(j))>>40)-(1<<23))/float(1<<23);
    return x;
}
Phase before(const Ids& ids,int n) {
    Phase p;
    p.keyed=true;
    for(int i=0;i<n;++i) p.push(age(p.age,ids[i]),ids[i]);
    return p;
}
struct Engine {
    Policy policy;
    std::vector<float> gain;
    Decisions decisions;
    Engine(const Policy& p,int n):policy(p),gain(n) {}
    Phase run(const Ids& ids,int pos,int n,Phase phase) {
        for(int t=pos;t<pos+n;) {
            phase.push(age(phase.age,ids[t]),ids[t]);
            const int start=phase.age;
            int end=t+1;
            for(;end<pos+n;++end) {
                const int next=age(phase.age,ids[end]);
                if((next>64)!=(start>64)) break;
                phase.push(next,ids[end]);
            }
            float g=0;
            if(start>65) g=policy.gain(decisions.recall(phase.decision));
            else if(start==65) g=policy.gain(decisions.choose(policy,phase.decision,t-start+1,input(ids,t+1).data()));
            std::fill(gain.begin()+t,gain.begin()+end,g);
            t=end;
        }
        return phase;
    }
};
template<class F> bool throws(F f) {
    try { f(); } catch(const std::runtime_error&) { return true; }
    return false;
}
int main(int argc,char** argv) {    // learned, uniform, zero, then invalid files
    for(int i=4;i<argc;++i) CHECK(throws([&]{ load(argv[i]); }));
    CHECK(!load(argv[0]));
    const auto learned=load(argv[1]), uniform=load(argv[2]), zero=load(argv[3]);
    CHECK(learned && uniform && zero);
    CHECK(learned->active() && !uniform->active() && zero->learned && !zero->active());
    for(const auto* p:{&*learned,&*uniform,&*zero}) {
        const auto raw=p->uniform();
        CHECK(uniform->raw==std::vector<unsigned char>(raw.begin(),raw.end()));
    }
    for(uint64_t h:{uint64_t(0),(uint64_t(1)<<63)-1,uint64_t(1)<<63,~uint64_t(0)}) CHECK(draw(h,0)==(h>>63 ? 1 : -1));

    const int N=12000;
    std::mt19937 r(7);
    Ids ids(N);
    for(int& id:ids) {
        const int k=int(r()%600);
        id=k<4 ? 3 : k<6 ? 4 : k==6 ? 5 : 10+int(r()%50);
    }
    ids[0]=1;
    std::vector<float> want(N), plain(N);
    int a=0, sign=0, base=0, actions=0, moved=0;
    for(int i=0;i<N;++i) {
        a=age(a,ids[i]);
        if(a==65) {
            const auto x=input(ids,i+1);
            const double z=learned->logit(x.data());
            sign=learned->sign(i-64,z);
            base=uniform->sign(i-64);
            moved+=sign!=base;
            if(++actions<=4) {
                std::printf("%d %d %a",i-64,sign,z);
                for(float f:x) std::printf(" %a",double(f));
                std::printf("\n");
            }
        }
        if(a>64) { want[i]=learned->gain(sign); plain[i]=uniform->gain(base); }
    }
    CHECK(actions>8 && moved>0);

    // Cold prefill in fixed and random tiles; the zero policy is D13OPT01.
    Engine cold(*learned,N), tiles(*learned,N), none(*zero,N);
    Phase p=before(ids,0), q=p;
    for(int i=0;i<N;i+=128) p=cold.run(ids,i,std::min(128,N-i),p);
    for(int i=0,n;i<N;i+=n) { n=std::min(1+int(r()%200),N-i); q=tiles.run(ids,i,n,q); }
    none.run(ids,0,N,before(ids,0));
    CHECK(cold.gain==want && tiles.gain==want && none.gain==plain);

    // Decode: every ID also runs as a proposal under its unverified parent, and
    // wrong ones (another ID, or a new thought) run before the right one.
    Engine live(*learned,N);
    bool ready=false;
    p=before(ids,0);
    for(int i=0;i<N;++i) {
        if(!ready) live.run(ids,i,1,p);
        p.push(age(p.age,ids[i]),ids[i]);
        ready=false;
        if(i+1==N) break;
        const int real=ids[i+1];
        if(r()%4) ready=true;
        else ids[i+1]=r()%3 ? real+1 : 3;
        live.run(ids,i+1,1,p);
        ids[i+1]=real;
    }
    CHECK(live.gain==want);

    // Rewind or restore anywhere, with the phase derived from IDs alone.
    for(int k=0;k<200;++k) {
        const int at=int(r()%N);
        live.run(ids,at,std::min(N-at,1+int(r()%400)),before(ids,at));
    }
    CHECK(live.gain==want);

    // The same position and thought after another first ID is another history.
    int inside=1;
    while(!want[inside] || !want[inside-1]) ++inside;
    Ids other=ids;
    other[0]=99;
    CHECK(throws([&]{ live.run(other,inside,1,before(other,inside)); }));
    const std::array<float,inputs> empty{};
    const Key key=live.decisions.made.begin()->first;
    CHECK(throws([&]{ live.decisions.choose(*learned,key,0,empty.data()); }));
    std::puts("ok");
}
'''
CXX = shlex.split(os.environ.get('CXX', 'c++'))


@unittest.skipUnless(shutil.which(CXX[0]), 'no host C++ compiler')
class Host(unittest.TestCase):
    def test_one_action_per_thought_on_every_path(self):
        salt = bytes(range(16))
        learned = option.pack_learned(0.5, salt, option.Logit(0.25, 2.0, [0.05 * (-1) ** j for j in range(3072)]))
        self.assertEqual(len(learned), 12336)
        bad = [learned[:-1], learned + b'\0', learned[:12] + b'\1' + learned[13:], learned[:32], option.MAGIC + learned[8:],
               learned[:32] + struct.pack('<d', math.nan) + learned[40:], learned[:-4] + struct.pack('<f', math.inf)]
        bad += [learned[:40] + struct.pack('<d', limit) + learned[48:] for limit in (-1, -0.0, 33, math.nan)]
        for data in bad:
            with self.assertRaises(SystemExit):
                option.read_policy(data)
        with tempfile.TemporaryDirectory() as tmp:
            tmp, files = Path(tmp), []
            for i, data in enumerate([learned, option.pack(0.5, salt), option.pack_learned(0.5, salt, option.UNIFORM)] + bad):
                files.append(tmp / str(i))
                files[-1].write_bytes(data)
            (tmp / 'host.cpp').write_text(HOST)
            source = Path(__file__).resolve().parents[1] / 'src/nemo'
            subprocess.run([*CXX, '-std=c++17', '-O2', '-Wall', '-Wextra', '-I', source, tmp / 'host.cpp', '-o', tmp / 'host'],
                           check=True)
            run = subprocess.run([tmp / 'host', *files], capture_output=True, text=True)
        *rows, last = run.stdout.splitlines()
        self.assertEqual((run.returncode, last, len(rows)), (0, 'ok', 4))
        strength, key, logit = option.read_policy(learned)
        self.assertEqual((strength, key), (0.5, salt))
        for row in rows:
            opening, sign, z, *x = row.split()
            self.assertEqual(option.score(logit, map(float.fromhex, x)), float.fromhex(z))
            self.assertEqual(option.sign(salt, int(opening), float.fromhex(z)), int(sign))


class Actions(unittest.TestCase):
    def found(self, *turns):
        row = rollout('p', 'r', 'a', turns=len(turns))
        for turn, (prompt, output) in zip(row['turns'], turns):
            turn.update(prompt=prompt, output=output)
        return [x for *_, x in option.actions(row, CONTROLS)]

    def test_keys(self):
        first = ([1, OPEN], [7] * 70 + [CLOSE, TOOLS, 9, 2])
        self.assertEqual(self.found(first, (dict(keep=76, ids=[9, OPEN]), [8] * 70 + [CLOSE, 2])), [[1], [77]])
        # [THINK] has age 1, so 64 more rows make the first steered one.
        self.assertEqual(self.found(([1, OPEN], [7] * 63 + [CLOSE])), [[]])
        self.assertEqual(self.found(([1, OPEN], [7] * 64)), [[1]])
        self.assertEqual(self.found(([1, OPEN] + [7] * 60, [7] * 4 + [CLOSE, OPEN] + [8] * 64)), [[1, 67]])
        moved = dict(keep=1, ids=[5, OPEN] + [7] * 70 + [CLOSE, 9, OPEN])
        with self.assertRaisesRegex(SystemExit, 'moved or rewritten'):
            self.found(first, (moved, [8] * 70))
        with self.assertRaisesRegex(SystemExit, 'moved or rewritten'):
            self.found(([1, OPEN] + [7] * 64, [7]))
        # A retry of the same prompt would reuse the random sign.
        with self.assertRaisesRegex(SystemExit, 'used twice'):
            self.found(first, ([1, OPEN], [7] * 70 + [CLOSE, 2]))


class Learner(unittest.TestCase):
    def test_gradient_is_unbiased(self):
        # Two thoughts; the second one's input and value depend on the first.
        def episode(name, first, second):
            checks = [0.5 if first > 0 else None, 1 if first > 0 and second > 0 else None]
            return with_options(rollout('p', 'r', name, won=first > 0 and second > 0, turns=2, checks=checks),
                                (0, first, [1.0]), (1, second, [2.0 if first > 0 else -1.0]))

        def value(theta):
            total = 0
            for first, second in itertools.product((1, -1), repeat=2):
                row = episode('a', first, second)
                chance = math.prod(1 / (1 + math.exp(-o['sign'] * theta * o['x'][0])) for o in row['options'])
                total += chance * credit.episode(row)[1][0]
            return total

        estimates = []
        for a in itertools.product((1, -1), repeat=2):
            for b in itertools.product((1, -1), repeat=2):
                items = option.pushes([episode('a', *a), episode('b', *b)])
                estimates.append(sum(push * o['x'][0] for _, o, _, push in items))
        h = 1e-4
        self.assertGreater(value(h) - value(-h), 0)
        self.assertAlmostEqual(sum(estimates) / 16, (value(h) - value(-h)) / (2 * h), places=6)

    def test_gradient_matches_finite_differences(self):
        items = option.pushes(world(reverse=(1,)))
        f, _, _ = option.features([o['x'] + [i * i, 1.0] for i, (_, o, *_) in enumerate(items)])

        def objective(theta):
            return sum(2 * push * o['sign'] * -math.log1p(math.exp(-o['sign'] * option.inner(theta, x)))
                       for (_, o, _, push), x in zip(items, f))

        for j in range(4):
            step = [1e-4 * (i == j) for i in range(4)]
            numeric = (objective(step) - objective([-x for x in step])) / 2e-4
            self.assertAlmostEqual(sum(push * x[j] for (*_, push), x in zip(items, f)), numeric, places=6)

    def test_last_row_has_no_effect(self):
        rows = world()
        rows[0]['options'][3]['after'] = 0      # last ID of the rollout
        rows[0]['options'][1]['after'] = 0      # later turns still read it
        self.assertEqual(len(option.pushes(rows)), 15)

    def test_fit(self):
        offset, v, report = option.fit(world())
        self.assertAlmostEqual(offset, 0)
        self.assertGreater(v[0], 0)
        self.assertEqual((report['actions'], report['roots'], report['propensity']), (16, 2, 0.5))
        self.assertAlmostEqual(report['average']['gradient'], 0)
        self.assertGreater(report['average']['null_sd'], 0)
        self.assertLessEqual(report['kl_per_trajectory'], credit.KL + 1e-9)
        self.assertLessEqual(report['rms_logit'], credit.CAP + 1e-9)
        self.assertLess(report['cross_project']['p'], 0.02)
        self.assertTrue(report['cross_project']['passes'] and report['cross_project']['diagnostic'])
        self.assertFalse(report['supported'])       # redrawn actions cannot support a policy

    def test_disagreeing_projects(self):
        rows = world(reverse=(1,))
        with self.assertRaisesRegex(SystemExit, 'cancel exactly'):
            option.fit(rows, draws=9)
        for row in rows[2:]:        # a stronger effect in the second project
            row['elapsed_s'] = 400
        report = option.fit(rows, draws=99)[2]
        self.assertLess(report['cross_project']['value'], 0)
        self.assertFalse(report['cross_project']['passes'] or report['supported'])

    def test_conditioning_separates_state_from_shift(self):
        report = option.conditioning(world())
        for fold in report['projects'].values():
            state = fold['state']
            self.assertEqual((fold['actions'], fold['constant']['gain']), (8, 0))
            self.assertGreater(min(state['outcome'], state['speed'], state['within'], state['null_sd']), 0)
            self.assertAlmostEqual(state['gain'], state['outcome'] + state['speed'])
            self.assertAlmostEqual(state['gain'], state['within'])      # its mean logit is 0 here
        self.assertAlmostEqual(report['mean']['joint']['gain'], report['mean']['state']['gain'])

        # +1 helps in every state: the state part must find nothing.
        rows = [with_options(rollout(f'p{p}', f'r{p}', name, won=side > 0, turns=4),
                             *[(t, side, [float(x)]) for t, x in enumerate((1, -1, 3, 2))])
                for p in range(2) for name, side in (('a', 1), ('b', -1))]
        for fold in option.conditioning(rows)['projects'].values():
            self.assertGreater(fold['constant']['gain'], 0)
            self.assertAlmostEqual(fold['constant']['within'], 0)
            self.assertEqual(fold['state']['gain'], 0)
            self.assertAlmostEqual(fold['joint']['gain'], fold['constant']['gain'])

        rows = world(reverse=(1,))
        self.assertLess(option.conditioning(rows)['mean']['state']['gain'], 0)
        self.assertIsNone(option.conditioning(rows[:2]))

    KINDS = list(itertools.product(('outcome', 'speed'), ('within', 'between', 'shift')))

    def test_project_flips_match_brute_force(self):
        # Four projects, one with two roots, unequal thoughts, mixed outcomes.
        rng, rows = random.Random(5), []
        for p, r in ((0, 0), (1, 0), (2, 0), (2, 1), (3, 0)):
            for name in 'ab':
                rows.append(with_options(
                    rollout(f'p{p}', f'p{p}r{r}', name, won=name == 'ab'[(p + r) % 2], turns=3,
                            elapsed_s=rng.randrange(300, 800)),
                    *[(t, rng.choice((1, -1)), [rng.gauss(p, 1), rng.gauss(0, 3), rng.gauss(0, 0.1)])
                      for t in range(3) for _ in range(rng.randrange(1, 3))]))

        def values(flip):
            changed = [r | dict(options=[o | dict(sign=o['sign'] * flip[int(r['project'][1])]) for o in r['options']])
                       for r in rows]
            found = option.project_test(changed)
            return [found[kind][part]['value'] for kind, part in self.KINDS]

        report = option.project_test(rows)
        self.assertEqual([report[k] for k in ('projects', 'flips', 'resolution')], [4, 8, 0.125])
        # Recompute everything from flipped rows, also for the redundant global flip.
        null = list(zip(*[values(flip) for flip in itertools.product((1, -1), repeat=4)]))
        for (kind, part), brute in zip(self.KINDS, null):
            found = report[kind][part]
            with self.subTest(kind=kind, part=part):
                self.assertAlmostEqual(found['value'], brute[0], places=12)
                self.assertEqual(found['p'], sum(x >= brute[0] - 1e-12 for x in brute) / 16)
                self.assertEqual(found['ties'], sum(abs(x - brute[0]) <= 1e-12 for x in brute) // 2 - 1)
                self.assertEqual(found['smallest_p'], sum(x >= max(brute) - 1e-12 for x in brute) / 16)
                self.assertAlmostEqual(math.fsum(found['per_project'].values()), found['value'], places=12)

    def test_flip_test_by_hand(self):
        # e_p*e_q*a: 1+2-4 observed, then 1-2+4, -1+2+4, -1-2-4.
        found = option.flip_test([[0, 1, 2], [0, 0, 0], [0, -4, 0]])
        self.assertEqual(found, dict(value=-1, p=0.75, ties=0, smallest_p=0.25))
        self.assertEqual(option.flip_test([[0, 0], [0, 0]]), dict(value=0, p=1, ties=1, smallest_p=1))

    def test_resolution_floor_at_six_independent_projects(self):
        for n in (2, 4, 5, 6, 8):
            report = option.fit(world(projects=n), draws=199)[2]
            self.assertTrue(report['cross_project']['passes'])
            test = report['project_test']
            self.assertEqual(test['delivery_contrast'], n)
            self.assertEqual(test['outcome']['within']['p'], 2 ** (1 - n))
            self.assertEqual(report['supported'], n >= 6)

    def test_project_is_the_unit(self):
        # Three projects agree on the state; a second root adds no resolution.
        rows = world(projects=3) + [r | dict(root=r['root'] + 'x', policy=r['policy'] + 'x') for r in world(projects=3)]
        report = option.project_test(rows)
        self.assertEqual((report['projects'], report['flips'], report['resolution']), (3, 4, 0.25))
        within, shift = report['outcome']['within'], report['outcome']['shift']
        self.assertGreater(min(within['per_project'].values()), 0)
        self.assertEqual((within['p'], within['ties'], within['smallest_p']), (0.25, 0, 0.25))
        self.assertEqual((shift['p'], shift['ties']), (1, 3))       # +1 and -1 are balanced

        # A project whose two roots cancel carries no evidence, only ties.
        for i, row in enumerate(rows):
            if row['project'] == 'p2' and row['root'].endswith('x'):
                rows[i] = world(reverse=(2,), projects=3)[i % 6] | dict(root=row['root'], policy=row['policy'])
        within = option.project_test(rows)['outcome']['within']
        self.assertEqual((within['p'], within['ties'], within['smallest_p']), (0.5, 1, 0.5))
        self.assertAlmostEqual(within['per_project']['p2'], 0)

    def test_project_test_separates_shift_and_speed(self):
        # +1 helps in every state: a shift, and nothing for the state part.
        rows = [with_options(rollout(f'p{p}', f'r{p}', name, won=side > 0, turns=4),
                             *[(t, side, [float(x)]) for t, x in enumerate((1, -1, 3, 2))])
                for p in range(3) for name, side in (('a', 1), ('b', -1))]
        outcome = option.project_test(rows)['outcome']
        self.assertEqual([(outcome[k]['p'], outcome[k]['ties']) for k in ('shift', 'between', 'within')],
                         [(0.25, 0), (1, 3), (1, 3)])

        # Both siblings deliver and one is faster: no evidence about outcomes.
        rows = world(projects=3)
        for row in rows:
            faster = row['delivered']
            row.update(delivered=True, durable=True, elapsed_s=400 if faster else 800)
            row['turns'][-1]['checks'] = 1
        report = option.project_test(rows)
        self.assertEqual([(report[k]['within']['p'], report[k]['within']['smallest_p']) for k in ('speed', 'outcome')],
                         [(0.25, 0.25), (1, 1)])
        self.assertEqual(report['contrast'], dict(outcome=0, speed=3))
        self.assertIsNone(option.project_test(rows[:2]))

    def test_project_test_is_the_state_policy_of_the_fold(self):
        # Per project, between + within is conditioning()'s state gain up to one
        # positive factor, here without the clamp.
        rows = world(projects=3)
        for i, row in enumerate(rows):
            for o in row['options']:
                o['x'] = [o['x'][0] * (1 + 0.1 * i), 0.5 * i]
        rows[2]['options'].pop()            # p1 now has a mean state and an average effect
        folds, report = option.conditioning(rows)['projects'], option.project_test(rows)
        parts = {name: [math.fsum(report[k][part]['per_project'][name] for k in ('outcome', 'speed'))
                        for part in ('within', 'between')] for name in folds}
        state = folds['p1']['state']        # its states lie inside those of the training projects
        self.assertLess(state['held']['largest'], state['train']['largest'])
        self.assertGreater(state['gain'], 0)
        self.assertGreater(abs(state['within'] / state['gain'] - 1), 1e-3)
        self.assertAlmostEqual(state['within'] / state['gain'], parts['p1'][0] / sum(parts['p1']), places=5)

    def test_held_out_project_fits_nothing(self):
        before = option.conditioning(world())['projects']['p1']
        rows = world()
        for i, row in enumerate(rows[2:]):
            row.update(elapsed_s=400 + i, delivered=False)
            for o in row['options']:
                o.update(x=[1000 * o['x'][0]], sign=1)
        after = option.conditioning(rows)['projects']['p1']
        self.assertNotEqual(before['state']['gain'], after['state']['gain'])
        for kind in ('constant', 'state', 'joint'):
            self.assertEqual(before[kind]['train'], after[kind]['train'])
            self.assertLessEqual(after[kind]['train']['kl'], credit.KL + 1e-9)
            self.assertLessEqual(after[kind]['train']['rms'], credit.CAP + 1e-9)
            # Even far outside the training range.
            self.assertLessEqual(after[kind]['held']['largest'], after[kind]['train']['largest'])

    def test_barely_moving_feature_stays_small(self):
        # In p0 the second feature copies the first at 1e-9 of its size; in p1
        # it is large and opposite. Plain whitening would follow it.
        rows = world()
        for i, row in enumerate(rows):
            for o in row['options']:
                o['x'].append((1e-9 if i < 2 else -1.0) * o['x'][0])
        for fold in option.conditioning(rows)['projects'].values():
            self.assertGreater(fold['state']['gain'], 0)
        # Features that never move give no state policy, and no error.
        for row in rows:
            for o in row['options']:
                o['x'] = [0.1, 0.3]
        report = option.conditioning(rows)
        self.assertEqual(report['mean']['state']['gain'], 0)
        # Nor does a project without a single action.
        for row in rows[:2]:
            row['options'] = []
        self.assertIsNone(option.conditioning(rows)['mean'])

    def test_executed_policy_and_its_constant(self):
        rows = world()
        rows[0]['options'].pop()        # its signs no longer balance: some average effect
        logit, stats = option.policies_from(rows)['joint']
        for x in (-1e6, -1.0, 1.0, 1e6):
            self.assertLessEqual(abs(option.score(logit, [x])), stats['largest'])
        self.assertEqual(option.score(logit, [1e6]), logit.limit)
        constant, spread = option.matched(rows, logit)
        low, mean, high = spread['propensity']
        self.assertTrue(low < 0.5 < high and low < mean < high)
        self.assertAlmostEqual(option.chance(constant), mean)
        # Choosing by state moves more signs than the shift it averages to.
        self.assertGreater(spread['switched'], spread['constant_switched'])
        self.assertEqual(option.matched(rows, option.UNIFORM)[0], 0)

    def test_refuses(self):
        rows = world()
        for bad, message in (([rows[0] | dict(policy=rows[1]['policy'])] + rows[1:], 'own salt'),
                             ([rows[0] | dict(strength=0.25)] + rows[1:], 'mixed'),
                             ([r | dict(options=[]) for r in rows], 'no outcome contrast'),
                             (rows[1:], 'at least two')):
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                option.fit(bad)


class Fake:
    """Replays GO from the IDs and the installed policy."""
    flip = 1

    def __init__(self, args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def install(self, data):
        _, self.salt, self.logit = option.read_policy(data)

    def prompt(self, ids):
        self.tokens = ids

    def call(self, line, kind):
        command, *output = line.split()
        assert command == 'GO' and kind == ('O',)
        output = list(map(int, output))
        found = option.thoughts(self.tokens + output, len(self.tokens), CONTROLS)
        reply = ['O', len(output), len(credit.steered(self.tokens, output, CONTROLS)), len(found)]
        for opening in found:
            x = [opening + 0.5] * 3072
            reply += [opening, self.flip * option.sign(self.salt, opening, option.score(self.logit, x)),
                      struct.pack('>3072f', *x).hex()]
        return list(map(str, reply))

    def state(self):
        return ['d' * 64, 'e' * 64]


class Commands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # The first signs differ, so the two outcomes cannot cancel exactly.
        salts = [bytes(16)]
        salts.append(next(bytes([i]) * 16 for i in range(1, 256)
                          if option.sign(bytes([i]) * 16, 1) != option.sign(salts[0], 1)))
        self.rows = []
        for name, salt in zip('ab', salts):
            data = option.pack(0.5, salt)
            (self.root / f'{credit.sha(data)}.option').write_bytes(data)
            row = rollout('p', 'r', name, won=name == 'a', turns=2, policy=credit.sha(data))
            row['live_dj'] = ['d' * 64, 'e' * 64]
            n = 70 if name == 'a' else 71
            row['turns'][0].update(prompt=[1, OPEN], output=[7] * n + [CLOSE, TOOLS, 9, 2])
            row['turns'][1].update(prompt=dict(keep=n + 6, ids=[9, OPEN]), output=[8] * 70 + [CLOSE, 2])
            self.rows.append(row)
        self.save()
        for name in ('engine', 'steer'):
            (self.root / name).write_text(name)
        self.args = SimpleNamespace(rollouts=str(self.root / 'train'), model='mock', policies=str(self.root),
                                    engine=str(self.root / 'engine'), steer=str(self.root / 'steer'),
                                    out=str(self.root / 'options'))
        for p in (patch.object(credit, 'controls', lambda model: CONTROLS), patch.object(credit, 'Native', Fake)):
            p.start()
            self.addCleanup(p.stop)

    def save(self):
        credit.save(self.root / 'train', b''.join(credit.canonical(r) + b'\n' for r in self.rows))

    def run_quiet(self, command, args=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            command(args or self.args)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_policy_command(self):
        args = SimpleNamespace(out=str(self.root / 'new'), strength=0.5)
        first, second = (self.run_quiet(option.policy_command, args)[-1] for _ in range(2))
        self.assertNotEqual(first['sha256'], second['sha256'])
        data = Path(first['path']).read_bytes()
        self.assertEqual((credit.sha(data), option.unpack(data)[0]), (first['sha256'], 0.5))

    def test_audit_reports_every_rollout(self):
        self.rows[1]['turns'][1]['prompt'] = [1, OPEN]
        self.save()
        lines = self.run_quiet(option.audit_command)
        self.assertEqual([x.get('usable') for x in lines[:2]], [True, False])
        self.assertEqual((lines[0]['actions'], lines[-1]['refused']), (2, 1))

    def test_capture_and_fit(self):
        lines = self.run_quiet(option.capture_command)
        self.assertEqual((lines[-1]['actions'], lines[-1]['captured_now']), (4, 2))
        self.assertLess(max(len(json.dumps(x)) for x in lines), 1000)   # no features on stdout
        self.assertEqual(os.stat(self.args.out).st_mode & 0o777, 0o600)
        stored = credit.read_lines(self.args.out)
        self.assertNotIn('output', stored[0]['turns'][0])
        self.assertEqual([(o['turn'], o['opening'], o['after']) for o in stored[0]['options']], [(0, 1, 10), (1, 77, 8)])

        # New grades need no engine; changed IDs are refused.
        self.rows[0]['elapsed_s'] = 500
        self.save()
        with patch.object(credit, 'Native', side_effect=AssertionError):
            self.run_quiet(option.capture_command)
        self.assertEqual(credit.read_lines(self.args.out)[0]['elapsed_s'], 500)

        args = SimpleNamespace(options=self.args.out, out=str(self.root / 'candidate'), draws=19)
        report = self.run_quiet(option.fit_command, args)[-1]
        self.assertIsNone(report['cross_project'])      # one project cannot support itself
        self.assertIsNone(report['conditioning'])
        self.assertIsNone(report['project_test'])
        self.assertFalse(report['supported'])
        self.assertNotIn('v', report)
        candidate = json.loads(credit.read_private(args.out))
        self.assertEqual((len(candidate['v']), candidate['strength']), (3072, 0.5))
        self.assertEqual((candidate['limit'], candidate['constant']),
                         (report['executed']['largest'], report['executed']['constant']))
        self.assertNotIn('propensity', stored[0]['options'][0])     # the collector's schema is unchanged

        self.rows[0]['turns'][0]['output'][3] = 6
        self.save()
        with self.assertRaisesRegex(SystemExit, 'IDs changed'):
            self.run_quiet(option.capture_command)

    def test_state_only_uses_the_centered_direction_not_a_zero_offset(self):
        self.run_quiet(option.capture_command)
        rows = credit.read_lines(self.args.out)
        def fixture(vary):
            for i, row in enumerate(rows):
                for o in row['options']:
                    o['x'] = struct.pack('>f', 8.0 + i * vary).hex() * option.WIDTH
                    o['sign'] = 1 if not i or o['turn'] else -1
            credit.save(self.args.out, b''.join(credit.canonical(row) + b'\n' for row in rows))
        args = SimpleNamespace(options=self.args.out, out=str(self.root / 'candidate'), draws=19)
        fixture(True)
        base = self.run_quiet(option.fit_command, args)[-1]
        self.assertEqual(base['executed_kind'], 'joint')
        args.state_only = True
        held = self.run_quiet(option.fit_command, args)[-1]
        self.assertEqual(held['executed_kind'], 'state')
        self.assertEqual(held['options_sha256'], base['options_sha256'])
        candidate = json.loads(credit.read_private(args.out))
        logit = option.Logit(candidate['offset'], candidate['limit'], candidate['v'])
        self.assertNotEqual(logit.offset, 0)
        self.assertAlmostEqual(option.score(logit, [8.5] * option.WIDTH), 0)
        self.assertLess(option.score(logit, [9] * option.WIDTH), 0)
        self.assertGreater(option.score(logit, [8] * option.WIDTH), 0)
        fixture(False)
        with self.assertRaisesRegex(SystemExit, 'no conditional direction'):
            self.run_quiet(option.fit_command, args)

    def export(self, salt, strength=0.5):
        (self.root / 'base').write_bytes(option.pack(strength, salt))
        return self.run_quiet(option.export_command, SimpleNamespace(
            candidate=str(self.root / 'candidate'), base=str(self.root / 'base'), out=str(self.root / 'arms')))[-1]

    def test_export_and_capture_learned(self):
        # Fake's x is opening+.5: z is -9.6 at the first thought and 9.4 or more later.
        candidate = dict(strength=0.5, offset=-10.0, limit=1.5, v=[0.25] + [0.0] * 3071, constant=0.3)
        credit.save(self.root / 'candidate', credit.canonical(candidate))
        with self.assertRaisesRegex(SystemExit, 'another strength'):
            self.export(bytes(16), 0.25)
        arms = [self.export(bytes([i]) * 16) for i in range(2)]
        self.assertLess(len(json.dumps(arms)), 1500)
        for i, arm in enumerate(arms):
            files = {k: self.root / 'arms' / f'{arm[k]}.option' for k in ('learned', 'constant', 'zero')}
            read = {k: option.read_policy(path.read_bytes()) for k, path in files.items()}
            for name, path in files.items():
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
                self.assertEqual(read[name][:2], (0.5, bytes([i]) * 16))
            self.assertEqual([option.score(read[k][2], [1.5]) for k in files], [-1.5, 0.3, 0])

        out = str(self.root / 'learned')
        args = SimpleNamespace(**vars(self.args) | dict(policies=str(self.root / 'arms'), out=out))
        self.rows[0]['policy'], self.rows[1]['policy'] = arms[0]['learned'], arms[0]['zero']
        self.save()
        with self.assertRaisesRegex(SystemExit, 'share a salt'):
            self.run_quiet(option.capture_command, args)
        self.rows[1]['policy'] = arms[1]['zero']
        self.save()
        self.run_quiet(option.capture_command, args)
        found = [[o['propensity'] for o in r['options']] for r in credit.read_lines(out)]
        self.assertEqual(found, [[option.chance(-1.5), option.chance(1.5)], [0.5, 0.5]])
        # The learner's score is that of P=1/2.
        with self.assertRaisesRegex(SystemExit, 'learned policy'):
            self.run_quiet(option.fit_command, SimpleNamespace(options=out, out=str(self.root / 'bad'), draws=9))

    def test_refuse_drift_even_on_resume(self):
        self.run_quiet(option.capture_command)
        self.rows[0]['live_dj'][1] = 'a' * 64
        self.save()
        with self.assertRaisesRegex(SystemExit, 'differs from live'):
            self.run_quiet(option.capture_command)

    def test_native_must_follow_the_policy(self):
        with patch.object(Fake, 'flip', -1), self.assertRaisesRegex(SystemExit, 'disagree on a sign'):
            self.run_quiet(option.capture_command)
        self.assertFalse(os.path.exists(self.args.out))


if __name__ == '__main__':
    unittest.main()
