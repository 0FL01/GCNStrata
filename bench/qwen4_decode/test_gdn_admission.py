"""Compile the actual CLI and verifier admission blocks; no device execution."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class GdnAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('c++')
        if not compiler:
            raise RuntimeError('Host C++ compiler required')
        cli = (ROOT / 'src/program/generate.cpp').read_text()
        begin = cli.index('    const auto& dense_config=dense_w4::config();const bool dense_on=')
        early = cli[begin:cli.index('    const char* fixed26_env =', begin)]
        begin = cli.index('    if(dense_on){\n        const auto enabled=')
        late = cli[begin:cli.index('    if (affine_on) {', begin)]
        verifier = (ROOT / 'src/core/verify.cpp').read_text()
        begin = verifier.index('    if (qwen4_affine_gu::requested() || qwen4_dense_w4::requested()) {')
        guard = verifier[begin:verifier.index('    if (qwen4_affine_gu::requested()) {', begin)]
        program = r'''
#include "strata/core/qwen4_dense_w4_profile.hpp"
#include <cstdio>
#include <string_view>
#include <utility>
namespace strata::core { inline bool kQ4Lite=true; }
using namespace strata::core;
namespace dense_w4=qwen4_dense_w4;
namespace affine_gu=qwen4_affine_gu;
bool gfx906_opt_in(const char* key) {
    const char* v=std::getenv(key);return v && *v && std::strcmp(v,"0");
}
bool g_side_mixer() { return gfx906_opt_in("STRATA_SIDE_MIXER"); }
struct Qwen4EpWindow { static bool requested() {return gfx906_opt_in("STRATA_Q4_EP_WINDOW");} };
struct Qwen4EpHelper { static bool requested() {return gfx906_opt_in("STRATA_Q4_EP_HELPER");} };
struct Qwen4DensePeers { static bool requested() {return gfx906_opt_in("STRATA_Q4_DENSE_PEERS");} };
bool actual_verifier(std::string_view bad, std::string& err) {
    struct {int n_layers=40,n_embd=2048,n_expert=256,n_ff=512;} g;
    int max_t_=8;
    bool all_resident_=true,split_=false,batch_rec_=false,loop_steps_=false,always_publish_=false;
    bool ext_stream_=false,remote_opt_=false,adapt_gate_=false,df_branch_=false;
    int scratch;
    void* affine_xq_=affine_gu::requested()?&scratch:nullptr;
    void* dense_qkv_xq_=&scratch;
    if(bad=="capacity1") max_t_=1;
    if(bad=="capacity9") max_t_=9;
    if(bad=="resident") all_resident_=false;
    if(bad=="dense_scratch") dense_qkv_xq_=nullptr;
    if(bad=="affine_scratch") affine_xq_=nullptr;
    if(bad=="layers") g.n_layers=39;
    if(bad=="embd") g.n_embd=4096;
    if(bad=="experts") g.n_expert=255;
    if(bad=="ff") g.n_ff=1024;
    if(bad=="family") kQ4Lite=false;
    for(auto p:{std::pair{"split",&split_},{"batch",&batch_rec_},{"loop",&loop_steps_},
                {"publish",&always_publish_},{"stream",&ext_stream_},{"remote",&remote_opt_},
                {"adapt",&adapt_gate_},{"branch",&df_branch_}}) if(bad==p.first) *p.second=true;
''' + guard + r'''
    return true;
}
int main(int argc,char** argv) {
    const std::string_view bad=argc>1?argv[1]:"";
    if(bad.substr(0,2)=="v:") {
        std::string err;
        const bool ok=actual_verifier(bad.substr(2),err);
        if(!ok) std::fprintf(stderr,"%s\n",err.c_str());
        return ok?0:3;
    }
''' + early + r'''
    (void)affine_on;
    struct {
        bool serve=true,batch=false,spec_split=false,split_skip_if_fits=false,stream_token=true;
        bool no_prefill_borrow=true,prefill_auto=false,expert_cache_per_layer=false,adapt_async=false;
        bool pcie_frac_auto=false,remote_expert_opt=false,resident_cpu_experts=false,cpu_oracle_q8_0=false;
        bool pool_measure=false,graph_only=false,gpu_only_full=false,gpu_stages=false,no_capture=false;
        bool no_token_graph=false,no_pool=false,suffix_draft=false,lookup_chain=false;
        int pipeline_windows=0,spec=8,prefill_chunk=1024,expert_cache=10240,adapt_every=0;
        int peer_device=-1,resident_budget=0;
        double pcie_frac=0;
        std::string native_preset="qwen4",native_dense_gguf="dense.gguf",expert_profile="resident";
        std::vector<int> dump_layers,dump_halves;
    } o;
    bool multi_gpu=true,split_auto=false,split_same=false,remote_caches=false,fixed26=false;
    bool reserve512_diagnostic=false,memory_policy_audit=false;
    int primary_device=0;
    std::vector<int64_t> split_at={10,20,30};
    std::vector<int> split_devs={1,2,3};
    if(bad=="pp4") split_at={9,20,30};
    if(bad=="owners") split_devs={1,3,2};
    if(bad=="serve") o.serve=false;
    if(bad=="capacity") o.spec=1;
    if(bad=="native") o.native_preset.clear();
    if(bad=="borrow") o.no_prefill_borrow=false;
    if(bad=="mutable") o.adapt_every=1;
    if(bad=="capture") o.no_capture=true;
''' + late + r'''
    return 0;
}
'''
        cls.temp = tempfile.TemporaryDirectory(prefix='gdn-admission-')
        cls.addClassCleanup(cls.temp.cleanup)
        path = Path(cls.temp.name)
        (path / 'case.cpp').write_text(program)
        cls.executables = {}
        for gfx906 in (False, True):
            exe = path / ('gfx906' if gfx906 else 'other')
            command = [compiler, '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
                       '-I', str(ROOT / 'include'), str(path / 'case.cpp'), '-o', str(exe)]
            if gfx906:
                command.append('-DSTRATA_HIP_GFX906=1')
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            cls.executables[gfx906] = exe

    def run_case(self, bad='', expert='0', gfx906=True, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}
        env.update(STRATA_Q4_DENSE_W4='gdn-qkv', STRATA_Q4_W4A4=expert,
                   STRATA_VERIFY_ALL_RESIDENT='1')
        env.update(extra)
        return subprocess.run([str(self.executables[gfx906]), bad], env=env,
                              capture_output=True, text=True)

    def test_cli_profiles_and_architecture(self):
        for expert in ('0', 'g16-g32pp'):
            with self.subTest(expert=expert):
                self.assertEqual(self.run_case(expert=expert).returncode, 0)
                self.assertEqual(self.run_case(expert=expert, gfx906=False).returncode, 2)
        for expert in ('1', 'g16', 'g16-g32pp-coeff16', 'g16-g32pp-front32',
                       'g16-g32pp-front32-coeff16', 'unknown'):
            with self.subTest(expert=expert):
                self.assertEqual(self.run_case(expert=expert).returncode, 2)

    def test_cli_owner_state_and_composition_guards(self):
        for expert in ('0', 'g16-g32pp'):
            for bad in ('pp4', 'owners', 'serve', 'capacity', 'native', 'borrow', 'mutable', 'capture'):
                with self.subTest(expert=expert, bad=bad):
                    result = self.run_case(bad, expert)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn('dense W4 admission refused', result.stderr)
            for env in ({'STRATA_VERIFY_ALL_RESIDENT': '0'}, {'STRATA_Q4_HC_W8A8': '1'},
                        {'STRATA_Q4_HC_W8A8': 'suspicious'}, {'STRATA_QWEN4_TREE': '1'},
                        {'STRATA_SIDE_MIXER': '1'}, {'STRATA_DF_BRANCH': '1'}):
                with self.subTest(expert=expert, env=env):
                    self.assertEqual(self.run_case(expert=expert, **env).returncode, 2)
            self.assertEqual(self.run_case(expert=expert, STRATA_Q4_HC_W8A8='0').returncode, 0)

    def test_actual_verifier_guard_without_affine_scratch(self):
        self.assertEqual(self.run_case('v:affine_scratch').returncode, 0)
        self.assertEqual(self.run_case('v:affine_scratch', 'g16-g32pp').returncode, 3)
        for expert in ('0', 'g16-g32pp'):
            self.assertEqual(self.run_case('v:', expert).returncode, 0)
            for bad in ('capacity1', 'capacity9', 'resident', 'dense_scratch', 'layers', 'embd',
                        'experts', 'ff', 'family', 'split', 'batch', 'loop', 'publish',
                        'stream', 'remote', 'adapt', 'branch'):
                with self.subTest(expert=expert, bad=bad):
                    result = self.run_case('v:' + bad, expert)
                    self.assertEqual(result.returncode, 3)
                    self.assertIn('immutable resident main40 owners', result.stderr)
            for key in ('STRATA_QWEN4_TREE', 'STRATA_SIDE_MIXER', 'STRATA_Q4_EP_WINDOW',
                        'STRATA_Q4_EP_HELPER', 'STRATA_Q4_DENSE_PEERS'):
                with self.subTest(expert=expert, key=key):
                    self.assertEqual(self.run_case('v:', expert, **{key: '1'}).returncode, 3)


if __name__ == '__main__':
    unittest.main()
