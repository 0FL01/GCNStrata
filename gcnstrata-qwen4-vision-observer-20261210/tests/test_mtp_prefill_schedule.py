"""CPU-only ownership/failure tests. No HIP library, GPU or native process is used."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests/prefill/mtp_schedule_fake_runtime"
INCLUDE = ROOT / "include"


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="mtp-schedule-cpu-")
        cls.path = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compile(self, name, source, fake=False):
        exe = self.path / name
        cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
               "-fsanitize=undefined", "-fno-omit-frame-pointer", "-pthread"]
        if fake:
            cmd += ["-I" + str(FAKE)]
        cmd += ["-I" + str(INCLUDE), str(source), "-o", str(exe)]
        built = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        return exe

    def run_case(self, exe, args=(), expected=0, extra_env=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
        env.update(extra_env or {})
        result = subprocess.run([str(exe), *args], text=True, capture_output=True, env=env, timeout=20)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        self.assertNotIn("runtime error:", result.stderr)
        return result

    def test_host_state_and_real_futures(self):
        exe = self.compile("host", ROOT / "tests/prefill/mtp_schedule_test.cpp")
        self.assertIn("PASS 8 host scheduling groups", self.run_case(exe).stdout)

    def test_production_backend_queued_dma_and_fatal_errors(self):
        exe = self.compile("backend", ROOT / "tests/prefill/mtp_schedule_device_test.cpp", fake=True)
        for name in ("off", "reject", "allocation", "reserve", "normal", "trace", "enqueue", "enqueue_throw"):
            with self.subTest(case=name):
                self.run_case(exe, (name,))
        for name in ("unretired", "get_device", "set_device", "restore", "copy", "sync", "query",
                     "event_record", "elapsed", "free", "event_destroy"):
            with self.subTest(case=name):
                result = self.run_case(exe, (name,), expected=1)
                self.assertIn("MTP prefill pipe:", result.stderr)

    def test_actual_startup_block_and_source_binding(self):
        generate = (ROOT / "src/program/generate.cpp").read_text()
        a = generate.index("        // Research-only completion scheduling.")
        b = generate.index("        // Separately gated diagnostic:", a)
        actual_startup = generate[a:b]
        prefill = (ROOT / "src/prefill/prefill.cpp").read_text()
        a = prefill.index("bool Prefill::snapshot_source(")
        b = prefill.index("\nbool Prefill::attach_loop", a)
        actual_source = prefill[a:b]
        src = self.path / "startup.cpp"
        src.write_text(STARTUP_TYPES + "\nnamespace strata::prefill {\n" + actual_source + "\n}\n" +
                       STARTUP_LOCALS + actual_startup + STARTUP_END)
        exe = self.compile("startup", src, fake=True)
        for case in range(25):
            with self.subTest(case=case):
                self.run_case(exe, (str(case),))
        for key in ("STRATA_MTP_PREFILL_SYNC", "STRATA_SPLIT_MTP_BATCH", "STRATA_MTP_PREFILL_PROFILE",
                    "STRATA_MTP_HIDDEN_CAPTURE", "STRATA_TEST_PAGEABLE", "STRATA_PREFILL_HELP"):
            for value in ("1", "", "00"):
                with self.subTest(key=key, value=value):
                    self.run_case(exe, ("25",), extra_env={key: value})


STARTUP_TYPES = r'''
#include "strata/program/mtp_prefill_schedule_device.hpp"
#include "strata/artifact/model_family.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <memory>
#include <vector>
using MtpScheduleMode=strata::program::mtp_schedule::Mode;
struct Geometry {
    int n_layers=40,n_embd=2048,n_expert=256,n_ff=512,hc=4,hc_lr=256,n_head=16,n_head_kv=2,head_dim=256;
    strata::ModelFamily family=strata::ModelFamily::Qwen4Exp;
};
namespace strata::core {
inline constexpr bool kQ4Lite=true;
struct ExpertCache {
    int owner=0,count=2560;bool duplicate=false,foreign=false;
    int64_t slots() const {return 2560;}
    int64_t resident() const {return count;}
    int32_t slot_of(int l,int e) const {
        if(foreign && l==39 && e==255) return 0;
        if(l/10!=owner) return -1;
        if(duplicate && l==39 && e==255) return 2558;
        return (l%10)*256+e;
    }
};
}
namespace strata::prefill {
inline bool cpu_share_on(){return false;}
inline bool split_help_env(){return false;}
struct Prefill {
    struct Impl {
        Geometry* g=nullptr;
        int device=3;int64_t T=4096,T_max=4096;
        bool borrowed=false,borrow_spill=false,f16_io=false;
        void *loop_plan=nullptr,*pp=nullptr,*help_pp=nullptr,*region=nullptr;
        float* R=nullptr;cudaStream_t cs=fake_cuda::stream;
        std::vector<void*> owned;
    };
    std::unique_ptr<Impl> impl_=std::make_unique<Impl>();
    Prefill* next_=nullptr;bool serial_stage_=false;void* helper_=nullptr;
    int64_t stage_lb_=30,stage_le_=40;
    bool snapshot_source(const float*&,int64_t&,int&) const;
};
}
struct Stage {int dev=0,lb=0,le=0;strata::core::ExpertCache cache;strata::prefill::Prefill sp;};
struct Options {
    int pipeline_windows=0,batch=0,spec=4,adapt_every=0,adapt_async=0;
    int64_t mtp_window=32768,kv_resident=0,max_context=350000,prefill_chunk=4096;
    bool batch_mtp=false,no_prefill_borrow=true,prefill_auto=false,prefill_head_alias=false,
         no_capture=false,no_token_graph=false,resident_cpu_experts=false;
    std::array<int,3> expert_cache_remote{};std::string kv="int8";
};
struct Peer {bool valid() const {return false;}};
struct PfPart {int first=-1,lent_chunk=0;std::vector<int> lent;};
'''
STARTUP_LOCALS = r'''
static int actual(int test) {
    Geometry g;Options o;Peer peer;std::string err;
    const bool native_pack=true,multi_gpu=true,split_auto=false,pipe=false,mtp_first=false,all_experts_resident=true;
    bool split_same=false,use_mtp=true;
    const int primary_device=0,n_stages=4,split_small=0;
    const void *remote_opt=nullptr,*fs_swap=nullptr;
    std::vector<int64_t> split_at{10,20,30};
    std::vector<PfPart> pf_parts;
    std::vector<int32_t> host_res(40*256);
    for(int i=0;i<40*256;++i) host_res[i]=i%2560;
    std::unique_ptr<void,decltype(&std::free)> source(std::aligned_alloc(256,134217728),&std::free);
    assert(source);
    strata::core::ExpertCache xcache;
    std::vector<std::unique_ptr<Stage>> stages;
    for(int i=1;i<4;++i) {
        auto st=std::make_unique<Stage>();st->dev=i;st->lb=i*10;st->le=(i+1)*10;st->cache.owner=i;
        auto& m=*st->sp.impl_;m.g=&g;m.region=source.get();m.R=static_cast<float*>(source.get());m.owned={m.R};
        stages.push_back(std::move(st));
    }
    strata::core::MtpDrafter mtp;
    MtpScheduleMode mtp_schedule_mode=test==17 ? MtpScheduleMode::off : MtpScheduleMode::snapshot_async;
    strata::program::mtp_schedule::DeviceBackend mtp_schedule_device(mtp);
    strata::program::mtp_schedule::Pipeline mtp_schedule(mtp_schedule_device,mtp_schedule_mode);
    auto& last=*stages.back()->sp.impl_;
    switch(test) {
        case 1:g.n_embd=2560;break;
        case 2:split_at[2]=31;break;
        case 3:stages.back()->dev=2;break;
        case 4:host_res.back()=-1;break;
        case 5:stages.back()->cache.duplicate=true;break;
        case 6:last.owned.clear();break;
        case 7:last.borrowed=true;break;
        case 8:last.T_max=2048;break;
        case 9:o.kv_resident=32768;break;
        case 10:o.pipeline_windows=2;break;
        case 11:o.adapt_async=1;break;
        case 12:pf_parts.push_back({0,0,{}});break;
        case 13:mtp.group=4;break;
        case 14:o.prefill_auto=true;break;
        case 15:xcache.foreign=true;break;
        case 16:g.n_head_kv=4;break;
        case 17:g.n_embd=1;stages.clear();break; // disabled never inspects unsupported state.
        case 18:split_same=true;break;
        case 19:use_mtp=false;break;
        case 20:stages.back()->cache.count=2559;break;
        case 21:last.f16_io=true;break;
        case 22:stages.back()->sp.helper_=source.get();break;
        case 23:last.R+=1;last.owned={last.R};break;
        case 24:g.family=strata::ModelFamily::Unknown;break;
    }
'''
STARTUP_END = r'''
    return 0;
}
int main(int argc,char** argv) {
    assert(argc==2);const int test=std::atoi(argv[1]);
    const int result=actual(test);
    assert(result==((test==0 || test==17) ? 0 : 1));
    assert(fake_cuda::allocs==(test==0 ? 1 : 0));
    assert(fake_cuda::allocs==fake_cuda::frees && fake_cuda::queue.empty() && fake_cuda::device==0);
}
'''

if __name__ == "__main__":
    unittest.main(verbosity=2)
