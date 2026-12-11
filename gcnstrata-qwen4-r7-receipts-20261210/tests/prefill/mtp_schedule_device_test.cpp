#include "strata/program/mtp_prefill_schedule_device.hpp"
#include <algorithm>
#include <cassert>
#include <memory>
#include <stdexcept>

namespace ms=strata::program::mtp_schedule;
using Owned=std::unique_ptr<float,decltype(&std::free)>;
static Owned allocation() {auto* p=static_cast<float*>(std::malloc(ms::kBytes));assert(p);return Owned(p,&std::free);}

int main(int argc,char** argv) {
    const std::string scenario=argc>1 ? argv[1] : "normal";
    auto source=allocation();auto foreign=allocation();
    std::string e;strata::core::MtpDrafter mtp;
    if(scenario=="off") {
        {ms::DeviceBackend b(mtp);assert(b.prepare(nullptr,0,-1,ms::Mode::off,false,e));}
        assert(fake_cuda::log.empty());return 0;
    }
    if(scenario=="reject") {
        ms::DeviceBackend b(mtp);
        assert(!b.prepare(nullptr,4096,3,ms::Mode::snapshot_async,false,e));
        assert(!b.prepare(source.get(),4095,3,ms::Mode::snapshot_async,false,e));
        assert(!b.prepare(source.get(),4096,2,ms::Mode::snapshot_async,false,e));
        mtp.group=4;assert(!b.prepare(source.get(),4096,3,ms::Mode::snapshot_async,false,e));
        assert(fake_cuda::log.empty());return 0;
    }
    if(scenario=="allocation" || scenario=="reserve") {
        fake_cuda::fail=scenario;
        {ms::DeviceBackend b(mtp);assert(!b.prepare(source.get(),4096,3,ms::Mode::snapshot_async,false,e));}
        assert(fake_cuda::allocs==fake_cuda::frees && fake_cuda::queue.empty() && fake_cuda::device==0);return 0;
    }
    const bool trace=scenario=="trace" || scenario=="query" || scenario=="event_record" ||
                     scenario=="event_destroy" || scenario=="elapsed";
    {
        ms::DeviceBackend b(mtp);assert(b.prepare(source.get(),4096,3,ms::Mode::snapshot_async,trace,e));
        assert(fake_cuda::allocs==1 && fake_cuda::bytes==ms::kBytes && fake_cuda::device==0);
        assert(fake_cuda::event_allocs==(trace ? 2 : 0));
        assert(!b.prepare(source.get(),4096,3,ms::Mode::snapshot_async,trace,e));e.clear();
        ms::Pipeline p(b,ms::Mode::snapshot_async);
        if(scenario=="unretired") {b.begin();assert(p.begin(0,8,e));return 90;}
        if(scenario=="get_device" || scenario=="set_device" || scenario=="restore") fake_cuda::fail=scenario;
        uint64_t bytes=0;
        assert(!b.snapshot(foreign.get(),8,0,bytes,e));
        assert(!b.snapshot(source.get(),4097,0,bytes,e));
        assert(!b.snapshot(source.get(),1,INT64_MAX,bytes,e));e.clear();
        if(scenario=="copy" || scenario=="sync") fake_cuda::fail=scenario;
        int64_t publications=0;
        auto publish=[&](int64_t rows,int64_t pos,std::string&) {
            assert(fake_cuda::queue.empty());assert(rows==8 && pos==0);++publications;return true;
        };
        b.begin();assert(p.begin(0,8,e));
        std::vector<uint32_t> expected(8*8192);
        for(size_t i=0;i<expected.size();++i) expected[i]=0x3f000000u+uint32_t(i);
        std::memcpy(source.get(),expected.data(),expected.size()*4);
        std::vector<int32_t> next{1,2,3,4,5,6,7,8};
        const auto expected_tokens=next;
        if(scenario=="enqueue" || scenario=="enqueue_throw" || scenario=="event_record") fake_cuda::fail=scenario;
        bool submitted=false,thrown=false;
        try{submitted=p.submit(source.get(),next.data(),8,0,false,publish,e);}
        catch(const std::runtime_error&){thrown=true;}
        assert(submitted==(scenario!="enqueue" && scenario!="enqueue_throw"));
        assert(thrown==(scenario=="enqueue_throw"));
        std::memset(source.get(),0,expected.size()*4);std::fill(next.begin(),next.end(),-1);
        assert(publications==0 && mtp.consumed.empty());
        if(scenario=="query" || scenario=="elapsed") fake_cuda::fail=scenario;
        const bool drained=p.finish(publish,e);
        assert(drained==(scenario!="enqueue"));
        assert(p.idle() && fake_cuda::queue.empty() && fake_cuda::device==0);
        assert(mtp.consumed==expected && mtp.tokens==expected_tokens);
        assert(publications==(submitted ? 1 : 0));
        b.report(ms::Mode::snapshot_async,p.counters(),drained,p.pending(),p.active());
        if(scenario=="free" || scenario=="event_destroy") fake_cuda::fail=scenario;
        if(scenario=="normal" || scenario=="trace") {
            mtp.first=32704;std::vector<int32_t> tk(4096,3);
            std::vector<uint32_t> tail(64*8192,0x3f9a43b1u);
            std::memcpy(source.get()+4032*8192,tail.data(),tail.size()*4);
            b.begin();assert(p.begin(28672,4096,e));
            assert(p.submit(source.get(),tk.data(),4096,28672,false,
                [](int64_t,int64_t,std::string&){return true;},e));
            assert(p.counters().copy_bytes==tail.size()*4);
            std::memset(source.get()+4032*8192,0,tail.size()*4);
            assert(p.finish([](int64_t n,int64_t pos,std::string&){return n==4096 && pos==28672;},e));
            assert(mtp.last_rows==4096 && mtp.last_pos==28672 && mtp.consumed==tail);
            b.begin();assert(p.begin(0,4096,e));
            assert(p.submit(source.get(),tk.data(),4096,0,false,
                [](int64_t,int64_t,std::string&){return true;},e));
            assert(p.counters().copy_bytes==0);
            assert(p.finish([](int64_t,int64_t,std::string&){return true;},e));
            assert(mtp.consumed.empty() && p.idle());
        }
    }
    assert(fake_cuda::allocs==fake_cuda::frees && fake_cuda::event_allocs==fake_cuda::event_frees);
    assert(fake_cuda::queue.empty() && fake_cuda::device==0);
    std::puts("PASS production device wrapper with queued CPU DMA (not a device numerical gate)");
}
