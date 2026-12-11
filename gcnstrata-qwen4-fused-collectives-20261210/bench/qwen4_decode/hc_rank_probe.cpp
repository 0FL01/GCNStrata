// Reuse the retained actual-frame parser, guarded buffers and native baseline.
// The embedded old entry point is not called. This probe changes no old test.
#define main qwen4_hc_narrow_embedded_main
#include "hc_narrow_probe.cpp"
#undef main
#include "strata/kernels/qwen4_hc_rank.hpp"

namespace {
struct HcShard {
    std::vector<uint16_t> hd,hu;
    Buffer down{K::Qwen4HcRankLayout::down_bytes},up{K::Qwen4HcRankLayout::up_bytes};
    HcShard(const Weights& w,int rank):hd(64*D),hu(4*512*L) {
        for(int i=0;i<64;++i) std::copy_n(w.hd.begin()+size_t(rank*64+i)*D,D,hd.begin()+size_t(i)*D);
        for(int i=0;i<4*512;++i) {
            const int source=K::Qwen4HcRankLayout::up_source_row(rank,i);
            std::copy_n(w.hu.begin()+size_t(source)*L,L,hu.begin()+size_t(i)*L);
        }
        down.put(hd.data(),down.bytes);up.put(hu.data(),up.bytes);
    }
    void check()const {down.equals(hd.data(),hd.size()*2,"rank down byte proof");up.equals(hu.data(),hu.size()*2,"rank up byte proof");}
};

struct RankChain {
    int T,mask;bool inject;
    Weights& weights;Frame frame;
    Buffer sync{K::kFusedGrSyncWords*4};State reference;
    std::array<std::unique_ptr<State>,4> ranks;
    std::array<std::unique_ptr<HcShard>,4> shards;
    cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
    RankChain(int t,int pending,bool has_inject,Weights& w,const Frame& f)
        :T(t),mask(pending),inject(has_inject),weights(w),frame(f),reference(w,sync) {
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"rank HC stream");
        ck(cudaMemset(sync.data,0,sync.bytes),"rank HC sync zero");
        for(int r=0;r<4;++r) {ranks[r]=std::make_unique<State>(w,sync);shards[r]=std::make_unique<HcShard>(w,r);}
        upload(f);
    }
    ~RankChain() {
        if(stream)(void)cudaStreamSynchronize(stream);
        if(exec)(void)cudaGraphExecDestroy(exec);if(graph)(void)cudaGraphDestroy(graph);
        if(stream)(void)cudaStreamDestroy(stream);
    }
    void upload(const Frame& f) {
        ck(cudaStreamSynchronize(stream),"join rank before new actual payload");
        frame=f;frame.h[14]=mask;frame.h[15]=inject;
        reference.upload(frame);for(auto& r:ranks)r->upload(frame);
    }
    void reset() {reference.reset(stream);for(auto& r:ranks)r->reset(stream);}
    std::array<K::FusedGrArgs,8> args(int rank) {
        auto& s=*ranks[rank];std::array<K::FusedGrArgs,8> a{};
        const uint32_t bits=uint32_t(frame.h[16]);float eps;std::memcpy(&eps,&bits,4);
        for(int t=0;t<T;++t) {
            auto& x=a[t];x.R=s.r.as<float>()+t*D;x.R_out=s.r.as<float>()+t*D;x.apply=(mask>>t)&1;
            x.bo_prev=s.bo.as<float>()+t*N;x.inj_prev=s.ip.as<float>()+t*H;
            x.w_norm=weights.norm.as<float>();x.w_down=shards[rank]->down.as<uint16_t>();x.w_up=shards[rank]->up.as<uint16_t>();
            x.w_inject=inject?weights.inject.as<uint16_t>():nullptr;x.eps=eps;
            x.lo=s.lo.as<float>()+t*L;x.rs=s.rs.as<float>()+t*H;x.inject_out=s.io.as<float>()+t*H;x.mixed=s.mixed.as<float>()+t*N;
        }
        return a;
    }
    void gather(bool mixed) {
        const int stride=mixed?N:L,quarter=stride/4;
        for(int src=0;src<4;++src) for(int dst=0;dst<4;++dst) if(src!=dst) {
            auto* from=(mixed?ranks[src]->mixed.as<float>():ranks[src]->lo.as<float>())+src*quarter;
            auto* to=(mixed?ranks[dst]->mixed.as<float>():ranks[dst]->lo.as<float>())+src*quarter;
            ck(cudaMemcpy2DAsync(to,stride*4,from,stride*4,quarter*4,T,cudaMemcpyDeviceToDevice,stream),"whole-row local oracle gather");
        }
    }
    void own_columns(bool mixed) {
        ck(cudaStreamSynchronize(stream),"read independent owned-column phase");
        const int stride=mixed?N:L,quarter=stride/4;
        auto expected=(mixed?reference.mixed:reference.lo).words();
        for(int r=0;r<4;++r) {
            auto actual=(mixed?ranks[r]->mixed:ranks[r]->lo).words();
            for(int t=0;t<TM;++t) for(int i=0;i<stride;++i) {
                const uint32_t want=t<T && i/quarter==r?expected[t*stride+i]:PoisonWord;
                if(actual[t*stride+i]!=want)fail("rank phase wrote foreign/inactive column or changed native value");
                ++compared_words;
            }
        }
    }
    void launch(bool inspect=false) {
        reference.launch(T,0,stream);
        for(int r=0;r<4;++r) {auto a=args(r);if(!K::qwen4_hc_rank_begin(a.data(),T,r,ranks[r]->xn.as<float>(),stream))fail("rank begin admission");}
        if(inspect)own_columns(false);
        gather(false);
        for(int r=0;r<4;++r) {auto a=args(r);if(!K::qwen4_hc_rank_finish(a.data(),T,r,stream))fail("rank finish admission");}
        if(inspect)own_columns(true);
        gather(true);ck(cudaGetLastError(),"rank HC launches");
    }
    void check() {
        ck(cudaStreamSynchronize(stream),"rank HC completion");
        for(auto& row:ranks) {
            State& s=*row;
            const std::array<std::pair<Buffer*,Buffer*>,9> pairs={{{&s.r,&reference.r},{&s.lo,&reference.lo},
                {&s.rs,&reference.rs},{&s.io,&reference.io},{&s.mixed,&reference.mixed},{&s.xn,&reference.xn},
                {&s.original,&reference.original},{&s.bo,&reference.bo},{&s.ip,&reference.ip}}};
            for(const auto& [actual,expected]:pairs) {compare(actual->words(),expected->words(),"native rank HC");actual->guard();expected->guard();}
        }
        for(const auto& shard:shards)shard->check();weights.check();sync.guard();
    }
    void capture() {
        ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"capture complete rank chain");
        launch();ck(cudaStreamEndCapture(stream,&graph),"end complete rank chain");
        ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate rank chain");
    }
    void replay() {reset();ck(cudaGraphLaunch(exec,stream),"replay persistent rank oracle");check();}
};
}

int main(int argc,char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        if(argc!=5) {std::fprintf(stderr,"usage: hc_rank_probe PACK FIRST_LIST SECOND_LIST DEVICE\n");return 2;}
        const int device=number(argv[4],0,3);
        for(const char* key:{"STRATA_GR_V3","STRATA_GR_SPLIT","STRATA_Q4_HC_CHUNK4","STRATA_Q4_HC_DIRECT","STRATA_HC_PERSIST","STRATA_HC_Q8","STRATA_QFUSE"}) {
            const char* v=std::getenv(key);if(v && std::strcmp(v,"0"))fail(std::string("unqualified HC reference override ")+key);
        }
        auto first=load_list(argv[2]),second=load_list(argv[3]);if(first.size()!=second.size())fail("frame pair count");
        ck(cudaSetDevice(device),"select rank component device");K::fused_gr_check();K::fused_gr_set_fast(1);
        Pack pack(argv[1]);size_t cases=0;
        for(size_t i=0;i<first.size();++i) {
            const auto& a=*first[i];const auto& b=*second[i];
            if(a.t()!=8 || b.t()!=8 || a.layer()!=b.layer() || a.half()!=b.half() || a.h[10]==b.h[10] || a.values[R]==b.values[R] || a.values[NORM]!=b.values[NORM] || a.h[16]!=b.h[16])fail("two changed actual T8 frames with fixed weights required");
            Weights weights(pack,a);
            for(int T=1;T<=8;++T) for(int variant=0;variant<4;++variant) {
                const int mask=variant==0?0:variant==1?255:85;const bool inject=variant!=3;
                RankChain chain(T,mask,inject,weights,a);chain.reset();chain.launch(true);chain.check();chain.capture();
                chain.replay();chain.upload(b);chain.replay();chain.upload(a);chain.replay();++cases;
                std::printf("{\"kind\":\"hc_rank_case\",\"status\":\"PASS\",\"device\":%d,\"layer\":%d,\"half\":%d,\"T\":%d,\"pending_mask\":%d,\"inject\":%s,\"replicas\":4,\"A_B_A\":true,\"native_bits\":true,\"guards\":true}\n",device,a.layer(),a.half(),T,mask,inject?"true":"false");
            }
        }
        std::printf("{\"kind\":\"closure\",\"status\":\"PASS\",\"cases\":%zu,\"compared_words\":%zu,\"actual_frame_inputs\":true,\"pending_masks_explicitly_varied\":true,\"same_device_component\":true,\"cross_gpu_protocol_claim\":false,\"TG_claim\":false}\n",cases,compared_words);
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"hc_rank_probe: %s\n",e.what());return 1;}
}
