#pragma once
// Destructive scratch replay, not an accepting decoder. Restore the prompt
// checkpoint after each width; compare only committed rows and recurrent state.
void sb_replay(Session& z,const Tokens& ids) {
    constexpr int M=SplitHead::rows;
    int base=z.tokens.size();
    if(!z.split || !z.draft || !z.stages[0]->fork || z.batch<8 || !q8i::enabled ||
       !moe_detail::mx_plane || base+ids.size()>=size_t(z.ctx) || ids.size()<64)
        throw std::runtime_error("SB prerequisites");
    z.discard(); z.save();
    std::cerr<<"SBFLAGS "<<z.stages[0]->fuse<<" "<<use_wide<<" "<<moe_detail::mx_a8<<" "<<moe_detail::gate_detail::enabled<<"\n";
    float *inputs[4],*scores[4];
    top_detail::Best* picks[4];
    for(int d=0;d<4;d++) {
        auto& st=*z.stages[d]; st.select();
        auto* w=static_cast<WindowRoute*>(st.global.reserve(sizeof(WindowRoute)));
        HIP_OK(hipMemset(w->counters,0,sizeof(w->counters)));
        for(auto& b:st.blocks) if(b->moe) b->moe->window=w;
        q8i::workspace(st.fork->stream);
        inputs[d]=st.global.alloc(8*width); scores[d]=st.global.alloc(8*M);
        picks[d]=static_cast<top_detail::Best*>(st.global.reserve(8*(M/256+1)*sizeof(top_detail::Best)));
    }
    auto resource=[](const char* name,int n,auto kernel,int threads) {
        hipFuncAttributes a{}; int blocks;
        HIP_OK(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(kernel)));
        HIP_OK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,threads,0));
        std::cerr<<"RSC "<<name<<" "<<n<<" "<<a.numRegs<<" "<<a.sharedSizeBytes<<" "<<a.localSizeBytes<<" "<<blocks*threads/64<<"\n";
    };
#define RES(T) resource("q8",T,q8i::narrow<T>,256); resource("head",T,head_window<T>,256); resource("gdp",T,(gdp_detail::project<4,true,T>),256);
    SB_WIDTHS(RES)
#undef RES
    resource("gdp",1,(gdp_detail::project<4,true>),512);
    resource("q8",1,(q8i::prefetch<96,4,3>),256);
    resource("head",1,plane_detail::streamed<384>,256);
    resource("mx_up",0,(moe_detail::mx_a8?moe_detail::mx_single::window<true,true>:moe_detail::mx_single::window<true,false>),128);
    resource("mx_down",0,(moe_detail::mx_a8?moe_detail::mx_single::window<false,true>:moe_detail::mx_single::window<false,false>),256);
    resource("pair_up",0,(moe_detail::mx_single::project_rows<true,false,true>),128);
    resource("pair_down",0,(moe_detail::mx_single::project_rows<false,false,true>),256);
#define NEW(T) resource("chunk",T,(q8i::chunked<T,384>),256); resource("fixed128",T,(q8i::fixed<T,128>),256); resource("fixed96",T,(q8i::fixed<T,96>),256); resource("stream",T,head_stream<T>,256);
    NEW(2) NEW(3) NEW(4)
#undef NEW
    resource("gate_window",2,(moe_detail::gate_window<2,true>),64);
    resource("gate_window",3,(moe_detail::gate_window<3,true>),64);
    resource("gate_window",4,(moe_detail::gate_window<4,true>),64);
    resource("fixed48",2,(q8i::fixed<2,48>),256);
    resource("fixed48",3,(q8i::fixed<3,48>),256);
    resource("fixed48",4,(q8i::fixed<4,48>),256);
    resource("chain",1,moe_detail::mx_single::slot_chain<1>,1024);
    resource("chain",3,moe_detail::mx_single::slot_chain<3>,1024);
    resource("skinny",4,(head_stream<4,true,2>),256);
    resource("hist_pair",2,dsa_detail::pair_hist<2>,256);
    resource("att_pair",2,dsa_detail::pair_attend,512);
    resource("gate_pair",2,moe_detail::route_raw<true>,256);
    resource("bound_head",3,(head_stream<3,true>),256);
    resource("bound_head",4,(head_stream<4,true>),256);
    resource("gather",0,dsa_detail::gather_selected,64);
    resource("scores",3,dsa_detail::score_long<3>,128);
    resource("scores",4,dsa_detail::score_long<4>,128);
    resource("scores",2,dsa_detail::score_long<2>,128);
    resource("mqa",2,dsa_detail::attend_mqa<2>,64);
    resource("radix",2,(dsa_detail::refine<16,2,2>),256);
    z.stages[0]->select(); SBEvents events;
    std::vector<float> logits(8*vocab),gold(8*vocab),hidden(8*width);
    std::vector<std::vector<float>> states(9);
    std::array<std::unique_ptr<SBEvents>,4> traces;
    for(int d=0;d<4;d++) { z.stages[d]->select(); traces[d]=std::make_unique<SBEvents>(); }
    auto snapshot=[&](int count) {
        std::vector<float> v;
        for(auto& stage:z.stages) {
            stage->select();
            auto append=[&](float* ptr,size_t size){
                size_t start=v.size();v.resize(start+size);
                HIP_OK(hipMemcpy(v.data()+start,ptr,size*4,hipMemcpyDeviceToHost));
            };
            for(auto& b:stage->blocks) {
                for(auto h:b->l.states) append(h.ptr,h.count);
                for(auto h:b->l.caches) append(h.ptr+base*h.count,count*h.count);
            }
        }
        return v;
    };
    using Clock=std::chrono::steady_clock;
    auto us=[](auto t){return std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
    const char* modes=std::getenv("NEMO_SB_MODES");
    std::istringstream variants(modes?modes:"0");
    while(variants>>sb_mode) {
    std::cerr<<"MODE "<<sb_mode<<"\n";
    for(int n=1;n<=(modes?4:8);n++) {
        sb_window=n>1;
        int windows=std::min(40,int(ids.size())/n);
        z.stages[0]->select();
        auto& st0=*z.stages[0]; auto& b6=*st0.blocks[6]; auto s=st0.stream;
        for(int r=0;r<12;r++) {
            sb_events=&events;
            { SBTimer t("empty",s); }
            { SBTimer t("isolated_up",s); q8_batch(b6.moe->shared_up,b6.x,b6.y,3072,4096,n,s); }
            { SBTimer t("isolated_down",s); q8_batch(b6.moe->shared_down,b6.y,b6.x,4096,3072,n,s); }
            if(n<=4) {
                SBTimer timer("isolated_head",s);
                auto* q=static_cast<const plane_detail::Pair*>(z.split->part[0].w);
                auto* a=reinterpret_cast<const plane_detail::Inputs*>(b6.x);
#define BENCH(T) case T: if((sb_mode&524288) && T==4) head_stream<T,true,2><<<M/8,256,0,s>>>(q,a,scores[0]); else if(sb_mode&65536) head_stream<T,true><<<M/16,256,0,s>>>(q,a,scores[0]); else if(sb_mode&8) head_stream<T><<<M/16,256,0,s>>>(q,a,scores[0]); else head_window<T><<<M/8,256,0,s>>>(q,a,scores[0]); break;
                switch(n) { case 1: q8_plane(q,b6.x,scores[0],width,M,s); break; BENCH(2) BENCH(3) BENCH(4) }
#undef BENCH
            }
            HIP_OK(hipStreamSynchronize(s)); sb_events=nullptr; events.print(n);
        }
        for(int i=0;i<windows;i++) {
            int j=i*n;
            double times[5];
            auto edge=[&](int d){return z.pinned+d*z.batch*wide;};
            auto* out=z.previous+width;
            bool profile=i>=windows-16;
            sb_block_only=profile && i<windows-10;
            for(int d=0;d<4;d++) {
                auto& st=*z.stages[d]; st.select();
                if((sb_mode&1048576) && profile && n<=2) {
                    sb_detail=sb_block_only?1:2;
                    if(!d || sb_block_only) sb_events=traces[d].get();
                } else if(profile && !d) sb_events=&events;
                auto start=Clock::now();
                st.step(ids.data()+j,base+j,n,d?edge(d-1):nullptr,d==3?out:edge(d),true);
                times[d]=us(start);
                if(sb_events) { sb_events->print(sb_block_only?-n:n); sb_events=nullptr; }
                sb_detail=0;
            }
            auto start=Clock::now();
            for(int d=0;d<4;d++) {
                z.stages[d]->select(); auto& p=z.split->part[d]; auto s=p.stream;
                HIP_OK(hipMemcpyAsync(inputs[d],out,n*width*4,hipMemcpyHostToDevice,s));
                if(n==1) q8_plane(p.w,inputs[d],scores[d],width,M,s);
#define HEAD(T) case T: head_window<T><<<M/8,256,0,s>>>(static_cast<const plane_detail::Pair*>(p.w),reinterpret_cast<const plane_detail::Inputs*>(inputs[d]),scores[d]); break;
#define STREAM(T) case T: if(sb_mode&65536) head_stream<T,true><<<M/16,256,0,s>>>(static_cast<const plane_detail::Pair*>(p.w),reinterpret_cast<const plane_detail::Inputs*>(inputs[d]),scores[d]); else head_stream<T><<<M/16,256,0,s>>>(static_cast<const plane_detail::Pair*>(p.w),reinterpret_cast<const plane_detail::Inputs*>(inputs[d]),scores[d]); break;
                else if((sb_mode&524288) && n==4) head_stream<4,true,2><<<M/8,256,0,s>>>(static_cast<const plane_detail::Pair*>(p.w),reinterpret_cast<const plane_detail::Inputs*>(inputs[d]),scores[d]);
                else if((sb_mode&8) && n<=4) switch(n) { STREAM(2) STREAM(3) STREAM(4) }
                else switch(n) { SB_WIDTHS(HEAD) }
#undef STREAM
#undef HEAD
            }
            auto* best=reinterpret_cast<top_detail::Best*>(edge(0));
            for(int d=0;d<4;d++) {
                z.stages[d]->select(); auto s=z.split->part[d].stream;
                top_detail::reduce<<<n*M/1024,256,0,s>>>(scores[d],picks[d]);
                auto* results=picks[d]+n*M/256;
                for(int t=0;t<n;t++) top_detail::finish<M><<<1,64,0,s>>>(picks[d]+t*M/256,results+t);
                HIP_OK(hipMemcpyAsync(best+n*d,results,n*sizeof(*best),hipMemcpyDeviceToHost,s));
            }
            for(int d=0;d<4;d++) { z.stages[d]->select(); HIP_OK(hipStreamSynchronize(z.split->part[d].stream)); }
            times[4]=us(start);
            if(!profile) { std::cerr<<"T "<<n<<" "<<i; for(double t:times) std::cerr<<" "<<t; std::cerr<<"\n"; }
            if((n==1 && i<8) || !i) {
                for(int d=0;d<4;d++) {
                    z.stages[d]->select();
                    HIP_OK(hipMemcpy2D(logits.data()+d*M,vocab*4,scores[d],M*4,M*4,n,hipMemcpyDeviceToHost));
                }
                if(n==1) {
                    states[i+1]=snapshot(i+1);
                    std::copy_n(logits.data(),vocab,gold.data()+i*vocab);
                    std::copy_n(out,width,hidden.data()+i*width);
                } else {
                    auto actual=snapshot(n);
                    auto diff=[](auto* a,auto* b,size_t count){size_t bad=0; for(size_t k=0;k<count;k++) bad+=std::memcmp(a+k,b+k,4)!=0; return bad;};
                    std::cerr<<"CHECK "<<n<<" "<<diff(out,hidden.data(),n*width)<<" "<<diff(logits.data(),gold.data(),n*vocab)<<" "<<diff(actual.data(),states[n].data(),actual.size())<<"\n";
                }
            }
        }
        sb_block_only=false;
        z.tokens.push_back(ids[0]); // force restore even though replay bypasses commit()
        z.rewind(base);
    }
    }
    for(int d=0;d<4;d++) { z.stages[d]->select(); traces[d].reset(); }
    z.stages[0]->select();
    sb_mode=0;
    sb_window=false;
}
