#pragma once
#include <type_traits>
// nemo-route --graph WEIGHTS DEVICE [DEVICE ...] (independent single-GPU runs).
// Like the span control at 775b0f45: 16 distinct residuals, one GDP trajectory.
// Only addresses are specialized. Expert selection still runs on every replay.
namespace island {
using namespace nemo;
constexpr int frames=16, layers=4;
using Clock=std::chrono::steady_clock;
using Words=std::vector<uint32_t>;
using Blocks=std::array<std::unique_ptr<Block>,layers>;
enum Arm { stock, record, serial, line, dag, arms };
constexpr const char* names[]={"stock","record","serial","graph-line","graph-dag"};

// Block::step without hipExtLaunchKernel stop events: capture needs explicit
// record/wait edges. MoE::route's null-event expand is the same B24 prefetch.
// With no fork, issue those same kernels serially in host submission order.
void ordinary(Block& b,float* r,Pending& p,hipStream_t s,Fork* f) {
    pending_norm(r,p,b.mixer->read,b.mixer->gain,b.x,b.sc_read,b.sc_gain,b.shortcut,s);
    if(b.moe) {
        if(f) {
            HIP_OK(hipEventRecord(f->ready,s));
            f->start();
        }
        b.moe->route(b.shortcut,f?f->stream:s);
        if(f) HIP_OK(hipEventRecord(f->done,f->stream));
    }
    b.gdp->run(b.x,b.y,0,s);
    p={b.y,nullptr,b.mixer->write,b.mixer->retain};
    if(b.moe) {
        pending_norm(r,p,b.ffn->read,b.ffn->gain,b.x,nullptr,nullptr,nullptr,s);
        b.moe->finish(b.x,b.y,s,f?f->done:nullptr,false);
        p={b.y,b.moe->routed,b.ffn->write,b.ffn->retain};
    }
    HIP_OK(hipGetLastError());
}

// Reject a lost branch, accidental serialization or a missing join before
// submitting any replay. B15..17 each have a norm then 8 route and 6 main
// kernels. The next norm consumes both. B18 is GDP only; flush ends the DAG.
void audit(hipGraph_t graph,bool parallel) {
    size_t n=0;
    HIP_OK(hipGraphGetNodes(graph,nullptr,&n));
    if(n!=3*15+4+1) throw std::runtime_error("unexpected island node count "+std::to_string(n));
    std::vector<hipGraphNode_t> nodes(n);
    HIP_OK(hipGraphGetNodes(graph,nodes.data(),&n));
    std::map<hipGraphNode_t,std::vector<hipGraphNode_t>> children;
    hipGraphNode_t root=nullptr;
    for(auto node:nodes) {
        hipGraphNodeType type;
        HIP_OK(hipGraphNodeGetType(node,&type));
        if(type!=hipGraphNodeTypeKernel) throw std::runtime_error("non-kernel island node");
        size_t count=0;
        HIP_OK(hipGraphNodeGetDependencies(node,nullptr,&count));
        if(!count) {
            if(root) throw std::runtime_error("multiple island roots");
            root=node;
        } else {
            std::vector<hipGraphNode_t> deps(count);
            HIP_OK(hipGraphNodeGetDependencies(node,deps.data(),&count));
            for(auto parent:deps) children[parent].push_back(node);
        }
    }
    auto walk=[&](hipGraphNode_t node,size_t steps) {
        while(steps--) {
            if(children[node].size()!=1) throw std::runtime_error("broken island chain");
            node=children[node][0];
        }
        return node;
    };
    if(parallel) for(int j=0;j<3;++j) {
        auto& branches=children[root];
        if(branches.size()!=2) throw std::runtime_error("missing island fork");
        auto a=walk(branches[0],6), b=walk(branches[1],6);
        // One path has arrived at the join; the other is two kernels behind.
        if(children[a].size()==1 && walk(a,2)==b) root=b;
        else if(children[b].size()==1 && walk(b,2)==a) root=a;
        else throw std::runtime_error("missing island join");
    }
    if(!children[walk(root,parallel?4:n-1)].empty()) throw std::runtime_error("unexpected island tail");
}

struct Replay {
    hipGraphExec_t exec{};
    ~Replay() { if(exec) (void)hipGraphExecDestroy(exec); }
    template<class Issue> void capture(hipStream_t s,bool parallel,Issue issue) {
        hipGraph_t graph=nullptr;
        HIP_OK(hipStreamBeginCapture(s,hipStreamCaptureModeRelaxed));
        try { issue(); }
        catch(...) {
            (void)hipStreamEndCapture(s,&graph);
            if(graph) (void)hipGraphDestroy(graph);
            throw;
        }
        HIP_OK(hipStreamEndCapture(s,&graph));
        std::unique_ptr<std::remove_pointer_t<hipGraph_t>,decltype(&hipGraphDestroy)> guard(graph,&hipGraphDestroy);
        audit(graph,parallel);
        HIP_OK(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    }
};

void append(Words& words,const float* ptr,size_t count) {
    const size_t start=words.size();
    words.resize(start+count);
    HIP_OK(hipMemcpy(words.data()+start,ptr,count*sizeof(float),hipMemcpyDeviceToHost));
    for(size_t i=start;i<words.size();++i)
        if((words[i]&0x7f800000u)==0x7f800000u) throw std::runtime_error("nonfinite island state");
}

struct Timing { double submit,wall; };
void run(Model& model,int device) {
    HIP_OK(hipSetDevice(device));
    int version=0;
    HIP_OK(hipRuntimeGetVersion(&version));
    std::printf("device=%d HIP=%d B15..18 single GPU, %d rows, alternating GDP banks\n",device,version,frames);
    hipStream_t s;
    HIP_OK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    std::unique_ptr<std::remove_pointer_t<hipStream_t>,decltype(&hipStreamDestroy)> stream(s,&hipStreamDestroy);
    Layer pool(model,"",1);
    auto scratch=pool.alloc(scratch_words), buf=pool.alloc(3*tile_rows*width), r=pool.alloc(frames*wide);
    Blocks blocks;
    for(int j=0;j<layers;++j) {
        auto& b=blocks[j];
        b=std::make_unique<Block>(model,15+j,1,scratch,buf);
        if(!b->gdp || bool(b->moe)!=(j<3) || b->l.states.size()!=2) throw std::runtime_error("unexpected island layout");
        auto& g=*b->gdp;
        g.bank_history[0]=g.history; g.bank_matrix[0]=g.matrix;
        g.bank_history[1]=pool.alloc(b->l.states[0].count);
        g.bank_matrix[1]=pool.alloc(b->l.states[1].count);
    }
    Fork eager;
    // Distinct capture branches avoid redundant stream-order edges between
    // consecutive routers. The previous join already orders the next fork.
    Fork captured[layers-1];
    Replay graphs[2][frames];
    auto issue=[&](Arm arm,int t,bool capture=false) {
        Pending p;
        auto row=r+t*wide;
        for(int j=0;j<layers;++j) {
            auto& b=blocks[j];
            b->gdp->ring_open(t%2,1-t%2);
            if(arm==stock) b->step(row,t,s,&eager,p);
            else {
                Fork* branch=nullptr;
                if(arm==record && b->moe) branch=capture?&captured[j]:&eager;
                ordinary(*b,row,p,s,branch);
            }
        }
        flush(row,p,s);
        HIP_OK(hipGetLastError());
    };
    std::vector<float> input(frames*wide);
    auto fill=[&](unsigned seed) {
        std::mt19937 rng(seed);
        for(float& x:input) x=std::uniform_real_distribution<float>(-1.f,1.f)(rng);
    };
    Words reference;
    auto trial=[&](Arm arm,bool fenced,bool prefixes=false) {
        for(auto& b:blocks) for(int k=0;k<2;++k) {
            auto& g=*b->gdp;
            HIP_OK(hipMemset(g.bank_history[k],0,b->l.states[0].count*sizeof(float)));
            HIP_OK(hipMemset(g.bank_matrix[k],0,b->l.states[1].count*sizeof(float)));
        }
        HIP_OK(hipMemcpy(r,input.data(),input.size()*sizeof(float),hipMemcpyHostToDevice));
        HIP_OK(hipDeviceSynchronize());
        Words actual;
        auto state=[&](int k) {
            for(auto& b:blocks) {
                append(actual,b->gdp->bank_history[k],b->l.states[0].count);
                append(actual,b->gdp->bank_matrix[k],b->l.states[1].count);
            }
        };
        Clock::duration submitted{};
        auto start=Clock::now();
        for(int t=0;t<frames;++t) {
            auto begin=Clock::now();
            if(arm>=line) HIP_OK(hipGraphLaunch(graphs[arm-line][t].exec,s));
            else issue(arm,t);
            submitted+=Clock::now()-begin;
            if(fenced) HIP_OK(hipStreamSynchronize(s));
            if(prefixes) state(1-t%2);
        }
        if(!fenced) HIP_OK(hipStreamSynchronize(s));
        auto elapsed=Clock::now()-start;
        append(actual,r,frames*wide);
        state(0); state(1);
        if(reference.empty()) reference=std::move(actual);
        else if(actual!=reference) {
            auto it=std::mismatch(actual.begin(),actual.end(),reference.begin(),reference.end());
            throw std::runtime_error(std::string(names[arm])+" mismatch at word "+std::to_string(it.first-actual.begin()));
        }
        using Us=std::chrono::duration<double,std::micro>;
        return Timing{Us(submitted).count()/frames,Us(elapsed).count()/frames};
    };
    fill(1937);
    for(auto arm:{stock,record,serial}) trial(arm,false);
    for(auto arm:{line,dag}) {
        auto start=Clock::now();
        for(int t=0;t<frames;++t) graphs[arm-line][t].capture(s,arm==dag,[&] {
            issue(arm==dag?record:serial,t,true);
        });
        std::printf("%s nodes=50 diamonds=%d capture_audit_instantiate_ms=%.3f\n",names[arm],arm==dag?3:0,
                    std::chrono::duration<double,std::milli>(Clock::now()-start).count());
        trial(arm,false);
    }
    // Change data under the captured pointers. Check every committed prefix
    // separately, then time without intermediate copies and verify both banks.
    fill(906);
    reference.clear();
    for(int a=0;a<arms;++a) trial(Arm(a),true,true);
    std::printf("all prefixes exact words=%zu\n",reference.size());
    fill(1937);
    reference.clear();
    trial(stock,false);
    for(bool fenced:{false,true}) {
        std::vector<double> submit[arms],wall[arms];
        for(int round=0;round<10;++round) for(int i=0;i<arms;++i) {
            auto arm=Arm((round/2+(round%2?arms-1-i:i))%arms);
            auto time=trial(arm,fenced);
            submit[arm].push_back(time.submit);
            wall[arm].push_back(time.wall);
        }
        auto median=[](auto& v) { std::sort(v.begin(),v.end()); return (v[4]+v[5])/2; };
        for(int a=0;a<arms;++a)
            std::printf("device=%d %s %s exact_words=%zu median_submit_us=%.2f median_wall_us=%.2f\n",
                        device,fenced?"per-row-fence":"queued",names[a],reference.size(),median(submit[a]),median(wall[a]));
    }
}
} // namespace island
