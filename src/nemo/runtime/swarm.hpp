#pragma once
// Inside nemo. A swarm owns the spare GDP banks, not another model. The
// primary retains its full checkpoint/RAM lineage. A stage only changes view
// after its previous consumer has fenced; other stages can keep progressing.
#include "../swarm_loan.hpp"
#include "../swarm_mtp.hpp"
struct Swarm {
    using Clock=std::chrono::steady_clock;
    struct Buffer {
        float* p=nullptr;
        int owner=-1;
        void alloc(int d,size_t words) {
            owner=d;
            HIP_OK(hipMalloc(&p,words*sizeof(float)));
        }
        ~Buffer() { if(p) { (void)hipSetDevice(owner); (void)hipFree(p); } }
    } kv[2][4];
    struct Binding {
        Block* b=nullptr;
        float *a,*z;
        void apply() const {
            if(b->gdp) {
                b->gdp->history=a; b->gdp->matrix=z; Stage::publish(*b);
            } else {
                b->dsa->cache=b->l.caches[0].ptr=a;
                b->dsa->index=b->l.caches[1].ptr=z;
            }
        }
    };
    struct Lane {
        std::vector<Binding> view[4];
        Tokens ids;
        std::vector<float> logits=std::vector<float>(vocab);
        std::array<float,width> hidden;
        std::unique_ptr<SwarmMtp> mtp;
        engram::Context suffix{};
        void bind(int d) const { for (auto& b:view[d]) b.apply(); }
    } lane[3];
    Session& s;
    int count;
    std::unique_ptr<SwarmLoan> loan;
    static void need(bool ok) { if(!ok) throw std::runtime_error("invalid swarm transition"); }
    explicit Swarm(Session& session,int c):s(session),count(c) {
        need((c==2 || c==3) && s.ctx==500000 && s.helix && s.stages[0]->visual.rows.empty() &&
             !s.tokens.empty() && s.batch>=tile_rows && s.profile==Profile::Off);
        s.discard();
        if(s.device_winner>=0) s.materialize();
        s.split->anticipate=false;
        for (auto& t:s.stages) { t->select(); HIP_OK(hipDeviceSynchronize()); need(t->clean()); }
        if(c==3) loan=std::make_unique<SwarmLoan>(s);
        lane[0].ids=s.tokens;
        lane[0].logits=s.scores;
        std::copy_n(s.previous,width,lane[0].hidden.data());
        lane[0].suffix=s.committed_suffix();
        for (int j=1;j<c;++j) lane[j].mtp=std::make_unique<SwarmMtp>(s);
        for (int d=0;d<4;++d) {
            auto& stage=*s.stages[d];stage.select();
            for(int j=0;j<c;++j) {
                // On interior GPUs borrow one of two index tables per lane.
                size_t words=0;
                const bool borrow=loan && d>0 && d<3;
                for(auto& b:stage.blocks) if(b->dsa)
                    for(auto h:b->l.caches) words+=h.count*s.ctx;
                if(borrow) words-=s.ctx*dsa_detail::index_stride;
                float* ptr=nullptr;
                if(j) {auto& buf=kv[j-1][d];buf.alloc(d,words); ptr=buf.p;}
                int attention=0;
                for(auto& b:stage.blocks) {
                    if (b->gdp) {
                        auto& g=*b->gdp;
                        need(!g.speculative && g.trial<0 && g.held<0);
                        int bank=(g.committed+j)%Helix::banks(d);
                        auto a=g.bank_history[bank],z=g.bank_matrix[bank];
                        need(a && z);
                        if(j) {
                            HIP_OK(hipMemsetAsync(a,0,b->l.states[0].count*4,stage.stream));
                            HIP_OK(hipMemsetAsync(z,0,b->l.states[1].count*4,stage.stream));
                        }
                        lane[j].view[d].push_back({b.get(),a,z});
                    } else if(b->dsa) {
                        float *a=b->dsa->cache,*z=b->dsa->index;
                        if(j) {
                            a=ptr;ptr+=b->l.caches[0].count*s.ctx;
                            if(borrow && !attention) z=loan->index(d,j-1);
                            else {z=ptr;ptr+=b->l.caches[1].count*s.ctx;}
                        }
                        ++attention;
                        lane[j].view[d].push_back({b.get(),a,z});
                    }
                }
                need(attention==2 && (!j || ptr==kv[j-1][d].p+words));
            }
            HIP_OK(hipStreamSynchronize(stage.stream));
        }
    }
    // At a global boundary install a complete target view for D/J or PP.
    void install(int j) {
        auto& l=lane[j];
        for(int d=0;d<4;++d) l.bind(d);
        s.tokens=l.ids; s.scores=l.logits; s.device_winner=-1;
        s.suffix=l.suffix; s.suffix_prefix=l.ids.size();
        std::copy_n(l.hidden.data(),width,s.previous);
    }
    void append(int j,const Tokens& prompt) {
        need(j>0 && j<count && !prompt.empty() && prompt.size()+lane[j].ids.size()<=size_t(s.ctx));
        auto& l=lane[j];install(j);
        s.redirect=[&l](const float* h,const int* ids,int pos,int n){l.mtp->append(h,ids,pos,n);};
        for(size_t i=0;i<prompt.size();) {
            int n=std::min<size_t>(s.chunk,prompt.size()-i);
            s.forward(prompt.data()+i,n);
            i+=n;
        }
        s.redirect={};s.materialize();
        l.logits=s.scores;l.ids=s.tokens;l.suffix=s.committed_suffix();
        std::copy_n(s.previous,width,l.hidden.data());
        install(0);
    }
    void restore() {
        install(0);s.discard();
        s.committed().reset_copy_index();s.committed().lexical_window();
        s.split->ranked=s.split->current=s.split->partial=false;
        loan.reset();
    }
    void digest(int j) {
        need(j>=0 && j<count && !lane[j].ids.empty());
        install(j);
        std::string target=s.state_digest();
        auto* m=lane[j].mtp.get();
        if(m) need(size_t(m->rows+1)==s.tokens.size());
        std::string draft=s.state_digest(true,m?m->host.data():nullptr);
        install(0);
        std::cout<<target<<' '<<draft<<std::endl;
    }
    // Each draw binds only to its own row. Overlap the next lane's S0
    // with this S1, not two tokens at two positions of the same GDP state.
    void generate(std::istringstream& in) {
        struct Row {int j,pos,id; uint64_t next; bool last; double start[4]{},stop[4]{},finish=0;};
        std::vector<Row> work;
        std::vector<uint64_t> seeds[3];
        int longest=0;
        for(int j=0;j<count;++j) {
            int n;
            need(number(in,n) && n>=0 && n<=4096 && (!n || !lane[j].ids.empty()) && lane[j].ids.size()+n<=size_t(s.ctx));
            seeds[j].resize(n);
            for(auto& x:seeds[j]) need(number(in,x));
            longest=std::max(longest,n);
        }
        need(end(in) && longest);
        const auto started=Clock::now();
        auto us=[&](){return std::chrono::duration<double,std::micro>(Clock::now()-started).count();};
        int next[3]={};
        for(int j=0;j<count;++j) if(!seeds[j].empty())
            next[j]=sample_cpu(lane[j].logits,1.,1.,0,seeds[j][0],.005);
        for(int i=0;i<longest;++i) for(int j=0;j<count;++j) if(i<int(seeds[j].size())) {
            bool last=i+1==int(seeds[j].size());
            work.push_back({j,int(lane[j].ids.size())+i,-1,last?0:seeds[j][i+1],last});
        }
        std::mutex lock;std::condition_variable changed;
        std::exception_ptr error;
        int done[4]={}, completed[3]={};
        auto worker=[&](int d) {
            try {
                auto& stage=*s.stages[d];
                for(int k=0;k<int(work.size());++k) {
                    auto& row=work[k]; const int j=row.j;
                    auto& l=lane[j];
                    {
                        std::unique_lock<std::mutex> g(lock);
                        changed.wait(g,[&]{return error || (d ? done[d-1]>k : completed[j]==row.pos-int(l.ids.size()));});
                        if(error) return;
                    }
                    stage.select();l.bind(d);
                    row.start[d]=us();
                    auto edge=[&](int p){return s.pinned+(size_t(p)*s.batch+j)*wide;};
                    float* out=s.previous+width*(j+1);
                    if(!d) row.id=next[j];
                    stage.step(&row.id,row.pos,1,d?edge(d-1):nullptr,d==3?out:edge(d),true,0,nullptr,d?nullptr:&l.suffix);
                    row.stop[d]=us();
                    if(!d) {
                        if(j) l.mtp->append(l.hidden.data(),&row.id,row.pos-1,1);
                        else s.draft->append(l.hidden.data(),&row.id,row.pos-1,1);
                    }
                    if(d==3) {
                        std::copy_n(out,width,l.hidden.data());
                        auto* host=reinterpret_cast<top_detail::Best*>(s.cdf_host);
                        s.split->project_host(out,host);
                        int id=-1;
                        if(!row.last && s.split->ranked)
                            id=topk_detail::sample(s.split->shards(),host,l.logits,1,1,0,row.next,.005,true);
                        if(id<0) {
                            s.split->gather(l.logits.data());
                            if(!row.last) id=sample_cpu(l.logits,1,1,0,row.next,.005);
                        }
                        next[j]=id;row.finish=us();
                    }
                    {std::lock_guard<std::mutex> g(lock); done[d]=k+1; if(d==3) ++completed[j];}
                    changed.notify_all();
                }
            } catch(...) {
                {std::lock_guard<std::mutex> g(lock);error=std::current_exception();}
                changed.notify_all();
            }
        };
        std::vector<std::thread> threads;threads.reserve(3);
        try { for(int d=0;d<3;++d) threads.emplace_back(worker,d);worker(3); }
        catch(...) { {std::lock_guard<std::mutex> g(lock);error=std::current_exception();} changed.notify_all(); }
        for(auto& t:threads)t.join();
        if(error) std::rethrow_exception(error);
        double elapsed=us();
        std::cout<<"W "<<long(elapsed);
        for(auto& r:work) {
            lane[r.j].ids.push_back(r.id);
            std::cout<<' '<<r.id<<' '<<long(r.finish);
            for(int d=0;d<4;++d) std::cout<<' '<<long(r.start[d])<<' '<<long(r.stop[d]);
        }
        install(0);
        std::cout<<std::endl;
    }
};
