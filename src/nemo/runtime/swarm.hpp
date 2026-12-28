#pragma once
// Inside nemo. A swarm owns the spare GDP banks, not another model. The
// primary retains its full checkpoint/RAM lineage. A stage only changes view
// after its previous consumer has fenced; other stages can keep progressing.
#include "../swarm_fold.hpp"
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
    } kv[2][4][2];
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
        std::array<float,width> hidden{};
        std::deque<Checkpoint> snapshots;
        std::string space;
        Tokens pending;
        int prompt=0, reuse=0, hits=0;
        bool args_saved=false;
        bool ready=false;
        std::unique_ptr<SwarmMtp> mtp;
        engram::Context suffix{};
        void bind(int d) const { for (auto& b:view[d]) b.apply(); }
    } lane[3];
    Session& s;
    int count;
    // Block-zero projection tags follow the active credential, including
    // during PP. Only the S0 worker touches the owner within a decode round.
    std::string memo_space;
    void switch_memo(const std::string& space) {
        if(space!=memo_space) { s.stages[0]->clear_tokens(); memo_space=space; }
    }
    std::unique_ptr<SwarmFold> fold;
    static constexpr size_t K=dsa_detail::row_slots<true>, I=dsa_detail::index_stride;
    static constexpr size_t half=250000, capacity=2*half, extent=capacity*(K+I);
    // One final layer extent initially stores two half-length tables:
    // K0 K1 I0 I1. K0/I0 already have their final addresses. Grow just
    // before a write OR a RAM installation, never during a running stage.
    bool middle(int j,int d) const {return j==2 && (d==1 || d==2);}
    // The GPU3 Strand is a disposable mirror, not the canonical draft.
    // s.discard() has drained its producer and invalidated every row before
    // admission; Helix cannot run in W mode. Reuse its first plane for one
    // complete target layer, and its second plane for the other index on
    // growth. Do not free, retag or change either allocation's owner.
    float* mirror(int plane) const {
        auto& m=*s.helix;
        auto& layer=m.strand.layer;
        need(!m.live && !m.mirrored && layer.ctx>=s.ctx && layer.caches.size()==2);
        const Span row=layer.caches.at(plane);
        need(row.ptr && row.count>=(plane?I:K+I));
        return row.ptr;
    }
    void ensure(int j,size_t limit) {
        if(!j) return;
        auto& l=lane[j];
        if(limit<=half || kv[j-1][0][1].p) return;
        need(j<count && limit<=capacity && l.ids.size()<=half);
        for(auto& t:s.stages) {t->select();HIP_OK(hipDeviceSynchronize());}
        for(int d=0;d<4;++d) if(!middle(j,d)) {
            s.stages[d]->select();kv[j-1][d][1].alloc(d,j==1 && d==3 ? capacity*K : extent);
        }
        if(j==2) fold->lend();
        for(int d=0;d<4;++d) {
            auto& stage=*s.stages[d];stage.select();
            auto move=[&](float*& src,float* dst,size_t stride) {
                if(src==dst) return;
                if(!l.ids.empty()) HIP_OK(hipMemcpyAsync(dst,src,l.ids.size()*stride*sizeof(float),
                                                         hipMemcpyDeviceToDevice,stage.stream));
                src=dst;
            };
            int i=0;
            for(auto& b:l.view[d]) if(b.b->dsa) {
                float* table=kv[j-1][d][i].p;
                if(middle(j,d) && i) table=fold->table(d);
                if(j==1 && d==3 && !i) table=mirror(0);
                need(table!=nullptr);
                move(b.a,table,K);
                float* index=table+capacity*K;
                if(j==1 && d==3 && i) index=mirror(1);
                move(b.z,index,I);
                ++i;
            }
            need(i==2);
            HIP_OK(hipStreamSynchronize(stage.stream));
        }
        install(0);
    }
    static void need(bool ok) { if(!ok) throw std::runtime_error("invalid swarm transition"); }
    explicit Swarm(Session& session,int c):s(session),count(c) {
        need((c==2 || c==3) && s.ctx==500000 && s.helix && s.stages[0]->visual.rows.empty() &&
             !s.tokens.empty() && s.batch>=tile_rows && s.profile==Profile::Off);
        s.discard();
        if(s.device_winner>=0) s.materialize();
        s.split->anticipate=false;
        for (auto& t:s.stages) { t->select(); HIP_OK(hipDeviceSynchronize()); need(t->clean()); }

        s.stages[0]->clear_tokens();
        lane[0].ids=s.tokens;
        lane[0].logits=s.scores;
        std::copy_n(s.previous,width,lane[0].hidden.data());
        lane[0].suffix=s.committed_suffix();
        reserve(0,c);
    }
    void reserve(int start,int c) {
        if(start) {
            need(count==2 && c==3 && start==2);
            for(auto& t:s.stages) {t->select();HIP_OK(hipDeviceSynchronize());}
        }
        for (int j=std::max(1,start);j<c;++j) lane[j].mtp=std::make_unique<SwarmMtp>(s);
        for (int d=0;d<4;++d) {
            auto& stage=*s.stages[d];stage.select();
            for(int j=start;j<c;++j) {
                float* ptr=nullptr;
                const size_t cap=capacity;
                if(j==1 && d==3) ptr=mirror(0);
                else if(j) {auto& buf=kv[j-1][d][0];buf.alloc(d,extent);ptr=buf.p;}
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
                            need(b->l.caches[0].count==K && b->l.caches[1].count==I && attention<2);
                            a=ptr+attention*(cap/2)*K;
                            z=ptr+cap*K+attention*(cap/2)*I;
                        }
                        ++attention;
                        lane[j].view[d].push_back({b.get(),a,z});
                    }
                }
                need(attention==2);
            }
            HIP_OK(hipStreamSynchronize(stage.stream));
        }
        if(c==3) fold=std::make_unique<SwarmFold>(s);
        count=c;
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
        auto& l=lane[j];ensure(j,l.ids.size()+prompt.size());install(j);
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
    // Exclusive PP, parking and handoff: only here can a secondary borrow
    // Session metadata, and never its checkpoints or its MTP backing.
    void swap_meta(int j,RamCache& ram) {
        if(!j) return;
        auto& l=lane[j];
        s.snapshots.swap(l.snapshots);
        ram.space.swap(l.space);
        std::swap(ram.completed,l.prompt);
        std::swap(s.draft->hits,l.hits);
        ram.backing=ram.backing ? nullptr : l.mtp->host.get();
    }
    #include "diagonal.inc"
    void prompt(int j,RamCache& ram,std::istringstream& in,bool begin) {
        need(j>=0 && j<count && ram.limit);
        auto& l=lane[j];
        std::string space;
        if(begin) {
            int id;
            need(l.pending.empty() && bool(in>>space) && snapshot::digest(space));
            while(!end(in)) {
                need(number(in,id) && id>=0 && id<vocab && l.pending.size()<size_t(s.ctx));
                l.pending.push_back(id);
            }
            need(!l.pending.empty());
            // A RAM donor can install the entire prompt before any WC.
            ensure(j,l.pending.size());
        }
        install(j);swap_meta(j,ram);
        switch_memo(begin?space:ram.space);
        s.anchors.clear();s.early_anchor=0;
        if(begin) {
            if(space!=ram.space) {ram.transition();ram.space=space;}
            l.reuse=ram.begin(l.pending);ram.completed=0;l.ready=false;l.args_saved=false;
            if(j) l.mtp->rows=std::max(0,l.reuse-1);
        }
        need(!l.pending.empty() && end(in));
        const int pos=int(s.tokens.size());
        // Never start Zenith's lead on another lane's GDP bank.
        if(int(l.pending.size())>pos && std::getenv("NEMO_D21_FAIR")) {
            if(begin) {
                l.ids=s.tokens; l.suffix=s.committed_suffix();
                std::copy_n(s.previous,width,l.hidden.data());
            }
            if(!diagonal(j)) {
                swap_meta(j,ram);install(0);
                if(!j) l.space=ram.space;
                std::cout<<"BUSY "<<pos<<std::endl;
                return;
            }
        } else if(int(l.pending.size())>pos) {
            if(j) s.redirect=[&l](const float* h,const int* ids,int start,int n){l.mtp->append(h,ids,start,n);};
            s.forward(l.pending.data()+pos,std::min({s.chunk,2048,16384-pos%16384,int(l.pending.size())-pos}));
            s.redirect={};
            if(s.device_winner>=0) s.materialize();
        }
        l.ids=s.tokens;l.logits=s.scores;l.suffix=s.committed_suffix();
        std::copy_n(s.previous,width,l.hidden.data());
        l.ready=l.ids.size()==l.pending.size();
        if(l.ready || !(l.ids.size()%16384)) s.save();
        if(l.ready) {l.pending.clear();ram.completed=int(l.ids.size());}
        swap_meta(j,ram);install(0);
        if(!j) l.space=ram.space;
        std::cout<<(l.ready?"OK ":"MORE ")<<(l.ready?l.reuse:l.ids.size())<<std::endl;
    }
    void collapse(int keep,RamCache& ram) {
        need(keep>=0 && keep<count && (!lane[keep].ids.empty() || !keep) && lane[keep].pending.empty());
        for(int j=0;j<count;++j) if(j!=keep && !lane[j].ids.empty()) {
            install(j);swap_meta(j,ram);
            if(lane[j].pending.empty()) ram.park({});
            swap_meta(j,ram);
        }
        if(keep) {
            auto& from=lane[keep];
            for(int d=0;d<4;++d) {
                auto& stage=*s.stages[d];stage.select();
                for(size_t i=0;i<from.view[d].size();++i) {
                    auto a=lane[0].view[d][i],b=from.view[d][i];
                    auto& spans=b.b->gdp?b.b->l.states:b.b->l.caches;
                    size_t rows=b.b->gdp?1:from.ids.size();
                    HIP_OK(hipMemcpyAsync(a.a,b.a,rows*spans[0].count*4,hipMemcpyDeviceToDevice,stage.stream));
                    HIP_OK(hipMemcpyAsync(a.z,b.z,rows*spans[1].count*4,hipMemcpyDeviceToDevice,stage.stream));
                }
                HIP_OK(hipStreamSynchronize(stage.stream));
            }
            from.mtp->upload(int(from.ids.size()));
            swap_meta(keep,ram);ram.backing=nullptr;
            lane[0].ids.swap(from.ids);lane[0].logits.swap(from.logits);
            lane[0].hidden=from.hidden;lane[0].suffix=from.suffix;
            s.anchors.clear();s.early_anchor=0;
        }
        restore();
    }
    void restore() {
        install(0);s.discard();
        s.stages[0]->clear_tokens();
        s.committed().reset_copy_index();s.committed().lexical_window();
        s.split->ranked=s.split->current=s.split->partial=false;
        fold.reset();
    }
    void digest(int j) {
        need(j>=0 && j<count && !lane[j].ids.empty());
        install(j);
        std::string target=s.state_digest();
        auto* m=lane[j].mtp.get();
        if(m) need(size_t(m->rows+1)==s.tokens.size());
        std::string draft=s.state_digest(true,m?m->host.get():nullptr);
        install(0);
        std::cout<<target<<' '<<draft<<std::endl;
    }
    // Each draw binds only to its own row. Overlap the next lane's S0
    // with this S1, not two tokens at two positions of the same GDP state.
    // WG only. Event spans *exclude* predecessor waits. On each GPU only
    // this worker uses the stage stream; a single history cannot issue its
    // next token until S3 has consumed the preceding one. Thus sum(span) >
    // fenced wall proves concurrent stream intervals for distinct histories.
    struct Meter {
        hipEvent_t a=nullptr,b=nullptr;
        explicit Meter(bool enabled) {
            if(enabled) { HIP_OK(hipEventCreate(&a));HIP_OK(hipEventCreate(&b)); }
        }
        ~Meter(){if(a) (void)hipEventDestroy(a);if(b) (void)hipEventDestroy(b);}
        void start(hipStream_t q) const { if(a) HIP_OK(hipEventRecord(a,q)); }
        void stop(double& total) const {
            if(!b) return;
            HIP_OK(hipEventSynchronize(b));
            float dt;HIP_OK(hipEventElapsedTime(&dt,a,b));total+=dt*1000.;
        }
    };
    #include "waves.inc"
    #include "../swarm_surge.hpp"
    #include "../swarm_duo.inc"
    void generate(std::istringstream& in,CommandInput* stream=nullptr) {
        struct Row {int j,pos,id; uint64_t next; bool last; double start[4]{},stop[4]{},finish=0;};
        std::vector<Row> work;
        std::vector<uint64_t> seeds[3];
        bool checkpoint[3]={};
        int longest=0;
        for(int j=0;j<count;++j) {
            int n;
            need(number(in,n) && n>=0 && n<=4096 && (!n || !lane[j].ids.empty()) && lane[j].ids.size()+n<=size_t(s.ctx));
            ensure(j,lane[j].ids.size()+n);
            seeds[j].resize(n);
            if(stream) {
                need(n<=128);
                if(n) need(lane[j].ready && lane[j].pending.empty() && number(in,seeds[j][0]));
            }
            else for(auto& x:seeds[j]) need(number(in,x));
            longest=std::max(longest,n);
        }
        need(end(in) && longest);
        if (duo(longest,seeds,stream)) return;
        if(!stream && generate_surge(longest,seeds)) return;
        auto& pipe=*s.helix;
        need(!pipe.live && count<=Helix::slots);
        const auto started=Clock::now();
        auto us=[&](){return std::chrono::duration<double,std::micro>(Clock::now()-started).count();};
        int next[3]={};
        // Keep the shifted MTP source in the pinned S3 landing row. Only
        // the first draw needs a copy from the lane's pageable hidden.
        auto hidden=[&](int j){return s.previous+width*(j+1);};
        for(int j=0;j<count;++j) if(!seeds[j].empty()) {
            std::copy_n(lane[j].hidden.data(),width,hidden(j));
            next[j]=sample_cpu(lane[j].logits,1.,1.,0,seeds[j][0],.005);
        }
        for(int i=0;i<longest;++i) for(int j=0;j<count;++j) if(i<int(seeds[j].size())) {
            bool last=i+1==int(seeds[j].size());
            work.push_back({j,int(lane[j].ids.size())+i,-1,last?0:seeds[j][i+1],last});
        }
        std::mutex lock;std::condition_variable changed;
        std::exception_ptr error;
        // Open the next S0 as soon as the precise hot shortlist arrives;
        // S1 only sees a pass certified against the middle and cold stripes.
        const bool rush=fold && !fold->borrowed && !s.beam && s.cold && !s.cold->early.empty()
            && std::getenv("NEMO_D21_RUSH");
        int verdict[3]={}, certified[3]={}, tried=0, repairs=0;
        bool flipped[3]={};
        double gpu_us[4]={}, project_us=0, reply_us=0, sample_us=0;
        // The last hidden lives in the lane, not the shared S3 working row.
        // Issue the next S3 while a separate owner handles projection/ACK.
        const auto* fan=std::getenv("NEMO_D21_FAN");
        const bool async=fold && !rush && !s.beam && fan;
        const bool four=async && !fold->borrowed && *fan=='4';
        bool lens=false;
        int agree[6]{},direct[6]{},valid=0;
#ifdef NEMO_HYPERLOOP_LITE
        auto& last=*s.stages[3];
        if(state_test && !stream && !async && !rush && last.tail && std::getenv("NEMO_D21_LENS")) {
            lens=true;last.tail->out_read=last.read;last.tail->out_gain=last.gain;
            last.tail->preview=last.hidden+width;
        }
#endif
        int issued[4]={}, appended=0, completed[3]={};
        auto publish=[&](int& cursor,int value) {
            {std::lock_guard<std::mutex> g(lock);cursor=value;}
            changed.notify_all();
        };
        auto fail=[&] {
            {std::lock_guard<std::mutex> g(lock);if(!error) error=std::current_exception();}
            changed.notify_all();
        };
        auto worker=[&](int d) {
            try {
                auto& stage=*s.stages[std::min(d,3)];stage.select();
                Meter meter(!stream && d<4);
                for(int k=0;k<int(work.size());++k) {
                    auto& row=work[k]; const int j=row.j;
                    auto& l=lane[j];
                    const int turn=row.pos-int(l.ids.size());
                    {
                        std::unique_lock<std::mutex> g(lock);
                        changed.wait(g,[&]{
                            if(error) return true;
                            if(!d) return completed[j]==turn;
                            // S3 replaces the previous hidden and may emit T.
                            return issued[d-1]>k && (d!=3 || appended>k);
                        });
                        if(error) return;
                    }
                    if(!d) row.id=next[j];
                    if(row.id<0) {
                        if(!d) publish(appended,k+1);
                        if(d<(async?4:3)) publish(issued[d],k+1);
                        else publish(completed[j],turn+1);
                        continue;
                    }
                    float* out=d>=3?hidden(j):pipe.edge(j,d);
                    if(d!=4) {
                    stage.select();l.bind(d);
                    if(!d) switch_memo(l.space);
                    row.start[d]=us();
                    auto* events=pipe.landed[j];
                    if(d && pipe.gate[d]) HIP_OK(hipStreamWaitEvent(stage.stream,events[d-1],0));

                    meter.start(stage.stream);
                    if(rush && !d) {
                        for(;;) {
                            for(auto& b:l.view[0]) if(b.b->gdp) {
                                auto& a=*b.b->gdp;
                                const int home=(a.committed+j)%Helix::banks(0);
                                const int other=(home+3)%Helix::banks(0);
                                a.ring_open(flipped[j]?other:home,flipped[j]?home:other);
                            }
                            auto path=l.suffix;
                            stage.step(&row.id,row.pos,1,nullptr,out,true,0,nullptr,&path,events[0]);
                            stage.settle();
                            if(turn) {
                                std::unique_lock<std::mutex> g(lock);
                                changed.wait(g,[&]{return error || certified[j]==turn;});
                                if(error)return;
                                if(row.id!=verdict[j]) {
                                    g.unlock();HIP_OK(hipEventSynchronize(events[0]));
                                    ++repairs;row.id=verdict[j];continue;
                                }
                            }
                            l.suffix=path; flipped[j]=!flipped[j];break;
                        }
                    } else stage.step(&row.id,row.pos,1,d?pipe.edge(j,d-1):nullptr,out,true,0,nullptr,
                               d?nullptr:&l.suffix,d<3?events[d]:meter.b);
                    if(d<3 && meter.b) HIP_OK(hipEventRecord(meter.b,stage.stream));
                    if(d<3) {
                        // A gated consumer can queue now. The producer still
                        // fences before rebinding its stage. On GPU0 the private
                        // single-row MTP path runs during that same interval.
                        if(pipe.gate[d+1]) publish(issued[d],k+1);
                        if(!d) {
                            if(j) l.mtp->append(hidden(j),&row.id,row.pos-1,1);
                            else s.draft->append(hidden(j),&row.id,row.pos-1,1);
                            publish(appended,k+1);
                        }
                        if(meter.b) meter.stop(gpu_us[d]);
                        else HIP_OK(hipEventSynchronize(events[d]));
                        row.stop[d]=us();
                        if(!pipe.gate[d+1]) publish(issued[d],k+1);
                    } else {
                        meter.stop(gpu_us[d]);
                        row.stop[d]=us();
                        if(async) publish(issued[3],k+1);
                    }
                    }
                    if(d==(async?4:3)) {
                        auto* host=reinterpret_cast<top_detail::Best*>(s.cdf_host);
                        // This draw is exact and committed. Let the client process
                        // it concurrently with the projection for the next draw.
                        if(stream) {
                            // As in C1, capture the first argument boundary.
                            // End this lane's issue window here; the other
                            // streams can finish their remaining draws.
                            if(row.id==s.args_id && !l.args_saved) {
                                row.last=true;checkpoint[j]=l.args_saved=true;
                            }
                            std::cout<<(checkpoint[j]?"A ":"T ")<<j<<' '<<row.id<<std::endl;
                        }
                        int guesses[6],greedy[6];
                        if(lens && !row.last) {
                            for(int tap=0;tap<6;++tap) {
                                HIP_OK(hipSetDevice(3));
                                auto* pinned=s.previous+width*(6+tap);
                                HIP_OK(hipMemcpy(pinned,stage.hidden+width*(tap+1),width*sizeof(float),hipMemcpyDeviceToHost));
                                greedy[tap]=s.split->project_host(pinned,host);
                                int token=s.split->ranked?topk_detail::sample(s.split->shards(),host,l.logits,1,1,0,row.next,.005,true):-1;
                                if(token<0) {
                                    s.split->gather(l.logits.data());
                                    token=sample_cpu(l.logits,1,1,0,row.next,.005);
                                }
                                guesses[tap]=token;
                            }
                        }
                        const double h=us();
                        int peak=-1;
                        if(rush && !row.last) {
                            HIP_OK(hipEventRecord(s.baton.landed[3],stage.stream));
                            peak=s.cold->project(out,host,s.baton);
                        } else if(fold && !async) fold->project(s,out,host);
                        else s.split->project_host(out,host);
                        const double ack=us(); project_us+=ack-h;
                        if(stream) {
                            std::string reply;
                            need(stream->line(reply,[]{}));
                            if(reply=="-") row.last=true;
                            else {
                                std::istringstream ack(reply);
                                need(!row.last && number(ack,row.next) && end(ack));
                            }
                        }
                        const double pick=us(); reply_us+=pick-ack;
                        int id=-1;
                        bool early=false;
                        if(rush && !row.last && peak>=0) {
                            const int first=s.cold->draw(host,row.next,-1);
                            if(first>=0) {
                                next[j]=first;publish(completed[j],turn+1);
                                ++tried;early=true;
                            }
                            id=s.cold->certify(first,row.next);
                        }
                        if(rush && id<0 && s.split->partial) {
                            for(int d:{1,2}) {HIP_OK(hipSetDevice(d));HIP_OK(hipStreamSynchronize(s.split->part[d].stream));}
                            fold->project(s,out,host);
                        }
                        if(id<0 && !row.last && s.split->ranked)
                            id=topk_detail::sample(s.split->shards(),host,l.logits,1,1,0,row.next,.005,true);
                        if(id<0) {
                            s.split->gather(l.logits.data());
                            if(!row.last) id=sample_cpu(l.logits,1,1,0,row.next,.005);
                        }
                        if(lens && !row.last) {
                            ++valid;
                            for(int tap=0;tap<6;++tap) {
                                agree[tap]+=guesses[tap]==id;
                                direct[tap]+=greedy[tap]==id;
                            }
                        }
                        row.finish=us(); sample_us+=row.finish-pick;
                        if(rush) {verdict[j]=id;publish(certified[j],turn+1);}
                        if(!early) {next[j]=id;publish(completed[j],turn+1);}
                    }
                }
            } catch(...) { fail(); }
        };
        // The middle target streams are free only under the C3 fold.
        SwarmBeam::Scope scope(fold && !seeds[0].empty() && !seeds[1].empty() && !seeds[2].empty()
                               ? s.beam.get() : nullptr);
        std::vector<std::thread> threads;threads.reserve(4);
        auto saved=s.split->folded;
        if(four)s.split->folded=nullptr;
        try { for(int d=0;d<(async?4:3);++d) threads.emplace_back(worker,d);worker(async?4:3); }
        catch(...) { fail(); }
        for(auto& t:threads)t.join();
        s.split->folded=saved;
#ifdef NEMO_HYPERLOOP_LITE
        if(lens){
            last.tail->preview=nullptr;
            std::cerr<<"swarm preview n="<<valid;
            for(int i=0;i<6;i++)std::cerr<<" B"<<38+i<<"="<<agree[i]<<"/"<<direct[i];
            std::cerr<<std::endl;
            if(!error)need(valid==agree[5]);
        }
#endif
        if(error) {
            // A failed append can leave a producer or a gated consumer in flight.
            for(auto& stage:s.stages) {stage->select();HIP_OK(hipDeviceSynchronize());}
            std::rethrow_exception(error);
        }
        if(rush) {
            auto& stage=*s.stages[0];stage.select();
            for(int j=0;j<count;++j) if(flipped[j]) for(auto& b:lane[j].view[0]) if(b.b->gdp) {
                auto& a=*b.b->gdp;
                const int other=(a.committed+j+3)%Helix::banks(0);
                HIP_OK(hipMemcpyAsync(b.a,a.bank_history[other],4*b.b->l.states[0].count,hipMemcpyDeviceToDevice,stage.stream));
                HIP_OK(hipMemcpyAsync(b.z,a.bank_matrix[other],4*b.b->l.states[1].count,hipMemcpyDeviceToDevice,stage.stream));
            }
            HIP_OK(hipStreamSynchronize(stage.stream));
            std::cerr<<"rush attempts="<<tried<<" repairs="<<repairs<<'\n';
        }
        double elapsed=us();
        if(std::getenv("NEMO_STAGE_STATS"))
            std::cerr<<"round "<<count<<' '<<bool(stream)<<' '<<work.size()<<' '<<elapsed<<' '<<project_us<<' '<<reply_us<<' '<<sample_us<<'\n';
        if(!stream) {
            std::cout<<"W "<<long(elapsed);
            for(double u:gpu_us) std::cout<<' '<<long(u);
        }
        for(auto& r:work) {
            if(r.id<0) continue;
            lane[r.j].ids.push_back(r.id);
            if(stream) continue;
            std::cout<<' '<<r.id<<' '<<long(r.finish);
            for(int d=0;d<4;++d) std::cout<<' '<<long(r.start[d])<<' '<<long(r.stop[d]);
        }
        for(int j=0;j<count;++j) if(!seeds[j].empty())
            std::copy_n(hidden(j),width,lane[j].hidden.data());
        for(int j=0;j<count;++j) if(checkpoint[j]) {
            install(j);
            if(j) s.snapshots.swap(lane[j].snapshots);
            s.save();
            if(j) s.snapshots.swap(lane[j].snapshots);
        }
        install(0);
        if(stream) std::cout<<"OK";
        std::cout<<std::endl;
    }
};
