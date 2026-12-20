// Included after Session. One cache per serving graph: model, arithmetic,
// layout and device ownership cannot change during its lifetime.
struct RamCache {
    using Clock=snapshot::Clock;
    struct Slab {
        char* p;
        size_t bytes;
        size_t& used;
        Slab(size_t n,size_t& u):bytes((n+4095)&~size_t(4095)),used(u) {
            p=static_cast<char*>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
            if(p==MAP_FAILED) throw std::bad_alloc();
            if(madvise(p,bytes,MADV_DONTDUMP)) { munmap(p,bytes); throw std::bad_alloc(); }
            used+=bytes;
        }
        ~Slab() { munmap(p,bytes); used-=bytes; }
        Slab(const Slab&)=delete;
    };
    using Memory=std::shared_ptr<Slab>;
    struct Rows {
        int lo,hi;
        Memory data;
        std::array<size_t,5> offset{};
        std::array<uint64_t,4> sum{};
    };
    struct Point {
        int pos;
        Memory data;
        uint64_t sum;
    };
    struct Branch {
        Memory ids;
        int n=0;
        std::vector<std::shared_ptr<Rows>> rows;
        std::vector<Point> points;
        int hits=0;
        int common(const Tokens& t) const {
            auto a=reinterpret_cast<const int*>(ids->p);
            return std::mismatch(a,a+std::min(n,int(t.size())),t.begin()).first-a;
        }
    };
    using Entry=std::shared_ptr<Branch>;
    Session& s;
    size_t used=0,limit=0,words=0;
    std::deque<Entry> entries;
    using Hash=uint64_t(*)(const void*,size_t);
    Hash hash=nullptr;
    explicit RamCache(Session& session):s(session) {
        auto opt=std::getenv("NEMO_RAM_MIB");
        if(!s.pipe3 || !opt) return;
        int mib=std::stoi(opt);
        if(mib<0 || mib>49152) throw std::runtime_error("invalid RAM budget");
        if(!mib) return;
        static auto lib=dlopen("libxxhash.so.0",RTLD_NOW|RTLD_LOCAL);
        if(lib) hash=reinterpret_cast<Hash>(dlsym(lib,"XXH3_64bits"));
        if(!hash) throw std::runtime_error("RAM cache requires XXH3");
        limit=size_t(mib)<<20;
        s.history([&](Span h){words+=h.count;});
    }
    Memory allocate(size_t n,const Entry& donor) {
        while(used+((n+4095)&~size_t(4095))>limit) {
            auto it=std::find_if(entries.begin(),entries.end(),[&](auto& e){return e!=donor;});
            if(it==entries.end()) throw std::bad_alloc();
            entries.erase(it);
        }
        return std::make_shared<Slab>(n,used);
    }
    // MTP row i-1 belongs to target position i. Split on target positions,
    // including the BOS exception, even for an interior cut in a shared slab.
    template<class F> void spans(int d,int lo,int hi,F f) {
        for(auto& b:s.stages[d]->blocks) for(auto h:b->l.caches) f(h,lo,hi);
        if(!d) for(auto h:s.draft->layer.caches) f(h,std::max(0,lo-1),std::max(0,hi-1));
    }
    void transfer(Branch& b,int from,int end,bool load) {
        if(from>=end) return;
        std::array<std::future<void>,4> jobs;
        for(int d=0;d<4;++d) jobs[d]=std::async(std::launch::async,[&,d]{
            HIP_OK(hipSetDevice(d));
            for(auto& block:b.rows) {
                auto& r=*block;
                if(r.hi<=from || r.lo>=end) continue;
                char* base=r.data->p+r.offset[d];
                size_t bytes=r.offset[d+1]-r.offset[d];
                if(load && hash(base,bytes)!=r.sum[d]) throw std::runtime_error("RAM row integrity");
                char* p=base;
                spans(d,r.lo,r.hi,[&](Span h,int lo,int hi){
                    // MTP coordinates are shifted by one, except at BOS.
                    int shift=r.hi-hi;
                    int first=std::max(lo,from-shift),last=std::min(hi,end-shift);
                    if(last>first) {
                        auto gpu=h.ptr+first*h.count;
                        auto cpu=p+(first-lo)*h.count*4;
                        size_t n=(last-first)*h.count*4;
                        if(load) { HIP_OK(hipMemcpy(gpu,cpu,n,hipMemcpyHostToDevice)); }
                        else { HIP_OK(hipMemcpy(cpu,gpu,n,hipMemcpyDeviceToHost)); }
                    }
                    p+=(hi-lo)*h.count*4;
                });
                if(!load) r.sum[d]=hash(base,bytes);
            }
        });
        for(auto& job:jobs) job.get();
    }
    void park(const Entry& donor) {
        if(!limit || s.tokens.empty() || !s.stages[0]->visual.rows.empty()) return;
        s.discard();
        s.save();
        auto b=std::make_shared<Branch>();
        b->n=s.tokens.size(); b->hits=s.draft->hits;
        int backed=0;
        Entry parent;
        for(auto& e:entries) {
            int k=e->common(s.tokens);
            if(k>backed) {parent=e; backed=k;}
        }
        // Share whole immutable fragments. Never overwrite the tail of a
        // sibling, even if the new branch ends inside that fragment.
        int start=0;
        if(parent) {
            for(auto& r:parent->rows) {
                if(r->hi>backed) break;
                b->rows.push_back(r); start=r->hi;
            }
            for(auto& cp:parent->points) if(cp.pos<=backed) b->points.push_back(cp);
        }
        try {
            b->ids=allocate(4*b->n,donor);
            std::memcpy(b->ids->p,s.tokens.data(),4*b->n);
            for(auto& cp:s.snapshots) {
                if(std::any_of(b->points.begin(),b->points.end(),[&](auto& p){return p.pos==cp.pos;})) continue;
                size_t bytes=4*(words+vocab+width);
                auto mem=allocate(bytes,donor);
                std::memcpy(mem->p,cp.state.data(),4*words);
                std::memcpy(mem->p+4*words,cp.scores.data(),4*vocab);
                std::memcpy(mem->p+4*(words+vocab),cp.hidden.data(),4*width);
                b->points.push_back({cp.pos,mem,hash(mem->p,bytes)});
            }
            for(int lo=start;lo<b->n;) {
                auto r=std::make_shared<Rows>();
                r->lo=lo; r->hi=std::min(b->n,(lo/2048+1)*2048);
                for(int d=0;d<4;++d) {
                    size_t bytes=0;
                    spans(d,lo,r->hi,[&](Span h,int i,int j){bytes+=4*h.count*(j-i);});
                    r->offset[d+1]=r->offset[d]+bytes;
                }
                r->data=allocate(r->offset[4],donor);
                b->rows.push_back(r); lo=r->hi;
            }
            transfer(*b,start,b->n,false);
            entries.push_back(b);
            if(parent && backed==parent->n) {
                auto it=std::find(entries.begin(),entries.end(),parent);
                if(it!=entries.end()) entries.erase(it);
            }
        } catch(const std::bad_alloc&) { /* unpublished; active graph intact */ }
    }
    void policy() {
        // Reconstruct the exact finite lexical window from committed IDs.
        int n=std::min(int(s.tokens.size()),DraftHead::window);
        s.draft_head->foreign=DraftHead::window;
        if(n) s.draft_head->note(s.tokens.data()+s.tokens.size()-n,n);
    }
    int begin(const Tokens& ids) {
        if(!limit || !s.stages[0]->visual.rows.empty()) return s.begin_prompt(ids);
        int common=std::mismatch(s.tokens.begin(),s.tokens.end(),ids.begin(),ids.end()).first-s.tokens.begin();
        if(common==int(s.tokens.size()) && common) return s.begin_prompt(ids);
        int active=0;
        for(auto& cp:s.snapshots) if(cp.pos<=common) active=cp.pos;
        Entry donor;
        Point best{};
        double gain=0;
        for(auto& e:entries) {
            int k=e->common(ids);
            for(auto& p:e->points) if(p.pos<=k) {
                double us=(p.pos-active)*510.-std::max(0,p.pos-common)*0.424-2500.;
                if(us>gain) {gain=us; best=p; donor=e;}
            }
        }
        park(donor);
        if(!donor) {
            s.rewind(common);
            if(!active) s.draft->reset_policy();
        } else {
            size_t bytes=4*(words+vocab+width);
            if(hash(best.data->p,bytes)!=best.sum) throw std::runtime_error("RAM point integrity");
            s.discard(); s.snapshots.clear();
            transfer(*donor,common,best.pos,true);
            auto p=reinterpret_cast<const float*>(best.data->p);
            s.snapshots.emplace_back(); auto& cp=s.snapshots.back();
            cp.pos=best.pos;
            cp.state.assign(p,p+words); p+=words;
            cp.scores.assign(p,p+vocab); p+=vocab;
            cp.hidden.assign(p,p+width);
            s.tokens.clear(); // force recurrent restore even at equal lengths
            s.rewind(best.pos);
            std::copy_n(ids.begin(),best.pos,s.tokens.begin());
            s.draft->reset_policy(); s.draft->hits=donor->hits;
            s.split->ranked=false; s.observed=false;
        }
        policy();
        return int(s.tokens.size());
    }
};
