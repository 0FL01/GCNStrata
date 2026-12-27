// nemo-theta-dsa VERIFIED_H5.gguf [ranks=2] [prefix=36997] [steps=128] [block=5]
// One target DSA+MoE block, synthetic residual tape. Prefill only the K/V and
// index rows of this block. Timings include submission and final completion on
// all ranks. Not an end-to-end decode or a claim that replicated MX banks fit.
#include "../../src/nemo/graph.hpp"
#include <atomic>
#include <functional>
#include <cstdlib>

namespace {
using namespace nemo;
namespace d = nemo::dsa_detail;
namespace m = nemo::moe_detail;
constexpr int channels=d::heads*d::dim;
static_assert(channels==4096 && m::hidden==4096 && m::embed==width);
enum Mode { stock, owner, symmetric };
const char* names[]={"stock","owner","symmetric"};

// Rank-local output rows in the original full 96-block Q8 planes. Keep the
// full row count for addressing the upper half and the scale tail.
__global__ void local_qkv(const void* wk,const void* wv,const void* wq,const float* x,
                          float* kv,float* q,int first) {
    int base=blockIdx.x*q8i::fused_rows;
    if (base<2*d::dim) {
        bool value=base>=d::dim;
        q8i::fused(value?wv:wk,x,kv+(value?d::dim:0),d::dim,base%d::dim);
    } else q8i::fused(wq,x,q,channels,first+base-2*d::dim);
}

// One contiguous publication per rank: whole heads followed by whole expert
// results in pick order. No partial floating-point sums cross the fabric.
constexpr int packet=channels+m::picks*m::latent;
struct Slice {
    int q,nq,k,nk;
    __host__ __device__ Slice(int i,int n):q(i*(channels/n)),nq(channels/n),
        k(i*m::picks/n),nk((i+1)*m::picks/n-k) {}
    __host__ __device__ int offset() const { return q+k*m::latent; }
    __host__ __device__ int size() const { return nq+nk*m::latent; }
};
__global__ void send_packet(float* box,const float* o,const float* rows,Slice a) {
    int j=4*(blockIdx.x*256+threadIdx.x);
    if (j>=a.size()) return;
    const float* src=j<a.nq ? o+a.q+j : rows+a.k*m::latent+(j-a.nq);
    __builtin_memcpy(box+a.offset()+j,src,16);
}
__global__ void take_packets(const float* box,float* o,float* rows,int rank,int n) {
    int peer=blockIdx.y+(blockIdx.y>=unsigned(rank));
    Slice a(peer,n);
    int j=4*(blockIdx.x*256+threadIdx.x);
    if (j>=a.size()) return;
    float* dst=j<a.nq ? o+a.q+j : rows+a.k*m::latent+(j-a.nq);
    __builtin_memcpy(dst,box+a.offset()+j,16);
}

// Independent, finite, dyadic input rows for this layer. All ranks and all
// arms append the same growing prefix, not the same hot row on every launch.
__global__ void tape(float* r,int first,int count) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    if (i>=unsigned(count)*wide) return;
    unsigned u=unsigned(first)*wide+i+907u;
    u=(u^(u>>16))*0x7feb352du;
    u=(u^(u>>15))*0x846ca68bu;
    r[i]=(int((u^(u>>16))>>16)-32768)*(1.f/32768.f);
}

void require(bool ok,const std::string& msg) { if (!ok) throw std::runtime_error(msg); }
template<class T> std::vector<T> host(const T* p,size_t count) {
    std::vector<T> v(count);
    HIP_OK(hipMemcpy(v.data(),p,count*sizeof(T),hipMemcpyDeviceToHost));
    return v;
}
template<class T> void compare(const char* label,const std::vector<T>& ref,const T* ptr) {
    auto got=host(ptr,ref.size());
    for (size_t i=0;i<ref.size();++i) if (std::memcmp(&got[i],&ref[i],sizeof(T)))
        throw std::runtime_error(std::string(label)+" mismatch at "+std::to_string(i));
}
struct Result {
    std::vector<float> r,cache,index,o,routed;
    std::vector<int> selected,picks;
    std::vector<unsigned> cut;
};

struct Rank {
    int id,n,first,steps;
    q8i::BatchStream stream;
    hipStream_t s;
    Fork fork;
    Layer pool;
    Block b;
    TargetDSA& a;
    MoE& moe;
    float *r,*box,*attention,*routes;
    int *ids,*picks;
    unsigned* cuts;
    std::vector<hipEvent_t> sent;
    std::atomic<int> issued{0};
    Rank(Model& model,int rank,int ranks,int prefix,int count,int layer,float* mail):
        id(rank),n(ranks),first(prefix),steps(count),s(stream.open()),
        pool(model,"",prefix+count),
        b(model,layer,prefix+count,pool.alloc(scratch_words),pool.alloc(3*tile_rows*width)),
        a(*b.dsa),moe(*b.moe),r(pool.alloc(size_t(count)*wide)),box(mail),
        attention(pool.alloc(count*channels)),routes(pool.alloc(count*width)),
        ids(static_cast<int*>(pool.reserve(count*d::top*sizeof(int)))),
        picks(static_cast<int*>(pool.reserve(count*m::picks*sizeof(int)))),
        cuts(static_cast<unsigned*>(pool.reserve(count*2*sizeof(unsigned)))),sent(count) {
        for (auto& e:sent) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming)); // system fence!
        // Use the real wide read, cache projections and store. No read or
        // write of a future row is allowed by the single-token selector.
        float* src=pool.alloc(tile_rows*wide);
        HIP_OK(hipDeviceSynchronize());
        float* k=a.work;
        float* v=k+tile_rows*d::dim;
        float* ik=v+tile_rows*d::dim;
        for (int p=0;p<first;p+=tile_rows) {
            int rows=std::min(first-p,tile_rows);
            tape<<<rows*wide/256,256,0,s>>>(src,p,rows);
            b.mixer->input(src,b.x,s,rows);
            q8_batch(a.wk,b.x,k,width,d::dim,rows,s);
            q8_batch(a.wv,b.x,v,width,d::dim,rows,s);
            q8_batch(a.wik,b.x,ik,width,d::idim,rows,s);
            d::store<true><<<dim3(5,rows),64,0,s>>>(k,v,ik,a.kn,a.kb,
                a.cache+p*d::row_slots<true>,a.index+p*d::index_stride);
        }
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(s));
    }
    ~Rank() { for (auto e:sent) (void)hipEventDestroy(e); }
    void reset() {
        HIP_OK(hipSetDevice(id));
        issued=0;
        tape<<<steps*wide/256,256,0,s>>>(r,first,steps);
        HIP_OK(hipMemsetAsync(attention,0xff,steps*channels*sizeof(float),s));
        HIP_OK(hipMemsetAsync(routes,0xff,steps*width*sizeof(float),s));
        HIP_OK(hipMemsetAsync(ids,0xff,steps*d::top*sizeof(int),s));
        HIP_OK(hipMemsetAsync(cuts,0xff,steps*2*sizeof(unsigned),s));
        HIP_OK(hipMemsetAsync(picks,0xff,steps*m::picks*sizeof(int),s));
        HIP_OK(hipMemsetAsync(a.cache+first*d::row_slots<true>,0xff,steps*d::row_slots<true>*sizeof(float),s));
        HIP_OK(hipMemsetAsync(a.index+first*d::index_stride,0xff,steps*d::index_stride*sizeof(float),s));
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(s));
    }
    void use(int t) {
        a.o=attention+t*channels;
        moe.routed=routes+t*width;
        a.selected=ids+t*d::top;
        a.state=cuts+2*t;
        moe.ids=picks+t*m::picks;
    }
    void reference(int t) {
        use(t);
        Pending p;
        b.step(r+t*wide,first+t,s,&fork,p);
        flush(r+t*wide,p,s);
    }
    // QKV is first on the side queue. While selection runs on s, project
    // only this rank's chosen slots. Delay the original ordered mix_norm
    // until the other ranks' expert outputs have arrived.
    void branch(int pos,Slice part) {
        auto side=fork.stream;
        local_qkv<<<(2*d::dim+part.nq)/16,512,0,side>>>(a.wk,a.wv,a.wq,b.x,a.kv,a.q,part.q);
        publish_kernel(d::store<true>,4,64,side,b.front->cached,a.kv,a.kv+d::dim,nullptr,nullptr,nullptr,
                       a.cache+pos*d::row_slots<true>,nullptr);
        d::index_front<<<d::front_blocks,512,0,s>>>(a.wik,a.wiq,a.wiw,b.x,a.qn,a.qb,a.kn,a.kb,
            a.qin,a.iq,a.iw,a.index+pos*d::index_stride,b.front->counter);
        a.select_decode(pos+1,s);
        (moe.gate_bf16 ? m::route_raw<true> : m::route_raw<false>)<<<m::experts/4,256,0,side>>>(
            moe.gate,b.shortcut,moe.logits,moe.bias,moe.ids,moe.weights,moe.counter);
        q8(moe.compress,b.shortcut,moe.z,width,m::latent,side);
        m::pack<m::latent/32><<<m::latent/64,64,0,side>>>(moe.z,moe.packed);
        m::project_planes<true><<<dim3(m::hidden/m::mx_single::tile<true>,part.nk),m::mx_single::threads<true>,0,side>>>(
            static_cast<const m::Words*>(moe.up.data),moe.up.raw,moe.ids+part.k,moe.packed,moe.h,moe.up.bias);
        m::pack<m::hidden/32><<<part.nk*m::hidden/64,64,0,side>>>(moe.h,moe.packed);
        m::project_planes<false><<<dim3(m::latent/m::mx_single::tile<false>,part.nk),m::mx_single::threads<false>,0,side>>>(
            static_cast<const m::Words*>(moe.down.data),moe.down.raw,moe.ids+part.k,moe.packed,
            moe.rows+part.k*m::latent,moe.down.bias);
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventRecord(fork.done,side));
    }
    void heads(Slice part) {
        HIP_OK(hipStreamWaitEvent(s,b.front->cached,0));
        namespace sa = nemo::dsa_detail::single_attend;
        int count=part.nq/d::dim;
        sa::gather<true><<<dim3(count/sa::group,sa::parts),256,0,s>>>(a.q+part.q,a.cache,a.selected,a.partial);
        sa::fold<false><<<count,256,0,s>>>(a.partial,a.o+part.q);
        HIP_OK(hipStreamWaitEvent(s,fork.done,0));
    }
    void send(Mode mode,int t) {
        use(t);
        const int pos=first+t;
        const bool overlap=mode==symmetric || id==0;
        Pending p;
        pending_norm(r+t*wide,p,b.mixer->read,b.mixer->gain,b.x,b.sc_read,b.sc_gain,b.shortcut,s,
                     overlap?fork.ready:nullptr);
        if (overlap) fork.start();
        float* mail=box+t*packet;
        if (mode==owner) {
            if (!id) {
                a.branch(b.x,pos,fork.stream,b.front->cached);
                a.run_front(b.x,b.y,pos,*b.front,s);
            } else moe.route(b.shortcut,s);
            auto* src=reinterpret_cast<const float4*>(id?moe.routed:b.y);
            publish_kernel(relay,width/1024,256,s,sent[t],reinterpret_cast<float4*>(mail+id*width),src,width/4);
        } else {
            Slice part(id,n);
            branch(pos,part);
            heads(part);
            publish_kernel(send_packet,(part.size()+1023)/1024,256,s,sent[t],mail,a.o,moe.rows,part);
        }
        HIP_OK(hipGetLastError());
        issued.store(t+1,std::memory_order_release);
    }
    void shared(int t,const float* mix,const float* route) {
        Pending p{mix,nullptr,b.mixer->write,b.mixer->retain};
        pending_norm(r+t*wide,p,b.ffn->read,b.ffn->gain,b.x,nullptr,nullptr,nullptr,s);
        m::activated_up(moe.shared_up,b.x,moe.shared_h,width,m::hidden,s);
        q8(moe.shared_down,moe.shared_h,b.y,m::hidden,width,s);
        p={b.y,route,b.ffn->write,b.ffn->retain};
        flush(r+t*wide,p,s);
    }
    void receive(Mode mode,int t,Rank** ranks,hipEvent_t waited) {
        int peers=mode==owner?2:n;
        for (int j=0;j<peers;++j) if (j!=id) {
            while (ranks[j]->issued.load(std::memory_order_acquire)<=t) std::this_thread::yield();
            HIP_OK(hipStreamWaitEvent(s,ranks[j]->sent[t],0));
        }
        if (waited) HIP_OK(hipEventRecord(waited,s));
        float* mail=box+t*packet;
        if (mode==owner) {
            // Direct reads of one remote vector by update_norm or flush.
            shared(t,id?mail:b.y,id?moe.routed:mail+width);
        } else {
            take_packets<<<dim3((channels/n+((m::picks+n-1)/n)*m::latent+1023)/1024,n-1),256,0,s>>>(
                mail,a.o,moe.rows,id,n);
            HIP_OK(hipEventRecord(fork.ready,s));
            fork.start();
            m::mix_norm<<<1,256,0,fork.stream>>>(moe.rows,moe.weights,moe.norm,moe.z);
            q8(moe.expand,moe.z,moe.routed,m::latent,width,fork.stream);
            HIP_OK(hipEventRecord(fork.done,fork.stream));
            q8(a.wo,a.o,b.y,channels,width,s);
            HIP_OK(hipStreamWaitEvent(s,fork.done,0));
            shared(t,b.y,moe.routed);
        }
        HIP_OK(hipGetLastError());
    }
    Result snapshot() {
        HIP_OK(hipSetDevice(id));
        Result ref{host(r,steps*wide),host(a.cache+first*d::row_slots<true>,steps*d::row_slots<true>),
            host(a.index+first*d::index_stride,steps*d::index_stride),host(attention,steps*channels),host(routes,steps*width),
            host(ids,steps*d::top),host(picks,steps*m::picks),host(cuts,steps*2)};
        for (auto v:ref.r) require(std::isfinite(v),"nonfinite stock residual");
        for (int i:ref.picks) require(i>=0 && i<m::experts,"invalid expert");
        for (int t=0;t<steps;++t) {
            unsigned quota=ref.cut[2*t+1];
            require(quota && quota<=d::top,"invalid tie quota");
            for (int j=0;j<d::top;++j) {
                int p=ref.selected[t*d::top+j];
                require(p>=0 && p<=first+t,"invalid attention ID");
                if (j && j!=d::top-int(quota)) require(p>ref.selected[t*d::top+j-1],"nonascending IDs");
            }
        }
        // Independent last-row cut and earliest-tie order, using the exact
        // device score keys (no floating-point re-evaluation on the CPU).
        auto keys=host(a.keys,first+steps),sorted=keys;
        std::nth_element(sorted.begin(),sorted.begin()+d::top-1,sorted.end(),std::greater<unsigned>());
        unsigned cut=sorted[d::top-1];
        require(ref.cut[2*steps-2]==cut,"wrong final cut");
        int j=(steps-1)*d::top;
        for (int i=0;i<first+steps;++i) if (keys[i]>cut) require(ref.selected.at(j++)==i,"wrong strict ID");
        require(unsigned(steps*d::top-j)==ref.cut.back(),"wrong final quota");
        for (int i=0;i<first+steps && j<steps*d::top;++i) if (keys[i]==cut) require(ref.selected.at(j++)==i,"wrong tie ID");
        require(j==steps*d::top,"missing final IDs");
        return ref;
    }
    void verify(Mode mode,const Result& ref) {
        HIP_OK(hipSetDevice(id));
        if (mode!=owner || !id) {
            compare("cut/quota",ref.cut,cuts);
            compare("selected",ref.selected,ids);
            compare("cache",ref.cache,a.cache+first*d::row_slots<true>);
            compare("index",ref.index,a.index+first*d::index_stride);
            compare("attention",ref.o,attention);
        }
        if (mode!=owner || id) {
            compare("picks",ref.picks,picks);
            compare("route",ref.routed,routes);
        }
        compare("residual",ref.r,r);
    }
};

// Set the HIP device before destroying device-bound resources, including
// when a later rank's construction or an oracle check throws.
struct Destroy {
    void operator()(Rank* r) const { (void)hipSetDevice(r->id); delete r; }
};
using Clock=std::chrono::steady_clock;
struct Markers {
    std::vector<hipEvent_t> events;
    explicit Markers(int count):events(count*4) {
        for (auto& e:events) HIP_OK(hipEventCreate(&e));
    }
    ~Markers() { for (auto e:events) (void)hipEventDestroy(e); }
    void mark(int t,int i,hipStream_t s) { if (!events.empty()) HIP_OK(hipEventRecord(events[4*t+i],s)); }
    std::array<double,3> means() {
        std::array<double,3> out{};
        for (size_t i=0;i<events.size();i+=4) for (int j=0;j<3;++j) {
            float ms;
            HIP_OK(hipEventElapsedTime(&ms,events[i+j],events[i+j+1]));
            out[j]+=4000.*ms/events.size();
        }
        return out;
    }
};

// Precreate one submitter per device. The host rendezvous is after the
// producer's dispatch, NOT its completion. A unique event and mailbox per
// step remove overwrite races even when a submitter runs far ahead.
void run(Rank** ranks,Mode mode,int pass,Result& ref) {
    const int count=mode==stock?1:mode==owner?2:ranks[0]->n;
    const int steps=ranks[0]->steps;
    const bool profile=pass<0;
    std::memset(ranks[0]->box,0xff,size_t(steps)*packet*sizeof(float));
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    Clock::time_point end[4];
    std::array<double,3> phase[4];
    std::vector<std::thread> workers;
    for (int i=0;i<count;++i) workers.emplace_back([&,i]{
        try {
            Rank& r=*ranks[i];
            r.reset();
            Markers marks(profile?steps:0);
            ++ready;
            while (!go.load()) std::this_thread::yield();
            for (int t=0;t<steps;++t) {
                if (mode==stock) r.reference(t);
                else {
                    marks.mark(t,0,r.s);
                    r.send(mode,t);
                    marks.mark(t,1,r.s);
                    r.receive(mode,t,ranks,profile?marks.events[4*t+2]:nullptr);
                    marks.mark(t,3,r.s);
                }
            }
            HIP_OK(hipGetLastError());
            HIP_OK(hipStreamSynchronize(r.s));
            end[i]=Clock::now();
            if (profile) phase[i]=marks.means();
        } catch (const std::exception& e) {
            // A peer may already be waiting for our event. Fail the probe
            // process, never attempt to continue with a half-submitted row.
            std::fprintf(stderr,"theta-dsa rank %d: %s\n",i,e.what());
            std::_Exit(2);
        }
    });
    while (ready.load()!=count) std::this_thread::yield();
    auto start=Clock::now();
    go=true;
    for (auto& w:workers) w.join();
    double us=std::chrono::duration<double,std::micro>(*std::max_element(end,end+count)-start).count()/steps;
    if (ref.r.empty()) ref=ranks[0]->snapshot();
    for (int i=0;i<count;++i) ranks[i]->verify(mode,ref);
    if (profile) {
        for (int i=0;i<count;++i)
            std::printf("{\"mode\":\"%s\",\"rank\":%d,\"through_publish_us\":%.3f,\"wait_us\":%.3f,\"tail_us\":%.3f}\n",
                        names[mode],i,phase[i][0],phase[i][1],phase[i][2]);
    } else std::printf("{\"mode\":\"%s\",\"ranks\":%d,\"pass\":%d,\"us_per_block\":%.3f,\"exact\":true}\n",
                       names[mode],count,pass,us);
    std::fflush(stdout);
}
} // namespace

int main(int argc,char** argv) try {
    require(argc>=2 && argc<=6,"usage: nemo-theta-dsa VERIFIED_H5.gguf [2|4] [prefix] [steps] [block]");
    const int n=argc>2?std::stoi(argv[2]):2, prefix=argc>3?std::stoi(argv[3]):36997;
    const int steps=argc>4?std::stoi(argv[4]):128, layer=argc>5?std::stoi(argv[5]):5;
    require((n==2 || n==4) && steps>0 && steps<=4096 && prefix>=d::stream_select::min_n &&
            prefix<=d::stream_select::max_n-steps,"require TP2/4, 1..4096 steps in MI50 streaming range");
    const auto spec=architecture::graph.blocks.at(layer);
    require(layer<38 && spec.mixer==architecture::Mixer::DSA && spec.moe,"expected DSA + MoE before Lite tail");
    require(!setenv("NEMO_DECODE_PLAN","mi50",1) && mi50_plan() && !trace,"require MI50, no trace");
    Model model(argv[1]);
    float* mail=nullptr;
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&mail),size_t(steps)*packet*sizeof(float),
                         hipHostMallocPortable|hipHostMallocCoherent));
    auto release=[](float* p){ (void)hipHostFree(p); };
    std::unique_ptr<float,decltype(release)> guard(mail,release);
    std::unique_ptr<Rank,Destroy> storage[4];
    Rank* ranks[4]{};
    for (int i=0;i<n;++i) {
        HIP_OK(hipSetDevice(i));
        storage[i].reset(new Rank(model,i,n,prefix,steps,layer,mail));
        ranks[i]=storage[i].get();
    }
    std::printf("{\"block\":%d,\"prefix\":%d,\"steps\":%d,\"tp\":%d,\"synthetic_residuals\":true}\n",layer,prefix,steps,n);
    Result ref;
    for (auto mode:{stock,owner,symmetric}) run(ranks,mode,0,ref); // warmup
    for (int pass=1;pass<=4;++pass)
        for (int i=0;i<3;++i) run(ranks,Mode(pass%2?i:2-i),pass,ref);
    for (auto mode:{owner,symmetric}) run(ranks,mode,-1,ref);
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"theta-dsa: %s\n",e.what()); return 1; }
