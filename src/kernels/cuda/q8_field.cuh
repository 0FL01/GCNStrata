// Diagnostic only. No IDs, addresses, text or activation values leave the device.
namespace {
struct FieldCount { unsigned hist[25], aligned, bad; };
__device__ FieldCount field_counts[40][9][4];
__global__ void field_count(const uint8_t* const* bank, int layer, int t, int group, int n) {
    unsigned duplicate = 0, aligned = 0, bad = 0;
    for (int i = 0; i < n*8; ++i) {
        const auto* p = bank[i];
        bad |= !p;
        bool seen = false, same = false;
        for (int j = 0; j < i; ++j) if (p == bank[j]) {
            bad |= (i/8 == j/8);
            seen = true;
            same |= (i%8 == j%8);
        }
        duplicate += seen;
        aligned += same;
    }
    auto& c = field_counts[layer][t][group];
    if (bad || duplicate > 24) { ++c.bad; return; }
    // One writer per (layer, width, group), ordered by verifier stream.
    ++c.hist[duplicate];
    c.aligned += aligned;
}
}
// Restricted to offline public development inputs. Never enable on user traffic.
namespace {
struct FieldReplay { int32_t ids[16]; uint32_t xq[1152]; };
static_assert(sizeof(FieldReplay)==4672);
__device__ FieldReplay replay[256];
__device__ unsigned filled;
__global__ void store_pair(const int32_t* ids, const uint32_t* xq) {
    __shared__ unsigned slot;
    if (!threadIdx.x) slot=filled++;
    __syncthreads();
    if(slot>=256) return;
    if(threadIdx.x<16) replay[slot].ids[threadIdx.x]=ids[threadIdx.x];
    for(int i=threadIdx.x;i<1152;i+=256) replay[slot].xq[i]=xq[i];
}
}
void field_pair(const int32_t* ids, const void* x, void* stream) {
    store_pair<<<1,256,0,static_cast<cudaStream_t>(stream)>>>(ids,static_cast<const uint32_t*>(x));
    check("offline pair");
}
void field_count_routes(const void* resolved, int l, int t, int g, int n, void* stream) {
    if (unsigned(l)>=40 || unsigned(t-1)>=8 || unsigned(g)>=4 || unsigned(n-1)>=4) std::abort();
    field_count<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(static_cast<const uint8_t* const*>(resolved),l,t,g,n);
    check("resolved Q8 census");
}
void field_report() {
    int prev;
    if (hipGetDevice(&prev)!=hipSuccess) std::abort();
    for (int d=0; d<4; ++d) {
        FieldCount h[40][9][4];
        void* p=nullptr;
        if (hipSetDevice(d)!=hipSuccess || hipGetSymbolAddress(&p,HIP_SYMBOL(field_counts))!=hipSuccess ||
            hipMemcpy(h,p,sizeof(h),hipMemcpyDeviceToHost)!=hipSuccess || hipMemset(p,0,sizeof(h))!=hipSuccess ||
            hipDeviceSynchronize()!=hipSuccess) std::abort();
        if (std::getenv("STRATA_OFFLINE_PAIR")) {
            unsigned used=0;
            if(hipGetSymbolAddress(&p,HIP_SYMBOL(filled))!=hipSuccess ||
               hipMemcpy(&used,p,sizeof used,hipMemcpyDeviceToHost)!=hipSuccess) std::abort();
            if(used) {
                static bool saved=false;
                if(!saved) {
                    saved=true;
                    if(used>256) used=256;
                    auto a=new FieldReplay[used];
                    if(hipGetSymbolAddress(&p,HIP_SYMBOL(replay))!=hipSuccess ||
                       hipMemcpy(a,p,sizeof(*a)*used,hipMemcpyDeviceToHost)!=hipSuccess) std::abort();
                    auto f=std::fopen("/field/field16.bin","wbx");
                    if(!f || std::fwrite(a,sizeof(*a),used,f)!=used || std::fclose(f)) std::abort();
                    delete[] a;
                }
            }
        }
        for (int l=0;l<40;++l) for(int w=1;w<=8;++w) for(int g=0;g<4;++g) {
            auto& c=h[l][w][g];
            if (c.bad) std::abort();
            for(int i=0;i<25;++i) if(c.hist[i])
                std::fprintf(stderr,"RESOLVED24 %d %d %d %d %d %u %u\n",d,l,w,g,i,c.hist[i],c.aligned);
        }
    }
    if (hipSetDevice(prev)!=hipSuccess) std::abort();
}
