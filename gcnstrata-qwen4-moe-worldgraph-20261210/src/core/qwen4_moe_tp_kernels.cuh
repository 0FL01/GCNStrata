// Included in qwen4_ep_window.cu's anonymous namespace. The candidate changes
// distributed dataflow, retaining the existing bounded epoch/lease lifetime.
__global__ void tp_pack_kernel(const uint32_t* q8,int qwords,const int32_t* ids,
    const uint32_t* weights,int entries,uint32_t* input) {
    for(int i=threadIdx.x;i<qwords;i+=blockDim.x) input[i]=q8[i];
    for(int i=threadIdx.x;i<entries;i+=blockDim.x) {
        input[qwords+i]=uint32_t(ids[i]);input[qwords+entries+i]=weights[i];
    }
}
__global__ void tp_plan_kernel(const int32_t* ids,int entries,const unsigned long long* pointers,
    Plan* plan,uint32_t* control) {
    if(threadIdx.x) return;
    K::qwen4_moe_tp_plan_fill(ids,entries,pointers,*plan);
    if(plan->counts[2]) mark_error(control,2);
}
struct TpDestinations { uint32_t* at[4]{}; };
__global__ void tp_allgather_kernel(const uint32_t* input,TpDestinations out,int rank,int entries) {
    // Each original 32-channel quantization block is copied as nine words.
    // Every rank writes disjoint complete blocks into persistent uncached hq.
    constexpr int quarter=128/32*9,full=512/32*9;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<entries*quarter;i+=gridDim.x*blockDim.x) {
        const uint32_t value=input[i];const int offset=(i/quarter)*full+rank*quarter+i%quarter;
        for(int d=0;d<4;++d) reinterpret_cast<volatile uint32_t*>(out.at[d])[offset]=value;
    }
    __threadfence_system();
}
__global__ void tp_signal_all_kernel(TpDestinations flags,const uint32_t* control) {
    if(threadIdx.x) return;
    __threadfence_system();const uint32_t epoch=*(const volatile uint32_t*)control;
    for(int d=0;d<4;++d) *(volatile uint32_t*)flags.at[d]=epoch;
    __threadfence_system();
}
__global__ void tp_wait_all_kernel(TpDestinations flags,int rank,uint32_t* control,
    uint32_t* failure,int owner,int layer) {
    if(threadIdx.x) return;
    const uint32_t epoch=*(const volatile uint32_t*)control;const auto begin=wall_clock64();
    for(;;) {
        if(*(const volatile uint32_t*)(control+1)) {mark_error(control,4);return;}
        if(*(const volatile uint32_t*)(control+2)) return;
        int pending=-1;uint32_t seen=0;
        for(int d=0;d<4;++d) if(d!=rank) {
            const uint32_t value=*(const volatile uint32_t*)flags.at[d];
            if(value>epoch) {wait_failure(failure,8,epoch,owner,layer,d,value,uint32_t(wall_clock64()-begin));mark_error(control,8);return;}
            if(value!=epoch) {pending=d;seen=value;}
        }
        if(pending<0) break;
        if((wall_clock64()-begin)*40ull>WaitNs) {
            wait_failure(failure,1,epoch,owner,layer,pending,seen,uint32_t(wall_clock64()-begin));mark_error(control,1);return;
        }
        __nanosleep(100);
    }
    __threadfence_system();
}
__global__ void tp_return_kernel(const uint32_t* compact,uint32_t* full,int rank,int T) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<T*512;i+=gridDim.x*blockDim.x)
        reinterpret_cast<volatile uint32_t*>(full)[(i/512)*2048+rank*512+i%512]=compact[i];
    __threadfence_system();
}
__global__ void tp_add_shared_kernel(const volatile float* routed,const float* shared,float* output,int words) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<words) output[i]=routed[i]+shared[i];
}
__global__ void tp_compare_bank_kernel(const uint8_t* copy,const unsigned long long* original,
    K::NativeExpertLayout layout,int rank,uint32_t* control) {
    const size_t gu=128*layout.gu_row,down=512*layout.d_row,blob=2*gu+down,vectors=blob/16;
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size_t(Experts)*vectors;i+=size_t(gridDim.x)*blockDim.x) {
        const int e=int(i/vectors);const size_t byte=(i%vectors)*16;
        const size_t source=byte<gu?rank*gu+byte:
            byte<2*gu?layout.up_off+rank*gu+(byte-gu):layout.down_off+rank*down+(byte-2*gu);
        const uint4 a=reinterpret_cast<const uint4*>(copy)[i];
        const uint4 b=*reinterpret_cast<const uint4*>(original[e]+source);
        if(a.x!=b.x || a.y!=b.y || a.z!=b.z || a.w!=b.w) {mark_error(control,16);return;}
    }
}
