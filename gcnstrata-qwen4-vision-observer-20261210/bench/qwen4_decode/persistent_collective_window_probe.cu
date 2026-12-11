// Keep the source-pinned four-node graph comparator and its independent host
// payload/guard/epoch oracle unchanged in this standalone experiment.
#define main retained_graph_comparator_entry
#include "collective_window_probe.cu"
#undef main
#include <hip/hip_cooperative_groups.h>

namespace CG = cooperative_groups;
constexpr int ResidentBlocks = 16, ResidentThreads = 256;
struct DevicePhase {
    size_t offset;
    int kind, rows, columns, first, ranks, owner, full_words, local_words;
};
struct PersistentArgs {
    const DevicePhase* phases;
    int count, rank, fault;
    const uint32_t* source;
    uint32_t* output;
    uint32_t* status;
    uint32_t* control;
    Pointers wire, flags;
};

__device__ uint32_t world_error(const uint32_t* control) {
    if (*(const volatile uint32_t*)(control + 1)) return 4;
    for (int d = 0; d < 4; ++d)
        if (*(const volatile uint32_t*)(control + 2 + d)) return 2;
    return 0;
}
// Every rank owns a separate coherent error word. No competing non-atomic
// error stores from different devices can erase a failure.
__device__ void rank_error(PersistentArgs a, uint32_t reason) {
    *(volatile uint32_t*)(a.control + 2 + a.rank) = reason;
    __threadfence_system();
}
__device__ int device_offset(const DevicePhase& p, int rank, int i) {
    const int r = rank - p.first;
    if (p.kind == int(W::Kind::Broadcast)) return i;
    if (p.kind == int(W::Kind::Columns)) {
        const int n = p.columns / p.ranks;
        return (i / n) * p.columns + r * n + i % n;
    }
    if (p.kind == int(W::Kind::LinearQ81)) {
        const int n = 144 / p.ranks;
        return (i / n) * 144 + r * n + i % n;
    }
    const int n = 1152 / p.ranks, block = (i % n) / 9;
    const int key_head = block / 4 % (16 / p.ranks);
    const int bank = block / (4 * (16 / p.ranks));
    const int full_block = (r * (16 / p.ranks) + key_head + bank * 16) * 4 + block % 4;
    return (i / n) * 1152 + full_block * 9 + i % 9;
}

// Real cooperative-grid admission is required; ordinary over-subscribed spin
// grids are deliberately not a fallback. All sixteen copy CTAs remain useful.
// Each active phase has three complete grid ordering points: all producer
// writes, the leader's signal/wait decision, and all cached consumer copies.
__global__ void __launch_bounds__(ResidentThreads) persistent_window(PersistentArgs a) {
    const auto grid = CG::this_grid();
    const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
    const uint32_t epoch = *(const volatile uint32_t*)a.control;
    for (int phase = 0; phase < a.count; ++phase) {
        const DevicePhase p = a.phases[phase];
        const bool consumer = a.rank >= p.first && a.rank < p.first + p.ranks;
        const bool broadcast = p.kind == int(W::Kind::Broadcast);
        const bool producer = broadcast ? a.rank == p.owner : consumer;
        if (!producer && !consumer) continue; // Uniform for this complete grid.
        if (producer) {
            for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < p.local_words;
                 i += ResidentBlocks * ResidentThreads) {
                const int offset = device_offset(p, a.rank, i);
                const int source = p.kind == int(W::Kind::Columns) ? offset : i;
                const uint32_t x = a.source[p.offset + source];
                for (int peer = p.first; peer < p.first + p.ranks; ++peer)
                    reinterpret_cast<volatile uint32_t*>(a.wire.at[peer])[p.offset + offset] = x;
            }
            // Same per-writer system ordering as the retained parallel kernel.
            __threadfence_system();
        }
        grid.sync();
        if (leader) {
            uint32_t error = world_error(a.control);
            if (!error && producer) {
                const uint32_t sent = epoch + uint32_t(a.fault == 2 && phase == 0);
                for (int peer = p.first; peer < p.first + p.ranks; ++peer)
                    reinterpret_cast<volatile uint32_t*>(a.flags.at[peer])[phase * FlagPitch + a.rank * FlagStride] = sent;
                __threadfence_system();
            }
            if (!error && consumer) {
                const auto started = wall_clock64();
                for (;;) {
                    if ((error = world_error(a.control))) break;
                    bool complete = true;
                    for (int peer = 0; peer < 4; ++peer) {
                        if (!(broadcast ? peer == p.owner : peer >= p.first && peer < p.first + p.ranks)) continue;
                        const uint32_t got = reinterpret_cast<const volatile uint32_t*>(a.flags.at[a.rank])
                            [phase * FlagPitch + peer * FlagStride];
                        if (got > epoch) { error = 8; break; }
                        complete = complete && got == epoch;
                    }
                    if (error || complete) break;
                    if ((wall_clock64() - started) * 40ull > WaitNs) { error = 1; break; }
                    __nanosleep(100);
                }
            }
            // Deliberately cancel after the final valid wait, not only before
            // an early wait. The host must reject a completed/cancelled flight.
            if (!error && a.fault == 3 && a.rank == 3 && phase == a.count - 1) {
                *(volatile uint32_t*)(a.control + 1) = 1;
                error = 4;
            }
            if (error) rank_error(a, error);
            *(volatile uint32_t*)a.status = error;
            __threadfence_system();
        }
        grid.sync();
        // The leader cannot change status again until EVERY block passes the
        // final barrier below. Thus this exit is uniform even under late cancel.
        if (*(const volatile uint32_t*)a.status) return;
        if (consumer) {
            for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < p.full_words;
                 i += ResidentBlocks * ResidentThreads)
                a.output[p.offset + i] = reinterpret_cast<const volatile uint32_t*>(a.wire.at[a.rank])[p.offset + i];
        }
        grid.sync();
    }
}

struct PersistentWorld : World {
    std::array<DevicePhase*, 4> device_phases{};
    std::array<uint32_t*, 4> status{};
    std::array<PersistentArgs, 4> args{};
    bool failed = false;
    explicit PersistentWorld(W::Plan p) : World(std::move(p)) {
        std::vector<DevicePhase> phases;
        for (size_t i = 0; i < plan.phases.size(); ++i) {
            const auto& x = plan.phases[i];
            phases.push_back({offsets[i],int(x.kind),x.rows,x.columns,x.first,x.ranks,x.owner,x.full_words(),x.local_words()});
        }
        for (int d = 0; d < 4; ++d) {
            check(cudaSetDevice(d), "persistent device");
            cudaDeviceProp property{}; check(cudaGetDeviceProperties(&property,d), "persistent properties");
            int cooperative = 0, blocks_per_cu = 0;
            check(hipDeviceGetAttribute(&cooperative,hipDeviceAttributeCooperativeLaunch,d), "cooperative capability");
            need(cooperative == 1, "cooperative launch unsupported; no unsafe spin-grid fallback");
            check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu,persistent_window,ResidentThreads,0), "resident bound");
            need(blocks_per_cu > 0 && ResidentBlocks <= blocks_per_cu * property.multiProcessorCount,
                 "persistent grid exceeds actual compiled-resource residency");
            hipFuncAttributes attributes{};
            check(hipFuncGetAttributes(&attributes,reinterpret_cast<const void*>(persistent_window)), "persistent function attributes");
            std::printf("{\"kind\":\"cooperative_admission\",\"device\":%d,\"actual_CUs\":%d,\"blocks_per_CU\":%d,\"grid\":%d,\"threads\":%d,\"registers_per_thread\":%d,\"static_shared_bytes\":%zu,\"local_bytes\":%zu}\n",
                d,property.multiProcessorCount,blocks_per_cu,ResidentBlocks,ResidentThreads,attributes.numRegs,
                attributes.sharedSizeBytes,attributes.localSizeBytes);
            check(cudaMalloc((void**)&device_phases[d],phases.size()*sizeof(DevicePhase)), "phase allocation");
            check(cudaMemcpy(device_phases[d],phases.data(),phases.size()*sizeof(DevicePhase),cudaMemcpyHostToDevice), "phase upload");
            check(cudaMalloc((void**)&status[d],Guard*sizeof(uint32_t)), "status allocation");
            std::vector<uint32_t> initial(Guard,Canary);initial[0]=0;
            check(cudaMemcpy(status[d],initial.data(),initial.size()*4,cudaMemcpyHostToDevice), "status initialization");
            args[d]={device_phases[d],int(phases.size()),d,0,card[d].source,card[d].output,status[d],card[d].control,{},{}};
            for (int peer=0;peer<4;++peer) {args[d].wire.at[peer]=card[peer].wire;args[d].flags.at[peer]=card[peer].flags;}
        }
        std::fflush(stdout);
    }
    ~PersistentWorld() {
        if(host) {host[1]=1;std::atomic_thread_fence(std::memory_order_seq_cst);}
        for(int d=0;d<4;++d) {
            (void)cudaSetDevice(d);(void)cudaStreamSynchronize(card[d].stream);
            if(device_phases[d]) (void)cudaFree(device_phases[d]);
            if(status[d]) (void)cudaFree(status[d]);
        }
    }
    double launch(int fault=0) {
        need(!failed,"failed cooperative world requires explicit drained reset");
        need(host[1]==0 && host[2]==0 && host[3]==0 && host[4]==0 && host[5]==0,"dirty control before new flight");
        need(epoch != UINT32_MAX,"cooperative epoch exhausted");
        const auto started=std::chrono::steady_clock::now();
        host[0]=++epoch;if(fault==1)host[1]=1;std::atomic_thread_fence(std::memory_order_seq_cst);
        for(int d:{3,2,1,0}) {
            check(cudaSetDevice(d),"cooperative launch device");args[d].fault=fault;
            void* kernel_args[]={&args[d]};
            check(hipLaunchCooperativeKernel(reinterpret_cast<const void*>(persistent_window),
                dim3(ResidentBlocks),dim3(ResidentThreads),kernel_args,0,card[d].stream),"cooperative launch");
        }
        drain();
        failed=host[1]||host[2]||host[3]||host[4]||host[5];
        need(fault?failed:!failed,"cooperative completion did not match cancellation/epoch contract");
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
    }
    void reset_failed() {
        need(failed,"failure reset requires a rejected flight");drain();
        for(int d=0;d<4;++d) {
            check(cudaSetDevice(d),"reset status device");
            check(cudaMemset(status[d],0,sizeof(uint32_t)),"reset per-grid status");
        }
        for(int i=1;i<6;++i)host[i]=0;
        std::atomic_thread_fence(std::memory_order_seq_cst);failed=false;
    }
    void verify_status() {
        std::vector<uint32_t> actual(Guard),expected(Guard,Canary);expected[0]=0;
        for(int d=0;d<4;++d) {
            check(cudaSetDevice(d),"status read device");
            check(cudaMemcpy(actual.data(),status[d],actual.size()*4,cudaMemcpyDeviceToHost),"status read");
            need(actual==expected,"status or status canary mismatch");
        }
    }
};

template<class WorldType> void checked_rounds(WorldType& w, bool persistent,int T,int ranks,int arm,
                                            uint64_t& compared) {
    w.prepare(0);w.launch();compared+=w.verify(0);
    w.prepare(1);w.launch();compared+=w.verify(1);
    w.prepare(0);w.launch();compared+=w.verify(0);
    for(int warm=0;warm<3;++warm)w.launch();
    std::vector<double> samples;for(int i=0;i<11;++i)samples.push_back(w.launch());
    compared+=w.verify(0);auto sorted=samples;std::sort(sorted.begin(),sorted.end());
    std::printf("{\"kind\":\"complete_transport_window\",\"T\":%d,\"ranks\":%d,\"arm\":%d,\"persistent\":%s,\"phases\":%zu,\"copy_CTAs\":16,\"median_host_window_ms\":%.6f,\"samples_ms\":[",
        T,ranks,arm,persistent?"true":"false",w.plan.phases.size(),sorted[5]);
    for(size_t i=0;i<samples.size();++i)std::printf("%s%.6f",i?",":"",samples[i]);
    std::printf("],\"payload_A_B_A\":true,\"all_payload_guards_inactive_planes_epochs_exact\":true}\n");std::fflush(stdout);
}

int main() {try {
    uint64_t compared=0;int cases=0,cancel_cases=0;
    for(int T:{2,3,4})for(int ranks:{4,2})for(int arm=0;arm<3;++arm) {
        if(arm==1) {
            PersistentWorld w(W::make_plan(ranks,T));
            checked_rounds(w,true,T,ranks,arm,compared);w.verify_status();
            for(int fault:{1,2,3}) {
                const double ms=w.launch(fault);
                std::printf("{\"kind\":\"rejected_flight\",\"T\":%d,\"ranks\":%d,\"fault\":%d,\"drained_ms\":%.6f,\"cancel\":%u,\"errors\":[%u,%u,%u,%u],\"output_accepted\":false}\n",
                    T,ranks,fault,ms,w.host[1],w.host[2],w.host[3],w.host[4],w.host[5]);
                w.reset_failed();w.prepare(1);w.launch();compared+=w.verify(1);w.verify_status();++cancel_cases;
            }
        }else{
            World w(W::make_plan(ranks,T));w.prepare(0);w.capture();
            checked_rounds(w,false,T,ranks,arm,compared);
        }
        ++cases;
    }
    std::printf("{\"status\":\"PASS\",\"cases\":%d,\"rejected_and_drained_reset_cases\":%d,\"compared_words\":%llu,\"compute_kernels\":0,\"model_execution\":false,\"external_island_progress_tested\":false,\"cooperative_graph_capture_tested\":false,\"state_capacity_or_TG_claim\":false}\n",cases,cancel_cases,(unsigned long long)compared);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"persistent transport probe failed: %s\n",e.what());return 1;}}
