#include "collective_window_plan.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace W = collective_window;
constexpr int Guard = 64, FlagPitch = 64, FlagStride = 16;
constexpr uint32_t Canary = 0x9e3779b9u, Poison = 0xcab5a17eu;
constexpr unsigned long long WaitNs = 5000000000ull;
struct Pointers { uint32_t* at[4]{}; };
void need(bool x, const char* why) { if (!x) throw std::runtime_error(why); }
void check(cudaError_t x, const char* why) {
    if (x != cudaSuccess) throw std::runtime_error(std::string(why) + ": " + cudaGetErrorString(x));
}
// Original four-node transport: parallel producer, signal, wait, cached copy.
// Two-rank variants change the participant count and whole-block partition.
// They intentionally do not use the slower one-CTA fused implementation.
__global__ void publish(const uint32_t* input, Pointers target, int words) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        const uint32_t value = input[i];
        for (int peer = 0; peer < 4; ++peer) if (target.at[peer])
            reinterpret_cast<volatile uint32_t*>(target.at[peer])[i] = value;
    }
    __threadfence_system();
}
template<int Ranks>
__global__ void columns(const uint32_t* input, Pointers target, int rows, int columns, int rank) {
    const int count = columns / Ranks;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * count; i += gridDim.x * blockDim.x) {
        const int offset = (i / count) * columns + rank * count + i % count;
        const uint32_t value = input[offset];
        for (int peer = 0; peer < Ranks; ++peer)
            reinterpret_cast<volatile uint32_t*>(target.at[peer])[offset] = value;
    }
    __threadfence_system();
}
template<int Ranks, bool Gdn>
__global__ void q81(const uint32_t* input, Pointers target, int rows, int rank) {
    constexpr int Full = Gdn ? 1152 : 144, Local = Full / Ranks;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * Local; i += gridDim.x * blockDim.x) {
        int offset;
        if constexpr (Gdn) {
            const int block = (i % Local) / 9;
            const int key_head = block / 4 % (16 / Ranks);
            const int value_bank = block / (4 * (16 / Ranks));
            const int full_block = (rank * (16 / Ranks) + key_head + value_bank * 16) * 4 + block % 4;
            offset = (i / Local) * Full + full_block * 9 + i % 9;
        } else offset = (i / Local) * Full + rank * Local + i % Local;
        const uint32_t value = input[i];
        for (int peer = 0; peer < Ranks; ++peer)
            reinterpret_cast<volatile uint32_t*>(target.at[peer])[offset] = value;
    }
    __threadfence_system();
}
__global__ void signal(Pointers flags, const uint32_t* control) {
    if (threadIdx.x) return;
    const uint32_t epoch = *(const volatile uint32_t*)control;
    __threadfence_system();
    for (int peer = 0; peer < 4; ++peer) if (flags.at[peer])
        *(volatile uint32_t*)flags.at[peer] = epoch;
    __threadfence_system();
}
__global__ void wait_flags(Pointers flags, uint32_t* control) {
    if (threadIdx.x) return;
    const auto begin = wall_clock64();
    const uint32_t epoch = *(const volatile uint32_t*)control;
    uint32_t error = 0;
    for (;;) {
        if (*(const volatile uint32_t*)(control + 1)) { error = 4; break; }
        if (*(const volatile uint32_t*)(control + 2)) return;
        bool complete = true;
        for (int peer = 0; peer < 4; ++peer) if (flags.at[peer]) {
            const uint32_t seen = *(const volatile uint32_t*)flags.at[peer];
            if (seen > epoch) { error = 8; break; }
            complete = complete && seen == epoch;
        }
        if (error || complete) break;
        if ((wall_clock64() - begin) * 40ull > WaitNs) { error = 1; break; }
        __nanosleep(100);
    }
    if (error) *(volatile uint32_t*)(control + 2) = error;
    __threadfence_system();
}
__global__ void cached_copy(uint32_t* out, const volatile uint32_t* in, int words) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) out[i] = in[i];
}
uint32_t value(int round, int phase, int rank, int word) {
    uint32_t x = uint32_t(round + 3) * 0x31415927u ^ uint32_t(phase + 9) * 0x9e3779b9u ^
                 uint32_t(rank + 17) * 0x85ebca6bu ^ uint32_t(word + 1);
    x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16; return x;
}
struct Card {
    uint32_t *source = nullptr, *wire = nullptr, *output = nullptr, *flags = nullptr, *control = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};
struct World {
    W::Plan plan;
    std::array<Card, 4> card{};
    std::array<std::vector<uint32_t>, 4> sources;
    std::vector<size_t> offsets;
    size_t words = 0;
    uint32_t* host = nullptr;
    uint32_t epoch = 0;
    explicit World(W::Plan p) : plan(std::move(p)) {
        for (const auto& phase : plan.phases) { offsets.push_back(words + Guard); words += phase.full_words() + 2 * Guard; }
        int n = 0; check(cudaGetDeviceCount(&n), "device count"); need(n == 4, "exactly four visible GPUs required");
        check(hipHostMalloc((void**)&host, 64, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent), "coherent control");
        std::memset(host, 0, 64);
        for (int d = 0; d < 4; ++d) {
            check(cudaSetDevice(d), "device"); cudaDeviceProp property{};
            check(cudaGetDeviceProperties(&property, d), "properties");
            need(!std::strncmp(property.gcnArchName, "gfx906", 6) && property.warpSize == 64, "gfx906 wave64 required");
            int wall_khz = 0; check(hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, d), "wall clock rate");
            need(wall_khz == 25000, "retained 40ns timeout conversion requires 25000kHz");
            for (int peer = 0; peer < 4; ++peer) if (peer != d) {
                int access = 0; check(cudaDeviceCanAccessPeer(&access, d, peer), "peer query"); need(access, "peer access");
                const auto e = cudaDeviceEnablePeerAccess(peer, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError(); else check(e, "peer enable");
            }
            auto& c = card[d]; check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking), "stream");
            check(cudaMalloc((void**)&c.source, words * 4), "source");
            check(hipExtMallocWithFlags((void**)&c.wire, words * 4, hipDeviceMallocUncached), "wire");
            check(cudaMalloc((void**)&c.output, words * 4), "output");
            check(hipExtMallocWithFlags((void**)&c.flags, plan.phases.size() * FlagPitch * 4, hipDeviceMallocUncached), "flags");
            check(cudaHostGetDevicePointer((void**)&c.control, host, 0), "control mapping");
        }
    }
    ~World() {
        if (host) { host[1] = 1; std::atomic_thread_fence(std::memory_order_seq_cst); }
        for (int d = 0; d < 4; ++d) {
            (void)cudaSetDevice(d); auto& c = card[d]; if (c.stream) (void)cudaStreamSynchronize(c.stream);
            if (c.exec) (void)cudaGraphExecDestroy(c.exec); if (c.graph) (void)cudaGraphDestroy(c.graph);
            for (auto ptr : {c.source, c.wire, c.output, c.flags}) if (ptr) (void)cudaFree(ptr);
            if (c.stream) (void)cudaStreamDestroy(c.stream);
        }
        if (host) (void)cudaFreeHost(host);
    }
    void drain() {
        for (int d = 0; d < 4; ++d) { check(cudaSetDevice(d), "drain device"); check(cudaStreamSynchronize(card[d].stream), "drain"); }
    }
    void prepare(int round) {
        drain();
        for (int d = 0; d < 4; ++d) {
            check(cudaSetDevice(d), "prepare device"); auto& c = card[d];
            sources[d].assign(words, Canary); std::vector<uint32_t> empty(words, Canary);
            std::vector<uint32_t> flags(plan.phases.size() * FlagPitch, Canary);
            for (size_t phase = 0; phase < plan.phases.size(); ++phase) {
                const auto& p = plan.phases[phase]; const size_t at = offsets[phase];
                std::fill_n(sources[d].begin() + at, p.full_words(), Poison);
                std::fill_n(empty.begin() + at, p.full_words(), Poison);
                if (p.producer(d)) for (int i = 0; i < p.local_words(); ++i)
                    sources[d][at + W::source_offset(p, d, i)] = value(round, int(phase), d, i);
                if (p.consumer(d)) for (int producer = 0; producer < 4; ++producer) if (p.producer(producer))
                    flags[phase * FlagPitch + producer * FlagStride] = epoch;
            }
            check(cudaMemcpy(c.source, sources[d].data(), words * 4, cudaMemcpyHostToDevice), "source upload");
            check(cudaMemcpy(c.wire, empty.data(), words * 4, cudaMemcpyHostToDevice), "wire poison");
            check(cudaMemcpy(c.output, empty.data(), words * 4, cudaMemcpyHostToDevice), "output poison");
            check(cudaMemcpy(c.flags, flags.data(), flags.size() * 4, cudaMemcpyHostToDevice), "flags upload");
        }
    }
    template<int Ranks> void gather(const W::Phase& p, int rank, uint32_t* source, Pointers dest, cudaStream_t stream) {
        if (p.kind == W::Kind::Columns) columns<Ranks><<<16,256,0,stream>>>(source,dest,p.rows,p.columns,rank);
        else if (p.kind == W::Kind::GdnQ81) q81<Ranks,true><<<16,256,0,stream>>>(source,dest,p.rows,rank);
        else q81<Ranks,false><<<16,256,0,stream>>>(source,dest,p.rows,rank);
    }
    void record(int d) {
        auto& c = card[d];
        for (size_t phase = 0; phase < plan.phases.size(); ++phase) {
            const auto& p = plan.phases[phase]; const size_t at = offsets[phase];
            if (p.producer(d)) {
                Pointers destination{}, sent{};
                for (int i = 0; i < p.ranks; ++i) {
                    const int peer = p.first + i;
                    destination.at[i] = card[peer].wire + at;
                    sent.at[peer] = card[peer].flags + phase * FlagPitch + d * FlagStride;
                }
                if (p.kind == W::Kind::Broadcast) publish<<<16,256,0,c.stream>>>(c.source+at,destination,p.full_words());
                else if (p.ranks == 4) gather<4>(p,d-p.first,c.source+at,destination,c.stream);
                else gather<2>(p,d-p.first,c.source+at,destination,c.stream);
                signal<<<1,64,0,c.stream>>>(sent,c.control);
            }
            if (p.consumer(d)) {
                Pointers seen{};
                for (int producer = 0; producer < 4; ++producer) if (p.producer(producer))
                    seen.at[producer] = c.flags + phase * FlagPitch + producer * FlagStride;
                wait_flags<<<1,64,0,c.stream>>>(seen,c.control);
                cached_copy<<<16,256,0,c.stream>>>(c.output+at,c.wire+at,p.full_words());
            }
        }
        check(cudaGetLastError(), "recorded kernels");
    }
    void capture() {
        const auto nodes = W::census(plan).nodes;
        for (int d = 0; d < 4; ++d) {
            check(cudaSetDevice(d), "capture device"); auto& c = card[d];
            check(cudaStreamBeginCapture(c.stream,cudaStreamCaptureModeThreadLocal), "capture begin"); record(d);
            check(cudaStreamEndCapture(c.stream,&c.graph), "capture end");
            size_t actual = 0; check(hipGraphGetNodes(c.graph,nullptr,&actual), "graph node census");
            need(actual == size_t(nodes[d]), "captured graph differs from CPU node census");
            check(cudaGraphInstantiate(&c.exec,c.graph,nullptr,nullptr,0), "instantiate");
        }
    }
    double launch() {
        const auto begin = std::chrono::steady_clock::now();
        host[0] = ++epoch; host[1] = 0; host[2] = 0; std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int d : {3,2,1,0}) {
            check(cudaSetDevice(d), "launch device"); check(cudaGraphLaunch(card[d].exec,card[d].stream), "graph launch");
        }
        drain(); need(host[2] == 0 && host[1] == 0, "collective error or cancellation");
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    }
    uint64_t verify(int round) {
        uint64_t compared = 0;
        for (int d = 0; d < 4; ++d) {
            check(cudaSetDevice(d), "verify device"); auto& c = card[d];
            std::vector<uint32_t> expected(words, Canary), got(words), flags(plan.phases.size()*FlagPitch,Canary);
            for (size_t phase = 0; phase < plan.phases.size(); ++phase) {
                const auto& p = plan.phases[phase]; const size_t at = offsets[phase];
                std::fill_n(expected.begin()+at,p.full_words(),Poison);
                if (p.consumer(d)) for (int producer = 0; producer < 4; ++producer) if (p.producer(producer)) {
                    for (int i = 0; i < p.local_words(); ++i)
                        expected[at+W::destination_offset(p,producer,i)] = value(round,int(phase),producer,i);
                    flags[phase*FlagPitch+producer*FlagStride] = epoch;
                }
            }
            check(cudaMemcpy(got.data(),c.source,words*4,cudaMemcpyDeviceToHost), "source read");
            need(got == sources[d], "source mutated"); compared += words;
            check(cudaMemcpy(got.data(),c.output,words*4,cudaMemcpyDeviceToHost), "output read");
            need(got == expected, "cached output, inactive plane or guard mismatch"); compared += words;
            check(cudaMemcpy(got.data(),c.wire,words*4,cudaMemcpyDeviceToHost), "wire read");
            need(got == expected, "unique phase inbox or guard mismatch"); compared += words;
            got.resize(flags.size()); check(cudaMemcpy(got.data(),c.flags,got.size()*4,cudaMemcpyDeviceToHost), "flag read");
            need(got == flags, "epoch or flag guard mismatch"); compared += flags.size();
        }
        return compared;
    }
};
int main() { try {
    uint64_t compared = 0; int cases = 0;
    for (int T : {2,3,4}) for (int arm = 0; arm < 3; ++arm) {
        const int ranks = arm == 1 ? 2 : 4;
        World world(W::make_plan(ranks,T)); world.prepare(0); world.capture();
        world.launch(); compared += world.verify(0);
        world.prepare(1); world.launch(); compared += world.verify(1);
        world.prepare(0); world.launch(); compared += world.verify(0);
        for (int warm = 0; warm < 3; ++warm) world.launch();
        std::vector<double> samples;
        for (int i = 0; i < 11; ++i) samples.push_back(world.launch());
        compared += world.verify(0);
        auto sorted = samples; std::sort(sorted.begin(),sorted.end());
        const auto c = W::census(world.plan);
        std::printf("{\"kind\":\"transport_window\",\"T\":%d,\"arm\":%d,\"ranks_per_pair\":%d,\"phases\":%zu,\"remote_write_bytes\":%llu,\"cached_receive_bytes\":%llu,\"nodes\":[%d,%d,%d,%d],\"median_host_window_ms\":%.6f,\"samples_ms\":[",
                    T,arm,ranks,world.plan.phases.size(),(unsigned long long)c.remote_write_bytes,
                    (unsigned long long)c.cached_receive_bytes,c.nodes[0],c.nodes[1],c.nodes[2],c.nodes[3],sorted[5]);
        for (size_t i = 0; i < samples.size(); ++i) std::printf("%s%.6f",i?",":"",samples[i]);
        std::printf("],\"payload_A_B_A\":true,\"source_guards_inactive_planes_epochs_exact\":true}\n");
        std::fflush(stdout); ++cases;
    }
    std::printf("{\"status\":\"PASS\",\"cases\":%d,\"compared_words\":%llu,\"compute_kernels\":0,\"model_execution\":false,\"state_capacity_or_TG_claim\":false}\n",cases,(unsigned long long)compared);
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"collective window probe failed: %s\n",e.what());return 1; } }
