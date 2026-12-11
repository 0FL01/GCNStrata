// Forty actual routed-MoE phases, with one prebuilt graph per physical GPU.
// This measures a serialized routed chain, not the omitted dense/HC/attention
// operators or model throughput. Two actual windows exercise persistent buffer
// reuse without recapturing graphs; timing uses the first immutable window.
#include "ep_common.cuh"
#include <atomic>
#include <filesystem>
#include <numeric>

using namespace qwen4_ep_bench;
namespace {
constexpr int Layers = 40, Devices = 4, FlagStride = 16;
constexpr size_t ReturnHeader = (sizeof(EpPlan) + 255) & ~size_t(255);
static_assert(ReturnHeader == 1792, "CPU payload model must follow the native plan ABI");
constexpr unsigned long long WaitNs = 5000000000ull;

__device__ void error_flag(uint32_t* control, uint32_t code) {
    *(volatile uint32_t*)(control + 2) = code;
    __threadfence_system();
}
__global__ void wait_flag(const volatile uint32_t* flag, uint32_t* control) {
    if (threadIdx.x) return;
    const uint32_t epoch = *(volatile uint32_t*)control;
    const auto start = wall_clock64();
    for (;;) {
        if (*(volatile uint32_t*)(control + 1)) { error_flag(control, 4); return; }
        if (*(volatile uint32_t*)(control + 2)) return;
        const uint32_t seen = *flag;
        if (seen == epoch) break;
        if (seen > epoch) { error_flag(control, 8); return; }
        if ((wall_clock64() - start) * 40ull > WaitNs) { error_flag(control, 1); return; }
        __nanosleep(100);
    }
    __threadfence_system();
}
__global__ void signal_flag(uint32_t* flag, const uint32_t* control) {
    if (threadIdx.x) return;
    const uint32_t epoch = *(const volatile uint32_t*)control;
    __threadfence_system();
    *(volatile uint32_t*)flag = epoch;
    __threadfence_system();
}

struct RankGraph {
    int device = -1;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t graph = nullptr;
    Buffer flags;
    uint32_t* control = nullptr;
    size_t nodes = 0, copies = 0, expected_copies = 0;
    void initialize(int d, uint32_t* host) {
        device = d; On on(d);
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "EP window stream");
        ck(cudaHostGetDevicePointer((void**)&control, host, 0), "EP coherent control map");
        // Start, input-ready, and four rank completion flags per phase; final window flag.
        flags.init(d, size_t(Layers * 6 + 1) * FlagStride * sizeof(uint32_t), true);
        ck(cudaMemset(flags.data, 0, flags.bytes), "EP flag clear");
    }
    uint32_t* start(int layer) const { return flags.as<uint32_t>() + layer * 6 * FlagStride; }
    uint32_t* ready(int layer) const { return start(layer) + FlagStride; }
    uint32_t* done(int layer, int rank) const { return start(layer) + (2 + rank) * FlagStride; }
    uint32_t* finished() const { return flags.as<uint32_t>() + Layers * 6 * FlagStride; }
    void release() {
        if (device < 0) return;
        On on(device);
        if (stream) (void)cudaStreamSynchronize(stream);
        if (graph) { (void)cudaGraphExecDestroy(graph); graph = nullptr; }
        if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
    }
    ~RankGraph() { release(); }
};

struct Work {
    Buffer bank, input, returned, staged;
    int physical = -1, rank = -1;
    EpPlan* plan() const { return returned.as<EpPlan>(); }
    float* compact() const { return reinterpret_cast<float*>(returned.data + ReturnHeader); }
};

struct Phase {
    Frame f;
    K::NativeExpertLayout layout{};
    int owner = -1, ranks = 0;
    std::array<int, Devices> participants{};
    std::array<Work, Devices> work{}; // indexed by physical device
    Buffer x, weights, shared, shared_gate, parts, output;
    size_t input_bytes = 0, return_bytes = 0;
    explicit Phase(const Frame& frame) : f(frame) {}
    bool participates(int d) const {
        return std::find(participants.begin(), participants.begin() + ranks, d) != participants.begin() + ranks;
    }
    void combine(cudaStream_t stream) {
        const unsigned mask = unsigned(f.h[12]) & 255u;
        const bool resident = (f.h[12] & (1 << 16)) != 0;
        if (mask == 0) {
            if (resident) K::native_moe_combine_multi(parts.as<float>(), weights.as<float>(), shared.as<float>(), output.as<float>(), f.n, f.k, f.t, stream);
            else K::native_moe_combine_multi_hits(parts.as<float>(), weights.as<float>(), shared.as<float>(), output.as<float>(), f.n, f.k, f.t, stream);
        } else if (mask == unsigned((1 << f.t) - 1)) {
            K::native_moe_combine_multi_hits_gated(parts.as<float>(), weights.as<float>(), shared.as<float>(), shared_gate.as<float>(), output.as<float>(), f.n, f.k, f.t, stream);
        } else for (int token = 0; token < f.t; ++token) {
            const auto* partial = parts.as<float>() + size_t(token) * f.k * f.n;
            if (mask & (1u << token)) K::native_moe_combine_multi_hits_gated(partial, weights.as<float>() + token * f.k,
                shared.as<float>() + token * f.n, shared_gate.as<float>() + token, output.as<float>() + token * f.n, f.n, f.k, 1, stream);
            else if (resident) K::native_moe_combine_multi(partial, weights.as<float>() + token * f.k,
                shared.as<float>() + token * f.n, output.as<float>() + token * f.n, f.n, f.k, 1, stream);
            else K::native_moe_combine_multi_hits(partial, weights.as<float>() + token * f.k,
                shared.as<float>() + token * f.n, output.as<float>() + token * f.n, f.n, f.k, 1, stream);
        }
    }
};

struct Chain {
    std::string name;
    int ep = 1;
    bool dma = false, pp2 = false;
    uint32_t* host_control = nullptr;
    uint32_t epoch = 0;
    std::array<RankGraph, Devices> gpu{};
    std::array<Buffer, Devices> scratch{};
    std::vector<std::unique_ptr<Phase>> phase;
    std::array<size_t, Devices> resident_bytes{}, scratch_bytes{};
    size_t input_payload = 0, actual_return_payload = 0, transfer_return_payload = 0;
    int T = 0;
    cudaEvent_t begin = nullptr, end = nullptr;

    Chain(const std::string& model, const std::vector<std::unique_ptr<Frame>>& frames, std::string label,
          int ranks, bool bulk, bool two_stages = false) : name(std::move(label)), ep(ranks), dma(bulk), pp2(two_stages) {
        T = frames.front()->t;
        {
            On on(0);
            ck(hipHostMalloc((void**)&host_control, 64, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent), "EP coherent control");
            std::memset(host_control, 0, 64);
            ck(cudaEventCreate(&begin), "window begin event");
            ck(cudaEventCreate(&end), "window end event");
        }
        for (int d = 0; d < Devices; ++d) {
            gpu[d].initialize(d, host_control);
            scratch_bytes[d] = K::native_expert_scratch_bytes(T * 8, 512);
            scratch[d].init(d, scratch_bytes[d]);
        }
        for (int l = 0; l < Layers; ++l) {
            auto ptr = std::make_unique<Phase>(*frames[l]); auto& p = *ptr;
            p.owner = pp2 ? (l < 20 ? 0 : 2) : l / 10;
            p.ranks = ep;
            if (ep == 1) p.participants[0] = p.owner;
            else if (ep == 2) { p.participants[0] = p.owner & ~1; p.participants[1] = p.participants[0] + 1; }
            else for (int d = 0; d < Devices; ++d) p.participants[d] = d;
            const auto& f = p.f; const int cap = f.t * f.k;
            const size_t qbytes = size_t(f.t) * f.n / 32 * 36;
            p.input_bytes = qbytes + size_t(cap) * sizeof(int32_t);
            p.return_bytes = ReturnHeader + size_t(cap) * f.n * sizeof(float);
            {
                On on(p.owner);
                p.x.init(p.owner, f.x.size() * 4); p.x.put(f.x);
                p.weights.init(p.owner, f.w.size() * 4); p.weights.put(f.w);
                p.shared.init(p.owner, f.shared.size() * 4); p.shared.put(f.shared);
                p.shared_gate.init(p.owner, f.sg.size() * 4); p.shared_gate.put(f.sg);
                p.parts.init(p.owner, size_t(cap) * f.n * 4, true);
                p.output.init(p.owner, f.output.size() * 4);
            }
            const Weights weights(model, l); p.layout = weights.layout;
            for (int r = 0; r < ep; ++r) {
                const int d = p.participants[r]; auto& work = p.work[d]; On on(d);
                work.physical = d; work.rank = r;
                const size_t bank_bytes = weights.blobs.size() / ep;
                size_t free = 0, total = 0; ck(cudaMemGetInfo(&free, &total), "EP capacity query");
                if (bank_bytes + (size_t(768) << 20) + 4 * p.return_bytes > free)
                    fail("resident banks would consume the 768MiB per-device reserve");
                work.bank.init(d, bank_bytes);
                if (ep == 1) work.bank.put(weights.blobs);
                else { const auto bank = weights.rank_bank(ep, r, false); work.bank.put(bank); }
                resident_bytes[d] += bank_bytes;
                work.input.init(d, p.input_bytes, d != p.owner);
                ck(cudaMemset(work.input.data, 0, work.input.bytes), "clear EP input");
                if (d == p.owner) ck(cudaMemcpy(work.input.data + qbytes, f.ids.data(), cap * 4, cudaMemcpyHostToDevice), "upload actual routes");
                work.returned.init(d, p.return_bytes);
                if (d != p.owner && dma) work.staged.init(p.owner, p.return_bytes, true);
                if (d != p.owner) {
                    input_payload += p.input_bytes;
                    const size_t owned = std::count_if(f.ids.begin(), f.ids.end(), [&](int expert) { return expert % ep == r; });
                    actual_return_payload += owned * f.n * sizeof(float);
                    transfer_return_payload += dma ? p.return_bytes : owned * f.n * sizeof(float);
                }
            }
            phase.push_back(std::move(ptr));
        }
        // Every stream graph is captured and uploaded before any window starts.
        for (int d = 0; d < Devices; ++d) capture(d);
    }
    ~Chain() {
        if (host_control) { *(volatile uint32_t*)(host_control + 1) = 1; std::atomic_thread_fence(std::memory_order_seq_cst); }
        for (auto& rank : gpu) rank.release();
        // Graphs no longer retain any weight, input or result pointers.
        if (host_control) { On on(0); (void)cudaFreeHost(host_control); }
        if (begin) { On on(0); (void)cudaEventDestroy(begin); }
        if (end) { On on(0); (void)cudaEventDestroy(end); }
    }
    void compute(Phase& p, int d, cudaStream_t stream) {
        auto& work = p.work[d]; const auto& f = p.f; const int cap = f.t * f.k;
        const auto* ids = reinterpret_cast<const int32_t*>(work.input.data + size_t(f.t) * f.n / 32 * 36);
        ep_plan_kernel<<<1,64,0,stream>>>(ids, cap, f.k, p.ranks, work.rank, false, work.bank.data, p.layout.bytes, work.plan());
        auto* plan = work.plan();
        K::native_expert_grouped(p.layout, plan->ptr, plan->start, plan->counts, plan->dst, plan->tok,
            cap, cap, work.input.data, scratch[d].data, work.compact(), stream, std::max(1, cap / ep));
        ck(cudaGetLastError(), "EP grouped kernels");
    }
    void scatter(Phase& p, const float* compact, const EpPlan* plan, cudaStream_t stream) {
        scatter_slots_kernel<<<dim3((p.f.n + 255) / 256, p.f.t * p.f.k),256,0,stream>>>(compact, plan, p.parts.as<float>(), p.f.n);
        ck(cudaGetLastError(), "EP original-slot scatter");
    }
    void record_owner(Phase& p, int layer, int d) {
        auto& rank = gpu[d]; const auto stream = rank.stream; const auto& f = p.f;
        if (layer && phase[layer - 1]->owner != d)
            wait_flag<<<1,64,0,stream>>>(rank.start(layer), rank.control);
        auto& own = p.work[d];
        K::quantize_q8_1_rows(p.x.as<float>(), f.t, f.n, own.input.data, stream);
        for (int r = 0; r < ep; ++r) {
            const int peer = p.participants[r]; if (peer == d) continue;
            // Ordinary D2D async is capturable on the source owner's stream.
            ck(cudaMemcpyAsync(p.work[peer].input.data, own.input.data, p.input_bytes, cudaMemcpyDeviceToDevice, stream), "capture EP input DMA");
            ++rank.expected_copies;
            signal_flag<<<1,64,0,stream>>>(gpu[peer].ready(layer), rank.control);
        }
        compute(p, d, stream);
        scatter(p, own.compact(), own.plan(), stream);
        for (int r = 0; r < ep; ++r) {
            const int peer = p.participants[r]; if (peer == d) continue;
            wait_flag<<<1,64,0,stream>>>(rank.done(layer, peer), rank.control);
            if (dma) {
                const auto* returned = p.work[peer].staged.data;
                scatter(p, reinterpret_cast<const float*>(returned + ReturnHeader), reinterpret_cast<const EpPlan*>(returned), stream);
            }
        }
        p.combine(stream);
        if (layer + 1 == Layers) signal_flag<<<1,64,0,stream>>>(gpu[0].finished(), rank.control);
        else if (phase[layer + 1]->owner != d)
            signal_flag<<<1,64,0,stream>>>(gpu[phase[layer + 1]->owner].start(layer + 1), rank.control);
    }
    void record_peer(Phase& p, int layer, int d) {
        auto& rank = gpu[d]; auto& work = p.work[d]; const auto stream = rank.stream;
        wait_flag<<<1,64,0,stream>>>(rank.ready(layer), rank.control);
        compute(p, d, stream);
        if (dma) {
            // Fixed worst-case payload is intentional: runtime counts stay on device.
            ck(cudaMemcpyAsync(work.staged.data, work.returned.data, p.return_bytes, cudaMemcpyDeviceToDevice, stream), "capture EP return DMA");
            ++rank.expected_copies;
        } else scatter(p, work.compact(), work.plan(), stream);
        signal_flag<<<1,64,0,stream>>>(gpu[p.owner].done(layer, d), rank.control);
    }
    void capture(int d) {
        auto& rank = gpu[d]; On on(d);
        ck(cudaStreamBeginCapture(rank.stream, cudaStreamCaptureModeThreadLocal), "EP whole-window capture begin");
        try {
            for (int l = 0; l < Layers; ++l) {
                auto& p = *phase[l];
                if (d == p.owner) record_owner(p, l, d);
                else if (p.participates(d)) record_peer(p, l, d);
            }
            if (d == 0) wait_flag<<<1,64,0,rank.stream>>>(rank.finished(), rank.control);
            ck(cudaGetLastError(), "EP whole-window capture kernels");
        } catch (...) {
            cudaGraph_t incomplete = nullptr; (void)cudaStreamEndCapture(rank.stream, &incomplete);
            if (incomplete) (void)cudaGraphDestroy(incomplete);
            throw;
        }
        cudaGraph_t graph = nullptr;
        ck(cudaStreamEndCapture(rank.stream, &graph), "EP whole-window capture end");
        try {
            ck(hipGraphGetNodes(graph, nullptr, &rank.nodes), "EP graph node count");
            std::vector<hipGraphNode_t> nodes(rank.nodes);
            ck(hipGraphGetNodes(graph, nodes.data(), &rank.nodes), "EP graph node inventory");
            for (auto node : nodes) { hipGraphNodeType type; ck(hipGraphNodeGetType(node, &type), "EP graph node type"); rank.copies += type == hipGraphNodeTypeMemcpy; }
            if (rank.copies != rank.expected_copies) fail("captured DMA node inventory differs");
            ck(cudaGraphInstantiate(&rank.graph, graph, nullptr, nullptr, 0), "EP window instantiate");
            ck(cudaGraphUpload(rank.graph, rank.stream), "EP window upload");
            ck(cudaStreamSynchronize(rank.stream), "EP window upload completion");
        } catch (...) { cudaGraphDestroy(graph); throw; }
        ck(cudaGraphDestroy(graph), "EP definition release");
    }
    std::pair<double,double> run() {
        if (!host_control || host_control[2] || epoch == UINT32_MAX) fail("EP control is failed or exhausted");
        const auto start = std::chrono::steady_clock::now();
        *(volatile uint32_t*)host_control = ++epoch;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        { On on(0); ck(cudaEventRecord(begin, gpu[0].stream), "EP window begin"); }
        for (int d : {3,2,1,0}) { On on(d); ck(cudaGraphLaunch(gpu[d].graph, gpu[d].stream), "EP whole-window launch"); }
        float ms = 0;
        { On on(0); ck(cudaEventRecord(end, gpu[0].stream), "EP window end"); ck(cudaEventSynchronize(end), "EP window wait"); ck(cudaEventElapsedTime(&ms, begin, end), "EP window GPU timing"); }
        for (int d = 1; d < Devices; ++d) { On on(d); ck(cudaStreamSynchronize(gpu[d].stream), "EP peer graph tail completion"); }
        if (host_control[2]) fail("EP device wait error " + std::to_string(host_control[2]));
        const double wall = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now() - start).count();
        return {ms * 1000., wall};
    }
    void reload(const std::vector<std::unique_ptr<Frame>>& frames) {
        // run() has joined every stream before this untimed host upload. Keep
        // every graph, allocation, expert pointer, flag and epoch unchanged.
        for (int l = 0; l < Layers; ++l) {
            auto& p = *phase[l]; const auto& f = *frames[l];
            if (f.t != p.f.t || f.layer != p.f.layer || f.h[12] != p.f.h[12])
                fail("second actual window changes a capture-time combine branch");
            p.x.put(f.x); p.weights.put(f.w); p.shared.put(f.shared); p.shared_gate.put(f.sg);
            { On on(p.owner); ck(cudaMemcpy(p.work[p.owner].input.data + size_t(f.t) * f.n / 32 * 36,
                f.ids.data(), f.ids.size() * 4, cudaMemcpyHostToDevice), "replace actual routes"); }
            p.f = f;
        }
    }
    std::vector<std::vector<uint8_t>> verify(const std::vector<std::vector<uint8_t>>* expected_parts = nullptr) {
        size_t output_words = 0, contribution_words = 0;
        std::vector<std::vector<uint8_t>> result;
        for (int l = 0; l < Layers; ++l) {
            auto& p = *phase[l]; const auto diff = compare(p.output, p.f.output);
            if (diff.words || diff.nonfinite) fail(name + " actual runtime output mismatch at layer " + std::to_string(l) + ": " + std::to_string(diff.words));
            output_words += p.f.output.size();
            const auto bytes = p.parts.get();
            if (expected_parts && bytes != (*expected_parts)[l]) fail(name + " expert contribution mismatch at layer " + std::to_string(l));
            contribution_words += bytes.size() / 4; result.push_back(bytes);
            for (int r = 0; r < ep; ++r) {
                auto& work = p.work[p.participants[r]];
                const auto raw = work.returned.get(); EpPlan plan; std::memcpy(&plan, raw.data(), sizeof plan);
                if (plan.counts[2] || plan.counts[0] < 0 || plan.counts[0] > p.f.t * p.f.k || plan.counts[1] < 0 || plan.counts[1] > p.f.t * p.f.k)
                    fail("EP route plan invalid");
                std::vector<int> seen(p.f.t * p.f.k);
                for (int i = 0; i < plan.counts[1]; ++i) {
                    const int row = plan.row[i];
                    if (row < 0 || row >= p.f.t * p.f.k || ++seen[row] != 1 || p.f.ids[row] % ep != r || plan.tok[i] != row / p.f.k || plan.dst[i] != i)
                        fail("EP dropped/reordered original slot");
                }
                for (size_t i = 0; i < seen.size(); ++i) if (bool(seen[i]) != (p.f.ids[i] % ep == r)) fail("EP route coverage differs");
                for (const auto* b : {&work.bank, &work.input, &work.returned}) b->check();
                if (work.staged.data) work.staged.check();
            }
            p.x.equal(p.f.x.data(), p.f.x.size() * 4, "captured activation");
            p.weights.equal(p.f.w.data(), p.f.w.size() * 4, "route coefficients");
            p.shared.equal(p.f.shared.data(), p.f.shared.size() * 4, "shared output");
            p.shared_gate.equal(p.f.sg.data(), p.f.sg.size() * 4, "shared gate");
            for (const auto* b : {&p.x, &p.weights, &p.shared, &p.shared_gate, &p.parts, &p.output}) b->check();
        }
        for (int d = 0; d < Devices; ++d) { gpu[d].flags.check(); scratch[d].check(); }
        std::printf("{\"kind\":\"parity\",\"arm\":%s,\"epoch\":%u,\"position\":%lld,\"window\":%lld,\"output_words\":%zu,\"contribution_words\":%zu,\"runtime_output_exact\":true,\"contributions_reference_exact\":%s,\"guards\":true}\n",json_string(name).c_str(),epoch,(long long)phase[0]->f.h[9],(long long)phase[0]->f.h[8],output_words,contribution_words,expected_parts?"true":"false");
        return result;
    }
    void identity() const {
        std::printf("{\"kind\":\"chain\",\"arm\":%s,\"T\":%d,\"layers\":40,\"ep\":%d,\"pipeline_owners\":%d,\"transport\":\"%s\",\"input_payload_bytes\":%zu,\"actual_return_bytes\":%zu,\"transferred_return_bytes\":%zu,\"bank_bytes\":[%zu,%zu,%zu,%zu],\"nodes\":[%zu,%zu,%zu,%zu],\"memcpy_nodes\":[%zu,%zu,%zu,%zu],\"host_launches_per_window\":4,\"host_launches_per_layer\":0}\n",
            json_string(name).c_str(),T,ep,pp2?2:4,dma?"captured_fixed_DMA":"device_compact_scatter",input_payload,actual_return_payload,transfer_return_payload,
            resident_bytes[0],resident_bytes[1],resident_bytes[2],resident_bytes[3],gpu[0].nodes,gpu[1].nodes,gpu[2].nodes,gpu[3].nodes,gpu[0].copies,gpu[1].copies,gpu[2].copies,gpu[3].copies);
    }
};

void peers() {
    int count = 0; ck(cudaGetDeviceCount(&count), "GPU count"); if (count != Devices) fail("exactly four visible GPUs required");
    for (int d = 0; d < Devices; ++d) {
        On on(d); cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop,d), "GPU properties");
        if (std::string(prop.gcnArchName).rfind("gfx906",0) || prop.warpSize != 64) fail("wave64 gfx906 required");
        for (int other = 0; other < Devices; ++other) if (other != d) {
            int available = 0; ck(cudaDeviceCanAccessPeer(&available,d,other), "peer availability"); if (!available) fail("full direct peer topology required");
            const auto rc = cudaDeviceEnablePeerAccess(other,0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError(); else ck(rc,"peer enable");
        }
    }
}

double median(std::vector<double> values) { std::sort(values.begin(),values.end()); return (values[(values.size()-1)/2]+values[values.size()/2])/2; }
void capacity(const Chain& reference, const Chain& candidate, const char* point) {
    for (int d = 0; d < Devices; ++d) {
        On on(d); size_t free = 0, total = 0;
        ck(cudaMemGetInfo(&free, &total), "resident chain capacity");
        if (free < (size_t(768) << 20)) fail("resident graph allocation consumed the 768MiB reserve");
        std::printf("{\"kind\":\"capacity\",\"point\":\"%s\",\"device\":%d,\"total_bytes\":%zu,\"free_bytes\":%zu,\"two_chain_bank_bytes\":%zu,\"reserve_mib\":768,\"context350000_qualified\":false}\n",point,d,total,free,reference.resident_bytes[d]+candidate.resident_bytes[d]);
    }
}
std::vector<std::unique_ptr<Frame>> load_frames(const char* list_path) {
    std::ifstream list(list_path); if (!list) fail("capture list not found");
    std::vector<std::unique_ptr<Frame>> frames(Layers);
    std::string path;
    while (std::getline(list,path)) {
        if (path.empty() || path.size() > 4096 || path.find('\r') != std::string::npos || !std::filesystem::path(path).is_absolute()) fail("invalid capture list path");
        auto f = std::make_unique<Frame>(path.c_str());
        if (f->layer < 0 || f->layer >= Layers || frames[f->layer]) fail("duplicate/out-of-range captured layer");
        if (f->h[1] != f->layer/10 || !(f->h[12] & (1 << 16))) fail("actual PP4 all-resident capture required");
        frames[f->layer] = std::move(f);
    }
    for (const auto& f : frames) if (!f) fail("every actual layer0..39 required; repeated layer fixtures are not a full chain");
    const auto& first = *frames[0];
    for (const auto& f : frames) if (f->t != first.t || f->h[8] != first.h[8] || f->h[9] != first.h[9] || f->tokens != first.tokens)
        fail("capture layers do not belong to the same actual window");
    return frames;
}
} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        if (argc != 7) { std::fprintf(stderr,"usage: ep_window_graph MODEL FIRST_CAPTURE_LIST SECOND_CAPTURE_LIST MODE TRANSPORT ITERATIONS\nMODE: ep2pp4|ep2pp2|ep4; TRANSPORT: dma|scatter\n"); return 2; }
        const std::string mode(argv[4]), transport(argv[5]);
        if (mode != "ep2pp4" && mode != "ep2pp2" && mode != "ep4") fail("unsupported EP mode");
        if (transport != "dma" && transport != "scatter") fail("unsupported transport");
        const int iterations = number(argv[6],1,1000);
        const auto frames = load_frames(argv[2]), second = load_frames(argv[3]);
        const auto& first = *frames[0];
        if (second[0]->t != first.t || second[0]->h[8] == first.h[8] || second[0]->h[9] == first.h[9])
            fail("a second distinct actual window of the same T is mandatory");
        for (int l = 0; l < Layers; ++l)
            if (second[l]->h[12] != frames[l]->h[12] || second[l]->x == frames[l]->x || second[l]->output == frames[l]->output)
                fail("actual second-window transition must change activation/output while preserving combine branch in every layer");
        peers();
        std::printf("{\"kind\":\"scope\",\"source\":\"actual 40-layer captured routed chain\",\"omitted\":\"router,shared computation,dense,HC,GDN,QSA,head,commit\",\"context350000_qualified\":false,\"T\":%d,\"position\":%lld,\"window\":%lld}\n",first.t,(long long)first.h[9],(long long)first.h[8]);
        Chain reference(argv[1],frames,"reference_pp4",1,false); reference.identity();
        (void)reference.run(); const auto exact = reference.verify();
        Chain candidate(argv[1],frames,mode+"_"+transport,mode=="ep4"?4:2,transport=="dma",mode=="ep2pp2"); candidate.identity();
        capacity(reference,candidate,"before");
        (void)candidate.run(); (void)candidate.verify(&exact);
        reference.reload(second); candidate.reload(second);
        (void)reference.run(); const auto second_exact = reference.verify();
        (void)candidate.run(); (void)candidate.verify(&second_exact);
        reference.reload(frames); candidate.reload(frames);
        (void)reference.run(); (void)reference.verify(&exact);
        (void)candidate.run(); (void)candidate.verify(&exact);
        std::printf("{\"kind\":\"epoch_transition\",\"status\":\"PASS\",\"distinct_actual_layers\":40,\"first_position\":%lld,\"second_position\":%lld,\"same_graphs_allocations\":true,\"restored_before_timing\":true}\n",(long long)first.h[9],(long long)second[0]->h[9]);
        for (int i=0;i<5;++i) { (void)reference.run(); (void)candidate.run(); }
        for (int round=0;round<4;++round) {
            const bool candidate_first = round==1 || round==2;
            for (int arm=0;arm<2;++arm) {
                const bool use_candidate = (arm==0)==candidate_first;
                auto& chain = use_candidate?candidate:reference;
                std::vector<double> gpu,wall;
                for (int i=0;i<iterations;++i) { const auto sample=chain.run();gpu.push_back(sample.first);wall.push_back(sample.second); }
                std::printf("{\"kind\":\"timing\",\"arm\":%s,\"round\":%d,\"first\":%s,\"iterations\":%d,\"gpu_median_us\":%.6f,\"wall_median_us\":%.6f,\"gpu_min_us\":%.6f,\"gpu_max_us\":%.6f}\n",json_string(chain.name).c_str(),round,arm==0?"true":"false",iterations,median(gpu),median(wall),*std::min_element(gpu.begin(),gpu.end()),*std::max_element(gpu.begin(),gpu.end()));
            }
        }
        (void)reference.verify(); (void)candidate.verify(&exact);
        capacity(reference,candidate,"after");
        std::puts("{\"kind\":\"closure\",\"status\":\"PASS\",\"actual_layers\":40,\"canonical_contributions\":true,\"whole_window_device_coordination\":true,\"distinct_actual_window_transition\":true}");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"qwen4_ep_window_graph: %s\n",e.what()); return 1; }
}
