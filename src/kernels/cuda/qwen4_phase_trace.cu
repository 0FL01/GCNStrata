#include "strata/kernels/qwen4_phase_trace.hpp"
#include "strata/core/swift_cycle.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strata::kernels::phase_trace_detail {
thread_local Q4PhaseExpertContext expert_context;
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_PHASE_TRACE_BUILD) && STRATA_Q4_PHASE_TRACE_BUILD
constexpr unsigned Capacity = 65536, SamplesPerWidth = 20, CalibrationSamples = 32;
struct Record {
    unsigned long long tick;
    int window, position, width, phase, layer, row, local;
    int route_ids[24];
};
static_assert(Q4CycleRx::Capacity >= 4 * (1+1+2+3+4) * SamplesPerWidth);
struct Control {
    Record* records;
    Q4CycleRx* rx;
    unsigned count, dropped, window, active;
    int position, width, row, local;
    unsigned decode, warm, warm_only;
    unsigned seen[9], eligible[9], sampled[9];
};
__global__ void request_scope_kernel(Control* c, bool decode, bool warm) {
    if (threadIdx.x || blockIdx.x) return;
    c->decode = decode; c->warm = warm; c->active = 0;
}
__global__ void marker_kernel(Control* c, int phase, int width, int layer, const int32_t* pos,
                              const int32_t* route_ids) {
    if (threadIdx.x || blockIdx.x) return;
    if (phase == int(Q4Phase::StageEntry)) {
        c->active = 0;
        if (!c->decode) return;
        ++c->window;
        c->width = width; c->row = 0; c->local = width;
        c->position = *pos;
        if (width >= 1 && width <= 8) {
            ++c->seen[width];
            if (!c->warm_only || c->warm) {
                ++c->eligible[width];
                if ((width == 2 || width == 3 || width == 4 || width == 6 || width == 8) && c->sampled[width] < SamplesPerWidth) {
                    ++c->sampled[width];
                    c->active = 1;
                }
            }
        }
    }
    if (phase == int(Q4Phase::CycleRxEntry)) {
        c->rx->slot = c->active ? c->rx->count++ : Q4CycleRx::Capacity;
        if (c->active && c->rx->slot >= Q4CycleRx::Capacity) atomicAdd(&c->dropped, 1u);
    }
    if (!c->active) return;
    // Only the main stream changes group identity, after the previous
    // shared stream joined. Head and footer belong to the entire parent.
    if (phase == int(Q4Phase::GroupEntry)) {
        c->row = layer; c->local = width;
    } else if (phase == int(Q4Phase::CycleEntry) || phase == int(Q4Phase::CycleRxEntry)) {
        c->row = layer % 8; c->local = width; layer /= 8;
    } else if (phase == int(Q4Phase::HeadBegin) || phase == int(Q4Phase::StageDone)) {
        c->row = 0; c->local = c->width;
    }
    const auto tick = static_cast<unsigned long long>(wall_clock64());
    const unsigned i = atomicAdd(&c->count, 1u);
    if (i >= Capacity) { atomicAdd(&c->dropped, 1u); return; }
    Record& r = c->records[i];
    r.tick=tick; r.window=int(c->window); r.position=c->position;
    r.width=c->width; r.row=c->row; r.local=c->local; r.phase=phase; r.layer=layer;
    if (phase == int(Q4Phase::RouterDone)) {
        // Snapshot only. Distinct-route census belongs on the CPU after the
        // streams drain: quadratic global reads here materially perturb T2/T3.
        if (route_ids && r.local>=2 && r.local<=3)
            for (int j=0;j<r.local*8;++j) r.route_ids[j]=route_ids[j];
        else r.route_ids[0]=-1; // reader must refuse, never infer balance
    }
}

// Same bounded host-bracketed wall-clock protocol qualified by the 12f observer.
// Common host CLOCK_MONOTONIC_RAW domain; GPU offset uncertainty stays explicit.
struct alignas(64) Mailbox {
    unsigned request, ack, stop, failed;
    unsigned long long tick;
};
struct Bracket { unsigned long long before, tick, after; int side, ordinal; };
__global__ void calibrate_kernel(volatile Mailbox* box, unsigned long long budget) {
    if (threadIdx.x || blockIdx.x) return;
    const auto first = wall_clock64();
    unsigned seen = 0;
    while (!box->stop && wall_clock64() - first < budget) {
        const unsigned request = box->request;
        if (request != seen) {
            box->tick = wall_clock64();
            __threadfence_system();
            box->ack = request;
            seen = request;
        }
    }
    if (!box->stop) { box->failed = 1; __threadfence_system(); }
}
unsigned long long host_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts)) throw std::runtime_error("clock_gettime failed");
    return static_cast<unsigned long long>(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}
void check(cudaError_t code, const char* operation) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code));
}
struct Gather {
    int width;
    int64_t position;
    unsigned long long ns[4];
};
struct Owner {
    bool eligible = false;
    unsigned gathers[9]{};
    std::vector<Gather> tops;
    Q4CycleRx* rx = nullptr;
    Control* control = nullptr;
    Record* records = nullptr;
    Mailbox* host = nullptr;
    Mailbox* mapped = nullptr;
    cudaStream_t stream = nullptr;
    int nominal_khz = 0;
    bool shared_fork = false, warm_only = false;
    unsigned long long resolution_ns = 0;
    std::vector<Bracket> brackets;
    ~Owner() {
        if (stream) (void)cudaStreamDestroy(stream);
        if (control) (void)cudaFree(control);
        if (rx) (void)cudaFree(rx);
        if (records) (void)cudaFree(records);
        if (host) (void)cudaFreeHost(host);
    }
};
std::mutex registry_mutex;
std::array<std::unique_ptr<Owner>, 4> owners;
void calibrate(Owner& o, int side) {
    int khz = 0, device = -1;
    check(cudaGetDevice(&device), "get calibration device");
    check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device), "wall clock rate");
    if (khz <= 0 || (o.nominal_khz && khz != o.nominal_khz)) throw std::runtime_error("unstable wall clock rate");
    o.nominal_khz = khz;
    std::memset(o.host, 0, sizeof(Mailbox));
    calibrate_kernel<<<1, 1, 0, o.stream>>>(o.mapped, static_cast<unsigned long long>(khz) * 500ull);
    check(cudaGetLastError(), "clock calibration launch");
    bool timeout = false;
    for (unsigned i = 1; i <= CalibrationSamples; ++i) {
        const auto first = host_ns();
        __atomic_store_n(&o.host->request, i, __ATOMIC_RELEASE);
        while (__atomic_load_n(&o.host->ack, __ATOMIC_ACQUIRE) != i) {
            if (host_ns() - first > 200000000ull) { timeout = true; break; }
        }
        const auto last = host_ns();
        if (timeout) break;
        const auto tick = __atomic_load_n(&o.host->tick, __ATOMIC_ACQUIRE);
        o.brackets.push_back({first, tick, last, side, int(i)});
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    __atomic_store_n(&o.host->stop, 1u, __ATOMIC_RELEASE);
    check(cudaStreamSynchronize(o.stream), "clock calibration drain");
    if (timeout || o.host->failed) throw std::runtime_error("bounded clock calibration failed");
}
#endif
}

namespace strata::kernels {
bool qwen4_phase_trace_requested() noexcept {
    const char* v = std::getenv("STRATA_Q4_PHASE_TRACE");
    return v && std::strcmp(v, "1") == 0;
}
bool qwen4_phase_trace_prepare(int device, bool shared_fork, std::string& error) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_PHASE_TRACE_BUILD) && STRATA_Q4_PHASE_TRACE_BUILD
    using namespace phase_trace_detail;
    int previous = -1;
    try {
        std::lock_guard<std::mutex> lock(registry_mutex);
        if (device < 0 || device > 3 || owners[device]) throw std::runtime_error("expected one owner per GPU");
        check(cudaGetDevice(&previous), "get previous device");
        check(cudaSetDevice(device), "set trace device");
        auto o = std::make_unique<Owner>();
        o->shared_fork = shared_fork;
        const char* warm = std::getenv("STRATA_Q4_PHASE_TRACE_WARM_ONLY");
        if (warm && std::strcmp(warm,"0") && std::strcmp(warm,"1"))
            throw std::runtime_error("STRATA_Q4_PHASE_TRACE_WARM_ONLY must be exactly 0 or 1");
        o->warm_only = warm && !std::strcmp(warm,"1");
        if (device == 3) o->tops.reserve(4*SamplesPerWidth);
        check(cudaMalloc(reinterpret_cast<void**>(&o->records), Capacity * sizeof(Record)), "trace records");
        check(cudaMalloc(reinterpret_cast<void**>(&o->control), sizeof(Control)), "trace control");
        if (strata::core::cycle::enabled()) {
            check(cudaMalloc(reinterpret_cast<void**>(&o->rx), sizeof(Q4CycleRx)), "cycle RX records");
            check(cudaMemset(o->rx, 0, sizeof(Q4CycleRx)), "cycle RX init");
        }
        Control control{}; control.records = o->records; control.warm_only = o->warm_only; control.rx = o->rx;
        check(cudaMemcpy(o->control, &control, sizeof(control), cudaMemcpyHostToDevice), "trace control init");
        check(cudaHostAlloc(reinterpret_cast<void**>(&o->host), sizeof(Mailbox), cudaHostAllocMapped), "clock mailbox");
        check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&o->mapped), o->host, 0), "clock mailbox map");
        check(cudaStreamCreateWithFlags(&o->stream, cudaStreamNonBlocking), "clock stream");
        timespec res{};
        if (clock_getres(CLOCK_MONOTONIC_RAW, &res)) throw std::runtime_error("clock_getres failed");
        o->resolution_ns = static_cast<unsigned long long>(res.tv_sec) * 1000000000ull + res.tv_nsec;
        calibrate(*o, 0);
        owners[device] = std::move(o);
        std::fprintf(stderr, "strata phase observer: GPU%d shared_stream=%s\n", device, shared_fork ? "forked" : "inline");
        check(cudaSetDevice(previous), "restore trace device");
        return true;
    } catch (const std::exception& e) {
        if (previous >= 0) (void)cudaSetDevice(previous);
        error = std::string("phase trace prepare: ") + e.what(); return false;
    }
#else
    (void)device; (void)shared_fork; error = "phase trace is not compiled; configure STRATA_QWEN4_PHASE_TRACE=ON"; return false;
#endif
}
bool qwen4_phase_trace_request(bool decode, bool warm, void* stream, std::string& error) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_PHASE_TRACE_BUILD) && STRATA_Q4_PHASE_TRACE_BUILD
    using namespace phase_trace_detail;
    try {
        int device = -1;
        check(cudaGetDevice(&device), "get phase request owner");
        if (device < 0 || device > 3 || !owners[device])
            throw std::runtime_error("phase request has no prepared owner");
        owners[device]->eligible = decode && (warm || !owners[device]->warm_only);
        request_scope_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(owners[device]->control, decode, warm);
        check(cudaGetLastError(), "phase request scope launch");
        return true;
    } catch (const std::exception& e) {
        error = std::string("phase request: ") + e.what(); return false;
    }
#else
    (void)decode; (void)warm; (void)stream;
    error = "phase trace is not compiled"; return false;
#endif
}
Q4CycleRx* qwen4_phase_trace_rx(int device) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_PHASE_TRACE_BUILD) && STRATA_Q4_PHASE_TRACE_BUILD
    using namespace phase_trace_detail;
    if (device < 0 || device > 3 || !owners[device] || !owners[device]->rx)
        throw std::runtime_error("cycle RX observer not prepared");
    return owners[device]->rx;
#else
    (void)device; return nullptr;
#endif
}
void qwen4_phase_trace_mark(Q4Phase phase, int width, int layer, const int32_t* position, void* stream,
                           const int32_t* route_ids) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_PHASE_TRACE_BUILD) && STRATA_Q4_PHASE_TRACE_BUILD
    using namespace phase_trace_detail;
    int device = -1;
    check(cudaGetDevice(&device), "get phase marker owner");
    if (device < 0 || device > 3 || !owners[device]) throw std::runtime_error("phase marker has no prepared owner");
    marker_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(owners[device]->control, int(phase), width, layer, position, route_ids);
    check(cudaGetLastError(), "phase marker launch");
#else
    (void)phase; (void)width; (void)layer; (void)position; (void)stream; (void)route_ids;
#endif
}
Q4PhaseExpertScope::Q4PhaseExpertScope(bool enabled, int width, int layer, const int32_t* position, void* stream) {
    previous = phase_trace_detail::expert_context;
    phase_trace_detail::expert_context = {width, layer, position, stream, enabled};
}
Q4PhaseExpertScope::~Q4PhaseExpertScope() { phase_trace_detail::expert_context = previous; }
void qwen4_phase_trace_expert_mark(Q4Phase phase, void* stream) {
    const auto& c = phase_trace_detail::expert_context;
    if (!c.enabled) return;
    if (stream != c.stream) throw std::runtime_error("phase expert stream changed");
    qwen4_phase_trace_mark(phase, c.width, c.layer, c.position, stream);
}
// Same host thread as request scope. Match the first eligible compact
// windows per width without reading device counters or syncing another stream.
void qwen4_phase_trace_top(TopHost point, int width, int64_t position) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_PHASE_TRACE_BUILD) && STRATA_Q4_PHASE_TRACE_BUILD
    using namespace phase_trace_detail;
    if (!owners[3] || !owners[3]->eligible || width < 2 || width > 8 || width%2) return;
    auto& o = *owners[3];
    if (o.gathers[width] >= SamplesPerWidth) return;
    if (point == TopHost::Published) o.tops.push_back({width,position,{}});
    o.tops.back().ns[int(point)] = host_ns();
    if (point == TopHost::Merged) ++o.gathers[width];
#else
    (void)point; (void)width; (void)position;
#endif
}
void qwen4_phase_trace_finish(int device) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_PHASE_TRACE_BUILD) && STRATA_Q4_PHASE_TRACE_BUILD
    using namespace phase_trace_detail;
    int previous = -1;
    try {
        std::lock_guard<std::mutex> lock(registry_mutex);
        if (device < 0 || device > 3 || !owners[device]) return;
        check(cudaGetDevice(&previous), "get finish device");
        check(cudaSetDevice(device), "set finish device");
        Owner& o = *owners[device];
        calibrate(o, 1);
        Control c{};
        check(cudaMemcpy(&c, o.control, sizeof(c), cudaMemcpyDeviceToHost), "read phase control");
        std::vector<Record> records(std::min(c.count, Capacity));
        if (!records.empty()) check(cudaMemcpy(records.data(), o.records, records.size() * sizeof(Record), cudaMemcpyDeviceToHost), "read phase records");
        std::fprintf(stderr, "Q4PHASE meta gpu=%d version=8 nominal_khz=%d resolution_ns=%llu capacity=%u limit=%u windows=%u count=%u dropped=%u shared_fork=%d warm_only=%d\n",
                     device, o.nominal_khz, o.resolution_ns, Capacity, SamplesPerWidth, c.window, c.count, c.dropped, int(o.shared_fork), int(o.warm_only));
        for (int t = 1; t <= 8; ++t)
            std::fprintf(stderr, "Q4PHASE width gpu=%d T=%d seen=%u eligible=%u sampled=%u\n", device, t, c.seen[t], c.eligible[t], c.sampled[t]);
        for (const auto& b : o.brackets)
            std::fprintf(stderr, "Q4PHASE cal gpu=%d side=%d ordinal=%d before=%llu tick=%llu after=%llu\n",
                         device, b.side, b.ordinal, b.before, b.tick, b.after);
        for (const auto& t : o.tops)
            std::fprintf(stderr, "Q4PHASE gather gpu=%d T=%d pos=%lld published=%llu synced=%llu drained=%llu merged=%llu\n",
                         device,t.width,(long long)t.position,t.ns[0],t.ns[1],t.ns[2],t.ns[3]);
        std::unique_ptr<Q4CycleRx> rx;
        unsigned rx_index = 0;
        if (o.rx) {
            rx = std::make_unique<Q4CycleRx>();
            check(cudaMemcpy(rx.get(), o.rx, sizeof(Q4CycleRx), cudaMemcpyDeviceToHost), "read cycle RX");
            if (rx->count > Q4CycleRx::Capacity) throw std::runtime_error("cycle RX overflow");
        }
        for (const auto& r : records) {
            std::fprintf(stderr, "Q4PHASE sample gpu=%d tick=%llu window=%d pos=%d T=%d row=%d n=%d phase=%d layer=%d\n",
                         device, r.tick, r.window, r.position, r.width, r.row, r.local, r.phase, r.layer);
            if (r.phase == int(Q4Phase::CycleRxEntry)) {
                if (!rx || rx_index >= rx->count || r.local < 2 || r.local > 3)
                    throw std::runtime_error("cycle RX group inventory");
                const auto* cta = rx->sample[rx_index++];
                unsigned long long entered=~0ull, first=~0ull, last=0, longest=0;
                for (int j=0; j<10*r.local; ++j) {
                    const auto& x = cta[j];
                    if (x.entered < r.tick || x.acquired < x.entered)
                        throw std::runtime_error("cycle RX missing or reversed CTA stamps");
                    entered = std::min(entered,x.entered);
                    first = std::min(first,x.acquired);
                    last = std::max(last,x.acquired);
                    longest = std::max(longest,x.acquired-x.entered);
                }
                std::fprintf(stderr, "Q4PHASE rx gpu=%d window=%d pos=%d T=%d visit=%d row=%d n=%d ctas=%d entered=%llu first=%llu last=%llu longest=%llu\n",
                             device,r.window,r.position,r.width,r.layer,r.row,r.local,10*r.local,entered,first,last,longest);
            }
            if (r.phase == int(Q4Phase::RouterDone)) {
                int count[4]{}, distinct[4]{};
                bool invalid=r.local<2 || r.local>3;
                for (int j=0;!invalid && j<r.local*8;++j) {
                    const int id=r.route_ids[j];
                    if (id<0 || id>=256) {invalid=true;break;}
                    ++count[id%4];
                    bool first=true;
                    for (int k=0;k<j;++k) if (r.route_ids[k]==id) {first=false;break;}
                    if (first) ++distinct[id%4];
                }
                if (invalid) count[0]=-1;
                std::fprintf(stderr, "Q4PHASE route gpu=%d window=%d pos=%d T=%d row=%d n=%d layer=%d c0=%d c1=%d c2=%d c3=%d d0=%d d1=%d d2=%d d3=%d\n",
                             device,r.window,r.position,r.width,r.row,r.local,r.layer,
                             count[0],count[1],count[2],count[3],distinct[0],distinct[1],distinct[2],distinct[3]);
                std::fprintf(stderr, "Q4PHASE ids gpu=%d window=%d pos=%d T=%d row=%d n=%d layer=%d", device,r.window,r.position,r.width,r.row,r.local,r.layer);
                for (int j=0;j<24;++j)
                    std::fprintf(stderr," i%d=%d",j,!invalid && j<r.local*8 ? r.route_ids[j] : -1);
                std::fprintf(stderr,"\n");
            }
        }
        if (rx && rx->count != rx_index) throw std::runtime_error("cycle RX trailing records");
        std::fprintf(stderr, "Q4PHASE complete gpu=%d count=%u dropped=%u\n", device, c.count, c.dropped);
        owners[device].reset();
        check(cudaSetDevice(previous), "restore finish device");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Q4PHASE error gpu=%d message=%s\n", device, e.what());
        if (device >= 0 && device < 4 && cudaSetDevice(device) == cudaSuccess) owners[device].reset();
        if (previous >= 0) (void)cudaSetDevice(previous);
    }
#else
    (void)device;
#endif
}
}
