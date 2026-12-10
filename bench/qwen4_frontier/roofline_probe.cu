// Standalone diagnostic, never linked into strata. See ROOFLINE.md.
// Current-window empirical instruction/copy rates, not an E2E benchmark.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <glob.h>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

namespace {
constexpr int block_size = 256, accumulators = 16;
constexpr uint32_t dot_a = 0x0102fffeu, dot_b = 0xfa05fc03u; // dot = 2
constexpr uint32_t hpa_a = 0x40003c00u, hpa_b = 0x44004200u; // {1,2}, {3,4}

void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
uint64_t now_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) throw std::runtime_error("clock_gettime");
    return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}
std::string quote(const std::string& s) {
    std::ostringstream o;
    o << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') o << '\\' << c;
        else if (c < 32) o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c);
        else o << c;
    }
    return o.str() + '"';
}
std::string text_file(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    if (f) std::getline(f, s);
    return s;
}
int64_t number_file(const std::string& path) {
    std::ifstream f(path);
    int64_t n = -1;
    return (f >> n) && n >= 0 ? n : -1;
}
std::string one_glob(const std::string& pattern) {
    glob_t g{};
    std::string p;
    if (!glob(pattern.c_str(), 0, nullptr, &g) && g.gl_pathc == 1) p = g.gl_pathv[0];
    globfree(&g);
    return p; // Missing/ambiguous sensor stays missing; no marketing-clock fallback.
}

template<int A> __global__ __launch_bounds__(block_size)
void dot_probe(uint32_t* out, int iterations) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    int a[A];
    #pragma unroll
    for (int j = 0; j < A; ++j) a[j] = ((tid & 31u) * 17u + j) & 1023u;
    #pragma unroll 1
    for (int k = 0; k < iterations; ++k) {
        #pragma unroll
        for (int j = 0; j < accumulators; ++j)
            asm volatile("v_dot4_i32_i8 %0, %1, %2, %0"
                         : "+v"(a[j % A]) : "v"(dot_a), "v"(dot_b));
    }
    #pragma unroll
    for (int j = 0; j < A; ++j) out[size_t(tid) * A + j] = uint32_t(a[j]);
}

// Every loop retains16 vector instructions. A16 is the original independent
// issue experiment; A1 serializes them on one accumulator without extra loops.
// Signed nibble squares sum to 60; unsigned squares sum to 764.
template<bool Unsigned, int A> __global__ __launch_bounds__(block_size)
void dot8_probe(uint32_t* out, int iterations) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a[A];
    constexpr uint32_t packed = 0x1234fedcu;
    #pragma unroll
    for (int j = 0; j < A; ++j) a[j] = ((tid & 31u) * 17u + j) & 1023u;
    #pragma unroll 1
    for (int k = 0; k < iterations; ++k) {
        #pragma unroll
        for (int j = 0; j < accumulators; ++j) {
            if constexpr (Unsigned)
                asm volatile("v_dot8_u32_u4 %0, %1, %1, %0" : "+v"(a[j % A]) : "v"(packed));
            else
                asm volatile("v_dot8_i32_i4 %0, %1, %1, %0" : "+v"(a[j % A]) : "v"(packed));
        }
    }
    #pragma unroll
    for (int j = 0; j < A; ++j) out[size_t(tid) * A + j] = a[j];
}
template<int A> __global__ __launch_bounds__(block_size)
void fdot2_probe(uint32_t* out, int iterations) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a[A];
    #pragma unroll
    for (int j = 0; j < A; ++j) a[j] = float(((tid & 31u) * 17u + j) & 1023u);
    #pragma unroll 1
    for (int k = 0; k < iterations; ++k) {
        #pragma unroll
        for (int j = 0; j < accumulators; ++j)
            asm volatile("v_dot2_f32_f16 %0, %1, %2, %0"
                         : "+v"(a[j % A]) : "v"(hpa_a), "v"(hpa_b));
    }
    #pragma unroll
    for (int j = 0; j < A; ++j) out[size_t(tid) * A + j] = __float_as_uint(a[j]);
}
template<int selector> __device__ __forceinline__ void hpa_step(float& a) {
    if constexpr (selector == 0)
        asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,1,0]"
                     : "+v"(a) : "v"(hpa_a), "v"(hpa_b));
    if constexpr (selector == 1)
        asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,1,0]"
                     : "+v"(a) : "v"(hpa_a), "v"(hpa_b));
    if constexpr (selector == 2)
        asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[1,1,0]"
                     : "+v"(a) : "v"(hpa_a), "v"(hpa_b));
    if constexpr (selector == 3)
        asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]"
                     : "+v"(a) : "v"(hpa_a), "v"(hpa_b));
}
template<int A> __global__ __launch_bounds__(block_size)
void hpa_probe(uint32_t* out, int iterations) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a[A];
    #pragma unroll
    for (int j = 0; j < A; ++j) a[j] = float(((tid & 31u) * 17u + j) & 1023u);
    #pragma unroll 1
    for (int k = 0; k < iterations; ++k) {
        #define STEP4(j) hpa_step<0>(a[(j)%A]); hpa_step<1>(a[(j+1)%A]); hpa_step<2>(a[(j+2)%A]); hpa_step<3>(a[(j+3)%A]);
        STEP4(0) STEP4(4) STEP4(8) STEP4(12)
        #undef STEP4
    }
    #pragma unroll
    for (int j = 0; j < A; ++j) out[size_t(tid) * A + j] = __float_as_uint(a[j]);
}
__global__ __launch_bounds__(block_size)
void copy_probe(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t count) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(gridDim.x) * blockDim.x) dst[i] = src[i];
}

struct Options {
    std::string mode, source;
    std::vector<int> devices;
    int iterations = 65536, blocks_per_cu = 8, batch = 0, reps = 20, warmups = 5;
    int mib = 256, poll_ms = 10;
    int accumulator_count = 16;
    bool single_wave = false;
    int threads() const { return single_wave ? 64 : block_size; }
};
int bounded(const std::string& s, int low, int high) {
    size_t n = 0;
    int x = std::stoi(s, &n);
    if (n != s.size() || x < low || x > high) throw std::runtime_error("out-of-range argument: " + s);
    return x;
}
Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--help") {
            std::cout << "roofline_probe --mode sdot4|sdot8|udot8|fdot2|hpa|hbm --devices 0[,1,2,3] --source-commit SHA40\n"
                         "  [--iterations 65536] [--blocks-per-cu 8] [--batch N]\n"
                         "  [--reps 20] [--warmups 5] [--mib 256] [--poll-ms 10]\n"
                         "  [--accumulators 1|16] [--single-wave 0|1]\n";
            std::exit(0);
        }
        if (++i == argc) throw std::runtime_error("missing argument for " + k);
        const std::string v = argv[i];
        if (k == "--mode") o.mode = v;
        else if (k == "--source-commit") o.source = v;
        else if (k == "--devices") {
            std::istringstream s(v);
            std::string part;
            while (std::getline(s, part, ',')) o.devices.push_back(bounded(part, 0, 31));
        } else if (k == "--iterations") o.iterations = bounded(v, 16, 1048576);
        else if (k == "--blocks-per-cu") o.blocks_per_cu = bounded(v, 1, 16);
        else if (k == "--batch") o.batch = bounded(v, 1, 128);
        else if (k == "--reps") o.reps = bounded(v, 3, 256);
        else if (k == "--warmups") o.warmups = bounded(v, 1, 64);
        else if (k == "--mib") o.mib = bounded(v, 64, 1024);
        else if (k == "--poll-ms") o.poll_ms = bounded(v, 5, 1000);
        else if (k == "--accumulators") o.accumulator_count = bounded(v, 1, 16);
        else if (k == "--single-wave") o.single_wave = bounded(v, 0, 1) != 0;
        else throw std::runtime_error("unknown argument: " + k);
    }
    if (o.mode != "sdot4" && o.mode != "sdot8" && o.mode != "udot8" && o.mode != "fdot2" && o.mode != "hpa" && o.mode != "hbm") throw std::runtime_error("mode required");
    if (o.devices.size() != 1 && o.devices.size() != 4) throw std::runtime_error("select one or four GPUs explicitly");
    if (std::set<int>(o.devices.begin(), o.devices.end()).size() != o.devices.size()) throw std::runtime_error("duplicate GPU");
    if (o.source.size() != 40 || o.source.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("full source commit required (also pin source/tree/ELF externally)");
    if (o.accumulator_count != 1 && o.accumulator_count != 16)
        throw std::runtime_error("accumulators must be exactly1 or16");
    if (o.single_wave && o.accumulator_count != 1)
        throw std::runtime_error("single-wave is the one-accumulator dependency experiment");
    if (o.accumulator_count == 1 && o.iterations > 65536)
        throw std::runtime_error("dependent chains cap65536 iterations to retain exact FP32/integer output oracles");
    if (o.mode == "hbm" && (o.single_wave || o.accumulator_count != 16))
        throw std::runtime_error("HBM keeps the original full-grid geometry");
    if (!o.batch) o.batch = o.mode == "hbm" ? 32 : 1;
    return o;
}
struct Device {
    int id, blocks;
    hipDeviceProp_t prop{};
    hipStream_t stream{};
    hipEvent_t begin{}, end{};
    void* src = nullptr;
    void* dst = nullptr;
    size_t bytes = 0;
    std::string bdf, sclk, mclk, power, temperature;
};
struct ClockRow {
    int device;
    uint64_t begin_ns, end_ns;
    int64_t sclk_hz, mclk_hz, power_uw, temperature_mc;
};
struct Sampler {
    const std::vector<Device>& devices;
    std::vector<ClockRow> rows;
    std::atomic<bool> stop{false};
    std::thread worker;
    Sampler(const std::vector<Device>& d, int period_ms) : devices(d), worker([this, period_ms] {
        auto next = std::chrono::steady_clock::now();
        while (!stop.load(std::memory_order_relaxed)) {
            for (const auto& dev : devices) {
                ClockRow r{dev.id, now_ns(), 0, number_file(dev.sclk), number_file(dev.mclk),
                           number_file(dev.power), number_file(dev.temperature)};
                r.end_ns = now_ns();
                rows.push_back(r);
            }
            next += std::chrono::milliseconds(period_ms);
            // Avoid a catch-up burst if a sysfs read was slow.
            next = std::max(next, std::chrono::steady_clock::now());
            std::this_thread::sleep_until(next);
        }
    }) {}
    void finish() { stop = true; if (worker.joinable()) worker.join(); }
    ~Sampler() { finish(); }
};
struct Sample {
    int rep, device;
    uint64_t submit_ns, queued_ns, observed_done_ns;
    float event_ms;
};
struct Group {
    int rep;
    uint64_t begin_ns, queued_ns, end_ns;
};
template<int A> const void* compute_kernel(const Options& o) {
    if (o.mode == "sdot4") return reinterpret_cast<const void*>(dot_probe<A>);
    if (o.mode == "sdot8") return reinterpret_cast<const void*>(dot8_probe<false,A>);
    if (o.mode == "udot8") return reinterpret_cast<const void*>(dot8_probe<true,A>);
    if (o.mode == "fdot2") return reinterpret_cast<const void*>(fdot2_probe<A>);
    return reinterpret_cast<const void*>(hpa_probe<A>);
}
template<int A> void launch_compute(const Options& o, Device& d) {
    if (o.mode == "sdot4") hipLaunchKernelGGL((dot_probe<A>), dim3(d.blocks), dim3(o.threads()), 0, d.stream,
        static_cast<uint32_t*>(d.dst), o.iterations);
    else if (o.mode == "sdot8") hipLaunchKernelGGL((dot8_probe<false,A>), dim3(d.blocks), dim3(o.threads()), 0, d.stream,
        static_cast<uint32_t*>(d.dst), o.iterations);
    else if (o.mode == "udot8") hipLaunchKernelGGL((dot8_probe<true,A>), dim3(d.blocks), dim3(o.threads()), 0, d.stream,
        static_cast<uint32_t*>(d.dst), o.iterations);
    else if (o.mode == "fdot2") hipLaunchKernelGGL((fdot2_probe<A>), dim3(d.blocks), dim3(o.threads()), 0, d.stream,
        static_cast<uint32_t*>(d.dst), o.iterations);
    else hipLaunchKernelGGL((hpa_probe<A>), dim3(d.blocks), dim3(o.threads()), 0, d.stream,
        static_cast<uint32_t*>(d.dst), o.iterations);
}
void launch(const Options& o, Device& d) {
    if (o.mode == "hbm") hipLaunchKernelGGL(copy_probe, dim3(d.blocks), dim3(block_size), 0, d.stream,
        static_cast<uint4*>(d.dst), static_cast<const uint4*>(d.src), d.bytes / sizeof(uint4));
    else if (o.accumulator_count == 1) launch_compute<1>(o,d);
    else launch_compute<16>(o,d);
    check(hipGetLastError());
}
uint64_t work(const Options& o, const Device& d) {
    if (o.mode == "hbm") return uint64_t(o.batch) * d.bytes * 2; // Logical read + write, NOT a DRAM counter.
    // accumulator_count changes dependencies/output extent, not instruction count.
    return uint64_t(o.batch) * d.blocks * o.threads() * accumulators * o.iterations * (o.mode == "hpa" ? 2 : o.mode == "fdot2" ? 4 : o.mode == "sdot4" ? 8 : 16);
}
} // namespace

int main(int argc, char** argv) try {
    const Options o = parse(argc, argv); // --help does not initialize HIP.
    int count = 0, runtime = 0, driver = 0;
    check(hipGetDeviceCount(&count));
    check(hipRuntimeGetVersion(&runtime));
    check(hipDriverGetVersion(&driver));
    std::vector<Device> devices;
    std::vector<uint32_t> input;
    if (o.mode == "hbm") {
        input.resize(size_t(o.mib) * 1024 * 1024 / sizeof(uint32_t));
        for (size_t i = 0; i < input.size(); ++i) input[i] = uint32_t(i) * 0x9e3779b9u ^ 0xa53c6d17u;
    }
    std::cout << std::setprecision(9)
              << "{\"kind\":\"config\",\"schema\":2,\"mode\":" << quote(o.mode)
              << ",\"source_commit\":" << quote(o.source) << ",\"gpu_count\":" << o.devices.size()
              << ",\"iterations\":" << o.iterations << ",\"accumulators\":" << o.accumulator_count
              << ",\"instructions_per_thread_iteration\":" << accumulators
              << ",\"single_wave\":" << (o.single_wave ? "true" : "false")
              << ",\"threads_per_block\":" << o.threads() << ",\"blocks_per_cu\":" << o.blocks_per_cu
              << ",\"batch\":" << o.batch << ",\"reps\":" << o.reps << ",\"warmups\":" << o.warmups
              << ",\"copy_mib\":" << o.mib << ",\"poll_ms\":" << o.poll_ms
              << ",\"host_clock\":\"CLOCK_MONOTONIC_RAW\",\"hip_runtime\":" << runtime
              << ",\"hip_driver\":" << driver << "}\n";
    for (int id : o.devices) {
        if (id >= count) throw std::runtime_error("GPU ordinal outside visible devices");
        Device d{};
        d.id = id;
        check(hipSetDevice(id));
        check(hipGetDeviceProperties(&d.prop, id));
        const std::string arch = d.prop.gcnArchName;
        if ((arch != "gfx906" && arch.rfind("gfx906:", 0) != 0) || d.prop.warpSize != 64 || d.prop.multiProcessorCount != 60)
            throw std::runtime_error("probe scope requires gfx906 / wave64 / 60CU");
        char pci[32]{};
        check(hipDeviceGetPCIBusId(pci, sizeof(pci), id));
        d.bdf = pci;
        std::transform(d.bdf.begin(), d.bdf.end(), d.bdf.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        const std::string base = "/sys/bus/pci/devices/" + d.bdf;
        d.sclk = one_glob(base + "/hwmon/hwmon*/freq1_input");
        d.mclk = one_glob(base + "/hwmon/hwmon*/freq2_input");
        d.power = one_glob(base + "/hwmon/hwmon*/power1_average");
        d.temperature = one_glob(base + "/hwmon/hwmon*/temp1_input");
        d.blocks = o.single_wave ? 1 : d.prop.multiProcessorCount * o.blocks_per_cu;
        d.bytes = o.mode == "hbm" ? input.size() * sizeof(uint32_t)
                                    : size_t(d.blocks) * o.threads() * o.accumulator_count * sizeof(uint32_t);
        const void* kernel = o.mode == "hbm" ? reinterpret_cast<const void*>(copy_probe) :
            o.accumulator_count == 1 ? compute_kernel<1>(o) : compute_kernel<16>(o);
        hipFuncAttributes attributes{};
        check(hipFuncGetAttributes(&attributes,kernel));
        int resident_blocks = 0;
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&resident_blocks,kernel,o.threads(),0));
        check(hipStreamCreateWithFlags(&d.stream, hipStreamNonBlocking));
        check(hipEventCreate(&d.begin)); check(hipEventCreate(&d.end));
        check(hipMalloc(&d.dst, d.bytes));
        if (o.mode == "hbm") {
            check(hipMalloc(&d.src, d.bytes));
            check(hipMemcpy(d.src, input.data(), d.bytes, hipMemcpyHostToDevice));
        }
        std::cout << "{\"kind\":\"device\",\"device\":" << id << ",\"name\":" << quote(d.prop.name)
                  << ",\"arch\":" << quote(d.prop.gcnArchName) << ",\"bdf\":" << quote(d.bdf)
                  << ",\"cu\":" << d.prop.multiProcessorCount << ",\"wave\":" << d.prop.warpSize
                  << ",\"vram_bytes\":" << d.prop.totalGlobalMem << ",\"l2_bytes\":" << d.prop.l2CacheSize
                  << ",\"reported_clock_rate_khz_NOT_sampled\":" << d.prop.clockRate
                  << ",\"reported_memory_clock_rate_khz_NOT_sampled\":" << d.prop.memoryClockRate
                  << ",\"memory_bus_bits\":" << d.prop.memoryBusWidth
                  << ",\"sclk_path\":" << quote(d.sclk) << ",\"mclk_path\":" << quote(d.mclk)
                  << ",\"power_path\":" << quote(d.power) << ",\"temperature_path\":" << quote(d.temperature)
                  << ",\"power_cap_uw\":" << number_file(one_glob(base + "/hwmon/hwmon*/power1_cap"))
                  << ",\"performance_level\":" << quote(text_file(base + "/power_dpm_force_performance_level"))
                  << ",\"allocated_bytes\":" << d.bytes * (o.mode == "hbm" ? 2 : 1)
                  << ",\"blocks\":" << d.blocks << ",\"work_units_per_sample\":" << work(o, d) << "}\n";
        std::cout << "{\"kind\":\"compiled_resources\",\"device\":" << id
                  << ",\"registers_per_thread\":" << attributes.numRegs
                  << ",\"static_shared_bytes\":" << attributes.sharedSizeBytes
                  << ",\"local_bytes\":" << attributes.localSizeBytes
                  << ",\"occupancy_blocks_per_CU\":" << resident_blocks << "}\n";
        devices.push_back(std::move(d));
    }
    std::cout.flush();
    for (int i = 0; i < o.warmups; ++i) {
        for (auto& d : devices) { check(hipSetDevice(d.id)); for (int j = 0; j < o.batch; ++j) launch(o, d); }
        for (auto& d : devices) { check(hipSetDevice(d.id)); check(hipStreamSynchronize(d.stream)); }
    }
    std::vector<Sample> samples;
    std::vector<Group> groups;
    Sampler sampler(devices, o.poll_ms);
    for (int rep = 0; rep < o.reps; ++rep) {
        Group g{rep, now_ns(), 0, 0};
        const size_t first = samples.size();
        for (auto& d : devices) {
            check(hipSetDevice(d.id));
            Sample s{rep, d.id, now_ns(), 0, 0, 0};
            check(hipEventRecord(d.begin, d.stream));
            for (int j = 0; j < o.batch; ++j) launch(o, d);
            check(hipEventRecord(d.end, d.stream));
            s.queued_ns = now_ns();
            samples.push_back(s);
        }
        g.queued_ns = now_ns();
        for (size_t i = 0; i < devices.size(); ++i) {
            auto& d = devices[i];
            check(hipSetDevice(d.id)); check(hipEventSynchronize(d.end));
            samples[first + i].observed_done_ns = now_ns(); // Host observation, NOT GPU end timestamp.
            check(hipEventElapsedTime(&samples[first + i].event_ms, d.begin, d.end));
        }
        g.end_ns = now_ns();
        groups.push_back(g);
    }
    sampler.finish(); // No stdout, hashing or correctness readback in timed loops.
    bool exact = true;
    for (auto& d : devices) {
        check(hipSetDevice(d.id));
        std::vector<uint32_t> out(d.bytes / sizeof(uint32_t));
        check(hipMemcpy(out.data(), d.dst, d.bytes, hipMemcpyDeviceToHost));
        size_t differences = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            uint32_t expected;
            if (o.mode == "hbm") expected = input[i];
            else {
                const int j = i % o.accumulator_count;
                const unsigned seed = (((i / o.accumulator_count) & 31u) * 17u + j) & 1023u;
                const unsigned repeats = accumulators / o.accumulator_count;
                if (o.mode == "sdot4") expected = seed + 2u * repeats * unsigned(o.iterations);
                else if (o.mode == "sdot8") expected = seed + 60u * repeats * unsigned(o.iterations);
                else if (o.mode == "udot8") expected = seed + 764u * repeats * unsigned(o.iterations);
                else if (o.mode == "fdot2") {
                    const float f = float(seed + 11u * repeats * unsigned(o.iterations));
                    std::memcpy(&expected, &f, sizeof(expected));
                }
                else {
                    constexpr int increment[4] = {3, 6, 4, 8};
                    unsigned sum = 0;
                    for (int instruction = j; instruction < accumulators; instruction += o.accumulator_count)
                        sum += increment[instruction % 4];
                    const float f = float(seed + sum * unsigned(o.iterations));
                    std::memcpy(&expected, &f, sizeof(expected));
                }
            }
            differences += out[i] != expected;
        }
        exact &= differences == 0;
        std::cout << "{\"kind\":\"oracle\",\"device\":" << d.id << ",\"words\":" << out.size()
                  << ",\"different_words\":" << differences << "}\n";
        check(hipFree(d.dst)); if (d.src) check(hipFree(d.src));
        check(hipEventDestroy(d.begin)); check(hipEventDestroy(d.end)); check(hipStreamDestroy(d.stream));
    }
    for (const auto& g : groups)
        std::cout << "{\"kind\":\"group\",\"rep\":" << g.rep << ",\"begin_ns\":" << g.begin_ns
                  << ",\"queued_ns\":" << g.queued_ns << ",\"end_ns\":" << g.end_ns << "}\n";
    for (const auto& s : samples)
        std::cout << "{\"kind\":\"sample\",\"rep\":" << s.rep << ",\"device\":" << s.device
                  << ",\"submit_ns\":" << s.submit_ns << ",\"queued_ns\":" << s.queued_ns
                  << ",\"observed_done_ns\":" << s.observed_done_ns << ",\"event_ms\":" << s.event_ms << "}\n";
    for (const auto& c : sampler.rows)
        std::cout << "{\"kind\":\"clock\",\"device\":" << c.device << ",\"begin_ns\":" << c.begin_ns
                  << ",\"end_ns\":" << c.end_ns << ",\"sclk_hz\":" << c.sclk_hz << ",\"mclk_hz\":" << c.mclk_hz
                  << ",\"power_uw\":" << c.power_uw << ",\"temperature_mc\":" << c.temperature_mc << "}\n";
    std::cout << "{\"kind\":\"complete\",\"exact\":" << (exact ? "true" : "false") << "}\n";
    return exact ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << "roofline_probe: " << e.what() << '\n';
    return 1;
}
