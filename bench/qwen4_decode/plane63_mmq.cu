// Compile instead of moe_mmq.cu.o; link the normal iq_kernels object for packing.
#include "../../src/prefill/moe_mmq.cu"
#include "strata/kernels/iq_kernels.hpp"
#include <vector>

namespace strata::prefill::mmq {
namespace {
constexpr int experts = 3;
constexpr size_t gu_bytes = 1024 * 64 * sizeof(block_q8_0);
constexpr size_t slot_bytes = gu_bytes + 2048 * 16 * sizeof(block_q8_0);

struct DeviceBuffer {
    uint8_t* p = nullptr;
    explicit DeviceBuffer(size_t bytes) { ck(hipMalloc((void**)&p, bytes), "allocate"); }
    ~DeviceBuffer() { ck(hipFree(p), "free"); }
    void put(const void* src, size_t bytes) { ck(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice), "upload"); }
};

uint32_t next_word(uint32_t& seed) {
    seed = seed * 1664525u + 1013904223u;
    return seed;
}

// A full tile, a short expert and a second tile with only one valid column.
template<int J, int Mode>
bool compare_product(const uint8_t* ref, const uint8_t* packed, bool down) {
    constexpr int ends[] = {0, J, 2 * J - 1, 3 * J};
    constexpr int total = ends[experts];
    constexpr auto type = GGML_TYPE_Q8_0;
    const int rows = down ? 2048 : 1024, cols = down ? 512 : 2048;
    const size_t offset = down ? gu_bytes : 0;
    const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const auto c = ggml_cuda_mmq_get_config(type, J, false, dev.cc);
    if (c.type != type || c.J != J || c.I != 128 || c.fallback || c.stream_k) {
        std::fprintf(stderr, "invalid Q8 MMQ config J=%d\n", J);
        std::exit(1);
    }
    const size_t shared = mmq_get_nbytes_shared(c, dev.cc);
    const dim3 threads(64, c.nthreads / 64);
    int order[total];
    for (int i = 0; i < total; ++i) order[i] = total - 1 - i;
    DeviceBuffer bounds(sizeof(ends)), ids(sizeof(order));
    bounds.put(ends, sizeof(ends));
    ids.put(order, sizeof(order));

    // Use the runtime quantizer for the Q8_1_mmq scales and K-major pitch.
    std::vector<float> input(total * cols);
    uint32_t seed = 63;
    for (float& x : input) x = (int(next_word(seed) >> 16) - 32768) / 32768.f;
    DeviceBuffer x(input.size() * sizeof(float)), xq(q8_bytes(total, cols));
    x.put(input.data(), input.size() * sizeof(float));
    ck(hipMemset(xq.p, 0, q8_bytes(total, cols)), "zero tail padding");
    quantize((float*)x.p, nullptr, xq.p, type, cols, cols, total, nullptr);

    const size_t bytes = total * rows * sizeof(float);
    DeviceBuffer dst(bytes);
    std::vector<uint32_t> stock(total * rows), got(total * rows);
    bool ok = true;
    for (int path = 0; path < 3; ++path) {
        auto run = [&]<int M>(const uint8_t* bank, std::vector<uint32_t>& out) {
            WeightTab tab{};
            Qwen4TilePlan plan{};
            Qwen4BucketPlan bucket{};
            plan.n = bucket.n = experts;
            plan.compact = path == 2;
            for (int e = 0; e < experts; ++e) {
                tab.p[e] = bucket.weights[e] = bank + e * slot_bytes + offset;
                bucket.expert[e] = e;
                const int tiles = (ends[e + 1] - ends[e] + J - 1) / J;
                plan.prefix[e + 1] = bucket.prefix[e + 1] = plan.prefix[e] + tiles;
            }
            ck(hipMemset(dst.p, 0xff, bytes), "poison output");
            const dim3 grid(rows / c.I, path == 1 ? 2 : plan.prefix[experts], path == 1 ? experts : 1);
            if (path == 0) {
                gfx906_qwen4_bucket<type, J, M><<<grid, threads, shared>>>(bucket, (int*)xq.p,
                    (int*)bounds.p, (int*)ids.p, (float*)dst.p, cols / 32, total, rows, rows);
            } else {
                gfx906_qwen4_tab<type, J, M><<<grid, threads, shared>>>(tab, plan, (int*)xq.p,
                    (int*)bounds.p, (int*)ids.p, (float*)dst.p, cols / 32, total, rows, rows);
            }
            ck(hipGetLastError(), "MMQ launch");
            ck(hipMemcpy(out.data(), dst.p, bytes, hipMemcpyDeviceToHost), "MMQ readback");
        };
        run.template operator()<0>(ref, stock);
        run.template operator()<Mode>(packed, got);
        // Integer exponent test also catches unwritten poison under fast-math.
        for (size_t i = 0; i < got.size(); ++i) {
            if (stock[i] == got[i] && (stock[i] & 0x7f800000u) != 0x7f800000u) continue;
            std::fprintf(stderr, "%s %s mode=%d J=%d token=%zu row=%zu stock=%08x packed=%08x\n",
                down ? "Down" : "GU", path == 0 ? "bucket" : path == 1 ? "tab" : "compact",
                Mode, J, i / rows, i % rows, stock[i], got[i]);
            ok = false;
            break;
        }
    }
    return ok;
}

template<int Mode>
bool check_mode(const std::vector<uint8_t>& raw) {
    DeviceBuffer ref(raw.size()), packed(raw.size()), table(experts * sizeof(void*));
    // Mode 0 must read the same rounded model, not the original unrounded Q8.
    for (auto* bank : {&ref, &packed}) {
        bank->put(raw.data(), raw.size());
        const uint8_t* ptr[experts];
        for (int e = 0; e < experts; ++e) ptr[e] = bank->p + e * slot_bytes;
        table.put(ptr, sizeof(ptr));
        if (!strata::kernels::qwen4_plane63_pack((const uint8_t* const*)table.p, experts, Mode,
                                                 bank == &ref, nullptr)) {
            std::fprintf(stderr, "pack failed mode=%d ref=%d\n", Mode, bank == &ref);
            return false;
        }
    }
    bool ok = true;
    auto check = [&]<int J>() {
        for (bool down : {false, true}) ok &= compare_product<J, Mode>(ref.p, packed.p, down);
    };
    check.template operator()<8>();
    check.template operator()<16>();
    check.template operator()<24>();
    check.template operator()<32>();
    check.template operator()<40>();
    check.template operator()<48>();
    check.template operator()<64>();
    check.template operator()<80>();
    check.template operator()<96>();
    check.template operator()<112>();
    check.template operator()<128>();
    return ok;
}

int bench_plane63_mmq() {
    std::vector<uint8_t> raw(experts * slot_bytes);
    uint32_t seed = 906;
    for (size_t i = 0; i < raw.size(); i += sizeof(block_q8_0)) {
        // Signed binary16 scales with magnitude in [2^-11, 2^-10).
        const uint16_t scale = 0x1000u | ((next_word(seed) >> 16) & 0x83ffu);
        std::memcpy(raw.data() + i, &scale, sizeof(scale));
        for (int j = 0; j < 32; ++j) raw[i + 2 + j] = next_word(seed) >> 24;
    }
    bool ok = check_mode<1>(raw);
    ok &= check_mode<2>(raw);
    std::puts(ok ? "plane63 MMQ PASS" : "plane63 MMQ FAIL");
    return ok ? 0 : 1;
}
} // namespace
} // namespace strata::prefill::mmq

int main() { return strata::prefill::mmq::bench_plane63_mmq(); }
