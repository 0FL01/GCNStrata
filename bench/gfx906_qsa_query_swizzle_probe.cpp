// Standalone HIP INT8 QSA query-LDS-swizzle component probe.
// Adapted from the cell-probability probe; input generation and full-byte dump are unchanged.
// Build/link in the project with strata_kernels + hip::host (or its HIP runtime target).
// Usage: gfx906_qsa_query_swizzle_probe [nq=32] [ctx=65536] [reps=20] [output.bin] [--masked-pages]
// G8 n1/n2: --fixed-cap uses stride 2051 and writes output.bin.scratch for cross-process cmp.
// Optional --first-ctx N (0 for an empty row) and --shuffle-ids stress asymmetric and non-sorted rows.
// Output path may instead be supplied by STRATA_QSA_PROBE_OUT. It is required.
// Run candidate environment settings in SEPARATE processes: the dispatcher caches them.
// No prompt-attention entry point, architecture skip, model loading, or repository writes.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace {
constexpr int64_t kBatch = 32;
constexpr size_t kGuard = 64;
constexpr uint64_t kSeed = 0x7161736150524f42ull;

[[noreturn]] void fail(const char* why) {
    std::fprintf(stderr, "qsa_query_swizzle_probe: %s\n", why);
    std::exit(2);
}
void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}
#define HIP_CHECK(x) ck((x), #x)

// Fixed integer generator and exact binary fractions avoid library-dependent
// normal distributions and never inspect the candidate environment setting.
struct Rng {
    uint64_t state = kSeed;
    uint32_t next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return uint32_t((state * 2685821657736338717ull) >> 32);
    }
    size_t below(size_t n) { return size_t(next()) % n; }
    template <class T> void shuffle(std::vector<T>& v) {
        for (size_t n = v.size(); n > 1; --n) std::swap(v[n - 1], v[below(n)]);
    }
};

template <class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        HIP_CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    ~Device() { if (p) (void) hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

uint64_t hash_bytes(uint64_t hash, const void* ptr, size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(ptr);
    for (size_t i = 0; i < bytes; ++i) hash = (hash ^ p[i]) * 1099511628211ull;
    return hash;
}
template <class T> void hash_vector(uint64_t& hash, const std::vector<T>& v) {
    hash = hash_bytes(hash, v.data(), v.size() * sizeof(T));
}
int64_t positive(const char* text) {
    errno = 0;
    char* end = nullptr;
    const long long n = std::strtoll(text, &end, 10);
    if (errno || end == text || *end || n <= 0 || n > INT32_MAX)
        fail("nq, ctx, and reps must be positive int32 values");
    return int64_t(n);
}
const char* env(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "<unset>";
}

std::vector<float> read_checked(const Device<float>& storage, size_t count) {
    std::vector<float> host(count + 2 * kGuard);
    HIP_CHECK(hipMemcpy(host.data(), storage.p, host.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < host.size(); ++i) {
        if (i >= kGuard && i < kGuard + count) {
            if (!std::isfinite(host[i])) {
                std::fprintf(stderr, "nonfinite or unwritten output at float %zu\n", i - kGuard);
                fail("output check failed");
            }
        } else {
            uint32_t bits;
            std::memcpy(&bits, &host[i], sizeof(bits));
            if (bits != UINT32_MAX) fail("output guard changed");
        }
    }
    return std::vector<float>(host.begin() + kGuard, host.begin() + kGuard + count);
}

// Include inactive chunks, all 64-float row pads and both allocation guards.
// The chunk pass initializes m/l even for empty chunks but leaves their acc untouched.
std::vector<uint32_t> read_scratch(const Device<float>& buf, size_t stride,
                                   const std::vector<int32_t>& steps, int chunks) {
    constexpr int heads = 16, hd = 256;
    const size_t slots = size_t(chunks) * heads;
    if (stride != slots * (hd + 2) + kGuard) fail("G8 scratch stride");
    const size_t span = (steps.size() / k::kStepCount) * stride;
    std::vector<uint32_t> words(span + 2 * kGuard);
    HIP_CHECK(hipMemcpy(words.data(), buf.p, words.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < words.size(); ++i) {
        bool written = false;
        if (i >= kGuard && i < kGuard + span) {
            const size_t row = (i - kGuard) / stride, offset = (i - kGuard) % stride;
            if (offset < slots * hd) {
                const int chunk = int(offset / (hd * 8) % chunks);
                written = chunk * 64 < steps[row * k::kStepCount + k::kStepWidth];
            } else written = offset < slots * (hd + 2);
        }
        if (written ? (words[i] & 0x7f800000u) == 0x7f800000u : words[i] != UINT32_MAX) {
            std::fprintf(stderr, "scratch word %zu expected %s, got %08x\n", i,
                         written ? "finite" : "poison", words[i]);
            fail("scratch coverage/guard");
        }
    }
    return words;
}

#if defined(STRATA_GEOMETRY_Q4_LITE)
// Standalone --front-t1: compare each boundary with the unbatched verifier,
// including the FP16 sum in each gate Q8_1 block. No model or prompt required.
int front_t1() {
    Rng rng;
    auto floats = [&](int n) {
        std::vector<float> x(n);
        for (auto& f : x) f = (int(rng.below(8192)) - 4096) / 4096.f;
        return x;
    };
    auto bf = [&](int rows) {
        std::vector<uint16_t> w(rows * 2048);
        for (auto& v : w) v = (rng.next() & 0x8000) | (0x3980 + rng.below(1024));
        return w;
    };
    auto q8 = [&](int rows) {
        std::vector<uint16_t> w(rows * 64 * 17);
        for (size_t j = 0; j < w.size(); ++j) w[j] = j % 17 ? rng.next() : 0x0800 + rng.below(2048);
        return w;
    };
    hipStream_t cs;
    HIP_CHECK(hipStreamCreate(&cs));
    auto equal = [&](const char* name, const void* ref, const void* got, size_t bytes) {
        HIP_CHECK(hipStreamSynchronize(cs));
        std::vector<unsigned char> a(bytes), b(bytes);
        HIP_CHECK(hipMemcpy(a.data(), ref, bytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(b.data(), got, bytes, hipMemcpyDeviceToHost));
        const auto diff = std::mismatch(a.begin(), a.end(), b.begin());
        if (diff.first != a.end()) {
            std::fprintf(stderr, "%s byte %zu ref=%02x got=%02x\n", name, size_t(diff.first - a.begin()), *diff.first, *diff.second);
            fail("T1 front parity");
        }
    };
    k::native_mmvq_set_multi_exact(true);
    Device<float> x(floats(2048)), attn(floats(4096)), gamma(floats(256)), gi(floats(128));
    Device<uint16_t> wq(q8(8192)), wk(q8(512)), wv(q8(512)), wi(bf(512)), wj(bf(128));
    Device<unsigned char> xq(k::native_q8_1_bytes(2048));
    Device<float> q(8192), qr(8192), key(512), kr(512), v(512), vr(512), i(512), ir(512), j(128), jr(128);
    k::native_quantize_q8_1(x.p, xq.p, 2048, 1, cs);
    k::native_mmvq(8, wq.p, xq.p, qr.p, 2048, 8192, 1, cs);
    k::native_mmvq(8, wk.p, xq.p, kr.p, 2048, 512, 1, cs);
    k::native_mmvq(8, wv.p, xq.p, vr.p, 2048, 512, 1, cs);
    if (!k::native_qsa_front2(wq.p, wk.p, wv.p, xq.p, q.p, key.p, v.p, cs, true)) fail("T1 front declined");
    equal("Q", qr.p, q.p, 8192 * sizeof(float));
    equal("K", kr.p, key.p, 512 * sizeof(float));
    equal("V", vr.p, v.p, 512 * sizeof(float));
    k::bf16_gemv_fp32_mmvf(x.p, wi.p, ir.p, 2048, 512, cs);
    k::bf16_gemv_fp32_mmvf(x.p, wj.p, jr.p, 2048, 128, cs);
    k::bf16_qsa_index2(x.p, wi.p, wj.p, i.p, j.p, cs, true);
    equal("index Q", ir.p, i.p, 512 * sizeof(float));
    equal("index K", jr.p, j.p, 128 * sizeof(float));
    Device<float> out(4096), ref(4096);
    Device<int> pos(std::vector<int>(16, 349999));
    constexpr float eps = 1e-6f;
    const k::RopeScaling scaling{};
    auto norm = [&](float* a, float* g, int rows, int width) {
        k::native_qsa_rms_norm_weighted(a, g, a, width, rows, eps, cs);
        k::native_rope_apply(a, a, rows, width, 64, scaling, pos.p, cs);
    };
    HIP_CHECK(hipMemcpy2DAsync(ref.p, 256 * sizeof(float), qr.p, 512 * sizeof(float), 256 * sizeof(float), 16,
                              hipMemcpyDeviceToDevice, cs));
    norm(ref.p, gamma.p, 16, 256);
    norm(kr.p, gamma.p, 2, 256);
    norm(ir.p, gi.p, 4, 128);
    if (!k::native_front_rope2(q.p, out.p, key.p, i.p, gamma.p, gamma.p, gi.p, pos.p, pos.p, pos.p,
                               eps, scaling, cs, true)) fail("T1 RoPE declined");
    equal("RoPE Q", ref.p, out.p, 4096 * sizeof(float));
    equal("RoPE K", kr.p, key.p, 512 * sizeof(float));
    equal("RoPE index", ir.p, i.p, 512 * sizeof(float));
    const size_t bytes = k::native_q8_1_bytes(4096);
    Device<unsigned char> gate(bytes), gr(bytes);
    k::native_qsa_gate_apply(attn.p, qr.p, ref.p, 16, 256, cs);
    k::native_quantize_q8_1(ref.p, gr.p, 4096, 1, cs);
    k::native_qsa_gate_q8_2(attn.p, q.p, gate.p, cs, true);
    equal("gate Q8_1", gr.p, gate.p, bytes);
    HIP_CHECK(hipStreamDestroy(cs));
    std::puts("T1 QKV, index Q/K, RoPE Q/K/index and gate Q8_1 byte parity PASS");
    return 0;
}
#endif

int run(int64_t nq, int64_t ctx, int reps, const char* output, bool masked,
        bool fixed, int64_t first_ctx, bool shuffle) {
    if (ctx < nq) fail("ctx must be >= nq (query positions are ctx-nq through ctx-1)");
    const char* lane = std::getenv("STRATA_ATTN_LANECELL");
    if (lane && lane[0] == '1') fail("unset STRATA_ATTN_LANECELL or set it to 0 for this probe");
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "probe requires IEEE binary32 output");
    const k::QsaShapes s = k::qsa_real_shapes();
    // Match prefill.cpp: use the model's actual 4-cell page layout.
    if ((s.n_head != 24 && s.n_head != 16) || s.n_head_kv != 2 || s.head_dim != 256 || s.page_size != 4)
        fail("unexpected model geometry");
    const int64_t hd = s.head_dim, nh = s.n_head, nkvh = s.n_head_kv, ps = s.page_size;
    const int64_t pages = (ctx + ps - 1) / ps, rows = pages * nkvh * ps;
    const bool check = nh == 16 && (nq == 1 || nq == 2);
    if ((fixed || shuffle || first_ctx >= 0) && !check) fail("row options require G8 and nq=1 or 2");
    if (first_ctx > ctx) fail("first context exceeds allocated pool");
    const int64_t cap = fixed ? 2051 : k::qsa_selection_width(ctx, s);
    const size_t count = size_t(nq) * size_t(nh * hd);
    Rng rng;
    std::vector<int8_t> kq(size_t(rows * hd)), vq(kq.size());
    std::vector<uint16_t> ks(size_t(rows * (hd / 64))), vs(ks.size());
    for (auto* v : {&kq, &vq})
        for (auto& x : *v) x = int8_t(int(rng.next() % 255) - 127);
    // Positive finite binary16 scales, directly encoded: [2^-8, 2^-5).
    for (auto* v : {&ks, &vs})
        for (auto& x : *v) x = uint16_t(0x1c00u + rng.next() % 0x0c00u);
    std::vector<int32_t> table(size_t(pages), 0);
    std::iota(table.begin(), table.end(), 0);
    rng.shuffle(table);
    const auto physical = table;
    if (masked)
        for (int64_t page = 1; page < pages; page += 3) table[size_t(page)] = -1;

    // The decode kernel reads ids[c0+t] only for t<n_here, and returns before
    // reading IDs for empty chunks. Unused row slots are nevertheless zeroed;
    // a final 64-cell initialized guard also avoids an exact allocation end.
    // cap remains the actual row stride; no per-row padding is passed as cap.
    std::vector<int32_t> ids(size_t(nq * cap) + kGuard, 0);
    std::vector<int32_t> steps(size_t(nq * k::kStepCount), 0);
    std::vector<float> query(count);
    for (auto& x : query) x = float(int(rng.next() % 4096) - 2048) * (1.0f / 1024.0f);
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t nkv = (i == 0 && first_ctx >= 0) ? first_ctx : ctx - nq + i + 1;
        if (!nkv) continue;  // all-zero step record, all chunks empty
        const int64_t width = k::qsa_selection_width(nkv, s);
        if (width > cap) fail("selection exceeds probe capacity");
        k::qsa_step_fill(steps.data() + i * k::kStepCount, nkv - 1, s);
        int32_t* sel = ids.data() + i * cap;
        if (width == nkv) {
            std::iota(sel, sel + width, 0);
        } else {
            // Same selection pattern as qsa_prompt_attn_parity: a recent
            // 512-cell window plus a sorted older set drifting ~3% per query.
            constexpr int64_t recent = 512;
            const int64_t older = width - recent;
            if (int64_t(old_cells.size()) != older) {
                std::vector<int32_t> all(size_t(nkv - recent), 0);
                std::iota(all.begin(), all.end(), 0);
                rng.shuffle(all);
                old_cells.assign(all.begin(), all.begin() + older);
            } else {
                for (int64_t r = 0; r < older / 32; ++r) {
                    const int32_t cell = int32_t(rng.below(size_t(nkv - recent)));
                    if (std::find(old_cells.begin(), old_cells.end(), cell) == old_cells.end())
                        old_cells[rng.below(size_t(older))] = cell;
                }
            }
            std::copy(old_cells.begin(), old_cells.end(), sel);
            std::iota(sel + older, sel + width, int32_t(nkv - recent));
            std::sort(sel, sel + width);
        }
        bool valid_page = false;
        for (int64_t c = 0; c < width; ++c) {
            if (sel[c] < 0 || sel[c] >= nkv || (c && sel[c - 1] >= sel[c]))
                fail("selection must be unique, sorted, and causal");
            valid_page |= table[size_t(sel[c] / ps)] >= 0;
        }
        // Restore a selected logical page if necessary, never allow an
        // all-masked query to make a vacuous zero-output equality check pass.
        if (!valid_page) {
            const size_t page = size_t(sel[0] / ps);
            table[page] = physical[page];
        }
        if (shuffle) {
            std::vector<int32_t> perm(sel, sel + width);
            rng.shuffle(perm);
            std::copy(perm.begin(), perm.end(), sel);
        }
    }
    size_t masked_selected = 0;
    for (int64_t i = 0; i < nq; ++i)
        for (int32_t c = 0; c < steps[size_t(i * k::kStepCount + k::kStepWidth)]; ++c)
            masked_selected += table[size_t(ids[size_t(i * cap + c)] / ps)] < 0;
    uint64_t input_hash = 14695981039346656037ull;
    hash_vector(input_hash, kq); hash_vector(input_hash, vq);
    hash_vector(input_hash, ks); hash_vector(input_hash, vs);
    hash_vector(input_hash, table); hash_vector(input_hash, ids);
    hash_vector(input_hash, steps); hash_vector(input_hash, query);

    Device<int8_t> dk(kq), dv(vq);
    Device<uint16_t> dks(ks), dvs(vs);
    Device<int32_t> dtable(table), dids(ids), dsteps(steps);
    Device<float> dq(query), dout(count + 2 * kGuard);
    const uint64_t stride = k::qsa_decode_attn_scratch_floats(cap, s);
    const size_t scratch_words = size_t(std::min(kBatch, nq)) * size_t(stride) + 2 * kGuard;
    Device<float> scratch(scratch_words);
    k::QsaAttnPools pools;
    pools.k_q = dk.p; pools.v_q = dv.p; pools.k_scale = dks.p; pools.v_scale = dvs.p;
    pools.page_table = dtable.p;
    HIP_CHECK(hipMemset(dout.p, 0xff, (count + 2 * kGuard) * sizeof(float)));
    HIP_CHECK(hipMemset(scratch.p, 0xff, scratch_words * sizeof(float)));
    auto launch = [&] {
        for (int64_t t = 0; t < nq; t += kBatch)
            k::qsa_decode_attn_batch(dq.p + t * nh * hd, pools, dids.p + t * cap,
                dsteps.p + t * k::kStepCount, cap, s, scratch.p + kGuard, dout.p + kGuard + t * nh * hd,
                std::min(kBatch, nq - t), nullptr, nq == 1);
        HIP_CHECK(hipGetLastError());
    };
    launch();
    HIP_CHECK(hipDeviceSynchronize());
    const auto first = read_checked(dout, count);
    constexpr int warmups = 3;
    for (int i = 0; i < warmups; ++i) launch();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t begin = nullptr, end = nullptr;
    HIP_CHECK(hipEventCreate(&begin)); HIP_CHECK(hipEventCreate(&end));
    std::vector<float> times(size_t(reps), 0.0f);
    for (int i = 0; i < reps; ++i) {
        // Excluded from event duration; the last timed invocation must also
        // overwrite every logical output element instead of inheriting it.
        HIP_CHECK(hipMemsetAsync(dout.p + kGuard, 0xff, count * sizeof(float), nullptr));
        HIP_CHECK(hipEventRecord(begin, nullptr));
        launch();
        HIP_CHECK(hipEventRecord(end, nullptr));
        HIP_CHECK(hipEventSynchronize(end));
        HIP_CHECK(hipEventElapsedTime(&times[size_t(i)], begin, end));
    }
    const auto result = read_checked(dout, count);
    if (std::memcmp(first.data(), result.data(), count * sizeof(float)) != 0)
        fail("first and final invocation differ byte-for-byte within this process");
    if (check) {
        // Force both historical passes irrespective of the cached environment.
        // Separate poisoned scratch prevents accidental reuse of the timed result.
        Device<float> tmp(scratch_words), ref(count + 2 * kGuard);
        HIP_CHECK(hipMemset(tmp.p, 0xff, scratch_words * sizeof(float)));
        HIP_CHECK(hipMemset(ref.p, 0xff, (count + 2 * kGuard) * sizeof(float)));
        k::qsa_decode_attn_chunks_only(dq.p, pools, dids.p, dsteps.p, cap, s, tmp.p + kGuard, nq, 0, nullptr);
        k::qsa_decode_attn_merge_only(dsteps.p, cap, s, tmp.p + kGuard, ref.p + kGuard, nq, 0, nullptr);
        const auto oracle = read_checked(ref, count);
        if (std::memcmp(oracle.data(), result.data(), count * sizeof(float))) fail("G8 scalar output mismatch");
        const int chunks = int((cap + 63) / 64);
        const auto actual = read_scratch(scratch, stride, steps, chunks);
        const auto expected = read_scratch(tmp, stride, steps, chunks);
        for (size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "scratch word %zu scalar=%08x actual=%08x\n", i, expected[i], actual[i]);
                fail("G8 scalar partial mismatch");
            }
        }
        if (fixed) {
            std::FILE* f = std::fopen((std::string(output) + ".scratch").c_str(), "wb");
            if (!f) fail("cannot open scratch output");
            const size_t n = std::fwrite(actual.data(), sizeof(uint32_t), actual.size(), f);
            if (std::fclose(f) || n != actual.size()) fail("cannot write scratch output");
        }
        std::printf("PASS G8 scalar output, acc/m/l, pads and guards; QSA_ROW=%s widths=%d,%d shuffled=%d\n",
                    env("STRATA_GFX906_QSA_ROW"), steps[k::kStepWidth],
                    nq == 2 ? steps[k::kStepCount + k::kStepWidth] : -1, int(shuffle));
    }
    const uint64_t output_hash = hash_bytes(14695981039346656037ull, result.data(), count * sizeof(float));
    std::FILE* file = std::fopen(output, "wb");
    if (!file) fail("cannot open output file");
    const size_t written = std::fwrite(result.data(), sizeof(float), count, file);
    const int close_status = std::fclose(file);
    if (written != count || close_status != 0) fail("cannot write complete output file");
    std::sort(times.begin(), times.end());
    const float median = reps % 2 ? times[size_t(reps / 2)]
        : 0.5f * (times[size_t(reps / 2 - 1)] + times[size_t(reps / 2)]);
    int device = 0;
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDevice(&device)); HIP_CHECK(hipGetDeviceProperties(&prop, device));
    std::printf("device=%s arch=%s nq=%lld ctx=%lld cap=%lld page_size=%lld batch=%lld reps=%d warmups=%d\n",
        prop.name, prop.gcnArchName, (long long)nq, (long long)ctx, (long long)cap,
        (long long)ps, (long long)kBatch, reps, warmups);
    std::printf("QUERY_SWIZZLE=%s LANECELL=%s seed=%016llx masked_pages=%zu masked_selected=%zu\n",
        env("STRATA_GFX906_ATTN_QUERY_SWIZZLE"), env("STRATA_ATTN_LANECELL"), (unsigned long long)kSeed,
        size_t(std::count(table.begin(), table.end(), -1)), masked_selected);
    std::printf("INPUT_FNV1A64=%016llx OUTPUT_FNV1A64=%016llx output_floats=%zu output_bytes=%zu\n",
        (unsigned long long)input_hash, (unsigned long long)output_hash, count, count * sizeof(float));
    std::printf("PASS finite_written_guards_and_repeat median_ms=%.6f min_ms=%.6f max_ms=%.6f us_per_query=%.6f output=%s\n",
        median, times.front(), times.back(), double(median) * 1000.0 / double(nq), output);
    HIP_CHECK(hipEventDestroy(begin)); HIP_CHECK(hipEventDestroy(end));
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
#if defined(STRATA_GEOMETRY_Q4_LITE)
        if (argc == 2 && std::strcmp(argv[1], "--front-t1") == 0) return front_t1();
#endif
        std::vector<const char*> args;
        bool masked = false, fixed = false, shuffle = false;
        int64_t first_ctx = -1;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--masked-pages") == 0) masked = true;
            else if (std::strcmp(argv[i], "--fixed-cap") == 0) fixed = true;
            else if (std::strcmp(argv[i], "--shuffle-ids") == 0) shuffle = true;
            else if (std::strcmp(argv[i], "--first-ctx") == 0) {
                if (++i == argc) fail("--first-ctx requires a cell count");
                first_ctx = std::strcmp(argv[i], "0") == 0 ? 0 : positive(argv[i]);
            } else args.push_back(argv[i]);
        }
        if (args.size() > 4) fail("usage: probe [nq] [ctx] [reps] [output.bin] [--masked-pages] [--fixed-cap] [--first-ctx N] [--shuffle-ids]");
        const int64_t nq = args.size() > 0 ? positive(args[0]) : 32;
        const int64_t ctx = args.size() > 1 ? positive(args[1]) : 65536;
        const int reps = args.size() > 2 ? int(positive(args[2])) : 20;
        const char* output = args.size() > 3 ? args[3] : std::getenv("STRATA_QSA_PROBE_OUT");
        if (!output || !*output) fail("pass output.bin as fourth positional argument or set STRATA_QSA_PROBE_OUT");
        return run(nq, ctx, reps, output, masked, fixed, first_ctx, shuffle);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qsa_query_swizzle_probe: %s\n", e.what());
        return 2;
    }
}
