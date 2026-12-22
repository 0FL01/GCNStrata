// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/relay.hip -o nemo-relay
// Synthetic bitwise differential and alternating ABBA timing probe for the
// D13 collapsed/fused restart DraftHead path (3072 -> 4 x 65536 = 262144).
#include "../../src/nemo/graph.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using nemo::check;
using nemo::QBlock;
using nemo::top_detail::Best;

constexpr int kIn = nemo::width;
constexpr int kVocab = nemo::vocab;
constexpr int kQuarter = kVocab / 4;
constexpr int kHalf = kVocab / 2;
constexpr int kBlocksPerRow = kIn / 32;
constexpr int kOctetsPerRow = kIn / 8;
constexpr int kHalfCtas = kHalf / 16;
constexpr int kRelayStride = nemo::DraftHead::relay_stride;

static_assert(kIn == 3072 && kVocab == 262144 && kQuarter == 65536 && kHalfCtas == 8192);

struct RowBackup {
    uint64_t q[kOctetsPerRow];
    uint16_t d[kBlocksPerRow];
};

__global__ void gen_q8_quarter(QBlock* out, unsigned seed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = kQuarter * kBlocksPerRow;
    if (idx >= total) return;
    unsigned x = seed ^ (unsigned(idx) * 0x9e3779b9u);
    auto next = [&] {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return x;
    };
    const int s = int(next() % 1025u) - 512;
    QBlock b;
    b.d = __float2half(float(s) / 16384.f);
#pragma unroll
    for (int j = 0; j < 32; ++j) b.q[j] = static_cast<signed char>(int(next() >> 24) - 128);
    out[idx] = b;
}

__global__ void save_repacked_row(const void* w, int local_row, RowBackup* bak) {
    const int i = threadIdx.x;
    const int p = local_row >> 1;
    const int odd = local_row & 1;
    const auto* q = static_cast<const nemo::plane_detail::Pair*>(w);
    const auto* d = nemo::plane_detail::scale_tail(q, kQuarter, kOctetsPerRow);
    if (i < kOctetsPerRow) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(q + p * kOctetsPerRow + i);
        uint64_t v = 0;
        __builtin_memcpy(&v, bytes + (odd ? 8 : 0), sizeof(v));
        bak->q[i] = v;
    }
    if (i < kBlocksPerRow) {
        const uint32_t s = d[p * kBlocksPerRow + i];
        bak->d[i] = uint16_t(odd ? (s >> 16) : (s & 0xffffu));
    }
}

__global__ void restore_repacked_row(void* w, int local_row, const RowBackup* bak) {
    const int i = threadIdx.x;
    const int p = local_row >> 1;
    const int odd = local_row & 1;
    auto* q = static_cast<nemo::plane_detail::Pair*>(w);
    auto* d = const_cast<uint32_t*>(nemo::plane_detail::scale_tail(q, kQuarter, kOctetsPerRow));
    if (i < kOctetsPerRow) {
        auto* bytes = reinterpret_cast<unsigned char*>(q + p * kOctetsPerRow + i);
        const uint64_t v = bak->q[i];
        __builtin_memcpy(bytes + (odd ? 8 : 0), &v, sizeof(v));
    }
    if (i < kBlocksPerRow) {
        uint32_t s = d[p * kBlocksPerRow + i];
        const uint32_t mask = odd ? 0x0000ffffu : 0xffff0000u;
        s = (s & mask) | (uint32_t(bak->d[i]) << (odd ? 16 : 0));
        d[p * kBlocksPerRow + i] = s;
    }
}

// Force a single repacked row to compute exact logit = __half2float(scale_bits) * x[0].
__global__ void patch_repacked_row(void* w, int local_row, uint16_t scale_bits) {
    const int i = threadIdx.x;
    const int p = local_row >> 1;
    const int odd = local_row & 1;
    auto* q = static_cast<nemo::plane_detail::Pair*>(w);
    auto* d = const_cast<uint32_t*>(nemo::plane_detail::scale_tail(q, kQuarter, kOctetsPerRow));
    if (i < kOctetsPerRow) {
        auto* bytes = reinterpret_cast<unsigned char*>(q + p * kOctetsPerRow + i);
        const uint64_t v = (i == 0) ? 1ull : 0ull; // byte 0 = 1, bytes 1..7 = 0
        __builtin_memcpy(bytes + (odd ? 8 : 0), &v, sizeof(v));
    }
    if (i < kBlocksPerRow) {
        uint32_t s = d[p * kBlocksPerRow + i];
        const uint32_t mask = odd ? 0x0000ffffu : 0xffff0000u;
        const uint16_t val = (i == 0) ? scale_bits : uint16_t(0);
        s = (s & mask) | (uint32_t(val) << (odd ? 16 : 0));
        d[p * kBlocksPerRow + i] = s;
    }
}

// Simulates an active MTP producer on GPU 0 before DraftHead::project.
__global__ void produce_hidden(float4* __restrict__ dst, const float4* __restrict__ src,
                               unsigned* __restrict__ sink, int count, int loops) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned u = unsigned(i) * 0x9e3779b9u + 1u;
    for (int k = 0; k < loops; ++k) u = u * 1664525u + 1013904223u;
    if (u == 0xdeadbeefu) *sink = u;
    dst[i] = src[i];
}

uint16_t half_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

bool bits_equal(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

Best cpu_better(Best a, Best b) {
    return (a.score > b.score || (a.score == b.score && a.id < b.id)) ? a : b;
}

void cpu_push(Best& first, Best& second, Best c) {
    if (c.score > first.score || (c.score == first.score && c.id < first.id)) {
        second = first;
        first = c;
    } else if (c.score > second.score || (c.score == second.score && c.id < second.id)) {
        second = c;
    }
}

// Exact baseline 4-quarter CPU oracle over pre-reduced CTA outputs.
int cpu_oracle_ctas(const std::vector<Best>& h0_pair, const std::vector<Best>& h1_pair,
                    bool pair, float& gap, bool& invalid) {
    invalid = false;
    Best qbest[4][2];
    for (int q = 0; q < 4; ++q) {
        const auto& src = (q < 2) ? h0_pair : h1_pair;
        const int c0 = (q & 1) * (kHalfCtas / 2);
        const int c1 = c0 + (kHalfCtas / 2);
        Best f{-__builtin_inff(), kVocab}, s{-__builtin_inff(), kVocab};
        for (int c = c0; c < c1; ++c) {
            Best a = src[2 * c];
            Best b = src[2 * c + 1];
            if (a.id >= 0 && a.id < kHalf) a.id -= (q & 1) * kQuarter;
            if (b.id >= 0 && b.id < kHalf) b.id -= (q & 1) * kQuarter;
            if (pair) {
                cpu_push(f, s, a);
                cpu_push(f, s, b);
            } else {
                f = cpu_better(f, a);
            }
        }
        qbest[q][0] = f;
        qbest[q][1] = s;
    }
    int winner = 0;
    for (int i = 0; i < 4; ++i) {
        if (qbest[i][0].id < 0 || qbest[i][0].id >= kQuarter) { invalid = true; return -1; }
        if (qbest[i][0].score > qbest[winner][0].score) winner = i;
    }
    if (pair) {
        int k = 2 * winner + 1;
        auto at = [&](int idx) -> Best { return qbest[idx / 2][idx & 1]; };
        for (int j = 0; j < 4; ++j) {
            if (j != winner && (at(2 * j).score > at(k).score || (at(2 * j).score == at(k).score && 2 * j < k)))
                k = 2 * j;
        }
        gap = at(2 * winner).score - at(k).score;
    }
    return winner * kQuarter + qbest[winner][0].id;
}

void check_finish_edges() {
    HIP_OK(hipSetDevice(0));
    void *d_in0 = nullptr, *d_in1 = nullptr;
    Best* host_out = nullptr;
    auto cleanup = [&] {
        if (d_in0) (void)hipFree(d_in0);
        if (d_in1) (void)hipFree(d_in1);
        if (host_out) (void)hipHostFree(host_out);
    };
    int cases = 0;
    try {
        HIP_OK(hipMalloc(&d_in0, kHalfCtas * sizeof(nemo::draft_relay::U4)));
        HIP_OK(hipMalloc(&d_in1, kHalfCtas * sizeof(nemo::draft_relay::U4)));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host_out), 2 * kRelayStride * sizeof(Best),
                             hipHostMallocPortable | hipHostMallocCoherent | hipHostMallocMapped));
        std::vector<Best> c0(2 * kHalfCtas), c1(2 * kHalfCtas);
        std::vector<Best> s0(kHalfCtas), s1(kHalfCtas);
        auto fill_default = [&](float base) {
            for (int c = 0; c < kHalfCtas; ++c) {
                c0[2 * c] = {base, c * 16};
                c0[2 * c + 1] = {base, c * 16 + 1};
                c1[2 * c] = {base, c * 16};
                c1[2 * c + 1] = {base, c * 16 + 1};
            }
        };
        auto run_case = [&](const char* label) {
            ++cases;
            for (int c = 0; c < kHalfCtas; ++c) {
                s0[c] = c0[2 * c];
                s1[c] = c1[2 * c];
            }
            for (bool pair : {false, true}) {
                float ref_gap = 123.f;
                bool ref_invalid = false;
                const int ref_id = cpu_oracle_ctas(c0, c1, pair, ref_gap, ref_invalid);
                if (pair) {
                    HIP_OK(hipMemcpy(d_in0, c0.data(), kHalfCtas * sizeof(nemo::draft_relay::U4), hipMemcpyHostToDevice));
                    HIP_OK(hipMemcpy(d_in1, c1.data(), kHalfCtas * sizeof(nemo::draft_relay::U4), hipMemcpyHostToDevice));
                } else {
                    HIP_OK(hipMemcpy(d_in0, s0.data(), kHalfCtas * sizeof(nemo::draft_relay::U2), hipMemcpyHostToDevice));
                    HIP_OK(hipMemcpy(d_in1, s1.data(), kHalfCtas * sizeof(nemo::draft_relay::U2), hipMemcpyHostToDevice));
                }
                host_out[0].id = -1;
                host_out[1].id = -1;
                host_out[kRelayStride].id = -1;
                host_out[kRelayStride + 1].id = -1;
                if (pair) {
                    nemo::draft_relay::finish_cta<kHalfCtas, true><<<1, 256>>>(d_in0, host_out);
                    nemo::draft_relay::finish_cta<kHalfCtas, true><<<1, 256>>>(d_in1, host_out + kRelayStride);
                } else {
                    nemo::draft_relay::finish_cta<kHalfCtas, false><<<1, 256>>>(d_in0, host_out);
                    nemo::draft_relay::finish_cta<kHalfCtas, false><<<1, 256>>>(d_in1, host_out + kRelayStride);
                }
                HIP_OK(hipGetLastError());
                HIP_OK(hipDeviceSynchronize());
                float got_gap = 123.f;
                bool got_invalid = false;
                int got_id = -1;
                try {
                    got_id = nemo::draft_relay::combine(host_out, host_out + kRelayStride, pair, got_gap);
                } catch (const std::runtime_error& e) {
                    if (std::string(e.what()) != "invalid draft scores") throw;
                    got_invalid = true;
                }
                if (got_invalid != ref_invalid || (!ref_invalid && (got_id != ref_id || !bits_equal(got_gap, ref_gap)))) {
                    std::fprintf(stderr, "finish_cta mismatch [%s] pair=%d ref=(%d,%a,inv=%d) got=(%d,%a,inv=%d)\n",
                                 label, int(pair), ref_id, ref_gap, int(ref_invalid), got_id, got_gap, int(got_invalid));
                    throw std::runtime_error("finish_cta edge mismatch");
                }
            }
        };

        // Signed-zero tie combinations (exact sign of zero in gap).
        constexpr float nz = -0.0f, pz = +0.0f;
        fill_default(-1.f); c0[0] = {nz, 0}; c0[1] = {pz, 1}; c0[2 * 4096] = {nz, 65536};
        run_case("negzero_q0_poszero_runner");
        fill_default(-1.f); c0[0] = {nz, 0}; c0[1] = {nz, 1}; c0[2 * 4096] = {pz, 65536};
        run_case("negzero_q0_negzero_runner");
        fill_default(-1.f); c0[0] = {nz, 0}; c0[2 * 4096] = {pz, 65536}; c1[0] = {nz, 0};
        run_case("negzero_q0_poszero_q1");
        fill_default(-1.f); c0[2 * 4096] = {nz, 65536}; c0[2 * 4096 + 1] = {pz, 65537}; c1[0] = {nz, 0};
        run_case("negzero_q1_poszero_runner");
        fill_default(-1.f); c1[0] = {nz, 0}; c1[1] = {pz, 1}; c1[2 * 4096] = {nz, 65536};
        run_case("negzero_q2_poszero_runner");
        fill_default(-1.f); c1[2 * 4096] = {nz, 65536}; c1[2 * 4096 + 1] = {pz, 65537};
        run_case("negzero_q3_poszero_runner");

        // Extreme finite values and subnormals.
        const float fmax = std::numeric_limits<float>::max();
        const float den = std::numeric_limits<float>::denorm_min();
        fill_default(-fmax); run_case("all_neg_flt_max");
        fill_default(fmax); run_case("all_pos_flt_max");
        fill_default(-fmax); c1[2 * (kHalfCtas - 1)] = {fmax, kHalf - 1}; run_case("gap_overflow_inf");
        fill_default(-den); c0[2 * 4095] = {den, 65535}; c1[2 * 4096] = {den, 65536}; run_case("subnormal_ties");

        // Wave/lane corners where both top-1 and top-2 come from a single CTA.
        for (int pos : {63, 64, 128, 192, kHalfCtas - 1}) {
            fill_default(-10.f);
            c0[2 * pos] = {9.f, pos * 16 + 15};
            c0[2 * pos + 1] = {8.25f, pos * 16 + 7};
            run_case("single_cta_top2_h0");
            fill_default(-10.f);
            c1[2 * pos] = {9.f, pos * 16 + 15};
            c1[2 * pos + 1] = {8.25f, pos * 16 + 7};
            run_case("single_cta_top2_h1");
        }

        // Cross-half runner-up tie breaking.
        fill_default(-10.f); c1[2 * 5000] = {10.f, 80000}; c1[2 * 5000 + 1] = {4.f, 80001}; c0[2 * 10] = {4.f, 160};
        run_case("runner_tie_winner_h1");
        fill_default(-10.f); c0[2 * 10] = {10.f, 160}; c0[2 * 10 + 1] = {4.f, 161}; c1[2 * 5000] = {4.f, 80000};
        run_case("runner_tie_winner_h0");

        // Random finite sweeps.
        std::mt19937 rng(1301);
        for (int t = 0; t < 4; ++t) {
            for (int c = 0; c < kHalfCtas; ++c) {
                float a = float(int(rng() % 65536) - 32768) / 256.f;
                float b = float(int(rng() % 65536) - 32768) / 256.f;
                if (b > a) std::swap(a, b);
                c0[2 * c] = {a, c * 16 + 2};
                c0[2 * c + 1] = {b, c * 16 + 11};
                a = float(int(rng() % 65536) - 32768) / 256.f;
                b = float(int(rng() % 65536) - 32768) / 256.f;
                if (b > a) std::swap(a, b);
                c1[2 * c] = {a, c * 16 + 3};
                c1[2 * c + 1] = {b, c * 16 + 14};
            }
            run_case("random_ctas");
        }

        // Non-finite propagation at boundaries (single, double-in-CTA, both halves).
        for (int pos : {0, 1, 4095, 4096, kHalfCtas - 1}) {
            fill_default(1.f); c0[2 * pos] = {__builtin_inff(), -1}; run_case("nonfinite_h0");
            fill_default(1.f); c1[2 * pos] = {__builtin_inff(), -1}; run_case("nonfinite_h1");
        }
        fill_default(1.f); c0[2 * 4095] = {__builtin_inff(), -1}; c0[2 * 4095 + 1] = {__builtin_inff(), -1};
        run_case("nonfinite_double_cta");
        fill_default(1.f); c0[0] = {__builtin_inff(), -1}; c1[2 * (kHalfCtas - 1)] = {__builtin_inff(), -1};
        run_case("nonfinite_both");
        cleanup();
    } catch (...) {
        cleanup();
        throw;
    }
    std::printf("finish_cta: %d edge/tie/signed-zero/extreme/wave/invalid cases bitwise exact\n", cases);
}

struct FullHarness {
    int dev[2]{0, 0};
    hipStream_t src_stream{};
    hipStream_t s[2]{};
    hipEvent_t relay_ready{};
    void* w[4]{};            // Q0,Q1 on dev[0]; Q2,Q3 on dev[1]
    float* scores[4]{};      // Q0,Q1 on dev[0]; Q2,Q3 on dev[1]
    Best* picks[4]{};        // baseline picks
    float* input[2]{};       // per-GPU input
    float* hidden_src = nullptr; // on dev[0]
    float* hidden_dev = nullptr; // on dev[0]
    unsigned* sink = nullptr;    // on dev[0]
    RowBackup* bak[2]{};         // per-GPU single-row backup
    float* old_pinned = nullptr;
    Best* old_best = nullptr;
    float* relay_in = nullptr;
    Best* relay_best = nullptr;

    void cleanup() noexcept {
        (void)hipSetDevice(dev[0]);
        if (src_stream) { (void)hipStreamDestroy(src_stream); src_stream = {}; }
        if (relay_ready) { (void)hipEventDestroy(relay_ready); relay_ready = {}; }
        if (hidden_src) { (void)hipFree(hidden_src); hidden_src = nullptr; }
        if (hidden_dev) { (void)hipFree(hidden_dev); hidden_dev = nullptr; }
        if (sink) { (void)hipFree(sink); sink = nullptr; }
        for (int g = 0; g < 2; ++g) {
            (void)hipSetDevice(dev[g]);
            if (s[g]) { (void)hipStreamDestroy(s[g]); s[g] = {}; }
            if (input[g]) { (void)hipFree(input[g]); input[g] = nullptr; }
            if (bak[g]) { (void)hipFree(bak[g]); bak[g] = nullptr; }
            for (int k = 0; k < 2; ++k) {
                const int q = 2 * g + k;
                if (w[q]) { (void)hipFree(w[q]); w[q] = nullptr; }
                if (scores[q]) { (void)hipFree(scores[q]); scores[q] = nullptr; }
                if (picks[q]) { (void)hipFree(picks[q]); picks[q] = nullptr; }
            }
        }
        if (old_pinned) { (void)hipHostFree(old_pinned); old_pinned = nullptr; old_best = nullptr; }
        if (relay_in) { (void)hipHostFree(relay_in); relay_in = nullptr; relay_best = nullptr; }
    }

    FullHarness(int d0, int d1) : dev{d0, d1} {
        constexpr size_t qbytes = size_t(kQuarter) * kBlocksPerRow * sizeof(QBlock);
        constexpr size_t pick_bytes = (kQuarter / 256 + 2) * sizeof(Best);
        try {
            HIP_OK(hipSetDevice(dev[0]));
            HIP_OK(hipStreamCreateWithFlags(&src_stream, hipStreamNonBlocking));
            HIP_OK(hipEventCreateWithFlags(&relay_ready, hipEventDisableTiming));
            HIP_OK(hipMalloc(&hidden_src, kIn * sizeof(float)));
            HIP_OK(hipMalloc(&hidden_dev, kIn * sizeof(float)));
            HIP_OK(hipMalloc(&sink, sizeof(unsigned)));
            HIP_OK(hipMemset(sink, 0, sizeof(unsigned)));
            for (int g = 0; g < 2; ++g) {
                HIP_OK(hipSetDevice(dev[g]));
                HIP_OK(hipStreamCreateWithFlags(&s[g], hipStreamNonBlocking));
                HIP_OK(hipMalloc(&input[g], kIn * sizeof(float)));
                HIP_OK(hipMalloc(&bak[g], sizeof(RowBackup)));
                for (int k = 0; k < 2; ++k) {
                    const int q = 2 * g + k;
                    HIP_OK(hipMalloc(&w[q], qbytes));
                    HIP_OK(hipMalloc(&scores[q], kQuarter * sizeof(float)));
                    HIP_OK(hipMalloc(&picks[q], pick_bytes));
                    const int blocks = (kQuarter * kBlocksPerRow + 255) / 256;
                    gen_q8_quarter<<<blocks, 256>>>(static_cast<QBlock*>(w[q]), 906u + unsigned(q) * 7919u);
                    HIP_OK(hipGetLastError());
                    nemo::repack_plane(w[q], qbytes, kIn, kQuarter);
                }
                HIP_OK(hipDeviceSynchronize());
            }
            HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&old_pinned), kIn * sizeof(float) + 8 * sizeof(Best),
                                 hipHostMallocPortable));
            old_best = reinterpret_cast<Best*>(old_pinned + kIn);
            HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&relay_in),
                                 kIn * sizeof(float) + 2 * kRelayStride * sizeof(Best),
                                 hipHostMallocPortable | hipHostMallocCoherent | hipHostMallocMapped));
            relay_best = reinterpret_cast<Best*>(relay_in + kIn);
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~FullHarness() { cleanup(); }

    // Exact baseline DraftHead::project(restart=true).
    int run_old(const float* hidden, hipStream_t source, bool pair, float& gap) {
        HIP_OK(hipSetDevice(dev[0]));
        HIP_OK(hipMemcpyAsync(old_pinned, hidden, kIn * sizeof(float), hipMemcpyDeviceToHost, source));
        HIP_OK(hipStreamSynchronize(source));
        constexpr int order[4] = {0, 3, 1, 2};
        for (int i : order) {
            const int g = i < 2 ? 0 : 1;
            const bool moved = (i == 1 || i == 2);
            HIP_OK(hipSetDevice(dev[g]));
            if (!moved) HIP_OK(hipMemcpyAsync(input[g], old_pinned, kIn * sizeof(float), hipMemcpyHostToDevice, s[g]));
            nemo::q8_plane(w[i], input[g], scores[i], kIn, kQuarter, s[g]);
        }
        for (int i : order) {
            const int g = i < 2 ? 0 : 1;
            HIP_OK(hipSetDevice(dev[g]));
            nemo::top_detail::reduce<<<kQuarter / 1024, 256, 0, s[g]>>>(scores[i], picks[i]);
            auto* result = picks[i] + kQuarter / 256;
            if (pair) nemo::top_detail::finish_pair<kQuarter><<<1, 64, 0, s[g]>>>(scores[i], picks[i], result);
            else nemo::top_detail::finish<kQuarter><<<1, 64, 0, s[g]>>>(picks[i], result);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(old_best + 2 * i, result, (pair ? 2 : 1) * sizeof(Best),
                                  hipMemcpyDeviceToHost, s[g]));
        }
        for (int g = 0; g < 2; ++g) {
            HIP_OK(hipSetDevice(dev[g]));
            HIP_OK(hipStreamSynchronize(s[g]));
        }
        int winner = 0;
        for (int i = 0; i < 4; ++i) {
            if (old_best[2 * i].id < 0 || old_best[2 * i].id >= kQuarter)
                throw std::runtime_error("invalid draft scores");
            if (old_best[2 * i].score > old_best[2 * winner].score) winner = i;
        }
        if (pair) {
            int k = 2 * winner + 1;
            for (int j = 0; j < 4; ++j)
                if (j != winner && (old_best[2 * j].score > old_best[k].score ||
                    (old_best[2 * j].score == old_best[k].score && 2 * j < k)))
                    k = 2 * j;
            gap = old_best[2 * winner].score - old_best[k].score;
        }
        return winner * kQuarter + old_best[2 * winner].id;
    }

    // Exact new DraftHead::project_relay(restart=true).
    int run_new(const float* hidden, hipStream_t source, bool pair, float& gap) {
        HIP_OK(hipSetDevice(dev[0]));
        relay_best[0].id = -1;
        relay_best[1].id = -1;
        relay_best[kRelayStride].id = -1;
        relay_best[kRelayStride + 1].id = -1;
        nemo::move_rows(relay_in, hidden, kIn, hipMemcpyDeviceToHost, source);
        HIP_OK(hipEventRecord(relay_ready, source));
        HIP_OK(hipSetDevice(dev[1]));
        HIP_OK(hipStreamWaitEvent(s[1], relay_ready, 0));
        nemo::move_rows(input[1], relay_in, kIn, hipMemcpyHostToDevice, s[1]);
        nemo::draft_relay::launch_half(w[2], w[3], input[1], scores[3],
                                       relay_best + kRelayStride, pair, s[1]);
        HIP_OK(hipSetDevice(dev[0]));
        nemo::draft_relay::launch_half(w[0], w[1], hidden, scores[0],
                                       relay_best, pair, source);
        HIP_OK(hipStreamSynchronize(source));
        HIP_OK(hipSetDevice(dev[1]));
        HIP_OK(hipStreamSynchronize(s[1]));
        return nemo::draft_relay::combine(relay_best, relay_best + kRelayStride, pair, gap);
    }

    struct ScopedPatch {
        FullHarness& h;
        int q, g, local;
        RowBackup saved{};
        ScopedPatch(FullHarness& h_, int global_row, uint16_t scale_bits)
            : h(h_), q(global_row / kQuarter), g(q < 2 ? 0 : 1), local(global_row % kQuarter) {
            HIP_OK(hipSetDevice(h.dev[g]));
            save_repacked_row<<<1, kOctetsPerRow>>>(h.w[q], local, h.bak[g]);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpy(&saved, h.bak[g], sizeof(saved), hipMemcpyDeviceToHost));
            patch_repacked_row<<<1, kOctetsPerRow>>>(h.w[q], local, scale_bits);
            HIP_OK(hipGetLastError());
            HIP_OK(hipDeviceSynchronize());
        }
        ~ScopedPatch() {
            (void)hipSetDevice(h.dev[g]);
            (void)hipMemcpy(h.bak[g], &saved, sizeof(saved), hipMemcpyHostToDevice);
            restore_repacked_row<<<1, kOctetsPerRow>>>(h.w[q], local, h.bak[g]);
            (void)hipDeviceSynchronize();
        }
    };

    void upload_hidden(const std::vector<float>& x, int producer_loops = 0) {
        HIP_OK(hipSetDevice(dev[0]));
        HIP_OK(hipMemcpy(hidden_src, x.data(), kIn * sizeof(float), hipMemcpyHostToDevice));
        if (producer_loops > 0) {
            // Poison device input and coherent relay buffer with NaN bytes before
            // the asynchronous producer so missed stream/event sync fails loudly.
            HIP_OK(hipMemset(hidden_dev, 0xff, kIn * sizeof(float)));
            std::memset(relay_in, 0xff, kIn * sizeof(float));
            HIP_OK(hipDeviceSynchronize());
            produce_hidden<<<3, 256, 0, src_stream>>>(
                reinterpret_cast<float4*>(hidden_dev), reinterpret_cast<const float4*>(hidden_src),
                sink, kIn / 4, producer_loops);
            HIP_OK(hipGetLastError());
        } else {
            HIP_OK(hipMemcpy(hidden_dev, hidden_src, kIn * sizeof(float), hipMemcpyDeviceToDevice));
        }
    }

    void compare(const char* label, const std::vector<float>& x, int producer_loops = 0,
                 int expect_id = -1, bool expect_invalid = false) {
        for (bool pair : {false, true}) {
            float g_old = 77.f, g_new = 77.f;
            bool inv_old = false, inv_new = false;
            int id_old = -1, id_new = -1;
            upload_hidden(x, producer_loops);
            try { id_old = run_old(hidden_dev, src_stream, pair, g_old); }
            catch (const std::runtime_error& e) {
                if (std::string(e.what()) != "invalid draft scores") throw;
                inv_old = true;
            }
            upload_hidden(x, producer_loops);
            try { id_new = run_new(hidden_dev, src_stream, pair, g_new); }
            catch (const std::runtime_error& e) {
                if (std::string(e.what()) != "invalid draft scores") throw;
                inv_new = true;
            }
            if (inv_old != inv_new || inv_old != expect_invalid) {
                std::fprintf(stderr, "invalid mismatch [%s] pair=%d expect=%d old=%d new=%d\n",
                             label, int(pair), int(expect_invalid), int(inv_old), int(inv_new));
                throw std::runtime_error("draft relay invalid handling mismatch");
            }
            if (!expect_invalid) {
                if (id_old != id_new || !bits_equal(g_old, g_new) || (expect_id >= 0 && id_new != expect_id)) {
                    std::fprintf(stderr, "mismatch [%s] pair=%d old=(%d,%a) new=(%d,%a) expect=%d\n",
                                 label, int(pair), id_old, g_old, id_new, g_new, expect_id);
                    throw std::runtime_error("draft relay bitwise mismatch");
                }
            }
        }
    }
};

void run_probe_and_bench(int rounds, int reps) {
    int ndev = 0;
    HIP_OK(hipGetDeviceCount(&ndev));
    if (ndev < 1) throw std::runtime_error("no GPU visible");
    const int d0 = 0;
    const int d1 = ndev >= 4 ? 3 : (ndev >= 2 ? 1 : 0);
    FullHarness h(d0, d1);

    std::mt19937 rng(1309);
    auto make_x = [&] {
        std::vector<float> x(kIn);
        for (float& v : x) v = float(int(rng() >> 8) - 8388608) / 8388608.f;
        x[0] = 1.f;
        return x;
    };

    // 1. Unmodified random Q8_0 across back-to-back changing inputs (both idle & queued producer).
    for (int i = 0; i < 8; ++i) h.compare("random_q8", make_x(), (i & 1) ? 4096 : 0);
    // 2. All-zero input: 262144-way tie -> must select ID 0 with gap +0.0f.
    h.compare("all_zero", std::vector<float>(kIn, 0.f), 0, 0);

    // 3. Surgical exact ties across wave, CTA, quarter, and cross-GPU boundaries.
    const std::vector<float> base_x = make_x();
    const uint16_t hi128 = half_bits(128.f);
    const std::pair<int, int> tie_pairs[] = {
        {0, 3}, {65536, 65539}, {131072, 131075}, {262140, 262143},
        {16, 31}, {196608, 196623}, {65535, 65536}, {196607, 196608},
        {131071, 131072}, {0, 262143}
    };
    for (auto [a, b] : tie_pairs) {
        FullHarness::ScopedPatch pa(h, a, hi128), pb(h, b, hi128);
        h.compare("tie_q8", base_x, 0, a);
    }

    // 4. Exact top-2 runner-up placement & 90K cutoff (1.5f) sensitivity.
    const uint16_t runners[] = {half_bits(126.5625f), half_bits(126.5f), half_bits(126.4375f)};
    const std::pair<int, int> pair_locs[] = {
        {4, 7}, {7, 4}, {131076, 131079}, {131079, 131076},
        {65535, 65536}, {65536, 65535}, {196607, 196608}, {196608, 196607},
        {100, 200000}, {200000, 100}
    };
    for (uint16_t rbits : runners) {
        for (auto [first_row, second_row] : pair_locs) {
            FullHarness::ScopedPatch p1(h, first_row, hi128), p2(h, second_row, rbits);
            h.compare("pair_q8", base_x, (first_row == 100 || second_row == 100) ? 2048 : 0, first_row);
        }
    }
    // Tied runner-ups across GPUs (winner in GPU 3, tied runner-ups in GPU 0 and GPU 3).
    {
        FullHarness::ScopedPatch p1(h, 200000, hi128), p2(h, 100, runners[1]), p3(h, 200001, runners[1]);
        h.compare("pair_tied_runner_q8", base_x, 2048, 200000);
    }

    // 5. Invalid (NaN, +inf, -inf) at all 8 quarter boundaries + same-wave pairs.
    for (int row : {0, 65535, 65536, 131071, 131072, 196607, 196608, 262143}) {
        for (uint16_t bad : {uint16_t(0x7e00u), uint16_t(0x7c00u), uint16_t(0xfc00u)}) {
            FullHarness::ScopedPatch p(h, row, bad);
            h.compare("nonfinite_q8", base_x, 0, -1, true);
        }
    }
    const std::pair<int, int> bad_pairs[] = {{0, 1}, {262142, 262143}};
    for (auto [r0, r1] : bad_pairs) {
        FullHarness::ScopedPatch p0(h, r0, uint16_t(0x7e00u)), p1(h, r1, uint16_t(0xfc00u));
        h.compare("nonfinite_pair_q8", base_x, 0, -1, true);
    }
    std::printf("full_q8 (gpus=%d,%d): random + zero + 10 ties + 31 pair/cutoff + 26x2 nonfinite bitwise exact\n",
                d0, d1);

    // 6. Alternating ABBA timing: idle stream and active GPU-0 producer stream.
    using Clock = std::chrono::steady_clock;
    struct ArmResult { double us; int id; float gap; };
    h.upload_hidden(base_x, 0);
    auto bench_mode = [&](const char* name, bool pair, int prod_loops) {
        auto time_arm = [&](bool is_new) -> ArmResult {
            float gap = 0.f;
            int id = -1;
            const auto t0 = Clock::now();
            for (int r = 0; r < reps; ++r) {
                if (prod_loops > 0) {
                    HIP_OK(hipSetDevice(d0));
                    produce_hidden<<<3, 256, 0, h.src_stream>>>(
                        reinterpret_cast<float4*>(h.hidden_dev),
                        reinterpret_cast<const float4*>(h.hidden_src),
                        h.sink, kIn / 4, prod_loops);
                    HIP_OK(hipGetLastError());
                }
                id = is_new ? h.run_new(h.hidden_dev, h.src_stream, pair, gap)
                            : h.run_old(h.hidden_dev, h.src_stream, pair, gap);
            }
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / reps;
            return {us, id, gap};
        };
        // Warmup both arms.
        const ArmResult w0 = time_arm(false);
        const ArmResult w1 = time_arm(true);
        if (w0.id != w1.id || (pair && !bits_equal(w0.gap, w1.gap))) throw std::runtime_error("bench warmup mismatch");

        std::vector<double> old_us, new_us;
        old_us.reserve(rounds * 2);
        new_us.reserve(rounds * 2);
        for (int k = 0; k < rounds; ++k) {
            const bool seq[4] = {false, true, true, false}; // ABBA
            for (bool is_new : seq) {
                const ArmResult res = time_arm(is_new);
                if (res.id != w0.id || (pair && !bits_equal(res.gap, w0.gap)))
                    throw std::runtime_error("bench drift during timing");
                (is_new ? new_us : old_us).push_back(res.us);
            }
        }
        auto stats = [](std::vector<double> v) {
            double sum = 0;
            for (double x : v) sum += x;
            std::sort(v.begin(), v.end());
            const double med = 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
            return std::pair<double, double>{med, sum / double(v.size())};
        };
        auto [om, omean] = stats(old_us);
        auto [nm, nmean] = stats(new_us);
        const double diff = nm - om;
        const double pct = 100.0 * diff / om;
        std::printf("abba %-12s gpus=%d,%d old=%.1f us (mean %.1f) new=%.1f us (mean %.1f) delta=%+.1f us (%+.2f%%)\n",
                    name, d0, d1, om, omean, nm, nmean, diff, pct);
    };
    bench_mode("idle_top1", false, 0);
    bench_mode("idle_pair", true, 0);
    bench_mode("queued_top1", false, 8192);
    bench_mode("queued_pair", true, 8192);
}
} // namespace

int main(int argc, char** argv) try {
    int rounds = 8, reps = 16;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--rounds" && i + 1 < argc) rounds = std::stoi(argv[++i]);
        else if (std::string(argv[i]) == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
        else throw std::runtime_error("usage: nemo-relay [--rounds N] [--reps N]");
    }
    if (rounds < 1 || reps < 1) throw std::runtime_error("rounds and reps must be >= 1");
    check_finish_edges();
    run_probe_and_bench(rounds, reps);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "nemo-relay: %s\n", e.what());
    return 1;
}
