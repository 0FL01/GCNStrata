// nemo-w64                     synthetic Down bank with every v1 wave class, bases 120 and 121
// nemo-w64 MODEL.gguf [PREFIX] real Down bank (default blk.20., MTP is mtp.) plus Up+Down timing
//
// One GPU, about 2 GiB. Compares Down outputs of the raw and the H5W64 bank
// bitwise for n=1, the small batch and the grouped batch. The Up input is the
// same bank read with Up geometry on both arms: it only feeds the Down stage.
#include "../../src/nemo/graph.hpp"

namespace {
using nemo::check;
using namespace nemo::moe_detail;
using Byte = unsigned char;
namespace fmt = nemo::w64_format;

template<class T> auto device(size_t count = 1) {
    void* p;
    HIP_OK(hipMalloc(&p, count*sizeof(T)));
    return std::unique_ptr<T, decltype(&hipFree)>(static_cast<T*>(p), &hipFree);
}

// Mostly plain waves, every exception class, and three incompressible experts.
std::vector<Byte> synthetic(unsigned base) {
    std::vector<Byte> v(size_t(fmt::stride)*bank_blocks);
    std::mt19937_64 rng(base);
    for (size_t i = 0; i + 8 <= v.size(); i += 8) { const uint64_t r = rng(); std::memcpy(v.data()+i, &r, 8); }
    for (int w = 0; w < bank_blocks/64; ++w) {
        Byte* s = v.data() + size_t(fmt::stride)*64*w;
        const bool raw = w/fmt::waves % 200 == 7;
        const uint64_t low = rng(), pick = rng(), sign = rng();
        const int kind = raw ? 4 : pick % 100 < 80 ? 0 : 1 + int((pick >> 8) & 3);
        const int one = int((pick >> 16) & 63), two = int((pick >> 24) & 63);
        for (int i = 0; i < 64; ++i) {
            const unsigned b = (low >> i) & 1, odd = (sign >> i) & 1 ? base+2 : base-1;
            const unsigned r = unsigned(rng() >> 32);
            unsigned e = base + b;
            if (kind == 1 && (i == one || i == two)) e = odd;
            if (kind == 2 && (i < 3 || r % 8 == 0)) e = odd;
            if (kind == 3) e = i ? base - 12 + r % 16 : base - 12;
            if (kind == 4) e = i ? 90 + r % 45 : 0;
            s[fmt::stride*i] = Byte(e);
        }
    }
    return v;
}

void run(const void* up, const void* down, BatchScratch& b, const int* ids, int n, hipStream_t s, unsigned base) {
    // The dispatch of MoE::batch_route, and of MoE::route at n=1.
    if (n >= 64) mx_batch_pair(up, down, b, n, s, base);
    else project_pair(up, down, ids, b.z, b.packed, b.h, b.rows, n, s, base);
}

void compare_banks(const Byte* gguf, const std::string& key, unsigned base, bool timing) {
    const auto im = fmt::image(gguf, experts, base);
    std::puts(w64::describe(key, im, base).c_str());
    auto scratch = device<Byte>(nemo::scratch_words*sizeof(float));
    auto bank = device<Byte>(w64::payload_bytes + im.bytes.size());
    w64::install(gguf, im, base, bank.get(), scratch.get());

    auto raw = device<Byte>(size_t(17)*bank_blocks);
    for (int i = 0; i < bank_blocks; i += w64::chunk) {
        HIP_OK(hipMemcpy(scratch.get(), gguf + size_t(17)*i, size_t(17)*w64::chunk, hipMemcpyHostToDevice));
        split_mx<<<w64::chunk/256, 256>>>(scratch.get(), reinterpret_cast<Words*>(raw.get())+i,
                                         raw.get() + size_t(16)*bank_blocks + i);
        HIP_OK(hipGetLastError());
        HIP_OK(hipDeviceSynchronize());
    }

    auto* b = reinterpret_cast<BatchScratch*>(scratch.get());
    constexpr int sets = 64;
    std::mt19937 rng(906);
    std::vector<int> ids(sets*batch_capacity*picks), order(experts);
    std::iota(order.begin(), order.end(), 0);
    for (size_t t = 0; t < ids.size(); t += picks) {
        for (int k = 0; k < picks; ++k) std::swap(order[k], order[k + rng() % (experts-k)]);
        std::copy_n(order.begin(), picks, ids.begin()+t);
    }
    std::vector<float> z(batch_capacity*latent), want(batch_capacity*picks*latent), got(want.size());
    for (auto& v : z) v = (int(rng() >> 8) - 8388608)/3700001.f;
    std::fill_n(z.begin(), 32, 0.f); // one zero activation block
    auto all = device<int>(ids.size());
    HIP_OK(hipMemcpy(all.get(), ids.data(), ids.size()*sizeof(int), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(b->ids, ids.data(), sizeof(b->ids), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(b->z, z.data(), sizeof(b->z), hipMemcpyHostToDevice));

    for (int n : {1, 2, 3, 7, 16, 63, 64, 65, 128, 256}) {
        const size_t count = size_t(n)*picks*latent;
        for (int arm = 0; arm < 2; ++arm) {
            HIP_OK(hipMemset(b->rows, 0xfe - arm, count*sizeof(float)));
            run(raw.get(), arm ? bank.get() : raw.get(), *b, b->ids, n, nullptr, arm ? base : 0);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpy((arm ? got : want).data(), b->rows, count*sizeof(float), hipMemcpyDeviceToHost));
        }
        for (size_t i = 0; i < count; ++i)
            if (!std::isfinite(want[i]) || std::memcmp(&want[i], &got[i], sizeof(float))) {
                std::fprintf(stderr, "n=%d row %zu raw=%a w64=%a\n", n, i, double(want[i]), double(got[i]));
                throw std::runtime_error("H5W64 projection mismatch");
            }
    }
    std::printf("%s base=%u: Down bitwise equal for n=1..256\n", key.c_str(), base);

    // Whole Up+Down pair; Up and both packs are identical, so the difference
    // is Down. Below 64 rows w64 also uses the shared-panel kernel, raw only
    // at n=1: compare exponent formats at n=1 and n>=64.
    if (timing) for (int n : {1, 8, 32, 128, 256}) {
        const int launches = n == 1 ? 2000 : 2000/n + 8;
        std::array<std::vector<double>,2> us;
        for (int round = 0; round < 12; ++round) for (int half = 0; half < 2; ++half) {
            const int arm = (round + half) & 1;
            HIP_OK(hipDeviceSynchronize());
            const auto begun = std::chrono::steady_clock::now();
            for (int i = 0; i < launches; ++i)
                run(raw.get(), arm ? bank.get() : raw.get(), *b, all.get() + (i%sets)*batch_capacity*picks,
                    n, nullptr, arm ? base : 0);
            HIP_OK(hipDeviceSynchronize());
            const double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-begun).count();
            if (round > 1) us[arm].push_back(t/launches);
        }
        for (auto& v : us) std::sort(v.begin(), v.end());
        const double a = us[0][us[0].size()/2], c = us[1][us[1].size()/2];
        std::printf("pair n=%d raw=%.3f w64=%.3f us median delta=%+.3f us (%+.2f%%) min %.3f/%.3f\n",
                    n, a, c, c-a, 100*(c/a-1), us[0][0], us[1][0]);
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 3) throw std::runtime_error("usage: nemo-w64 [MODEL.gguf [PREFIX]]");
    if (argc > 1) {
        nemo::Model model(argv[1]);
        const std::string prefix = argc > 2 ? argv[2] : "blk.20.", key = prefix + "ffn_down_exps.weight";
        if (model.bytes(key) != size_t(17)*bank_blocks) throw std::runtime_error("invalid Down bank");
        compare_banks(static_cast<const Byte*>(model.data(key)), key, w64::base_for(prefix), true);
    } else for (unsigned base : {120u, 121u}) {
        const auto v = synthetic(base);
        compare_banks(v.data(), "synthetic", base, false);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "nemo-w64: %s\n", e.what());
    return 1;
}
