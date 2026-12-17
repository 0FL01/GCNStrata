// hipcc -std=c++17 -O3 --offload-arch=gfx906 -Iinclude -Ix55/src/nemo ties55.hip -o ties55
// Run in separate processes: env -u NEMO_SELECT55 ./ties55 and NEMO_SELECT55=1 ./ties55
#define main nemo_main
#include "main.hip"
#undef main
#include <cstdlib>

namespace ties55 {
using nemo::check;
using namespace nemo::dsa_detail;

struct Device {
    std::vector<void*> owned;
    ~Device() { for (auto p : owned) (void)hipFree(p); }
    template<class T> T* alloc(size_t count) {
        void* p = nullptr;
        HIP_OK(hipMalloc(&p, count * sizeof(T)));
        owned.push_back(p);
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        HIP_OK(hipMemcpy(p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
};

enum Pattern { zero, last_wins, interleaved, negative, random_full };
const char* const names[] = {"zero", "last-wins", "interleaved", "negative", "random"};

void probe(int n, Pattern pattern) {
    std::mt19937 rng(550906u + n);
    auto sample = [&] { return (int(rng() >> 16)-32768) / 16384.f; };
    std::vector<Element> index(n*idim);
    std::vector<float> iq(ih*idim), iw(ih);
    if (pattern == random_full) {
        for (auto& x : index) x = sample();
        for (auto& x : iq) x = sample();
        iw = {1.125f, -0.75f, 0.375f, -1.25f};
    } else {
        iq[0] = 1.f;
        iw[0] = pattern == negative ? -1.f : 1.f;
        for (int i = 0; i < n; ++i) {
            // Exactly top-1 strict winners at the end, leaving one early tie.
            if (pattern == last_wins) index[i*idim] = i >= n-(top-1) ? 2 : 1;
            if (pattern == interleaved) index[i*idim] = (i*13 + i/64) % 17;
            if (pattern == negative) index[i*idim] = 1 + (rng() % 5);
        }
    }
    Device dev;
    auto idx = reinterpret_cast<const float*>(dev.upload(index));
    unsigned* keys = dev.alloc<unsigned>((n+31)/32*32);
    int* selected = dev.alloc<int>(top);
    HIP_OK(hipMemset(selected, 0xff, top*sizeof(int)));
    HIP_OK(hipMemset(keys, 0xff, n*sizeof(unsigned)));
    nemo::DSA::select_rows(idx, dev.upload(iq), dev.upload(iw), keys,
        dev.alloc<unsigned>(256*256), dev.alloc<unsigned>(2), selected, n, 1, nullptr);
    HIP_OK(hipGetLastError());
    std::vector<unsigned> key(n);
    std::vector<int> got(top), ids(n);
    HIP_OK(hipMemcpy(key.data(), keys, n*sizeof(unsigned), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(got.data(), selected, top*sizeof(int), hipMemcpyDeviceToHost));
    if (std::find(key.begin(), key.end(), ~0u) != key.end())
        throw std::runtime_error("unwritten GPU score key");

    // GPU keys already encode increasing FP32 score. Stable ranking chooses
    // earliest ties; the device emits strict winners in position order first.
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return key[a] > key[b]; });
    const unsigned cut = key[ids[top-1]];
    const auto ties = std::find_if(ids.begin(), ids.end(), [&](int i) { return key[i] == cut; });
    if ((pattern == zero && (ties != ids.begin() || key[ids.back()] != cut)) ||
        (pattern == last_wins && (ties-ids.begin() != top-1 || key[ids[top]] != cut)))
        throw std::runtime_error("expected cutoff tie not generated");
    std::sort(ids.begin(), ties);
    for (int i = 0; i < top; ++i) if (got[i] != ids[i]) {
        std::fprintf(stderr, "slot=%d got=%d expected=%d expected_key=%08x cut=%08x\n",
                     i, got[i], ids[i], key[ids[i]], cut);
        throw std::runtime_error("stable ID mismatch");
    }
}
} // namespace ties55

int main() {
    const char* mode = std::getenv("NEMO_SELECT55") ? "present" : "absent";
    int cases = 0;
    for (int n : {2049, 2050, 2079, 2080, 2081, 2111, 2112, 2113, 2303, 2304, 2305,
                  4095, 4096, 4097, 8191, 8192, 8193, 12287, 12288, 12289,
                  16383, 16384, 16385, 24575, 24576, 24577, 32769}) {
        for (auto p : {ties55::zero, ties55::last_wins, ties55::interleaved,
                       ties55::negative, ties55::random_full}) {
            try {
                ties55::probe(n, p);
                ++cases;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FAIL NEMO_SELECT55=%s n=%d pattern=%s: %s\n",
                             mode, n, ties55::names[p], e.what());
                return 1;
            }
        }
    }
    std::printf("PASS NEMO_SELECT55=%s cases=%d\n", mode, cases);
    return 0;
}
