// Lab-only B3 prefill probe. Included inside prefill.cpp's private namespace.
// The cache owns one physical layer's packed blobs for at most 16384 prompt rows.
// The existing tile/visit scheduler and all GEMMs, grouping and combine stay in place.
struct WeightStationaryProbe {
    static constexpr int initial_layer = 10;
    static constexpr int initial_extent = 8192;
    static constexpr int next_layer = 27;
    static constexpr int next_slots = 128;
    static constexpr size_t floor = size_t{2} << 30;

    struct Settings {
        bool on = false;
        int slots = 0;
        bool audit = false;
    };

    static const Settings& settings() {
        static const Settings s = [] {
            Settings cfg;
#if defined(STRATA_HIP_GFX906)
            if (const char* v = std::getenv("STRATA_P1_STATIONARY_SLOTS")) {
                char* end = nullptr;
                const long slots = std::strtol(v, &end, 10);
                if (end == v || *end != '\0' || slots < 0 || slots > 256) {
                    std::fprintf(stderr, "prefill P1: expected 0..256 stationary slots\n");
                    std::abort();
                }
                cfg = {true, static_cast<int>(slots), std::getenv("STRATA_P1_AUDIT") != nullptr};
            }
#endif
            return cfg;
        }();
        return s;
    }

    static void check(cudaError_t result) {
        if (result == cudaSuccess) return;
        std::fprintf(stderr, "prefill P1: %s\n", cudaGetErrorString(result));
        std::abort();
    }

    struct Timer {
        cudaEvent_t start = nullptr, end = nullptr;
        void begin(cudaStream_t s) {
            if (!start) {
                check(cudaEventCreate(&start));
                check(cudaEventCreate(&end));
            }
            check(cudaEventRecord(start, s));
        }
        void finish(cudaStream_t s) { check(cudaEventRecord(end, s)); }
        double ms() const {
            float value = 0;
            check(cudaEventElapsedTime(&value, start, end));
            return value;
        }
        ~Timer() {
            if (end) cudaEventDestroy(end);
            if (start) cudaEventDestroy(start);
        }
    };

    std::array<int, NE> index{};
    std::array<bool, 256> valid{};
    std::array<bool, 256> queued{};
    uint8_t* pool = nullptr;
    size_t stride = 0, bytes = 0, free = 0, total = 0;
    int next_slot = 0, request = 0, layer = initial_layer, active_slots = 0;
    int64_t last_end = -1;
    bool detail = false, check_rows = false;
    uint64_t h2d = 0, hits = 0, resident = 0, placement = 0;
    double stage_host_ms = 0;
    size_t ndma = 0, ngroup = 0;
    Timer full, combine;
    std::array<Timer, NE> dma;
    std::array<Timer, NE> gu, down;

    bool begin(int64_t pos, size_t blob, const int32_t* slots, int mode, int extent, std::string& err) {
        if (pos == 0) {
            ++request;
            index.fill(-1);
            valid.fill(false);
            next_slot = 0;
        } else if (pos != last_end) {
            err = "prefill P1: diagnostic requires an uninterrupted cold " + std::to_string(extent) + "-row window";
            return false;
        }
        last_end = -1;  // publish continuity only after both streams prove completion
        queued.fill(false);
        layer = mode >= 0 ? next_layer : initial_layer;
        active_slots = mode >= 0 ? ((mode & 1) ? next_slots : 0) : settings().slots;
        check_rows = mode >= 0 ? mode >= 2 : settings().audit && request == 1;
        detail = mode >= 0 ? check_rows : settings().audit && request <= 2;
        h2d = hits = resident = ndma = ngroup = 0;
        stage_host_ms = 0;
        placement = 14695981039346656037ull;
        for (int e = 0; e < NE; ++e) {
            resident += slots[e] >= 0;
            placement = (placement ^ uint32_t(slots[e])) * 1099511628211ull;
        }
        stride = (blob + 255) & ~size_t{255};
        // Same-process A/B holds the same allocation in both arms. Control never reads it.
        bytes = (mode >= 0 ? next_slots : active_slots) * stride;
        check(cudaMemGetInfo(&free, &total));
        if (!pool && bytes) {
            if (free < bytes + floor) {
                err = "prefill P1: stationary pool would leave less than 2 GiB free HBM (free=" +
                      std::to_string(free) + ", pool=" + std::to_string(bytes) + ")";
                return false;
            }
            if (cudaMalloc(&pool, bytes) != cudaSuccess) {
                err = "prefill P1: stationary pool allocation failed";
                return false;
            }
            check(cudaMemGetInfo(&free, &total));
        }
        if (free < floor) {
            err = "prefill P1: measured free HBM is below the 2 GiB floor (free=" +
                  std::to_string(free) + ", pool=" + std::to_string(bytes) + ")";
            return false;
        }
        return true;
    }

    int slot(int expert) {
        int& i = index[expert];
        if (i < 0 && next_slot < active_slots) i = next_slot++;
        return i;
    }

    uint8_t* data(int slot) const { return pool + static_cast<size_t>(slot) * stride; }

    void audit(const char* field, const void* src, size_t words, bool fp, int64_t pos, int64_t rows, cudaStream_t cs,
               bool host = false) {
        if (!check_rows) return;
        check(cudaStreamSynchronize(cs));
        const auto* p = static_cast<const uint8_t*>(src);
        std::vector<uint32_t> buf(1 << 18);
        uint64_t hash = 14695981039346656037ull;
        size_t nonfinite = 0, nonzero = 0;
        for (size_t i = 0; i < words; i += buf.size()) {
            const size_t count = std::min(buf.size(), words - i);
            if (host) std::memcpy(buf.data(), p + i * 4, count * 4);
            else check(cudaMemcpy(buf.data(), p + i * 4, count * 4, cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < count; ++j) {
                const uint32_t w = buf[j];
                hash = (hash ^ w) * 1099511628211ull;
                nonfinite += fp && (w & 0x7f800000u) == 0x7f800000u;
                nonzero += (w & 0x7fffffffu) != 0;
            }
        }
        std::fprintf(stderr, "P1_AUDIT layer=%d request=%d pos=%lld rows=%lld field=%s words=%zu hash=%016llx nonfinite=%zu nonzero=%zu\n",
                     layer, request, (long long)pos, (long long)rows, field, words, (unsigned long long)hash, nonfinite, nonzero);
    }

    void report(int device, int visit, int64_t pos, int64_t rows, size_t region_bytes) {
        double dma_ms = 0, gu_ms = 0, down_ms = 0;
        for (size_t i = 0; i < ndma; ++i) dma_ms += dma[i].ms();
        for (size_t i = 0; i < ngroup; ++i) {
            gu_ms += gu[i].ms();
            down_ms += down[i].ms();
        }
        std::fprintf(stderr, "P1_LAYER layer=%d device=%d visit=%d request=%d pos=%lld rows=%lld slots=%d detail=%d audit=%d "
                     "placement=%016llx resident=%llu h2d_bytes=%llu hits=%llu workspace_region_bytes=%zu "
                     "weight_pool_bytes=%zu hbm_used_bytes=%zu layer_ms=%.4f stage_host_ms=%.4f "
                     "dma_ms=%.4f gu_swiglu_ms=%.4f down_ms=%.4f combine_ms=%.4f\n",
                     layer, device, visit, request, (long long)pos, (long long)rows, active_slots, detail, check_rows,
                     (unsigned long long)placement, (unsigned long long)resident, (unsigned long long)h2d,
                     (unsigned long long)hits, region_bytes, bytes, total - free, full.ms(), stage_host_ms,
                     dma_ms, gu_ms, down_ms, combine.ms());
        // The caller joined the issuer and drained both streams. A successful record alone
        // proves ordering, not completion of the upload into the immutable slot.
        for (int i = 0; i < next_slot; ++i) valid[i] = valid[i] || queued[i];
        last_end = pos + rows;
    }

    ~WeightStationaryProbe() { if (pool) cudaFree(pool); }
};
