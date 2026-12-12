// Included only in the gfx906 Q4 Lite q8_gemv_bench target.
void gdn_split_t2(bool, int, const void*, const void*, float*, cudaStream_t);

namespace {
// No expansion: every group of 32 original blocks becomes one 1 KiB
// lane-major code tile and one 64 B scale tile in a separate plane.
void split_q80(const uint8_t* src, uint8_t* dst, int tiles) {
    auto* scales = dst + tiles * 1024;
    for (int p = 0; p < tiles; ++p) {
        for (int b = 0; b < 32; ++b) {
            const int h = b / 16, quartet = b % 16;
            const auto* block = src + (32 * p + b) * 34;
            std::memcpy(scales + 64 * p + 4 * quartet + 2 * h, block, 2);
            for (int q = 0; q < 4; ++q)
                std::memcpy(dst + 1024 * p + 64 * quartet + 16 * q + 8 * h, block + 2 + 8 * q, 8);
        }
    }
}

int gdn_abba(bool front, int iters, int rounds) {
    for (auto key : {"STRATA_Q4_Q8_POLICY", "STRATA_GDN_FRONT"}) {
        const char* e = std::getenv(key);
        if (!e || std::strcmp(e, "1")) { std::fprintf(stderr, "require %s=1\n", key); return 2; }
    }
    const char* wave = std::getenv("STRATA_MMVQ_WAVE");
    const char* lds = std::getenv("STRATA_MMVQ_WAVE_LDS");
    if ((wave && !std::strcmp(wave, "0")) || (lds && !std::strcmp(lds, "1")) || K::native_q8_0_packed_enabled()) {
        std::fprintf(stderr, "incompatible wave/LDS or packed Q8 override\n");
        return 2;
    }
    constexpr int copies = 8, modes = 4;
    const int k = front ? 2048 : 4096, m = front ? 12288 : 2048;
    const size_t bytes = size_t(k) * m / 32 * 34, stride = m * 2;
    const char* what = front ? "qkvz" : "out";
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    auto alloc = [](size_t n) {
        void* p = nullptr;
        ck(cudaMalloc(&p, n), "alloc");
        return static_cast<uint8_t*>(p);
    };
    auto* raw = alloc(bytes * copies);
    auto* packed = alloc(bytes * copies);
    auto* x = reinterpret_cast<float*>(alloc(k * 2 * sizeof(float)));
    auto* xq = alloc(K::native_q8_1_bytes(k, 2));
    const size_t result_bytes = stride * copies * sizeof(float);
    auto* y = reinterpret_cast<float*>(alloc(modes * result_bytes));
    ck(cudaMemset(y, 0xff, modes * result_bytes), "poison");
    std::mt19937 rng(17);
    std::vector<uint8_t> a(bytes), b(bytes);
    for (int i = 0; i < copies; ++i) {
        for (size_t j = 0; j < bytes; j += 34) {
            const uint16_t sign = rng() & 0x8000;
            const uint16_t scale = (0x1400 + rng() % 0x1800) | sign;
            std::memcpy(&a[j], &scale, 2);
            for (int q = 0; q < 32; q += 4) {
                const uint32_t v = rng();
                std::memcpy(&a[j + 2 + q], &v, 4);
            }
        }
        split_q80(a.data(), b.data(), k * m / 1024);
        ck(cudaMemcpy(raw + i * bytes, a.data(), bytes, cudaMemcpyHostToDevice), "raw");
        ck(cudaMemcpy(packed + i * bytes, b.data(), bytes, cudaMemcpyHostToDevice), "split");
    }
    std::vector<float> input(2 * k);
    for (auto& f : input) f = std::normal_distribution<float>()(rng);
    ck(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice), "input");
    K::native_quantize_q8_1(x, xq, k, 2, st);
    auto batch = [&](int mode) {
        for (int i = 0; i < copies; ++i) {
            float* dst = y + (mode * copies + i) * stride;
            if (mode) gdn_split_t2(front, mode, packed + i * bytes, xq, dst, st);
            else if (!front) K::native_mmvq(8, raw + i * bytes, xq, dst, k, m, 2, st);
            else if (!K::native_gdn_front(raw + i * bytes, raw + i * bytes + 8192 * 64 * 34,
                                          xq, dst, dst + 2 * 8192, 2, st)) {
                std::fprintf(stderr, "R9 paired front unavailable\n"); std::exit(2);
            }
        }
    };
    cudaGraphExec_t exec[modes];
    std::vector<uint32_t> ref(stride * copies), got(ref.size());
    for (int mode = 0; mode < modes; ++mode) {
        batch(mode);
        ck(cudaStreamSynchronize(st), "warm");
        cudaGraph_t graph;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        batch(mode);
        ck(cudaStreamEndCapture(st, &graph), "end capture");
        ck(cudaGraphInstantiate(&exec[mode], graph, 0), "instantiate");
        ck(cudaGraphDestroy(graph), "destroy");
        auto* out = y + mode * stride * copies;
        ck(cudaMemsetAsync(out, 0xff, result_bytes, st), "clear");
        ck(cudaGraphLaunch(exec[mode], st), "replay");
        ck(cudaStreamSynchronize(st), "check");
        ck(cudaMemcpy(got.data(), out, result_bytes, cudaMemcpyDeviceToHost), "download");
        if (!mode) ref = got;
        for (size_t j = 0; j < ref.size(); ++j) {
            if ((got[j] & 0x7f800000u) == 0x7f800000u || got[j] != ref[j]) {
                std::fprintf(stderr, "%s mode=%d copy=%zu index=%zu expected=%08x got=%08x\n",
                             what, mode, j / stride, j % stride, ref[j], got[j]);
                return 1;
            }
        }
    }
    cudaEvent_t start, stop;
    ck(cudaEventCreate(&start), "start"); ck(cudaEventCreate(&stop), "stop");
    auto time = [&](int mode) {
        ck(cudaEventRecord(start, st), "begin");
        for (int i = 0; i < iters; ++i) ck(cudaGraphLaunch(exec[mode], st), "run");
        ck(cudaEventRecord(stop, st), "end");
        ck(cudaEventSynchronize(stop), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        return 1000. * ms / iters / copies;
    };
    std::printf("%s T2 synthetic exact=%zu floats/variant copies=%d graph_replays/leg=%d\n",
                what, ref.size(), copies, iters);
    for (int mode = 1; mode < modes; ++mode) {
        const char* label = front ? (mode == 1 ? "r3" : mode == 2 ? "r1" : "r3-loop")
                                  : (mode == 1 ? "r1" : mode == 2 ? "r1-lds-loop" : "r1-loop");
        std::vector<double> base, test;
        for (int r = 0; r < rounds; ++r) {
            const double a0 = time(0), b0 = time(mode), b1 = time(mode), a1 = time(0);
            std::printf("%s %s round=%d ABBA_us %.3f %.3f %.3f %.3f\n", what, label, r, a0,b0,b1,a1);
            base.push_back((a0+a1)/2); test.push_back((b0+b1)/2);
        }
        std::sort(base.begin(), base.end()); std::sort(test.begin(), test.end());
        std::printf("%s %s median_us A=%.3f B=%.3f B_GB/s=%.1f\n", what, label,
                    base[rounds/2], test[rounds/2], bytes / (test[rounds/2] * 1000));
    }
    for (auto e : exec) ck(cudaGraphExecDestroy(e), "exec destroy");
    ck(cudaEventDestroy(start), "start destroy"); ck(cudaEventDestroy(stop), "stop destroy");
    ck(cudaStreamDestroy(st), "stream destroy");
    for (void* p : {static_cast<void*>(raw), static_cast<void*>(packed), static_cast<void*>(x),
                    static_cast<void*>(xq), static_cast<void*>(y)}) ck(cudaFree(p), "free");
    return 0;
}
} // namespace
