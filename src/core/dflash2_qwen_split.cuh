// Synchronous asks only. No peer mappings, foreign device pointers, or
// cross-device events. Each helper owns one stream and one slab. The pinned
// mailbox outlives all streams (including on a partially submitted ask).
constexpr int kShardRows = kVocab / 4, kShardLists = kShardRows / kHeadCta;
static_assert(kTop * 2 == 64);
static_assert(kShardLists * kHeadCta * 4 == kVocab);

__global__ void join_heads(const DeviceResult* shards, DeviceResult* out) {
    const int row = blockIdx.x, t = threadIdx.x, owner = t / kTop;
    const int i = row * kTop + t % kTop;
    // One wave, two absolute-ID candidates per lane. Keep the loser live
    // even when all 32 winners come from the same shard.
    Candidate a{shards[owner].unary[i], shards[owner].ids[i] + owner * kShardRows};
    Candidate b{shards[owner + 2].unary[i], shards[owner + 2].ids[i] + (owner + 2) * kShardRows};
    for (int rank = 0; rank < kTop; ++rank) {
        const Candidate best = wave_best(better(a, b) ? a : b);
        if (!t) {
            out->ids[row * kTop + rank] = best.id;
            out->unary[row * kTop + rank] = best.logit;
        }
        if (a.id == best.id) a = kInvalid;
        if (b.id == best.id) b = kInvalid;
    }
}

struct HeadSplit {
    static constexpr size_t codes = size_t(kShardRows) * kWidth, scales = codes / 16;
    static constexpr size_t scratch = size_t(kSteps) * kShardLists * kTop * sizeof(Candidate);
    static constexpr size_t input = kWidth * kSteps * 9 / 8;
    static constexpr size_t bytes = codes + scales + scratch + input + sizeof(DeviceResult);
    struct Helper {
        cudaStream_t stream{};
        uint8_t* slab{};
    } helpers[3];
    uint8_t* mailbox{};
    DeviceResult* gathered{};
    bool active = false;

    bool failed = false;

    // Called with GPU3 current. A failed ask must not leave a DMA in flight
    // when the serve loop unwinds (its other GPU owners may destruct first).
    void abort_ask(cudaStream_t st) noexcept {
        failed = true;
        (void)cudaStreamSynchronize(st);
        for (int i = 0; i < 3; ++i)
            if (helpers[i].stream && cudaSetDevice(i) == cudaSuccess)
                (void)cudaStreamSynchronize(helpers[i].stream);
        (void)cudaSetDevice(3);
    }

    // GPU3 stream is drained by Impl before releasing its pinned mailbox.
    ~HeadSplit() {
        bool drained = true;
        for (int i = 0; i < 3; ++i) {
            auto& h = helpers[i];
            if (!h.stream) continue;
            if (cudaSetDevice(i) != cudaSuccess || cudaStreamSynchronize(h.stream) != cudaSuccess) {
                // Lost device: leave outstanding resources to process teardown.
                drained = false;
                continue;
            }
            (void)cudaStreamDestroy(h.stream);
            if (h.slab) (void)cudaFree(h.slab);
        }
        if (cudaSetDevice(3) == cudaSuccess && drained && mailbox) (void)cudaFreeHost(mailbox);
    }

    static void admit(int owner, size_t floor, size_t extra) {
        size_t free, total;
        check(cudaMemGetInfo(&free, &total), "split owner VRAM");
        std::fprintf(stderr, "DFlash2 HEAD4 owner=%d free=%zu reserve=%zu pending=%zu\n", owner, free, floor, extra);
        if (free < floor || free - floor < extra)
            throw std::runtime_error("split head VRAM reserve on GPU" + std::to_string(owner));
    }

    void init(Packed full, DeviceResult* storage, size_t primary_floor, size_t later_floor) {
        admit(3, later_floor, 0);
        gathered = storage;
        check(hipHostMalloc(reinterpret_cast<void**>(&mailbox), input + 3 * sizeof(DeviceResult),
                            hipHostMallocPortable), "allocate split mailbox");
        std::vector<uint8_t> stage(4 << 20);
        for (int i = 0; i < 3; ++i) {
            auto& h = helpers[i];
            {
                OnDevice on(i);
                cudaDeviceProp p{};
                check(cudaGetDeviceProperties(&p, i), "split owner properties");
                if (p.warpSize != 64 || std::string(p.gcnArchName).rfind("gfx906", 0) != 0)
                    throw std::runtime_error("split head requires four gfx906 owners");
                check(cudaStreamCreateWithFlags(&h.stream, cudaStreamNonBlocking), "create split stream");
                admit(i, i ? later_floor : primary_floor, bytes);
                check(cudaMalloc(reinterpret_cast<void**>(&h.slab), bytes), "allocate split slab");
            }
            // Copy the actual packed bytes, never independently requantize.
            const auto copy = [&](const void* src, size_t dst, size_t n) {
                for (size_t j = 0; j < n; j += stage.size()) {
                    const size_t len = std::min(n - j, stage.size());
                    check(cudaMemcpy(stage.data(), static_cast<const uint8_t*>(src) + j, len,
                                     cudaMemcpyDeviceToHost), "stage head shard");
                    OnDevice on(i);
                    check(cudaMemcpy(h.slab + dst + j, stage.data(), len, cudaMemcpyHostToDevice), "install head shard");
                }
            };
            const auto w = full.slice(i * kShardRows, kShardRows);
            copy(w.codes, 0, codes);
            copy(w.scales, codes, scales);
            OnDevice on(i);
            admit(i, i ? later_floor : primary_floor, 0);
        }
    }

    template<int M>
    void run(Packed full, Quant a, Candidate* parts, DeviceResult* result, cudaStream_t st) {
        constexpr size_t q = M * kWidth, d = q / 8;
        check(cudaMemcpyAsync(mailbox, a.q, q, cudaMemcpyDeviceToHost, st), "broadcast codes");
        check(cudaMemcpyAsync(mailbox + q, a.d, d, cudaMemcpyDeviceToHost, st), "broadcast scales");
        check(cudaStreamSynchronize(st), "publish split activation");
        const auto launch = [](Packed w, Quant x, Candidate* tmp, DeviceResult* out, cudaStream_t s) {
            packed_launch<M, 8, 2, true>(w, x, {}, s, 1, tmp);
            check(cudaGetLastError(), "launch head projection");
            fast_top_merge<kShardLists><<<M, kMergeCta, 0, s>>>(tmp, out);
            check(cudaGetLastError(), "launch local top-k");
        };
        for (int i = 0; i < 3; ++i) {
            OnDevice on(i);
            auto& h = helpers[i];
            auto* tmp = reinterpret_cast<Candidate*>(h.slab + codes + scales);
            auto* x = h.slab + codes + scales + scratch;
            auto* out = reinterpret_cast<DeviceResult*>(x + input);
            check(cudaMemcpyAsync(x, mailbox, q + d, cudaMemcpyHostToDevice, h.stream), "receive activation");
            launch({reinterpret_cast<int4*>(h.slab), reinterpret_cast<__half*>(h.slab + codes), kWidth, kShardRows, false},
                   {reinterpret_cast<int8_t*>(x), reinterpret_cast<float*>(x + q), nullptr}, tmp, out, h.stream);
            check(cudaMemcpyAsync(mailbox + input + i * sizeof(DeviceResult), out, sizeof(DeviceResult),
                                  cudaMemcpyDeviceToHost, h.stream), "send local top-k");
        }
        launch(full.slice(3 * kShardRows, kShardRows), a, parts, gathered + 3, st);
        for (int i = 0; i < 3; ++i) {
            OnDevice on(i);
            check(cudaStreamSynchronize(helpers[i].stream), "complete head shard");
        }
        check(cudaMemcpyAsync(gathered, mailbox + input, 3 * sizeof(DeviceResult), cudaMemcpyHostToDevice, st),
              "gather local top-k");
        join_heads<<<M, 64, 0, st>>>(gathered, result);
        check(cudaGetLastError(), "merge split head results");
    }
};
