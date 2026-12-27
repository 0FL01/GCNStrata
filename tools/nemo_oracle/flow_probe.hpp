// Included inside the anonymous namespace of plane.hip. Flow dispatches against
// the separate production kernels they replace; no model or environment needed.
constexpr char flow_size[] = "%s: registers=%d LDS=%zu private=%zu\n";
constexpr char flow_diff[] = "flow %s[%zu] step=%d reference=%a actual=%a\n";
constexpr char flow_fail[] = "flow mismatch", flow_spill[] = "flow kernel uses private memory";
constexpr char flow_done[] = "GDP and shared-expert flow match the separate kernels bitwise";
constexpr char gdp_name[] = "GDP flow", expert_name[] = "expert flow";
constexpr char raw_name[] = "raw slot", gated_name[] = "gated output", out_name[] = "projection";
constexpr char state_name[] = "bank", lift_name[] = "activated Up", burst_name[] = "burst";

struct FlowProbe {
    using Buffer = decltype(device<float>(1));
    std::mt19937 rng{1911};
    int at = 0;

    std::vector<float> random(size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = (int(rng() >> 8) - 8388608) * 0x1p-23f;
        return v;
    }
    static Buffer upload(const std::vector<float>& v) {
        auto p = device<float>(v.size());
        HIP_OK(hipMemcpy(p.get(), v.data(), v.size()*sizeof(float), hipMemcpyHostToDevice));
        return p;
    }
    static std::vector<float> read(const float* p, size_t n) {
        std::vector<float> v(n);
        HIP_OK(hipMemcpy(v.data(), p, n*sizeof(float), hipMemcpyDeviceToHost));
        return v;
    }
    auto matrix(int in, int out) {
        std::vector<QBlock> w(size_t(out)*(in/32));
        for (auto& b : w) {
            b.d = __float2half((int(rng()%2049)-1024)/31001.f);
            for (auto& q : b.q) q = int(rng() >> 24)-128;
        }
        const size_t bytes = w.size()*sizeof(QBlock);
        auto packed = nemo::q8i::convert(w.data(), bytes, in, out);
        auto p = device<unsigned char>(bytes);
        HIP_OK(hipMemcpy(p.get(), packed.data(), bytes, hipMemcpyHostToDevice));
        return p;
    }
    void same(const char* what, const float* reference, const float* actual, size_t n) const {
        const auto a = read(reference, n), b = read(actual, n);
        for (size_t i = 0; i < n; ++i) if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float))) {
            std::fprintf(stderr, flow_diff, what, i, at, a[i], b[i]);
            throw std::runtime_error(flow_fail);
        }
    }
    // Start just below 2^32 so that the first launches cross the wrap.
    static auto counters(nemo::flow::Gates& g) {
        constexpr unsigned start = 0u - 700u;
        std::vector<unsigned> v(g.words, start);
        auto p = device<unsigned>(v.size());
        HIP_OK(hipMemcpy(p.get(), v.data(), v.size()*sizeof(unsigned), hipMemcpyHostToDevice));
        g.device = p.get();
        g.tickets = g.first = g.second = start;
        return p;
    }
    static void size(const char* name, const void* kernel) {
        hipFuncAttributes a{};
        HIP_OK(hipFuncGetAttributes(&a, kernel));
        std::printf(flow_size, name, a.numRegs, size_t(a.sharedSizeBytes), size_t(a.localSizeBytes));
        if (a.localSizeBytes) throw std::runtime_error(flow_spill);
    }

    void run() {
        using namespace nemo::gdp_detail;
        using nemo::moe_detail::embed;
        constexpr int lift = nemo::moe_detail::hidden, hist = 3*channels, bank = hist + nv*dk;
        size(gdp_name, reinterpret_cast<const void*>(gdp_chain));
        size(expert_name, reinterpret_cast<const void*>(nemo::moe_detail::expert_chain));

        auto q = matrix(embed, nq), k = matrix(embed, nk), v = matrix(embed, steps*nv), d = matrix(embed, heads),
             b = matrix(embed, steps*heads), g = matrix(embed, nv), o = matrix(nv, embed);
        const ChainWeights w{q.get(), k.get(), v.get(), d.get(), b.get(), g.get(), o.get()};
        auto taps = upload(random(4*channels + 2*heads + nv));
        const auto initial = random(4*bank);
        auto banks0 = upload(initial), banks1 = upload(initial);
        auto out0 = device<float>(nv), out1 = device<float>(nv);
        auto bind = [&](nemo::GDPRecurrence& r, float* base, float* output) {
            r.cq = taps.get(); r.ck = r.cq + 4*nq; r.cv = r.ck + 4*nk;
            r.a_log = r.cv + 4*steps*nv; r.dt_bias = r.a_log + heads; r.norm = r.dt_bias + heads;
            r.output = output;
            for (int i = 0; i < 4; ++i) {
                r.bank_history[i] = base + i*bank;
                r.bank_matrix[i] = r.bank_history[i] + hist;
            }
            r.ring_select(0);
        };
        nemo::GDPRecurrence stock{}, chained{};
        bind(stock, banks0.get(), out0.get());
        bind(chained, banks1.get(), out1.get());
        auto raw0 = device<float>(token_words), raw1 = device<float>(token_words);
        auto y0 = device<float>(embed), y1 = device<float>(embed);
        nemo::flow::Gates gates, lifted;
        auto words = counters(gates), more = counters(lifted);

        auto up = matrix(embed, lift), down = matrix(lift, embed);
        auto h0 = device<float>(lift), h1 = device<float>(lift);
        auto e0 = device<float>(embed), e1 = device<float>(embed);

        auto reference = [&](const float* x, bool filled) {
            if (!filled) project<<<integer_rows/nemo::q8i::fused_rows, 512>>>(
                w.q, w.k, w.v, w.decay, w.beta, w.gate, x, raw0.get(), raw0.get()+channels,
                raw0.get()+channels+heads, raw0.get()+token_words-nv);
            stock.advance(raw0.get(), nullptr);
            nemo::q8i::launch_prefetch<nv/32,4,2>(w.out, stock.output, y0.get(), embed, nullptr);
            HIP_OK(hipGetLastError());
        };
        auto expert = [&](const float* x) {
            nemo::q8i::project_out<nemo::moe_detail::Activated>(up.get(), x, h0.get(), embed, lift, nullptr);
            nemo::q8i::launch_prefetch<128,4,4>(down.get(), h0.get(), e0.get(), embed, nullptr);
            HIP_OK(hipGetLastError());
        };
        for (at = 0; at < 24; ++at) {
            auto x = upload(random(embed));
            // Ordinary, speculative (then promoted) and memo-hit launches.
            const bool filled = at%4 == 3, spec = at%3 == 1;
            if (spec) { stock.ring_speculate(); chained.ring_speculate(); }
            reference(x.get(), filled);
            launch_gdp(chained, w, x.get(), raw1.get(), y1.get(), filled, gates, nullptr);
            if (spec) {
                stock.speculative = chained.speculative = false;
                stock.ring_commit(); chained.ring_commit();
            }
            same(raw_name, raw0.get(), raw1.get(), token_words);
            same(gated_name, out0.get(), out1.get(), nv);
            same(out_name, y0.get(), y1.get(), embed);
            same(state_name, banks0.get(), banks1.get(), 4*bank); // parents stay intact too
            expert(x.get());
            nemo::moe_detail::launch_expert(up.get(), down.get(), x.get(), h1.get(), e1.get(), lifted, nullptr);
            same(lift_name, h0.get(), h1.get(), lift);
            same(out_name, e0.get(), e1.get(), embed);
        }
        // Two chains compete for the same wave slots without host fences.
        nemo::Fork left, right;
        auto x = upload(random(embed));
        for (int i = 0; i < 200; ++i) {
            launch_gdp(chained, w, x.get(), raw1.get(), y1.get(), i%2, gates, left.stream);
            nemo::moe_detail::launch_expert(up.get(), down.get(), x.get(), h1.get(), e1.get(), lifted, right.stream);
        }
        HIP_OK(hipStreamSynchronize(left.stream));
        HIP_OK(hipStreamSynchronize(right.stream));
        for (int i = 0; i < 200; ++i) reference(x.get(), i%2);
        expert(x.get());
        same(burst_name, banks0.get(), banks1.get(), 4*bank);
        same(burst_name, y0.get(), y1.get(), embed);
        same(burst_name, e0.get(), e1.get(), embed);
        std::puts(flow_done);
    }
};
