// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/residual.hip -o nemo-residual
// Differential bitwise verification (including all 3 residual lanes) and
// rotating-weights / L2-hot-residual synthetic HIP timing probe for
// D13 single-row residual/norm/handoff kernels.
#include "../../src/nemo/graph.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using nemo::BlendCoeff;
using nemo::QBlock;
using nemo::WideCoeff;
using nemo::check;
using nemo::wide;
using nemo::width;

constexpr size_t kGuard = 256;

template<class T>
auto dev_alloc(size_t count) {
    void* p = nullptr;
    HIP_OK(hipMalloc(&p, count * sizeof(T)));
    return std::unique_ptr<T, decltype(&hipFree)>(static_cast<T*>(p), &hipFree);
}

template<class T>
auto host_pinned(size_t count) {
    void* p = nullptr;
    HIP_OK(hipHostMalloc(&p, count * sizeof(T), hipHostMallocPortable));
    return std::unique_ptr<T, decltype(&hipHostFree)>(static_cast<T*>(p), &hipHostFree);
}

void poison(float* dev, size_t total) {
    HIP_OK(hipMemset(dev, 0xff, total * sizeof(float)));
}

void check_bitwise(const char* tag, const float* got, const float* ref, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            uint32_t gb = 0, rb = 0;
            std::memcpy(&gb, &got[i], 4);
            std::memcpy(&rb, &ref[i], 4);
            std::fprintf(stderr, "MISMATCH %s idx=%zu ref=%a (0x%08x) got=%a (0x%08x)\n",
                         tag, i, ref[i], rb, got[i], gb);
            throw std::runtime_error(std::string("bitwise mismatch: ") + tag);
        }
    }
}

void check_guard(const char* tag, const float* dev, size_t used) {
    std::vector<unsigned char> tail(kGuard * sizeof(float));
    HIP_OK(hipMemcpy(tail.data(), dev + used, tail.size(), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < tail.size(); ++i) {
        if (tail[i] != 0xff) {
            std::fprintf(stderr, "GUARD CORRUPTED %s byte=%zu val=0x%02x\n", tag, i, tail[i]);
            throw std::runtime_error(std::string("out-of-bounds store: ") + tag);
        }
    }
}

void fill_case(std::vector<float>& v, std::mt19937& rng, int cid, float scale = 1.f) {
    std::uniform_real_distribution<float> u0(-2.f, 2.f);
    std::uniform_real_distribution<float> u1(-1.f, 1.f);
    for (size_t i = 0; i < v.size(); ++i) {
        if (cid == 0) {
            v[i] = u0(rng) * scale;
        } else if (cid == 1) {
            const unsigned r = rng();
            if ((r & 31u) == 0) v[i] = 0.f;
            else if ((r & 31u) == 1) v[i] = -0.f;
            else {
                const float mag = std::ldexp(1.f + float(r & 1023u) / 1024.f, int((r >> 10) % 18) - 10);
                v[i] = ((r >> 20) & 1u ? -mag : mag) * scale;
            }
        } else {
            const unsigned r = rng();
            if ((r & 15u) == 0) v[i] = 1e-40f * ((r & 16u) ? -1.f : 1.f);
            else if ((r & 15u) == 1) v[i] = 0.f;
            else v[i] = u1(rng) * ((r & 32u) ? 50.f : 1e-3f) * scale;
        }
    }
}

void prepare_coeffs(const float* h_read_raw, const float* h_sc_raw,
                    const float* h_write_raw, const float* h_retain_raw,
                    float* d_read, float* d_sc_read, float* d_write, float* d_retain,
                    WideCoeff& read_c, WideCoeff& sc_c, BlendCoeff& blend_c, hipStream_t s) {
    HIP_OK(hipMemcpyAsync(d_read, h_read_raw, 3 * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(d_sc_read, h_sc_raw, 3 * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(d_write, h_write_raw, 3 * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(d_retain, h_retain_raw, 3 * sizeof(float), hipMemcpyHostToDevice, s));
    nemo::prepare_wide<<<1, 64, 0, s>>>(d_read);
    nemo::prepare_wide<<<1, 64, 0, s>>>(d_sc_read);
    auto d_bc = dev_alloc<BlendCoeff>(1);
    nemo::prepare_blend<<<1, 64, 0, s>>>(d_write, d_retain, d_bc.get());
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpyAsync(read_c.c, d_read, 3 * sizeof(float), hipMemcpyDeviceToHost, s));
    HIP_OK(hipMemcpyAsync(sc_c.c, d_sc_read, 3 * sizeof(float), hipMemcpyDeviceToHost, s));
    HIP_OK(hipMemcpyAsync(&blend_c, d_bc.get(), sizeof(BlendCoeff), hipMemcpyDeviceToHost, s));
    HIP_OK(hipStreamSynchronize(s));
}

template<bool Dual>
void verify_wide_norm(int cid, const float* d_r, const float* d_read, WideCoeff rd,
                      const float* d_gain, const float* d_sc_read, WideCoeff sc_rd,
                      const float* d_sc_gain, hipStream_t s) {
    auto d_y_ref = dev_alloc<float>(width + kGuard);
    auto d_sc_ref = dev_alloc<float>(width + kGuard);
    auto d_y = dev_alloc<float>(width + kGuard);
    auto d_sc = dev_alloc<float>(width + kGuard);
    poison(d_y_ref.get(), width + kGuard);
    poison(d_sc_ref.get(), width + kGuard);
    nemo::wide_norm<Dual><<<1, 256, 0, s>>>(
        d_r, d_read, d_gain, d_y_ref.get(),
        Dual ? d_sc_read : nullptr, Dual ? d_sc_gain : nullptr, Dual ? d_sc_ref.get() : nullptr);
    HIP_OK(hipGetLastError());
    std::vector<float> ref_y(width), ref_sc(width), got_y(width), got_sc(width);
    HIP_OK(hipMemcpyAsync(ref_y.data(), d_y_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
    if constexpr (Dual) HIP_OK(hipMemcpyAsync(ref_sc.data(), d_sc_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
    HIP_OK(hipStreamSynchronize(s));

    for (int mode = 1; mode <= 4; ++mode) {
        poison(d_y.get(), width + kGuard);
        poison(d_sc.get(), width + kGuard);
        if (mode == 1) {
            nemo::wide_d13::wide_norm_split768<Dual><<<Dual ? 2 : 1, 768, 0, s>>>(
                d_r, rd, d_gain, d_y.get(), sc_rd, Dual ? d_sc_gain : nullptr, Dual ? d_sc.get() : nullptr);
        } else if (mode == 2) {
            nemo::wide_d13::wide_norm_inplace768<Dual><<<1, 768, 0, s>>>(
                d_r, rd, d_gain, d_y.get(), sc_rd, Dual ? d_sc_gain : nullptr, Dual ? d_sc.get() : nullptr);
        } else if (mode == 3) {
            nemo::wide_d13::wide_norm_split256<Dual><<<Dual ? 2 : 1, 256, 0, s>>>(
                d_r, rd, d_gain, d_y.get(), sc_rd, Dual ? d_sc_gain : nullptr, Dual ? d_sc.get() : nullptr);
        } else {
            nemo::wide_d13::wide_norm_inplace256<Dual><<<1, 256, 0, s>>>(
                d_r, rd, d_gain, d_y.get(), sc_rd, Dual ? d_sc_gain : nullptr, Dual ? d_sc.get() : nullptr);
        }
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(got_y.data(), d_y.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        if constexpr (Dual) HIP_OK(hipMemcpyAsync(got_sc.data(), d_sc.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        const std::string tag = "wide_norm<" + std::to_string(int(Dual)) + "> m" + std::to_string(mode) + " c" + std::to_string(cid);
        check_bitwise((tag + " y").c_str(), got_y.data(), ref_y.data(), width);
        check_guard((tag + " y").c_str(), d_y.get(), width);
        if constexpr (Dual) {
            check_bitwise((tag + " sc").c_str(), got_sc.data(), ref_sc.data(), width);
            check_guard((tag + " sc").c_str(), d_sc.get(), width);
        }
    }
}

template<bool Dual, bool Route>
void verify_update_norm(int cid, const std::vector<float>& h_r_init, const float* d_u, const float* d_routed,
                        const float* d_write, const float* d_retain, BlendCoeff bc,
                        const float* d_read, WideCoeff rd, const float* d_gain,
                        const float* d_sc_read, WideCoeff sc_rd, const float* d_sc_gain, hipStream_t s) {
    auto d_r_ref = dev_alloc<float>(wide + kGuard);
    auto d_r_src = dev_alloc<float>(wide + kGuard);
    auto d_r_dst = dev_alloc<float>(wide + kGuard);
    auto d_y_ref = dev_alloc<float>(width + kGuard);
    auto d_sc_ref = dev_alloc<float>(width + kGuard);
    auto d_y = dev_alloc<float>(width + kGuard);
    auto d_sc = dev_alloc<float>(width + kGuard);

    poison(d_r_ref.get(), wide + kGuard);
    poison(d_y_ref.get(), width + kGuard);
    poison(d_sc_ref.get(), width + kGuard);
    HIP_OK(hipMemcpyAsync(d_r_ref.get(), h_r_init.data(), wide * sizeof(float), hipMemcpyHostToDevice, s));
    nemo::update_norm<Dual, Route><<<1, 256, 0, s>>>(
        d_r_ref.get(), d_u, Route ? d_routed : nullptr, d_write, d_retain,
        d_read, d_gain, d_y_ref.get(),
        Dual ? d_sc_read : nullptr, Dual ? d_sc_gain : nullptr, Dual ? d_sc_ref.get() : nullptr);
    HIP_OK(hipGetLastError());

    std::vector<float> ref_r(wide), ref_y(width), ref_sc(width);
    std::vector<float> got_r(wide), got_y(width), got_sc(width);
    HIP_OK(hipMemcpyAsync(ref_r.data(), d_r_ref.get(), wide * sizeof(float), hipMemcpyDeviceToHost, s));
    HIP_OK(hipMemcpyAsync(ref_y.data(), d_y_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
    if constexpr (Dual) HIP_OK(hipMemcpyAsync(ref_sc.data(), d_sc_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
    HIP_OK(hipStreamSynchronize(s));

    for (int mode = 1; mode <= 4; ++mode) {
        poison(d_r_src.get(), wide + kGuard);
        poison(d_r_dst.get(), wide + kGuard);
        poison(d_y.get(), width + kGuard);
        poison(d_sc.get(), width + kGuard);
        HIP_OK(hipMemcpyAsync(d_r_src.get(), h_r_init.data(), wide * sizeof(float), hipMemcpyHostToDevice, s));
        float* r_out_dev = d_r_src.get();
        if (mode == 1) {
            nemo::wide_d13::update_norm_split768<Dual, Route><<<(Dual ? 2 : 1) + 3, 768, 0, s>>>(
                d_r_src.get(), d_r_dst.get(), d_u, Route ? d_routed : nullptr, bc,
                rd, d_gain, d_y.get(), sc_rd, Dual ? d_sc_gain : nullptr, Dual ? d_sc.get() : nullptr);
            r_out_dev = d_r_dst.get();
        } else if (mode == 2) {
            nemo::wide_d13::update_norm_inplace768<Dual, Route><<<1, 768, 0, s>>>(
                d_r_src.get(), d_u, Route ? d_routed : nullptr, bc,
                rd, d_gain, d_y.get(), sc_rd, Dual ? d_sc_gain : nullptr, Dual ? d_sc.get() : nullptr);
        } else if (mode == 3) {
            nemo::wide_d13::update_norm_split256<Dual, Route><<<(Dual ? 2 : 1) + 12, 256, 0, s>>>(
                d_r_src.get(), d_r_dst.get(), d_u, Route ? d_routed : nullptr, bc,
                rd, d_gain, d_y.get(), sc_rd, Dual ? d_sc_gain : nullptr, Dual ? d_sc.get() : nullptr);
            r_out_dev = d_r_dst.get();
        } else {
            nemo::wide_d13::update_norm_inplace256<Dual, Route><<<1, 256, 0, s>>>(
                d_r_src.get(), d_u, Route ? d_routed : nullptr, bc,
                rd, d_gain, d_y.get(), sc_rd, Dual ? d_sc_gain : nullptr, Dual ? d_sc.get() : nullptr);
        }
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(got_r.data(), r_out_dev, wide * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(got_y.data(), d_y.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        if constexpr (Dual) HIP_OK(hipMemcpyAsync(got_sc.data(), d_sc.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));

        const std::string tag = "update_norm<" + std::to_string(int(Dual)) + "," + std::to_string(int(Route)) +
                                "> m" + std::to_string(mode) + " c" + std::to_string(cid);
        check_bitwise((tag + " r[0..3*width]").c_str(), got_r.data(), ref_r.data(), wide);
        check_guard((tag + " r").c_str(), r_out_dev, wide);
        check_bitwise((tag + " y").c_str(), got_y.data(), ref_y.data(), width);
        check_guard((tag + " y").c_str(), d_y.get(), width);
        if constexpr (Dual) {
            check_bitwise((tag + " sc").c_str(), got_sc.data(), ref_sc.data(), width);
            check_guard((tag + " sc").c_str(), d_sc.get(), width);
        }
    }
}

void verify_handoffs_and_mtp(int cid, std::mt19937& rng, hipStream_t s) {
    // Prepare weights and inputs.
    std::vector<float> h_r(wide), h_u(width), h_rt(width), h_gain(width), h_sc_gain(width);
    fill_case(h_r, rng, cid);
    fill_case(h_u, rng, cid);
    fill_case(h_rt, rng, cid);
    fill_case(h_gain, rng, cid, 0.5f);
    fill_case(h_sc_gain, rng, cid, 0.5f);

    float h_read_raw[3], h_sc_raw[3], h_write_raw[3], h_retain_raw[3];
    if (cid == 2) {
        h_read_raw[0] = -25.f; h_read_raw[1] = 0.f; h_read_raw[2] = 25.f;
        h_sc_raw[0] = 18.f; h_sc_raw[1] = -18.f; h_sc_raw[2] = 0.5f;
        h_write_raw[0] = -30.f; h_write_raw[1] = 0.f; h_write_raw[2] = 30.f;
        h_retain_raw[0] = 30.f; h_retain_raw[1] = 0.f; h_retain_raw[2] = -30.f;
    } else {
        std::uniform_real_distribution<float> ud(-3.f, 3.f);
        for (int k = 0; k < 3; ++k) {
            h_read_raw[k] = ud(rng);
            h_sc_raw[k] = ud(rng);
            h_write_raw[k] = ud(rng);
            h_retain_raw[k] = ud(rng);
        }
    }

    auto d_read = dev_alloc<float>(3), d_sc_read = dev_alloc<float>(3);
    auto d_write = dev_alloc<float>(3), d_retain = dev_alloc<float>(3);
    WideCoeff rd{}, sc_rd{};
    BlendCoeff bc{};
    prepare_coeffs(h_read_raw, h_sc_raw, h_write_raw, h_retain_raw,
                   d_read.get(), d_sc_read.get(), d_write.get(), d_retain.get(),
                   rd, sc_rd, bc, s);

    auto d_r = dev_alloc<float>(wide + kGuard);
    auto d_u = dev_alloc<float>(width + kGuard);
    auto d_rt = dev_alloc<float>(width + kGuard);
    auto d_gain = dev_alloc<float>(width);
    auto d_sc_gain = dev_alloc<float>(width);
    HIP_OK(hipMemcpyAsync(d_r.get(), h_r.data(), wide * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(d_u.get(), h_u.data(), width * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(d_rt.get(), h_rt.data(), width * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(d_gain.get(), h_gain.data(), width * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(d_sc_gain.get(), h_sc_gain.data(), width * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipStreamSynchronize(s));

    // A & B: wide_norm and update_norm (all combinations x all 4 modes).
    verify_wide_norm<false>(cid, d_r.get(), d_read.get(), rd, d_gain.get(), d_sc_read.get(), sc_rd, d_sc_gain.get(), s);
    verify_wide_norm<true>(cid, d_r.get(), d_read.get(), rd, d_gain.get(), d_sc_read.get(), sc_rd, d_sc_gain.get(), s);
    verify_update_norm<false, false>(cid, h_r, d_u.get(), d_rt.get(), d_write.get(), d_retain.get(), bc,
                                     d_read.get(), rd, d_gain.get(), d_sc_read.get(), sc_rd, d_sc_gain.get(), s);
    verify_update_norm<false, true>(cid, h_r, d_u.get(), d_rt.get(), d_write.get(), d_retain.get(), bc,
                                    d_read.get(), rd, d_gain.get(), d_sc_read.get(), sc_rd, d_sc_gain.get(), s);
    verify_update_norm<true, false>(cid, h_r, d_u.get(), d_rt.get(), d_write.get(), d_retain.get(), bc,
                                    d_read.get(), rd, d_gain.get(), d_sc_read.get(), sc_rd, d_sc_gain.get(), s);
    verify_update_norm<true, true>(cid, h_r, d_u.get(), d_rt.get(), d_write.get(), d_retain.get(), bc,
                                   d_read.get(), rd, d_gain.get(), d_sc_read.get(), sc_rd, d_sc_gain.get(), s);

    // C: Stage 0 entry (H2D ids + embedding + wide_norm<false>) vs embed_wide_norm_768.
    {
        constexpr int ntok = 16;
        std::vector<QBlock> table(ntok * (width / 32));
        for (auto& blk : table) {
            blk.d = __float2half((int(rng() % 2049) - 1024) / 8192.f);
            for (auto& q : blk.q) q = static_cast<signed char>(int(rng() >> 24) - 128);
        }
        auto d_table = dev_alloc<QBlock>(table.size());
        auto d_ids = dev_alloc<int>(1);
        auto d_r_ref = dev_alloc<float>(wide + kGuard), d_r_got = dev_alloc<float>(wide + kGuard);
        auto d_y_ref = dev_alloc<float>(width + kGuard), d_y_got = dev_alloc<float>(width + kGuard);
        HIP_OK(hipMemcpyAsync(d_table.get(), table.data(), table.size() * sizeof(QBlock), hipMemcpyHostToDevice, s));
        const int tok = (cid == 0) ? 0 : (cid == 1 ? 7 : 15);
        poison(d_r_ref.get(), wide + kGuard);
        poison(d_y_ref.get(), width + kGuard);
        HIP_OK(hipMemcpyAsync(d_ids.get(), &tok, sizeof(int), hipMemcpyHostToDevice, s));
        nemo::embedding<<<dim3(12, 1), 256, 0, s>>>(d_table.get(), d_ids.get(), d_r_ref.get());
        nemo::wide_norm<false><<<1, 256, 0, s>>>(d_r_ref.get(), d_read.get(), d_gain.get(), d_y_ref.get(), nullptr, nullptr, nullptr);
        poison(d_r_got.get(), wide + kGuard);
        poison(d_y_got.get(), width + kGuard);
        nemo::wide_d13::embed_wide_norm_768<<<4, 768, 0, s>>>(d_table.get(), tok, d_r_got.get(), rd, d_gain.get(), d_y_got.get());
        HIP_OK(hipGetLastError());
        std::vector<float> rr(wide), rg(wide), yr(width), yg(width);
        HIP_OK(hipMemcpyAsync(rr.data(), d_r_ref.get(), wide * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(rg.data(), d_r_got.get(), wide * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(yr.data(), d_y_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(yg.data(), d_y_got.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        check_bitwise("embed_wide_norm r", rg.data(), rr.data(), wide);
        check_bitwise("embed_wide_norm y", yg.data(), yr.data(), width);
        check_guard("embed_wide_norm r", d_r_got.get(), wide);
        check_guard("embed_wide_norm y", d_y_got.get(), width);
    }

    // D: Stage 1/2/3 entry (pinned H2D relay + wide_norm<true>) vs handoff_in_wide_norm_768.
    {
        auto p_in = host_pinned<float>(wide);
        std::memcpy(p_in.get(), h_r.data(), wide * sizeof(float));
        auto d_r_ref = dev_alloc<float>(wide + kGuard), d_r_got = dev_alloc<float>(wide + kGuard);
        auto d_y_ref = dev_alloc<float>(width + kGuard), d_y_got = dev_alloc<float>(width + kGuard);
        auto d_sc_ref = dev_alloc<float>(width + kGuard), d_sc_got = dev_alloc<float>(width + kGuard);
        poison(d_r_ref.get(), wide + kGuard); poison(d_r_got.get(), wide + kGuard);
        poison(d_y_ref.get(), width + kGuard); poison(d_y_got.get(), width + kGuard);
        poison(d_sc_ref.get(), width + kGuard); poison(d_sc_got.get(), width + kGuard);

        nemo::move_rows(d_r_ref.get(), p_in.get(), wide, hipMemcpyHostToDevice, s);
        nemo::wide_norm<true><<<1, 256, 0, s>>>(d_r_ref.get(), d_read.get(), d_gain.get(), d_y_ref.get(),
                                                d_sc_read.get(), d_sc_gain.get(), d_sc_ref.get());
        nemo::wide_d13::handoff_in_wide_norm_768<<<1, 768, 0, s>>>(
            p_in.get(), d_r_got.get(), rd, d_gain.get(), d_y_got.get(), sc_rd, d_sc_gain.get(), d_sc_got.get());
        HIP_OK(hipGetLastError());
        std::vector<float> rr(wide), rg(wide), yr(width), yg(width), sr(width), sg(width);
        HIP_OK(hipMemcpyAsync(rr.data(), d_r_ref.get(), wide * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(rg.data(), d_r_got.get(), wide * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(yr.data(), d_y_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(yg.data(), d_y_got.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(sr.data(), d_sc_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(sg.data(), d_sc_got.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        check_bitwise("handoff_in r", rg.data(), rr.data(), wide);
        check_bitwise("handoff_in y", yg.data(), yr.data(), width);
        check_bitwise("handoff_in sc", sg.data(), sr.data(), width);
        check_guard("handoff_in r", d_r_got.get(), wide);
        check_guard("handoff_in y", d_y_got.get(), width);
        check_guard("handoff_in sc", d_sc_got.get(), width);
    }

    // E: Stage 0/1/2 exit (flush + relay D2H) vs flush_out_f4 (pinned + in-place device).
    for (int route = 0; route < 2; ++route) {
        auto p_ref = host_pinned<float>(wide);
        auto p_got = host_pinned<float>(wide);
        auto d_r_ref = dev_alloc<float>(wide + kGuard);
        auto d_r_ip = dev_alloc<float>(wide + kGuard);
        poison(d_r_ref.get(), wide + kGuard);
        poison(d_r_ip.get(), wide + kGuard);
        HIP_OK(hipMemcpyAsync(d_r_ref.get(), h_r.data(), wide * sizeof(float), hipMemcpyHostToDevice, s));
        HIP_OK(hipMemcpyAsync(d_r_ip.get(), h_r.data(), wide * sizeof(float), hipMemcpyHostToDevice, s));
        nemo::Pending pref{d_u.get(), route ? d_rt.get() : nullptr, d_write.get(), d_retain.get(), bc};
        nemo::flush(d_r_ref.get(), pref, s);
        nemo::move_rows(p_ref.get(), d_r_ref.get(), wide, hipMemcpyDeviceToHost, s);

        nemo::Pending pgot1{d_u.get(), route ? d_rt.get() : nullptr, d_write.get(), d_retain.get(), bc};
        nemo::flush_to_d13(d_r.get(), p_got.get(), pgot1, s);
        nemo::Pending pgot2{d_u.get(), route ? d_rt.get() : nullptr, d_write.get(), d_retain.get(), bc};
        nemo::flush_to_d13(d_r_ip.get(), d_r_ip.get(), pgot2, s);
        HIP_OK(hipGetLastError());
        std::vector<float> ip_got(wide);
        HIP_OK(hipMemcpyAsync(ip_got.data(), d_r_ip.get(), wide * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        check_bitwise(route ? "flush_out_f4<1> pinned" : "flush_out_f4<0> pinned", p_got.get(), p_ref.get(), wide);
        check_bitwise(route ? "flush_out_f4<1> inplace" : "flush_out_f4<0> inplace", ip_got.data(), p_ref.get(), wide);
        check_guard("flush_out_f4 inplace", d_r_ip.get(), wide);
    }

    // F: Stage 3 exit (flush + wide_norm<false> + relay D2H) vs finish_hidden_d13.
    for (int route = 0; route < 2; ++route) {
        auto p_ref = host_pinned<float>(width);
        auto p_got = host_pinned<float>(width);
        auto d_r_ref = dev_alloc<float>(wide + kGuard);
        auto d_h_ref = dev_alloc<float>(width + kGuard);
        auto d_h_got1 = dev_alloc<float>(width + kGuard);
        auto d_h_got2 = dev_alloc<float>(width + kGuard);
        poison(d_h_ref.get(), width + kGuard);
        poison(d_h_got1.get(), width + kGuard);
        poison(d_h_got2.get(), width + kGuard);
        HIP_OK(hipMemcpyAsync(d_r_ref.get(), h_r.data(), wide * sizeof(float), hipMemcpyHostToDevice, s));
        nemo::Pending pref{d_u.get(), route ? d_rt.get() : nullptr, d_write.get(), d_retain.get(), bc};
        nemo::flush(d_r_ref.get(), pref, s);
        nemo::wide_input(d_r_ref.get(), d_read.get(), d_gain.get(), d_h_ref.get(), s, 1);
        nemo::move_rows(p_ref.get(), d_h_ref.get(), width, hipMemcpyDeviceToHost, s);

        nemo::Pending p1{d_u.get(), route ? d_rt.get() : nullptr, d_write.get(), d_retain.get(), bc};
        nemo::finish_hidden_d13(d_r.get(), p1, rd, d_gain.get(), d_h_got1.get(), p_got.get(), s);
        nemo::Pending p2{d_u.get(), route ? d_rt.get() : nullptr, d_write.get(), d_retain.get(), bc};
        nemo::finish_hidden_d13(d_r.get(), p2, rd, d_gain.get(), d_h_got2.get(), nullptr, s);
        HIP_OK(hipGetLastError());
        std::vector<float> hr(width), hg1(width), hg2(width);
        HIP_OK(hipMemcpyAsync(hr.data(), d_h_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(hg1.data(), d_h_got1.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(hg2.data(), d_h_got2.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        check_bitwise("finish_hidden pinned", p_got.get(), p_ref.get(), width);
        check_bitwise("finish_hidden dev(has_out=1)", hg1.data(), hr.data(), width);
        check_bitwise("finish_hidden dev(has_out=0)", hg2.data(), hr.data(), width);
        check_guard("finish_hidden dev1", d_h_got1.get(), width);
        check_guard("finish_hidden dev2", d_h_got2.get(), width);
    }

    // G: MTP pair_norm, dual_row_norm, row_norm (plain + residual).
    {
        auto d_cat_ref = dev_alloc<float>(2 * width + kGuard);
        auto d_cat_got = dev_alloc<float>(2 * width + kGuard);
        auto d_x_ref = dev_alloc<float>(width + kGuard), d_x_got = dev_alloc<float>(width + kGuard);
        auto d_s_ref = dev_alloc<float>(width + kGuard), d_s_got = dev_alloc<float>(width + kGuard);
        auto d_mr_ref = dev_alloc<float>(width + kGuard), d_mr_got = dev_alloc<float>(width + kGuard);

        // pair_norm
        poison(d_cat_ref.get(), 2 * width + kGuard);
        nemo::mtp_detail::pair_norm<<<2, 256, 0, s>>>(d_u.get(), d_rt.get(), d_gain.get(), d_sc_gain.get(), d_cat_ref.get());
        std::vector<float> cat_r(2 * width), cat_g(2 * width);
        HIP_OK(hipMemcpyAsync(cat_r.data(), d_cat_ref.get(), 2 * width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        for (int use768 : {1, 0}) {
            poison(d_cat_got.get(), 2 * width + kGuard);
            if (use768) nemo::mtp_detail::pair_norm_d13_768<<<2, 768, 0, s>>>(d_u.get(), d_rt.get(), d_gain.get(), d_sc_gain.get(), d_cat_got.get());
            else nemo::mtp_detail::pair_norm_d13_256<<<2, 256, 0, s>>>(d_u.get(), d_rt.get(), d_gain.get(), d_sc_gain.get(), d_cat_got.get());
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(cat_g.data(), d_cat_got.get(), 2 * width * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP_OK(hipStreamSynchronize(s));
            check_bitwise(use768 ? "mtp pair_norm 768" : "mtp pair_norm 256", cat_g.data(), cat_r.data(), 2 * width);
            check_guard("mtp pair_norm", d_cat_got.get(), 2 * width);
        }

        // dual_row_norm (attn_gain + sc_gain on same input)
        nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), d_gain.get(), d_x_ref.get(), nullptr);
        nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), d_sc_gain.get(), d_s_ref.get(), nullptr);
        std::vector<float> xr(width), xg(width), sr(width), sg(width);
        HIP_OK(hipMemcpyAsync(xr.data(), d_x_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(sr.data(), d_s_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        for (int use768 : {1, 0}) {
            poison(d_x_got.get(), width + kGuard);
            poison(d_s_got.get(), width + kGuard);
            if (use768) nemo::mtp_detail::dual_row_norm_d13_768<<<1, 768, 0, s>>>(d_u.get(), d_gain.get(), d_x_got.get(), d_sc_gain.get(), d_s_got.get());
            else nemo::mtp_detail::dual_row_norm_d13_256<<<1, 256, 0, s>>>(d_u.get(), d_gain.get(), d_x_got.get(), d_sc_gain.get(), d_s_got.get());
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(xg.data(), d_x_got.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP_OK(hipMemcpyAsync(sg.data(), d_s_got.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP_OK(hipStreamSynchronize(s));
            check_bitwise(use768 ? "mtp dual_row 768 x" : "mtp dual_row 256 x", xg.data(), xr.data(), width);
            check_bitwise(use768 ? "mtp dual_row 768 sc" : "mtp dual_row 256 sc", sg.data(), sr.data(), width);
            check_guard("mtp dual_row x", d_x_got.get(), width);
            check_guard("mtp dual_row sc", d_s_got.get(), width);
        }

        // row_norm with residual + without residual
        for (int has_res : {0, 1}) {
            HIP_OK(hipMemcpyAsync(d_mr_ref.get(), h_rt.data(), width * sizeof(float), hipMemcpyHostToDevice, s));
            nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), d_gain.get(), d_x_ref.get(), has_res ? d_mr_ref.get() : nullptr);
            std::vector<float> mr_r(width), mr_g(width);
            HIP_OK(hipMemcpyAsync(xr.data(), d_x_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
            if (has_res) HIP_OK(hipMemcpyAsync(mr_r.data(), d_mr_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP_OK(hipStreamSynchronize(s));
            for (int use768 : {1, 0}) {
                poison(d_x_got.get(), width + kGuard);
                poison(d_mr_got.get(), width + kGuard);
                HIP_OK(hipMemcpyAsync(d_mr_got.get(), h_rt.data(), width * sizeof(float), hipMemcpyHostToDevice, s));
                if (use768) {
                    if (has_res) nemo::mtp_detail::row_norm_d13_768<true><<<1, 768, 0, s>>>(d_u.get(), d_gain.get(), d_x_got.get(), d_mr_got.get());
                    else nemo::mtp_detail::row_norm_d13_768<false><<<1, 768, 0, s>>>(d_u.get(), d_gain.get(), d_x_got.get(), nullptr);
                } else {
                    if (has_res) nemo::mtp_detail::row_norm_d13_256<true><<<1, 256, 0, s>>>(d_u.get(), d_gain.get(), d_x_got.get(), d_mr_got.get());
                    else nemo::mtp_detail::row_norm_d13_256<false><<<1, 256, 0, s>>>(d_u.get(), d_gain.get(), d_x_got.get(), nullptr);
                }
                HIP_OK(hipGetLastError());
                HIP_OK(hipMemcpyAsync(xg.data(), d_x_got.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
                if (has_res) HIP_OK(hipMemcpyAsync(mr_g.data(), d_mr_got.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
                HIP_OK(hipStreamSynchronize(s));
                check_bitwise("mtp row_norm x", xg.data(), xr.data(), width);
                check_guard("mtp row_norm x", d_x_got.get(), width);
                if (has_res) {
                    check_bitwise("mtp row_norm r", mr_g.data(), mr_r.data(), width);
                    check_guard("mtp row_norm r", d_mr_got.get(), width);
                }
            }
        }
    }
}

struct LayerBank {
    int count;
    std::vector<WideCoeff> rd, sc_rd;
    std::vector<BlendCoeff> bc;
    std::unique_ptr<float, decltype(&hipFree)> d_read, d_sc_read, d_write, d_retain, d_gain, d_sc_gain;
    LayerBank(int n, std::mt19937& rng, hipStream_t s)
        : count(n), rd(n), sc_rd(n), bc(n),
          d_read(dev_alloc<float>(size_t(n) * 3)),
          d_sc_read(dev_alloc<float>(size_t(n) * 3)),
          d_write(dev_alloc<float>(size_t(n) * 3)),
          d_retain(dev_alloc<float>(size_t(n) * 3)),
          d_gain(dev_alloc<float>(size_t(n) * width)),
          d_sc_gain(dev_alloc<float>(size_t(n) * width)) {
        std::vector<float> h_r(size_t(n) * 3), h_sr(size_t(n) * 3), h_w(size_t(n) * 3), h_ret(size_t(n) * 3);
        std::vector<float> h_g(size_t(n) * width), h_sg(size_t(n) * width);
        fill_case(h_r, rng, 0);
        fill_case(h_sr, rng, 0);
        fill_case(h_w, rng, 0);
        fill_case(h_ret, rng, 0);
        fill_case(h_g, rng, 0, 0.5f);
        fill_case(h_sg, rng, 0, 0.5f);
        HIP_OK(hipMemcpyAsync(d_read.get(), h_r.data(), h_r.size() * sizeof(float), hipMemcpyHostToDevice, s));
        HIP_OK(hipMemcpyAsync(d_sc_read.get(), h_sr.data(), h_sr.size() * sizeof(float), hipMemcpyHostToDevice, s));
        HIP_OK(hipMemcpyAsync(d_write.get(), h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice, s));
        HIP_OK(hipMemcpyAsync(d_retain.get(), h_ret.data(), h_ret.size() * sizeof(float), hipMemcpyHostToDevice, s));
        HIP_OK(hipMemcpyAsync(d_gain.get(), h_g.data(), h_g.size() * sizeof(float), hipMemcpyHostToDevice, s));
        HIP_OK(hipMemcpyAsync(d_sc_gain.get(), h_sg.data(), h_sg.size() * sizeof(float), hipMemcpyHostToDevice, s));
        auto d_bc = dev_alloc<BlendCoeff>(n);
        for (int i = 0; i < n; ++i) {
            nemo::prepare_wide<<<1, 64, 0, s>>>(d_read.get() + size_t(i) * 3);
            nemo::prepare_wide<<<1, 64, 0, s>>>(d_sc_read.get() + size_t(i) * 3);
            nemo::prepare_blend<<<1, 64, 0, s>>>(d_write.get() + size_t(i) * 3, d_retain.get() + size_t(i) * 3, d_bc.get() + i);
        }
        HIP_OK(hipGetLastError());
        std::vector<float> h_r_prep(size_t(n) * 3), h_sr_prep(size_t(n) * 3);
        HIP_OK(hipMemcpyAsync(h_r_prep.data(), d_read.get(), h_r_prep.size() * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(h_sr_prep.data(), d_sc_read.get(), h_sr_prep.size() * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(bc.data(), d_bc.get(), size_t(n) * sizeof(BlendCoeff), hipMemcpyDeviceToHost, s));
        HIP_OK(hipStreamSynchronize(s));
        for (int i = 0; i < n; ++i) {
            std::memcpy(rd[i].c, h_r_prep.data() + size_t(i) * 3, 3 * sizeof(float));
            std::memcpy(sc_rd[i].c, h_sr_prep.data() + size_t(i) * 3, 3 * sizeof(float));
        }
    }
    const float* read_p(int i) const { return d_read.get() + size_t(i) * 3; }
    const float* sc_read_p(int i) const { return d_sc_read.get() + size_t(i) * 3; }
    const float* write_p(int i) const { return d_write.get() + size_t(i) * 3; }
    const float* retain_p(int i) const { return d_retain.get() + size_t(i) * 3; }
    const float* gain_p(int i) const { return d_gain.get() + size_t(i) * width; }
    const float* sc_gain_p(int i) const { return d_sc_gain.get() + size_t(i) * width; }
};

// Dispatch helper taking explicit mode (0..4) for chained verification & timing.
template<bool Dual, bool Route>
void run_update_norm_mode(int mode, float*& cur, float*& alt, const float* u, const float* rt,
                          const LayerBank& bank, int li, float* y, float* sc, hipStream_t s) {
    if (mode == 0) {
        nemo::update_norm<Dual, Route><<<1, 256, 0, s>>>(
            cur, u, Route ? rt : nullptr, bank.write_p(li), bank.retain_p(li),
            bank.read_p(li), bank.gain_p(li), y,
            Dual ? bank.sc_read_p(li) : nullptr, Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
    } else if (mode == 1) {
        nemo::wide_d13::update_norm_split768<Dual, Route><<<(Dual ? 2 : 1) + 3, 768, 0, s>>>(
            cur, alt, u, Route ? rt : nullptr, bank.bc[li],
            bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
        std::swap(cur, alt);
    } else if (mode == 2) {
        nemo::wide_d13::update_norm_inplace768<Dual, Route><<<1, 768, 0, s>>>(
            cur, u, Route ? rt : nullptr, bank.bc[li],
            bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
    } else if (mode == 3) {
        nemo::wide_d13::update_norm_split256<Dual, Route><<<(Dual ? 2 : 1) + 12, 256, 0, s>>>(
            cur, alt, u, Route ? rt : nullptr, bank.bc[li],
            bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
        std::swap(cur, alt);
    } else {
        nemo::wide_d13::update_norm_inplace256<Dual, Route><<<1, 256, 0, s>>>(
            cur, u, Route ? rt : nullptr, bank.bc[li],
            bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
    }
}

template<bool Dual>
void run_wide_norm_mode(int mode, const float* cur, const LayerBank& bank, int li, float* y, float* sc, hipStream_t s) {
    if (mode == 0) {
        nemo::wide_norm<Dual><<<1, 256, 0, s>>>(
            cur, bank.read_p(li), bank.gain_p(li), y,
            Dual ? bank.sc_read_p(li) : nullptr, Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
    } else if (mode == 1) {
        nemo::wide_d13::wide_norm_split768<Dual><<<Dual ? 2 : 1, 768, 0, s>>>(
            cur, bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
    } else if (mode == 2) {
        nemo::wide_d13::wide_norm_inplace768<Dual><<<1, 768, 0, s>>>(
            cur, bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
    } else if (mode == 3) {
        nemo::wide_d13::wide_norm_split256<Dual><<<Dual ? 2 : 1, 256, 0, s>>>(
            cur, bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
    } else {
        nemo::wide_d13::wide_norm_inplace256<Dual><<<1, 256, 0, s>>>(
            cur, bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], Dual ? bank.sc_gain_p(li) : nullptr, Dual ? sc : nullptr);
    }
}

// Replay the real residual transitions within a contiguous stage slice. A
// mixer with experts consumes a shortcut, but only its FFN produces a route.
// This models norm and relay launches, not the intervening projections.
int interior(int first, int end, int mode, float*& cur, float*& alt, const float* u,
             const float* rt, float* y, float* sc, const LayerBank& bank, int base, hipStream_t s) {
    using nemo::architecture::graph;
    int step = 1;
    for (int i = first; i < end; ++i) {
        const bool expert = graph.blocks[i].moe;
        if (expert)
            run_update_norm_mode<false,false>(mode,cur,alt,u,rt,bank,(base+step++)%bank.count,y,sc,s);
        if (i+1 == end) break;
        const int li = (base+step++)%bank.count;
        const bool dual = graph.blocks[i+1].moe;
        if (dual && expert) run_update_norm_mode<true,true>(mode,cur,alt,u,rt,bank,li,y,sc,s);
        else if (dual) run_update_norm_mode<true,false>(mode,cur,alt,u,rt,bank,li,y,sc,s);
        else if (expert) run_update_norm_mode<false,true>(mode,cur,alt,u,rt,bank,li,y,sc,s);
        else run_update_norm_mode<false,false>(mode,cur,alt,u,rt,bank,li,y,sc,s);
    }
    return (base+step)%bank.count;
}

void run_stage1_chain(int mode, const float* p_in, float* p_out, float* r0, float* r1,
                      const float* u, const float* rt, float* y, float* sc,
                      const LayerBank& bank, int base, hipStream_t s) {
    float* cur = r0;
    float* alt = r1;
    const int n = bank.count;
    if (mode == 0) {
        nemo::move_rows(cur, p_in, wide, hipMemcpyHostToDevice, s);
        run_wide_norm_mode<true>(0, cur, bank, base % n, y, sc, s);
    } else {
        const int li = base % n;
        nemo::wide_d13::handoff_in_wide_norm_768<<<1, 768, 0, s>>>(
            p_in, cur, bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], bank.sc_gain_p(li), sc);
    }
    const int last_li = interior(12,22,mode,cur,alt,u,rt,y,sc,bank,base,s);
    nemo::Pending p{u, rt, bank.write_p(last_li), bank.retain_p(last_li), bank.bc[last_li]};
    if (mode == 0) {
        nemo::flush(cur, p, s);
        nemo::move_rows(p_out, cur, wide, hipMemcpyDeviceToHost, s);
    } else {
        nemo::flush_to_d13(cur, p_out, p, s);
    }
}

void run_stage3_chain(int mode, const float* p_in, float* p_out_hidden, float* d_hidden,
                      float* r0, float* r1, const float* u, const float* rt, float* y, float* sc,
                      const LayerBank& bank, int base, hipStream_t s) {
    float* cur = r0;
    float* alt = r1;
    const int n = bank.count;
    if (mode == 0) {
        nemo::move_rows(cur, p_in, wide, hipMemcpyHostToDevice, s);
        run_wide_norm_mode<true>(0, cur, bank, base % n, y, sc, s);
    } else {
        const int li = base % n;
        nemo::wide_d13::handoff_in_wide_norm_768<<<1, 768, 0, s>>>(
            p_in, cur, bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], bank.sc_gain_p(li), sc);
    }
    const int out_li = interior(32,44,mode,cur,alt,u,rt,y,sc,bank,base,s);
    nemo::Pending p{u, nullptr, bank.write_p(out_li), bank.retain_p(out_li), bank.bc[out_li]};
    if (mode == 0) {
        nemo::flush(cur, p, s);
        nemo::wide_input(cur, bank.read_p(out_li), bank.gain_p(out_li), d_hidden, s, 1);
        nemo::move_rows(p_out_hidden, d_hidden, width, hipMemcpyDeviceToHost, s);
    } else {
        nemo::finish_hidden_d13(cur, p, bank.rd[out_li], bank.gain_p(out_li), d_hidden, p_out_hidden, s);
    }
}

void run_stage2_split_chain(int mode, const float* p_in, float* p_out, float* rb, float* r_alt,
                            const float* u, const float* rt, float* y, float* sc,
                            const LayerBank& bank, int base, hipStream_t s) {
    const int n = bank.count;
    // Half 1: [0, 5) flushing back into rb (required by snapshot.hpp and half 2).
    {
        float* cur = rb;
        float* alt = r_alt;
        if (mode == 0) {
            nemo::move_rows(cur, p_in, wide, hipMemcpyHostToDevice, s);
            run_wide_norm_mode<true>(0, cur, bank, base % n, y, sc, s);
        } else {
            const int li = base % n;
            nemo::wide_d13::handoff_in_wide_norm_768<<<1, 768, 0, s>>>(
                p_in, cur, bank.rd[li], bank.gain_p(li), y, bank.sc_rd[li], bank.sc_gain_p(li), sc);
        }
        const int mid_li = interior(22,27,mode,cur,alt,u,rt,y,sc,bank,base,s);
        nemo::Pending p{u, rt, bank.write_p(mid_li), bank.retain_p(mid_li), bank.bc[mid_li]};
        if (mode == 0) nemo::flush(cur, p, s);
        else nemo::flush_to_d13(cur, rb, p, s);
    }
    // Half 2: [5, 10) reading rb and flushing directly to pinned p_out.
    {
        float* cur = rb;
        float* alt = r_alt;
        run_wide_norm_mode<true>(mode, cur, bank, (base + 10) % n, y, sc, s);
        const int end_li = interior(27,32,mode,cur,alt,u,rt,y,sc,bank,base+10,s);
        nemo::Pending p{u, rt, bank.write_p(end_li), bank.retain_p(end_li), bank.bc[end_li]};
        if (mode == 0) {
            nemo::flush(cur, p, s);
            nemo::move_rows(p_out, cur, wide, hipMemcpyDeviceToHost, s);
        } else {
            nemo::flush_to_d13(cur, p_out, p, s);
        }
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template<class Fn>
double measure_us(hipEvent_t e0, hipEvent_t e1, hipStream_t s, int iters, Fn&& fn) {
    for (int i = 0; i < 8; ++i) fn(i);
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(s));
    HIP_OK(hipEventRecord(e0, s));
    for (int i = 0; i < iters; ++i) fn(i);
    HIP_OK(hipGetLastError());
    HIP_OK(hipEventRecord(e1, s));
    HIP_OK(hipEventSynchronize(e1));
    float ms = 0;
    HIP_OK(hipEventElapsedTime(&ms, e0, e1));
    return double(ms) * 1000.0 / iters;
}
} // namespace

int main() try {
    HIP_OK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, 0));
    std::printf("device=%s arch=%s\n", prop.name, prop.gcnArchName);

    hipStream_t s{};
    HIP_OK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t e0{}, e1{};
    HIP_OK(hipEventCreate(&e0));
    HIP_OK(hipEventCreate(&e1));

    // 1. Differential bitwise verification across 3 adversarial distributions.
    std::mt19937 rng(90613);
    for (int cid = 0; cid < 3; ++cid) verify_handoffs_and_mtp(cid, rng, s);

    // 2. Multi-block chained verification + rotating-weight timing bank.
    // 512 layers x 24 KiB gain/sc_gain = 12 MiB (3x Vega20 4 MiB L2).
    LayerBank bank(512, rng, s);
    auto p_in = host_pinned<float>(wide);
    auto p_out_ref = host_pinned<float>(wide);
    auto p_out_got = host_pinned<float>(wide);
    auto p_hid_ref = host_pinned<float>(width);
    auto p_hid_got = host_pinned<float>(width);
    std::vector<float> h_in(wide), h_u(width), h_rt(width);
    fill_case(h_in, rng, 0);
    fill_case(h_u, rng, 0, 0.25f);
    fill_case(h_rt, rng, 0, 0.25f);
    std::memcpy(p_in.get(), h_in.data(), wide * sizeof(float));

    auto d_r0 = dev_alloc<float>(wide + kGuard);
    auto d_r1 = dev_alloc<float>(wide + kGuard);
    auto d_u = dev_alloc<float>(width);
    auto d_rt = dev_alloc<float>(width);
    auto d_y = dev_alloc<float>(width);
    auto d_sc = dev_alloc<float>(width);
    auto d_hid_ref = dev_alloc<float>(width + kGuard);
    auto d_hid_got = dev_alloc<float>(width + kGuard);
    HIP_OK(hipMemcpyAsync(d_u.get(), h_u.data(), width * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(d_rt.get(), h_rt.data(), width * sizeof(float), hipMemcpyHostToDevice, s));
    HIP_OK(hipStreamSynchronize(s));

    // Verify full Stage-1, Stage-2 (5+5 split), and Stage-3 chains bitwise across all 4 modes.
    auto p_s2_ref = host_pinned<float>(wide);
    auto p_s2_got = host_pinned<float>(wide);
    run_stage1_chain(0, p_in.get(), p_out_ref.get(), d_r0.get(), d_r1.get(), d_u.get(), d_rt.get(), d_y.get(), d_sc.get(), bank, 0, s);
    std::vector<float> s1_y_ref(width), s1_sc_ref(width), s1_y_got(width), s1_sc_got(width);
    HIP_OK(hipMemcpyAsync(s1_y_ref.data(), d_y.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
    HIP_OK(hipMemcpyAsync(s1_sc_ref.data(), d_sc.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
    run_stage2_split_chain(0, p_in.get(), p_s2_ref.get(), d_r0.get(), d_r1.get(), d_u.get(), d_rt.get(), d_y.get(), d_sc.get(), bank, 32, s);
    run_stage3_chain(0, p_in.get(), p_hid_ref.get(), d_hid_ref.get(), d_r0.get(), d_r1.get(), d_u.get(), d_rt.get(), d_y.get(), d_sc.get(), bank, 64, s);
    HIP_OK(hipStreamSynchronize(s));
    std::vector<float> s3_dev_ref(width), s3_dev_got(width);
    HIP_OK(hipMemcpy(s3_dev_ref.data(), d_hid_ref.get(), width * sizeof(float), hipMemcpyDeviceToHost));

    for (int mode = 1; mode <= 4; ++mode) {
        run_stage1_chain(mode, p_in.get(), p_out_got.get(), d_r0.get(), d_r1.get(), d_u.get(), d_rt.get(), d_y.get(), d_sc.get(), bank, 0, s);
        HIP_OK(hipMemcpyAsync(s1_y_got.data(), d_y.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_OK(hipMemcpyAsync(s1_sc_got.data(), d_sc.get(), width * sizeof(float), hipMemcpyDeviceToHost, s));
        run_stage2_split_chain(mode, p_in.get(), p_s2_got.get(), d_r0.get(), d_r1.get(), d_u.get(), d_rt.get(), d_y.get(), d_sc.get(), bank, 32, s);
        run_stage3_chain(mode, p_in.get(), p_hid_got.get(), d_hid_got.get(), d_r0.get(), d_r1.get(), d_u.get(), d_rt.get(), d_y.get(), d_sc.get(), bank, 64, s);
        HIP_OK(hipStreamSynchronize(s));
        HIP_OK(hipMemcpy(s3_dev_got.data(), d_hid_got.get(), width * sizeof(float), hipMemcpyDeviceToHost));
        const std::string tag1 = "stage1_10blk_chain m" + std::to_string(mode);
        const std::string tag2 = "stage2_5+5_chain m" + std::to_string(mode);
        const std::string tag3 = "stage3_12blk_chain m" + std::to_string(mode);
        check_bitwise(tag1.c_str(), p_out_got.get(), p_out_ref.get(), wide);
        check_bitwise((tag1 + " y").c_str(), s1_y_got.data(), s1_y_ref.data(), width);
        check_bitwise((tag1 + " sc").c_str(), s1_sc_got.data(), s1_sc_ref.data(), width);
        check_bitwise(tag2.c_str(), p_s2_got.get(), p_s2_ref.get(), wide);
        check_bitwise((tag3 + " pinned").c_str(), p_hid_got.get(), p_hid_ref.get(), width);
        check_bitwise((tag3 + " hidden").c_str(), s3_dev_got.data(), s3_dev_ref.data(), width);
    }
    std::puts("PASS: all bitwise differential checks (3 distributions + all 4 modes + handoffs + MTP + stage1/2/3 chains)");

    // 3. Interleaved synthetic HIP timing (L2-hot residual/u/routed, L2-cold 12 MiB weight bank).
    constexpr int kRounds = 11, kIters = 128;
    auto bench5 = [&](const char* name, auto&& runner) {
        std::array<std::vector<double>, 5> samples;
        for (int r = 0; r < kRounds; ++r) {
            for (int k = 0; k < 5; ++k) {
                const int m = (r & 1) ? (4 - k) : k;
                samples[m].push_back(measure_us(e0, e1, s, kIters, [&](int it) { runner(m, (r * kIters + it) % bank.count); }));
            }
        }
        std::array<double, 5> med{};
        for (int m = 0; m < 5; ++m) med[m] = median(samples[m]);
        std::printf("%-24s stock=%6.2f  m1(s768)=%6.2f(%+5.1f%%)  m2(i768)=%6.2f(%+5.1f%%)  m3(s256)=%6.2f(%+5.1f%%)  m4(i256)=%6.2f(%+5.1f%%)\n",
                    name, med[0],
                    med[1], 100.0 * (med[1] - med[0]) / med[0],
                    med[2], 100.0 * (med[2] - med[0]) / med[0],
                    med[3], 100.0 * (med[3] - med[0]) / med[0],
                    med[4], 100.0 * (med[4] - med[0]) / med[0]);
        return med;
    };

    float* cur = d_r0.get();
    float* alt = d_r1.get();
    HIP_OK(hipMemcpy(cur, h_in.data(), wide * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(alt, h_in.data(), wide * sizeof(float), hipMemcpyHostToDevice));

    std::puts("\nSynthetic isolated timing (us/call, median of 11 interleaved rounds x 128 iters, 12 MiB rotating weights):");
    bench5("update_norm<1,1>", [&](int m, int li) {
        run_update_norm_mode<true, true>(m, cur, alt, d_u.get(), d_rt.get(), bank, li, d_y.get(), d_sc.get(), s);
    });
    bench5("update_norm<0,0>", [&](int m, int li) {
        run_update_norm_mode<false, false>(m, cur, alt, d_u.get(), d_rt.get(), bank, li, d_y.get(), d_sc.get(), s);
    });
    bench5("wide_norm<1>", [&](int m, int li) {
        run_wide_norm_mode<true>(m, cur, bank, li, d_y.get(), d_sc.get(), s);
    });
    bench5("wide_norm<0>", [&](int m, int li) {
        run_wide_norm_mode<false>(m, cur, bank, li, d_y.get(), d_sc.get(), s);
    });

    // Stage boundary handoffs (stock vs D13 fused).
    auto bench2 = [&](const char* name, auto&& run_stock, auto&& run_d13) {
        std::vector<double> a, b;
        for (int r = 0; r < kRounds; ++r) {
            if (r & 1) {
                b.push_back(measure_us(e0, e1, s, kIters, [&](int it) { run_d13((r * kIters + it) % bank.count); }));
                a.push_back(measure_us(e0, e1, s, kIters, [&](int it) { run_stock((r * kIters + it) % bank.count); }));
            } else {
                a.push_back(measure_us(e0, e1, s, kIters, [&](int it) { run_stock((r * kIters + it) % bank.count); }));
                b.push_back(measure_us(e0, e1, s, kIters, [&](int it) { run_d13((r * kIters + it) % bank.count); }));
            }
        }
        const double ma = median(a), mb = median(b);
        std::printf("%-24s stock=%6.2f  d13=%6.2f  delta=%+6.2f us (%+5.1f%%)\n",
                    name, ma, mb, mb - ma, 100.0 * (mb - ma) / ma);
        return std::pair<double, double>{ma, mb};
    };

    // Embed + wide_norm (Stage 0 entry)
    std::vector<QBlock> etable(512 * (width / 32));
    for (auto& blk : etable) {
        blk.d = __float2half(0.01f);
        for (auto& q : blk.q) q = 3;
    }
    auto d_etable = dev_alloc<QBlock>(etable.size());
    auto d_eid = dev_alloc<int>(1);
    HIP_OK(hipMemcpy(d_etable.get(), etable.data(), etable.size() * sizeof(QBlock), hipMemcpyHostToDevice));
    std::array<int, 512> h_toks{};
    for (int i = 0; i < 512; ++i) h_toks[i] = i;
    bench2(
        "stage0_entry     ( 1x)",
        [&](int li) {
            HIP_OK(hipMemcpyAsync(d_eid.get(), &h_toks[li], sizeof(int), hipMemcpyHostToDevice, s));
            nemo::embedding<<<dim3(12, 1), 256, 0, s>>>(d_etable.get(), d_eid.get(), d_r0.get());
            nemo::wide_norm<false><<<1, 256, 0, s>>>(d_r0.get(), bank.read_p(li), bank.gain_p(li), d_y.get(), nullptr, nullptr, nullptr);
        },
        [&](int li) {
            nemo::wide_d13::embed_wide_norm_768<<<4, 768, 0, s>>>(d_etable.get(), li, d_r0.get(), bank.rd[li], bank.gain_p(li), d_y.get());
        });

    bench2(
        "stage123_entry   ( 3x)",
        [&](int li) {
            nemo::move_rows(d_r0.get(), p_in.get(), wide, hipMemcpyHostToDevice, s);
            nemo::wide_norm<true><<<1, 256, 0, s>>>(d_r0.get(), bank.read_p(li), bank.gain_p(li), d_y.get(),
                                                    bank.sc_read_p(li), bank.sc_gain_p(li), d_sc.get());
        },
        [&](int li) {
            nemo::wide_d13::handoff_in_wide_norm_768<<<1, 768, 0, s>>>(
                p_in.get(), d_r0.get(), bank.rd[li], bank.gain_p(li), d_y.get(), bank.sc_rd[li], bank.sc_gain_p(li), d_sc.get());
        });

    bench2(
        "stage012_exit    ( 3x)",
        [&](int li) {
            nemo::Pending p{d_u.get(), d_rt.get(), bank.write_p(li), bank.retain_p(li), bank.bc[li]};
            nemo::flush(d_r0.get(), p, s);
            nemo::move_rows(p_out_got.get(), d_r0.get(), wide, hipMemcpyDeviceToHost, s);
        },
        [&](int li) {
            nemo::Pending p{d_u.get(), d_rt.get(), bank.write_p(li), bank.retain_p(li), bank.bc[li]};
            nemo::flush_to_d13(d_r0.get(), p_out_got.get(), p, s);
        });

    bench2(
        "stage3_exit      ( 1x)",
        [&](int li) {
            nemo::Pending p{d_u.get(), nullptr, bank.write_p(li), bank.retain_p(li), bank.bc[li]};
            nemo::flush(d_r0.get(), p, s);
            nemo::wide_input(d_r0.get(), bank.read_p(li), bank.gain_p(li), d_hid_got.get(), s, 1);
            nemo::move_rows(p_hid_got.get(), d_hid_got.get(), width, hipMemcpyDeviceToHost, s);
        },
        [&](int li) {
            nemo::Pending p{d_u.get(), nullptr, bank.write_p(li), bank.retain_p(li), bank.bc[li]};
            nemo::finish_hidden_d13(d_r0.get(), p, bank.rd[li], bank.gain_p(li), d_hid_got.get(), p_hid_got.get(), s);
        });

    // MTP 5-norm sequence (pair_norm + 2x row_norm + 2x row_norm_res vs D13 768T & 256T).
    auto d_cat = dev_alloc<float>(2 * width);
    auto d_mr = dev_alloc<float>(width);
    HIP_OK(hipMemset(d_mr.get(), 0, width * sizeof(float)));
    bench2(
        "mtp_norms_768    ( 1x)",
        [&](int li) {
            nemo::mtp_detail::pair_norm<<<2, 256, 0, s>>>(d_u.get(), d_rt.get(), bank.gain_p(li), bank.sc_gain_p(li), d_cat.get());
            nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), bank.gain_p(li), d_y.get(), nullptr);
            nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), bank.sc_gain_p(li), d_sc.get(), nullptr);
            nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), bank.gain_p(li), d_y.get(), d_mr.get());
            nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), bank.sc_gain_p(li), d_y.get(), d_mr.get());
        },
        [&](int li) {
            nemo::mtp_detail::pair_norm_d13_768<<<2, 768, 0, s>>>(d_u.get(), d_rt.get(), bank.gain_p(li), bank.sc_gain_p(li), d_cat.get());
            nemo::mtp_detail::dual_row_norm_d13_768<<<1, 768, 0, s>>>(d_u.get(), bank.gain_p(li), d_y.get(), bank.sc_gain_p(li), d_sc.get());
            nemo::mtp_detail::row_norm_d13_768<true><<<1, 768, 0, s>>>(d_u.get(), bank.gain_p(li), d_y.get(), d_mr.get());
            nemo::mtp_detail::row_norm_d13_768<true><<<1, 768, 0, s>>>(d_u.get(), bank.sc_gain_p(li), d_y.get(), d_mr.get());
        });
    bench2(
        "mtp_norms_256    ( 1x)",
        [&](int li) {
            nemo::mtp_detail::pair_norm<<<2, 256, 0, s>>>(d_u.get(), d_rt.get(), bank.gain_p(li), bank.sc_gain_p(li), d_cat.get());
            nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), bank.gain_p(li), d_y.get(), nullptr);
            nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), bank.sc_gain_p(li), d_sc.get(), nullptr);
            nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), bank.gain_p(li), d_y.get(), d_mr.get());
            nemo::mtp_detail::row_norm<<<1, 256, 0, s>>>(d_u.get(), bank.sc_gain_p(li), d_y.get(), d_mr.get());
        },
        [&](int li) {
            nemo::mtp_detail::pair_norm_d13_256<<<2, 256, 0, s>>>(d_u.get(), d_rt.get(), bank.gain_p(li), bank.sc_gain_p(li), d_cat.get());
            nemo::mtp_detail::dual_row_norm_d13_256<<<1, 256, 0, s>>>(d_u.get(), bank.gain_p(li), d_y.get(), bank.sc_gain_p(li), d_sc.get());
            nemo::mtp_detail::row_norm_d13_256<true><<<1, 256, 0, s>>>(d_u.get(), bank.gain_p(li), d_y.get(), d_mr.get());
            nemo::mtp_detail::row_norm_d13_256<true><<<1, 256, 0, s>>>(d_u.get(), bank.sc_gain_p(li), d_y.get(), d_mr.get());
        });

    // End-to-end synthetic stage chains (back-to-back launches, 32 iters/round).
    auto bench_chain = [&](const char* name, auto&& runner) {
        std::array<std::vector<double>, 5> samples;
        for (int r = 0; r < kRounds; ++r) {
            for (int k = 0; k < 5; ++k) {
                const int m = (r & 1) ? (4 - k) : k;
                samples[m].push_back(measure_us(e0, e1, s, 32, [&](int it) { runner(m, ((r * 32 + it) * 23) % bank.count); }));
            }
        }
        std::array<double, 5> med{};
        for (int m = 0; m < 5; ++m) med[m] = median(samples[m]);
        std::printf("%-24s stock=%6.2f  m1(s768)=%6.2f(%+5.1f%%)  m2(i768)=%6.2f(%+5.1f%%)  m3(s256)=%6.2f(%+5.1f%%)  m4(i256)=%6.2f(%+5.1f%%)\n",
                    name, med[0],
                    med[1], 100.0 * (med[1] - med[0]) / med[0],
                    med[2], 100.0 * (med[2] - med[0]) / med[0],
                    med[3], 100.0 * (med[3] - med[0]) / med[0],
                    med[4], 100.0 * (med[4] - med[0]) / med[0]);
    };
    bench_chain("stage1_10blk_chain", [&](int m, int base) {
        run_stage1_chain(m, p_in.get(), p_out_got.get(), d_r0.get(), d_r1.get(), d_u.get(), d_rt.get(), d_y.get(), d_sc.get(), bank, base, s);
    });
    bench_chain("stage3_12blk_chain", [&](int m, int base) {
        run_stage3_chain(m, p_in.get(), p_hid_got.get(), d_hid_got.get(), d_r0.get(), d_r1.get(), d_u.get(), d_rt.get(), d_y.get(), d_sc.get(), bank, base, s);
    });

    HIP_OK(hipEventDestroy(e0));
    HIP_OK(hipEventDestroy(e1));
    HIP_OK(hipStreamDestroy(s));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "nemo-residual: %s\n", e.what());
    return 1;
}
