#include "strata/core/loop_device_gfx906.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"

#include <algorithm>

namespace strata::core {

LoopTrialState::~LoopTrialState() {
    const OnDevice on(dev_);
    if (buf_) (void)hipFree(buf_);
}

bool LoopTrialState::init(const ModelGeometry& g, SessionState& ss, int max_rows, hipStream_t stream, std::string& err) {
    if (buf_ || max_rows<2 || max_rows>8 || !stream || g.idx_block<=0 || g.idx_key_dim<=0 ||
        hipGetDevice(&dev_)!=hipSuccess) {
        err="Loop trial: invalid window geometry or device";
        return false;
    }
    ss_=&ss; stream_=stream; max_=max_rows; block_=g.idx_block; dim_=g.idx_key_dim;
    const size_t gdn_floats=(size_t)g.ssm_state_size*g.ssm_v_heads*g.ssm_state_size +
                            (size_t)g.ssm_conv_channels*(g.ssm_d_conv-1);
    const size_t row=(size_t)dim_*sizeof(float);
    size_t size=0;
    auto add=[&](void* p,size_t n) { spans_.emplace_back(p,n); size+=n; };
    if (ss.gdn_alloc) add(ss.gdn_state,(size_t)ss.gdn_alloc*gdn_floats*sizeof(float));
    if (ss.ple.ready()) add(ss.ple.hist,(size_t)kernels::NG_HIST*kernels::NG_HC_DIM*sizeof(float));
    for (int64_t j=0; j<ss.qsa_alloc; ++j) {
        const auto& q=ss.qsa_states[ss.qsa_ord0+j];
        add(q.idx_tail,(size_t)(block_-1)*row);
        add(q.idx_dead,row);
        add(q.idx_block_pos,sizeof(int32_t));
    }
    size+=(size_t)ss.qsa_alloc*(size_t)((max_rows+block_-1)/block_+2)*row;
    const auto rc=hipMalloc(reinterpret_cast<void**>(&buf_),size);
    if (rc==hipSuccess) return true;
    err=std::string("Loop trial: GPU rewind slab: ")+hipGetErrorString(rc);
    return false;
}

bool LoopTrialState::save(int64_t pos,int rows,std::string& err) {
    if (!buf_ || pos<0 || rows<2 || rows>max_ || pos>ss_->max_cells-rows) {
        err="Loop trial: position outside the allocated window";
        return false;
    }
    pos_=pos; rows_=rows;
    prev_[0]=ss_->ple_prev[0]; prev_[1]=ss_->ple_prev[1]; token_=ss_->ple_token;
    return copy(false,err);
}

bool LoopTrialState::rewind(std::string& err) {
    if (rows_<=0) { err="Loop trial: no window to rewind"; return false; }
    if (!copy(true,err)) return false;
    ss_->ple_prev[0]=prev_[0]; ss_->ple_prev[1]=prev_[1]; ss_->ple_token=token_;
    rows_=0;
    return true;
}

bool LoopTrialState::copy(bool restore,std::string& err) {
    const OnDevice on(dev_);
    uint8_t* out=buf_;
    auto rc=hipSuccess;
    auto part=[&](void* p,size_t bytes) {
        if (rc==hipSuccess) rc=hipMemcpyAsync(restore?p:out,restore?out:p,bytes,hipMemcpyDeviceToDevice,stream_);
        out+=bytes;
    };
    for (const auto& [p,n] : spans_) part(p,n);
    const int64_t first=pos_/block_, last=(pos_+rows_-1)/block_+1;  // completed blocks and the spare
    for (int64_t j=0; j<ss_->qsa_alloc; ++j) {
        const auto& q=ss_->qsa_states[ss_->qsa_ord0+j];
        part(q.idx_pooled+first*dim_,(size_t)(std::min(last+1,q.idx_pooled_rows)-first)*dim_*sizeof(float));
    }
    // Both operations precede the visit on this very stream; the owner is
    // otherwise idle. No device-wide fence or CPU copy is needed.
    if (rc==hipSuccess) return true;
    err=std::string("Loop trial: ")+hipGetErrorString(rc);
    return false;
}

namespace {

template <typename Slice>
void for_weights(const LoopCheckpoint& ck, int lo, int hi, Slice&& f) {
    if (lo <= LoopPlan::kStart && LoopPlan::kStart < hi) {
        const auto& w = ck.entry;
        f(w.norm_prev); f(w.norm_anchor); f(w.a); f(w.b); f(w.state); f(w.mix);
    }
    for (int l = std::max(lo,LoopPlan::kStart); l < std::min(hi,LoopPlan::kCodaEnd); ++l) {
        const int i = l-LoopPlan::kStart;
        if (l < LoopPlan::kEnd) {
            const auto& w = ck.mixers[i];
            f(w.norm); f(w.a); f(w.b); f(w.gamma); f(w.kappa);
        }
        for (const auto& w : ck.loras[i]) {
            f(w.a); f(w.b);
        }
    }
}
} // namespace

size_t LoopDeviceWeights::bytes(const LoopCheckpoint& ck, int lo, int hi) {
    size_t n = 0;
    for_weights(ck,lo,hi,[&](const std::vector<float>& w) { n += w.size()*sizeof(float); });
    return n;
}

LoopDeviceWeights::~LoopDeviceWeights() {
    if (!base_) return;
    int prev = -1;
    if (hipGetDevice(&prev) == hipSuccess && hipSetDevice(dev_) == hipSuccess) {
        (void)hipFree(base_);
        if (prev != dev_) (void)hipSetDevice(prev);
    }
}

bool LoopDeviceWeights::init(const LoopCheckpoint& ck, const LoopOwner& o, std::string& error) {
    if (dev_ != -1 || o.lo < 0 || o.lo >= o.hi || o.hi > LoopPlan::kLayers || ck.entry.a.empty()) {
        error = "loop weights: invalid owner or checkpoint (or owner already loaded)";
        return false;
    }
    int dev = -1;
    hipError_t status = hipGetDevice(&dev);
    const size_t n = bytes(ck,o.lo,o.hi);
    float* block = nullptr;
    if (status == hipSuccess && n) status = hipMalloc(reinterpret_cast<void**>(&block),n);
    float* p = block;
    auto copy = [&](const std::vector<float>& w) -> const float* {
        if (w.empty() || status != hipSuccess) return nullptr;
        auto* const dst = p;
        status = hipMemcpy(dst,w.data(),w.size()*sizeof(float),hipMemcpyHostToDevice);
        p += w.size();
        return dst;
    };

    Workspace entry{};
    decltype(mixers_) mixers{};
    decltype(loras_) loras{};
    if (o.lo <= LoopPlan::kStart && LoopPlan::kStart < o.hi) {
        const auto& w = ck.entry;
        entry = {copy(w.norm_prev),copy(w.norm_anchor),copy(w.a),copy(w.b),copy(w.state),copy(w.mix)};
    }
    for (int l = std::max(o.lo,LoopPlan::kStart); l < std::min(o.hi,LoopPlan::kCodaEnd); ++l) {
        const int i = l-LoopPlan::kStart;
        if (l < LoopPlan::kEnd) {
            const auto& w = ck.mixers[i];
            mixers[i] = {copy(w.norm),copy(w.a),copy(w.b),copy(w.gamma),copy(w.kappa)};
        }
        for (size_t t = 0; t < ck.loras[i].size(); ++t) {
            const auto& w = ck.loras[i][t];
            loras[i][t] = {copy(w.a),copy(w.b),w.in,w.out};
        }
    }
    if (status != hipSuccess) {
        if (block) (void)hipFree(block);
        error = "loop weights on GPU " + std::to_string(dev) + ": " + hipGetErrorString(status);
        return false;
    }
    base_ = block;
    dev_ = dev;
    entry_ = entry;
    mixers_ = mixers;
    loras_ = loras;
    error.clear();
    return true;
}

const LoopDeviceWeights::Mixer* LoopDeviceWeights::mixer(int layer) const {
    if (layer < LoopPlan::kStart || layer >= LoopPlan::kEnd) return nullptr;
    const auto& m = mixers_[layer-LoopPlan::kStart];
    return m.a ? &m : nullptr;
}

const LoopDeviceWeights::Lora* LoopDeviceWeights::lora(const LoopStep& step, LoopTarget target) const {
    const size_t t = static_cast<size_t>(target);
    if (!step.lora || step.layer < LoopPlan::kStart || step.layer >= LoopPlan::kCodaEnd ||
        t >= static_cast<size_t>(LoopTarget::Count)) return nullptr;
    const auto& l = loras_[step.layer-LoopPlan::kStart][t];
    return l.a ? &l : nullptr;
}

namespace lk = kernels::loop_gfx906;

LoopRows::~LoopRows() {
    if (dev_ < 0) return;
    int last = -1;
    if (hipGetDevice(&last) == hipSuccess && hipSetDevice(dev_) == hipSuccess) {
        if (blas_) (void)hipblasDestroy(blas_);
        if (base_) (void)hipFree(base_);
        if (last != dev_) (void)hipSetDevice(last);
    }
}

size_t LoopRows::storage_bytes(const LoopDeviceWeights& w,const LoopOwner& o,int rows,int anchor_slots) {
    if (o.hi<=LoopPlan::kStart || o.lo>=LoopPlan::kCodaEnd) return 0;
    const size_t tile=std::min(rows,512);
    const int saved=(w.workspace()?anchor_slots:0)+(o.extra_gdn+o.extra_qsa!=0);
    return (size_t(saved)*rows*lk::kWidth+tile*(2*lk::kWidth+lk::kWorkspaceRank+lk::kHC))*sizeof(float);
}

bool LoopRows::init(const LoopDeviceWeights& w, const LoopOwner& o, int rows, hipStream_t stream, bool batched,
                    std::string& err, int anchor_slots) {
    if (dev_ >= 0 || !stream || rows < 1 || rows > 8192 || anchor_slots < 1 || anchor_slots > LoopPlan::kMaxPrefillCredits) {
        err = "loop scratch: invalid stream or capacity, or already initialized";
        return false;
    }
    int dev = -1;
    auto rc = hipGetDevice(&dev);
    if (rc != hipSuccess) { err = hipGetErrorString(rc); return false; }
    dev_ = dev;
    rows_ = rows;
    tile_ = std::min(rows,512);
    stream_ = stream;
    const size_t wide = size_t(tile_)*lk::kWidth;
    const size_t ck = size_t(rows)*lk::kWidth;
    const size_t lo = size_t(tile_)*lk::kWorkspaceRank;
    anchor_slots_ = w.workspace() ? anchor_slots : 0;
    const bool message = o.extra_gdn + o.extra_qsa != 0;
    w_ = &w;
    if (o.hi <= LoopPlan::kStart || o.lo >= LoopPlan::kCodaEnd) return true;
    const size_t saved = (size_t(anchor_slots_)+size_t(message))*ck;
    rc = hipMalloc(reinterpret_cast<void**>(&base_),storage_bytes(w,o,rows,anchor_slots));
    if (rc != hipSuccess) { err = "loop scratch: " + std::string(hipGetErrorString(rc)); return false; }
    anchor_ = anchor_slots_ ? base_ : nullptr;
    prev_ = message ? base_+size_t(anchor_slots_)*ck : nullptr;
    auto* const s = base_+saved;
    scratch_ = {s,s+wide,s+2*wide,s+2*wide+lo};
    if (batched && (hipblasCreate(&blas_) != HIPBLAS_STATUS_SUCCESS ||
                    hipblasSetStream(blas_,stream) != HIPBLAS_STATUS_SUCCESS)) {
        err = "loop scratch: could not bind hipBLAS handle";
        return false;
    }
    err.clear();
    return true;
}

hipError_t LoopRows::import_message(const float* host, int rows) {
    if (!prev_ || !host || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    return hipMemcpyAsync(prev_,host,size_t(rows)*lk::kWidth*sizeof(float),hipMemcpyHostToDevice,stream_);
}

hipError_t LoopRows::before(const LoopStep& step, float* r, int rows, int anchor_slot) {
    constexpr size_t width = lk::kWidth;
    if (!w_ || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    if ((step.save_anchor_before || step.workspace_before) &&
        (anchor_slot < 0 || anchor_slot >= anchor_slots_)) return hipErrorInvalidValue;
    float* anchor = step.save_anchor_before || step.workspace_before ? anchor_+size_t(anchor_slot)*rows_*width : nullptr;
    if (step.save_anchor_before)
        return hipMemcpyAsync(anchor,r,size_t(rows)*width*sizeof(float),hipMemcpyDeviceToDevice,stream_);
    if (!step.mixer_before) return hipSuccess;
    const auto* entry = step.workspace_before ? w_->workspace() : nullptr;
    const auto* mix = w_->mixer(step.layer);
    if (!mix || (step.workspace_before && !entry)) return hipErrorInvalidValue;
    for (int base = 0; base < rows; base += tile_) {
        const int n = std::min(rows-base,tile_);
        const auto h = n >= 128 ? blas_ : nullptr;
        const size_t off = size_t(base)*width;
        if (entry) {
            const auto e = lk::workspace(*entry,anchor+off,prev_+off,r+off,scratch_,n,stream_,h,decode_project4_);
            if (e != hipSuccess) return e;
        }
        const auto e = lk::mixer(*mix,r+off,prev_+off,r+off,scratch_,n,stream_,h,decode_project4_);
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}

hipError_t LoopRows::after(const LoopStep& step, const float* r, int rows) {
    if (!step.save_message_after) return hipSuccess;
    if (!w_ || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    return hipMemcpyAsync(prev_,r,size_t(rows)*lk::kWidth*sizeof(float),hipMemcpyDeviceToDevice,stream_);
}

hipError_t LoopRows::add(const LoopStep& step, LoopTarget target, const float* x, int xs, float* y, int ys, int rows) {
    if (!step.lora) return hipSuccess;
    if (!w_ || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    const auto* w = w_->lora(step,target);
    if (!w) return hipErrorInvalidValue;
    for (int base = 0; base < rows; base += tile_) {
        const int n = std::min(rows-base,tile_);
        const auto e = lk::lora_add(*w,x+size_t(base)*xs,xs,y+size_t(base)*ys,ys,scratch_.low,n,stream_,
                                    n >= 512 ? blas_ : nullptr,decode_project4_);
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}

hipError_t LoopRows::add_f16(const LoopStep& step, LoopTarget target, const uint16_t* x, int xs, float* y, int ys, int rows) {
    if (!step.lora) return hipSuccess;
    if (!w_ || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    const auto* w = w_->lora(step,target);
    if (!w) return hipErrorInvalidValue;
    for (int base = 0; base < rows; base += tile_) {
        const int n = std::min(rows-base,tile_);
        const auto e = lk::lora_add_f16(*w,x+size_t(base)*xs,xs,y+size_t(base)*ys,ys,scratch_.low,scratch_.wide0,n,stream_,
                                        n >= 512 ? blas_ : nullptr,decode_project4_);
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}

} // namespace strata::core
