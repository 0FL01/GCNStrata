#pragma once
// Included inside namespace nemo. Lab switch of the D13 decode schedule.
// Unset: the released launches, one for one. A '+' list (mtp, mtp+token, ...)
// selects parts. "1" stays the four parts measured together in speed2; token
// must be named. Only valid on top of the mi50 plan.
//   route  router/selection and the latent projection in one launch
//   mx     both MX banks carry their own packing; the last CTA mixes and norms
//   dsa    sparse blocks: K, V and Q join the route launch
//   mtp    the MTP route runs beside its attention on stage 0's idle streams
//   token  block-0 projections are kept per token ID and copied back
namespace d13 {
enum : unsigned { route=1, mx=2, dsa=4, mtp=8, all=15,
                  skip=16, // probe only: no expert route at all, a wrong answer
                  token=32 };
inline unsigned read_mode() {
    const char* p=std::getenv("NEMO_D13_SPEED");
    if (!p) return 0;
    const std::string_view value=p;
    unsigned mode=0;
    if (value=="1") mode=all;
    else for (size_t at=0;at<=value.size();) {
        const size_t end=std::min(value.find('+',at),value.size());
        const auto name=value.substr(at,end-at);
        const unsigned bit=name=="route" ? route : name=="mx" ? mx : name=="dsa" ? dsa : name=="mtp" ? mtp :
                           name=="token" ? token : 0;
        if (!bit || (mode&bit)) throw std::runtime_error("invalid NEMO_D13_SPEED");
        mode|=bit;
        at=end+1;
    }
    if (!mi50_plan()) throw std::runtime_error("NEMO_D13_SPEED requires NEMO_DECODE_PLAN=mi50");
    return mode;
}
// Written by the probe between runs, never by a session.
inline unsigned& mode() {
    static unsigned value=read_mode();
    return value;
}
inline bool on(unsigned part) { return mode()&part; }
} // namespace d13
