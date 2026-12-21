#pragma once
namespace nemo {
struct ThinkPhase {
    int age=0, rounds=0;
    enum Reply : int { none, calls, waiting, reading, ready } reply=none;
    bool late(bool feedback) const {
        return feedback ? reply==ready && age>128 : age>64;
    }
    float multiplier() const { return 1.f+0.25f*(rounds-1); }
};

// Only input IDs drive depth. EOS is pinned by metadata validation below.
struct ThinkTokens {
    int open=-1, close=-1, tools=-1;
    int inst_end=-1, result=-1, result_end=-1;
    // V15: one or more calls, EOS, one or more adjacent result blocks.
    // Count the batch once. No lookahead for a future (last) tool call.
    ThinkPhase advance(ThinkPhase p,int id,bool feedback) const {
        using P=ThinkPhase;
        if(feedback) {
            if(id==inst_end) return {};
            if(id==tools) return {0,p.rounds,P::calls};
            if(id==2) {
                if(p.reply==P::calls) return {0,p.rounds,P::waiting};
                return {};
            }
            if(id==result) {
                if(p.reply==P::waiting) return {0,p.rounds<4 ? p.rounds+1 : 4,P::reading};
                if(p.reply==P::ready) return {0,p.rounds,P::reading};
                return {};
            }
            if(id==result_end) {
                if(p.reply==P::reading) return {0,p.rounds,P::ready};
                return {};
            }
            if(p.reply!=P::ready) return p;
        }
        p.age=age(p.age,id);
        return p;
    }
    // One-based age includes the opening ID. Reopening restarts the ramp.
    int age(int parent,int id) const {
        return id==open ? 1 : active(parent!=0,id) ? parent+1 : 0;
    }
    bool active(bool parent,int id) const {
        return id==open || (parent && id!=close && id!=tools && id!=2);
    }
};

} // namespace nemo
