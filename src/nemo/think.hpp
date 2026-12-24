#pragma once

namespace nemo {

// Only input IDs drive depth. EOS is pinned by Model's metadata validation.
struct ThinkTokens {
    int open=-1, close=-1, tools=-1;
    // One-based age includes the opening ID. Reopening restarts the ramp.
    int age(int parent,int id) const {
        return id==open ? 1 : active(parent!=0,id) ? parent+1 : 0;
    }
    bool active(bool parent,int id) const {
        return id==open || (parent && id!=close && id!=tools && id!=2);
    }
};

} // namespace nemo
