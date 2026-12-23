#pragma once
#include "broad.hpp"

namespace nemo {
// Only input IDs drive depth. EOS is pinned by metadata validation in model.hpp.
struct ThinkTokens {
    int open=-1, close=-1, tools=-1;
    int result=-1; // ends a tool result; read by t2-broad only
    // One-based age includes the opening ID. Reopening restarts the ramp.
    int age(int parent,int id) const {
        return id==open ? 1 : active(parent!=0,id) ? parent+1 : 0;
    }
    bool active(bool parent,int id) const {
        return id==open || (parent && id!=close && id!=tools && id!=2);
    }
    // t2-broad only. age is id's own, from the function above.
    broad::Work work(const broad::Work& parent,int age,int id) const {
        return broad::ingest(parent,age,id,close,tools,result);
    }
};
} // namespace nemo
