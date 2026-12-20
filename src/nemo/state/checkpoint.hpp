#pragma once
// Included inside nemo after Stage and PinnedAlloc. A checkpoint belongs
// to the active lineage: valid KV/index/MTP rows stay on their owners.
struct Checkpoint {
    int pos;
    std::vector<float,PinnedAlloc<float>> state;
    std::vector<float> scores, hidden;
};
#include "layout.hpp"
