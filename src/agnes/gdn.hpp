#pragma once
#include "agnes.hpp"

namespace agnes {
// Compact, device-to-device checkpoint for ONE logical layer. pos is the
// number of consumed tokens, any valid prefix of the last verify included.
// Save is non-destructive. Restore at the same pos; only this prefix remains
// valid. Use the layer stream and disjoint device buffers: 256-byte aligned
// state, 16-byte aligned snapshot.
size_t gdn_snapshot_bytes();
void gdn_save(hipStream_t stream, int pos, const void* state, void* snapshot);
void gdn_restore(hipStream_t stream, int pos, void* state, const void* snapshot);
}
