#pragma once
// Included inside nemo::gdp_detail. D13: raw block-0 projections by token ID.
//
// Block 0 is a GDP and its input is the normalized embedding. Its six input
// projections, 60 MB of weights and the longest launch of the block, are thus
// a function of the ID alone: no position, history, bank or profile enters
// before prepare. Every stage-0 pass repeats them, three times per restart.
// Keep the raw rows and copy them back bit for bit; prepare and the
// recurrence run as before. Rewinds and misses never invalidate a row.
static_assert(architecture::graph.blocks[0].mixer == architecture::Mixer::GDP && !architecture::graph.blocks[0].moe);
constexpr int token_row = channels + heads + steps * heads + nv;
constexpr int token_grid = (token_row / 4 + 255) / 256;
static_assert(nq % 4 == 0 && nk % 4 == 0 && steps * nv % 4 == 0 && heads % 4 == 0 && nv % 4 == 0);

// A kept row is [qkv | decay | beta | gate], exactly what project writes.
__global__ void recall(const float4* __restrict__ raw, float4* __restrict__ qkv, float4* __restrict__ decay,
                       float4* __restrict__ beta, float4* __restrict__ gate) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= token_row / 4) return;
    const float4 v = raw[i];
    if (i < channels / 4) { qkv[i] = v; return; }
    i -= channels / 4;
    if (i < heads / 4) { decay[i] = v; return; }
    i -= heads / 4;
    if (i < steps * heads / 4) { beta[i] = v; return; }
    gate[i - steps * heads / 4] = v;
}

// The same rows out of a prefill tile, whose projections are separate planes.
// q8i gives one row the same bits for every tile size.
__global__ void remember(float4* __restrict__ bank, const int* __restrict__ slots,
                         const float4* __restrict__ q, const float4* __restrict__ k, const float4* __restrict__ v,
                         const float4* __restrict__ decay, const float4* __restrict__ beta,
                         const float4* __restrict__ gate) {
    const int t = blockIdx.y, slot = slots[t], out = blockIdx.x * 256 + threadIdx.x;
    if (slot < 0 || out >= token_row / 4) return;
    const float4* src = q;
    int i = out, n = nq / 4;
    if (i >= n) { i -= n; src = k; n = nk / 4;
        if (i >= n) { i -= n; src = v; n = steps * nv / 4;
            if (i >= n) { i -= n; src = decay; n = heads / 4;
                if (i >= n) { i -= n; src = beta; n = steps * heads / 4;
                    if (i >= n) { i -= n; src = gate; n = nv / 4; } } } } }
    bank[size_t(slot) * (token_row / 4) + out] = src[t * n + i];
}

// Owned by stage 0. Host metadata changes when a launch is queued; all rows
// are written and read on the stage stream, so its order is the only fence.
struct TokenRows {
    static constexpr int slots = 1024; // 72 MiB
    static_assert(slots >= 2 * tile_rows); // a tile cannot evict its own rows
    struct Row { float* raw = nullptr; bool ready = false; };
    float* bank;
    int* targets; // device: destination slot per row of the coming tile, or -1
    std::array<int, tile_rows> staged{};
    std::vector<int> slot_of, id_of;
    std::vector<uint64_t> used;
    uint64_t clock = 0;
    size_t hits = 0, fills = 0; // one-row passes only
    int next = -1;
    bool tile = false;

    explicit TokenRows(Layer& l)
        : bank(static_cast<float*>(l.reserve(size_t(slots) * token_row * sizeof(float)))),
          targets(static_cast<int*>(l.reserve(tile_rows * sizeof(int)))) { clear(); }
    void clear() {
        slot_of.assign(vocab, -1);
        id_of.assign(slots, -1);
        used.assign(slots, 0);
        next = -1;
        tile = false;
    }
    // The row of an ID. Not ready: the least recently used slot is now its own
    // and the caller must queue the projection into it.
    Row find(int id) {
        int slot = slot_of.at(id);
        const bool ready = slot >= 0;
        if (!ready) {
            slot = int(std::min_element(used.begin(), used.end()) - used.begin());
            if (id_of[slot] >= 0) slot_of[id_of[slot]] = -1;
            id_of[slot] = id;
            slot_of[id] = slot;
        }
        used[slot] = ++clock;
        return {bank + size_t(slot) * token_row, ready};
    }
    // Announce the next pass. plain(t) is false where an image row replaces
    // the embedding: that input does not belong to the ID.
    template<class Plain>
    void expect(bool on, const int* ids, int n, Plain plain, hipStream_t s) {
        next = -1;
        tile = false;
        if (!on) return;
        if (n == 1) {
            if (plain(0)) next = ids[0];
            return;
        }
        for (int t = 0; t < n; ++t)
            staged[t] = plain(t) && !find(ids[t]).ready ? slot_of[ids[t]] : -1;
        HIP_OK(hipMemcpyAsync(targets, staged.data(), n * sizeof(int), hipMemcpyHostToDevice, s));
        tile = true;
    }
    Row take() {
        if (next < 0) return {};
        const Row row = find(std::exchange(next, -1));
        ++(row.ready ? hits : fills);
        return row;
    }
    const int* take_tile() { return std::exchange(tile, false) ? targets : nullptr; }
};
