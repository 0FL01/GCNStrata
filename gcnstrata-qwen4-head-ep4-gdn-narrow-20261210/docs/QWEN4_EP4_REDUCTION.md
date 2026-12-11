# Explicit EP4 local accumulation and rank reduction

This component supports the first Qwen4 head/whole-expert EP4 discriminator.
It is not connected to the runtime or its CMake target. The admitted geometry
is N2048, top8, T1..512, four whole-expert owners `expert_id % 4`.

`qwen4_ep4_accumulate_top8` consumes unweighted Down results in original
`[token][slot][column]` order. Each owner reads only its own slots. The first
owned product rounds to FP32; subsequent owned products use FP32 FMA in
ascending original slot order. An owner with no routes writes positive zero.
This defines `qwen4-ep4-top8-firstmul-fma-v1`. It does not require equality to
the historical eight-slot MMQ sum. A grouped expert plan may write its Down
results directly to original slots in a rank-local buffer. Only the resulting
T×2048 partial needs to be exchanged; no all-gather of expert slot results is
required by this primitive.

`qwen4_ep4_reduce4` defines `qwen4-ep4-f32-pairtree-v1`: three separately rounded
FP32 additions in the fixed tree `((p0+p1)+(p2+p3))`. Inactive mask bits supply
positive zero without reading the corresponding pointer. QSA2 producers on
ranks1/2 use mask6; GDN4 and MoE use mask15. Inactive nonnull buffers may contain
stale values. The shared expert is excluded from both primitives and must be
added exactly once by the caller after rank reduction.

Both interfaces use explicit 64-bit element strides, check complete extents
and address overflow, reject active output aliasing, and require an ordered
nonnull stream. They allocate no storage, do not synchronize, and do not manage
peer access or completion events. The caller owns valid route IDs, device
placement, stream/event joins, and buffer lifetime. Local slot buffers must
cover eight complete slot strides for each token, including final padding.

## Evidence and remaining scope

The CPU fixture test passed ten cases across T1/2/3/8/512, checking 15,081,472
oracle words. Exact cancellation cases distinguish original slot order from
reverse order and FP32 FMA from separately rounded products. Empty owners are
positive zero. Unowned slots and padding contain NaNs or canaries.

The standalone HIP component compiles for gfx906 with the exact project SDK.
Its device probe contains an independent serial GPU oracle, a host FMA oracle,
full output/padding/input comparisons, noncontiguous routes, empty ranks,
inactive NaN pointers for mask6, all-null mask0, overflow/alias admission, and
A/B/A replays of the same captured graph. Initial allocation poison is joined
before nonblocking-stream use. **The probe has not executed on hardware.** CPU
and build checks establish no speed, complete-layer, quality, or runtime claim.
Hardware execution must use the campaign worker and an independently reviewed
immutable packet. Shared-output-once and transport correctness still need the
complete-layer consumer gate.
