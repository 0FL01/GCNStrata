# Bounded actual Q8 counter discriminator

`q8_pmc_probe` reconstructs the production shared-down Q8_1 activation by running
the unchanged shared expert path on leading rows of an actual verifier capture.
It uses actual layer32 shared weights (K512, M2048), and compares explicit R2/global
and R1/LDS variants with the existing fullword result. It verifies input and weight
immutability, output parity and canaries. No runtime dispatch changes are included.

Only eight graph kernel nodes execute inside a ROCTx selected region. Allocation,
weight copies, warmups and a 64 MiB eviction read are outside that region. The first
dispatch follows that read and the following seven reuse the same buffers. This
does not prove a cold HBM state; per-dispatch read traffic determines the observed
cache behavior. T5 uses the first five actual T8 rows, explicitly as a component
width discriminator. There are no tiled synthetic activations.

`run_q8_pmc.py` requires a pinned packet, the current selected research lease and
its fresh target witness. The packet includes the reviewed EP lock/target helper
and K-quant environment/loader/owned-process cleanup helper. It checks actual
provider paths and hashes before launch and the live HIP/HSA/COMGR/libc/ROCTx
providers afterward. The parent owns queueing; the wrapper does not acquire a
lease or change a service.

Run separate HBM, SQ and LDS counter groups. HBM read bytes include **both** EA and
EA1: each interface contributes `32 * requests32 + 64 * (requestsAll - requests32)`.
Raw rows and per-counter instance counts are retained. Exactly eight complete
target dispatches are required. SQ wave counts are not an occupancy measurement;
diagnostic profiler timing is not clean decode throughput.

Example packet invocation (identities must come from the current staged packet):

```sh
python3 run_q8_pmc.py --manifest-sha256 HASH \
  --lease-plan CURRENT_PLAN --lease-plan-sha256 CURRENT_PLAN_HASH \
  --target-pin CURRENT_TARGET_WITNESS --out NEW_OWNED_DIRECTORY \
  --device 0 --width 8 --rows 1 --lds 1 --group hbm
```

An installed ROCprofiler-SDK with selected-regions support, ROCTx headers/library,
the actual target, complete capture, immutable native64 object and original406
kernel/core archives are the component build dependencies. A manifest pins their
exact bytes. The optional CMake target is excluded from the normal engine build.
