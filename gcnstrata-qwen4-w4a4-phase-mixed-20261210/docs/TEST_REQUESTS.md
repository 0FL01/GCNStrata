# Qualification requests

The maintained hardware target is gfx906 and the two target families are Qwen4Exp and Inkling-2-Mini. Read the [goal map](goals/README.md) and [ledger](goals/ledger.md) for current hypotheses and their conditions; this page does not create a second status ledger.

For cleanup and dependency changes, qualify both engines' real compile/link graph and role-aware model admission. Device gates must bind the actual source/ELF/toolchain, mixed quantization, target/drafter/tokenizer, topology, context, placement and session configuration. The [operations guide](OPERATIONS.md) distinguishes the observed Qwen profile from stored Inkling qualification.

Changes to arithmetic require exact comparisons where the existing contract is exact. Changes to scheduling, allocation or session behavior require raw IDs and committed state, SAVE/RESTORE, STOP/drain, cold/warm cache reuse, speculation and affected adaptive placement. Count actual route executions and preserve failures/refusals. Long-context admission alone is not a long-context test.

Use CPU tests and isolated builds to resolve source/configuration/lifecycle questions before scarce device time. Run device work only through the current guarded slot, without interrupting active requests or bypassing identity drift. Describe blocked gates precisely; never substitute CPU results for GPU parity or performance.

Report results using [COMMUNITY_BENCHMARKS](COMMUNITY_BENCHMARKS.md). Out-of-scope hardware/model performance is not needed to justify their product removal.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/TEST_REQUESTS.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
