# DS36 — offline lab only, 584d45ae, MC, FP16 cache

Build the usual `strata-nemo` lab target. Do not deploy. Use the same full MC GGUF for both processes, same host architecture (little-endian Linux, GCC with `_Float16`). The patch only observes single-row block 5 after DSA completes and before residual writeback. X is the normalized mixer input, not a token embedding. Prefix rows remain intact; the current cache row is included separately in comparisons. Synchronization invalidates timing. Never use live prompts or commit captures.

From this directory, with lab executable and a whitespace-separated public prose Tekken token file (at least 4095 IDs including any desired BOS):

```sh
bash build.sh /path/to/ds4
python3 capture.py "$LAB_ELF" "$MC" prose.ids edge 2047
python3 capture.py "$LAB_ELF" "$MC" prose.ids long 4095
./check "$MC" edge/*.ds36 long/*.ds36
```

Each invocation starts cold and disables MTP; use new directories. First run: 2047 prompt tokens plus greedy single-token steps at zero-based 2047 (dense), 2048 and 2049 (sparse). Second: 4095 prompt tokens plus 4095 and 4096 (roughly half excluded). Separate prompts, not one trajectory. No benchmark or service changes. `NEMO_DS36` is set by the script; existing files are rejected. For manual use disable NEMO_MTP entirely, including `=0`.

`build.sh` checks pinned ds4 SHA, adds memcpy/score observation only in compiler input. `check` maps weights as in nemo_oracle; it runs original `mistral5_ref_attention` once per file, never forward_token. Only positions < pos are imported from GPU (half→float); ds4 computes current Q/K/V, normalized index key, index projections, scores, stable selection, attention and WO with its own FP32 current row. Thus this does **not** independently validate earlier KV, upstream normalization, batch path, full logits or retrieval quality. FP16 rounding on current row and accumulation order can shift close ties. Compare ID sets, not array order (ds4 ranks by score, GPU compacts). Inspect overlap, disputed distance from CPU cutoff and relL2/maxAbs for all stages, especially MQA_ds4 and WO_ds4. Near-zero reference norms need absolute errors. Separate controls: exact sorted GPU keys with ascending ID ties vs emitted set, and double-precision MQA on actual GPU Q, rounded KV and emitted IDs (result rounded to float). Dense IDs are implicit. Invalid sizes, nonfinite data in comparisons/history, invalid IDs or incorrect GPU-key selection fail; no invented numeric pass threshold. Exit 0 alone is not numerical qualification.
