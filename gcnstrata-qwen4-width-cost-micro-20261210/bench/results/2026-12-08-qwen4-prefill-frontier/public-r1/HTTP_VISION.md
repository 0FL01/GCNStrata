# R1 HTTP, vision and production qualification

**R1 is qualified and selected as the new production baseline.** The actual
running executable matches source `20f1deab2a8a4a180417363cc766913a901f1d10` and ELF SHA256
`5884471adc7c97cd26f26bbf8cde046ffcb5ad921cd4d569b21f1783d81523ce`. The preceding [native checkpoint](native.json),
[isolated HTTP/vision receipt](http-vision.json) and
[production receipt](production.json) cover different acceptance boundaries.

## Production-policy comparison

The isolated service comparison uses the previously selected executable from
source `7a8d4a225edc3db5c2ac1bb0c9e30ef43e8fd155` / ELF SHA256 `719875aa6cc6cd7362173806a2e0b2b77ad5a83516fb3973fecb23f8b44b7ecd` as the baseline.
Its startup pipe remains implicit 0. R1 uses explicit 512 plus the qualified
optimization bundle. Both keep prompt-cache0, INT8 KV, all 10240 experts resident,
four pipeline owners, context capacity 350000 and decode spec4/max_t4. The startup
pipe is a cost ratio, not a fixed token chunk size. Primary requests omit the
HTTP pipe override. This measures the combined executable and policy change;
the matched native receipt separately controls the policy for attribution.

Inputs come from fourteen public source/documentation files, with the actual
renderer/tokenizer and a 32-token neutral calibration tail. The primary 32K/64K
inputs are identical across variants and have no reused prefix. Each is run
twice with 128 generated tokens. These are medians of the reported native rates:

- 32K: 1819.5 → 2269.1 PP
  (+24.71%).
- 64K: 2217.8 → 2629.8 PP
  (+18.58%).

The repeated rates and elapsed times remain visible in the numeric receipt;
first-use costs are included. Output/usage and draft counters match for all
five paired requests. HTTP output parity refers to the returned response;
exact generated-token-ID parity remains the separate native-suite claim.

A separate 32K request completes all 1024 generated tokens in both variants.
Reported decode rate is 69.5 t/s in both. The more precise change computed from
native elapsed decode time is -0.104%.
This is a 1024-token guard, not an unbounded-duration decode claim. The candidate
also passes three 8K controls: inherit 512, override 0, inherit 512 again, with
identical outputs and native dispatch observations. The isolated text suite
contains 13 requests; none stream expert blobs or reuse prompt tokens.

## Actual production result

After selection, the live service passes eight HTTP requests and one image
request against the qualified isolated R1 reference. Every primary/decode
request reproduces at least 95% of its isolated prefill rate; the 1024-token
decode guard also passes the 97% rate floor. Inputs, returned outputs, usage
and draft counters match. Runtime observations retain 350000 context capacity,
10240 resident experts, INT8 KV and four owners, with zero streamed expert
blobs, prompt reuse or reasoning recovery events in this qualification.

Live primary PP medians are **2279.4 at 32K** and
**2628.1 at 64K**. Live 32K samples are
2224.7/2334.1; 64K samples are
2629.7/2626.5.
The live 1024-token decode guard reports 69.5 t/s and changes elapsed-time throughput
by +0.115% against isolated R1.
The override 0/reset sequence passes on the live service as well.

The running ELF, readiness, context, authentication and vision availability
were checked against the selected qualification. The previous qualified
Qwen4 baseline is retained for explicit recovery. Operational bindings and
full selection/recovery evidence remain private; no such details are needed
to interpret these public result fields.

## Vision proof and limits

A fixed synthetic 224×224 red image is submitted through the actual image
request path. Each tested service identifies the expected color. The retained
CPU encoder produces 49 image tokens and finite nonzero embeddings. Replacing
one image placeholder expands 43 input tokens to 91; native input accounting
matches and the native read observation covers at least the embedding payload.
Embeddings, input, output and usage match first across baseline/R1 and then
between isolated R1 and live R1. Each image request generates 32 tokens.

This is a functional vision smoke, not a vision performance benchmark or broad
quality claim. It adds no first-logit or complete-physical-state assertion.
The 4000 PP research direction remains open. Subsequent experiments should use
the qualified R1 binary and the stated policy as their new baseline.
