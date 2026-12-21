#!/usr/bin/env python3
"""Sparse stand-in for the 55 GB GGUF: exact directory, zero payload, 16 random
tag bytes per tensor (and per used embedding row). No weights are read."""
import os, random, struct, sys
START, SIZE = 5644320, 55168915904
PAT = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
def tensors():
    out = []; add = lambda n, t, *s: out.append((n, t, s)); F, Q, X = 0, 8, 39
    add("token_embd.weight", Q, 3072, 262144); add("output_wide_read.weight", F, 3); add("output_norm.weight", F, 3072); add("output.weight", Q, 3072, 262144)
    def attn(p):
        for n, t, *s in [("attn_q.weight", Q, 3072, 4096), ("attn_k.weight", Q, 3072, 256), ("attn_v.weight", Q, 3072, 256), ("attn_output.weight", Q, 4096, 3072), ("idx_q_norm.weight", F, 3072), ("idx_q_norm.bias", F, 3072), ("idx_wq_b.weight", Q, 3072, 512), ("idx_wk.weight", Q, 3072, 128), ("idx_k_norm.weight", F, 128), ("idx_k_norm.bias", F, 128), ("idx_weights.weight", Q, 3072, 4)]: add(p+n, t, *s)
    def moe(p):
        for n, t, *s in [("moe_sc_norm.weight", F, 3072), ("ffn_gate_inp.weight", F, 3072, 512), ("ffn_exp_probs_b", F, 512), ("moe_down_proj.weight", Q, 3072, 768), ("moe_up_norm.weight", F, 768), ("moe_up_proj.weight", Q, 768, 3072), ("ffn_up_shexp.weight", Q, 3072, 4096), ("ffn_down_shexp.weight", Q, 4096, 3072), ("ffn_up_exps.weight", X, 768, 4096, 512), ("ffn_down_exps.weight", X, 4096, 768, 512)]: add(p+n, t, *s)
    i = b = 0
    while i < len(PAT):
        p, c = f"blk.{b}.", PAT[i]; b += 1; e = PAT[i+1:i+2] == 'E'; i += 2 if e else 1
        if c != '-':
            for n in ("read", "write", "retain"): add(p+f"attn_{n}.weight", F, 3)
            add(p+"attn_norm.weight", F, 3072)
            if c == '*': attn(p)
            else:
                for n, t, *s in [("q", Q, 3072, 3072), ("k", Q, 3072, 9216), ("v", Q, 3072, 4608), ("decay", Q, 3072, 24), ("beta", Q, 3072, 72), ("gate", Q, 3072, 1536), ("out", Q, 1536, 3072), ("q_conv", F, 4, 3072), ("k_conv", F, 4, 9216), ("v_conv", F, 4, 4608), ("a_log", F, 24), ("dt_bias", F, 24), ("o_norm", F, 1536)]: add(p+f"gdp_{n}.weight", t, *s)
        if c != '-' and not e: continue
        for n in ("read", "write", "retain"): add(p+f"ffn_{n}.weight", F, 3)
        add(p+"ffn_norm.weight", F, 3072)
        if e: add(p+"moe_sc_read.weight", F, 3); moe(p)
        else: add(p+"ffn_up.weight", Q, 3072, 12288); add(p+"ffn_down.weight", Q, 12288, 3072)
    for n, t, *s in [("enorm.weight", F, 3072), ("hnorm.weight", F, 3072), ("eh_proj.weight", Q, 6144, 3072), ("shared_head_norm.weight", F, 3072), ("attn_norm.weight", F, 3072), ("ffn_norm.weight", F, 3072)]: add("mtp."+n, t, *s)
    attn("mtp."); moe("mtp."); return out
def main(path, tape):
    rnd = random.Random(5); st = lambda s: struct.pack('<Q', len(s))+s
    kv = [("general.architecture", "mistral5"), ("general.name", "NemoChonk-Nano-95B-A7B-Preview-MC-MXFP4-Q8_0"), ("mistral5.variant", "nano"), ("mistral5.hybrid_layer_pattern", PAT), ("mistral5.router_bias_space", "score"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "tekken"), ("general.quantized_by", "MonteCarlo"), ("general.license.name", "Mistral 5 Ecosystem Open-Weight License"), ("general.source.url", "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6"), ("general.description", "Native MXFP4 experts and Q8_0 dense weights with Monte Carlo block scale search. Requires ds4 Mistral 5 support.")]
    u = dict(block_count=44, embedding_length=3072, feed_forward_length=12288, context_length=1048576, expert_count=512, expert_used_count=10, expert_shared_count=1, expert_latent_dim=768, expert_feed_forward_length=4096, nextn_predict_layers=1)
    u.update({"attention.head_count": 16, "attention.head_count_kv": 1, "attention.key_length": 256, "attention.value_length": 256, "wide_residual.count": 3, "gdp.qk_head_count": 24, "gdp.v_head_count": 24, "gdp.qk_head_dim": 128, "gdp.v_head_dim": 64, "gdp.conv_kernel": 4, "gdp.num_householder": 3, "dsa.head_count": 4, "dsa.head_dim": 128, "dsa.top_k": 2048})
    f = {"attention.layer_norm_rms_epsilon": 1e-5, "wide_residual.max_forget": .1, "gdp.decay_lower_bound": 0., "expert_weight_scale": 3.16, "squared_relu_tanh_clamp_scale": 16.}
    meta = [st(k.encode())+struct.pack('<I', 8)+st(v.encode()) for k, v in kv]
    meta += [st(b"mistral5."+k.encode())+struct.pack('<II', 4, v) for k, v in u.items()]+[st(b"mistral5."+k.encode())+struct.pack('<If', 6, v) for k, v in f.items()]
    meta += [st(k)+struct.pack('<II', 4, v) for k, v in [(b"tokenizer.ggml.tekken_special_count", 1000), (b"tokenizer.ggml.bos_token_id", 1), (b"tokenizer.ggml.eos_token_id", 2)]]
    meta.append(st(b"tokenizer.ggml.merges")+struct.pack('<IIQ', 9, 8, 0))
    T, off, d, tags = tensors(), 0, [], []
    for n, t, s in T:
        c = 1
        for x in s: c *= x
        b = c*4 if t == 0 else c//32*(34 if t == 8 else 17)
        d.append(st(n.encode())+struct.pack('<I', len(s))+struct.pack(f'<{len(s)}Q', *s)+struct.pack('<IQ', t, off)); tags.append((n, off, min(16, b))); off = (off+b+31)//32*32
    assert len(T) == 1139 and off == SIZE-START, (len(T), off, SIZE-START)
    special = {3: "[/INST]", 4: "[/TOOL_RESULTS]", 5: "[THINK]", 6: "[/THINK]", 7: "[TOOL_CALLS]", 8: "[ARGS]"}
    fixed = 24+sum(map(len, meta))+len(st(b"tokenizer.ggml.tokens"))+16+sum(map(len, d))
    # ASCII below 131072, foreign above: committed foreign IDs keep full-vocabulary drafts.
    names = [special.get(i, f"<{i}>").encode() if i < 1000 else ((b'a' if i < 131072 else '\u0436'.encode())+str(i).encode()) for i in range(262144)]
    pad = START-8-fixed-sum(8+len(x) for x in names); names[-1] += b'z'*pad; assert pad >= 0
    head = struct.pack('<IIQQ', 0x46554747, 3, 1139, len(meta)+1)+b''.join(meta)+st(b"tokenizer.ggml.tokens")+struct.pack('<IIQ', 9, 8, 262144)+b''.join(map(st, names))+b''.join(d)
    assert 0 <= START-len(head) < 32
    with open(path, 'wb') as o:
        o.truncate(SIZE); o.write(head)
        for n, a, b in tags:
            if n == "output.weight":
                for q in range(4): o.seek(START+a+q*65536*3264); o.write(struct.pack('<Q', 0x4e454d4f4844 << 16 | q))
                continue
            t = bytearray(rnd.randbytes(b))
            if n.endswith("ffn_gate_inp.weight"):
                for j in range(0, b, 4): t[j] = t[j+1] = 0
            o.seek(START+a); o.write(t)
            if n.endswith("gdp_k.weight"): o.seek(START+a+3072*3264); o.write(rnd.randbytes(18))  # first moved row (NEMO_SPLIT_GDP)
            if n == "token_embd.weight":
                for i in sorted(set(tape)): o.seek(START+a+i*3264); o.write(rnd.randbytes(16))
if __name__ == '__main__': main(sys.argv[1], [int(x) for x in open(sys.argv[2]).read().split()])
