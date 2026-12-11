"""Index only the original Q8_0 HC tensors. No model contents are exported."""
import sys
import gguf

reader = gguf.GGUFReader(sys.argv[1])
tensors = {t.name: t for t in reader.tensors}
for layer in range(40):
    for half in ('attn', 'ffn'):
        for part, k, m in [('down', 8192, 256), ('inject', 8192, 4), ('up', 256, 8192)]:
            name = f'blk.{layer}.hc_{half}_{part}.weight'
            t = tensors[name]
            if (t.tensor_type != gguf.GGMLQuantizationType.Q8_0 or tuple(t.shape) != (k, m)
                    or t.n_bytes != k * m // 32 * 34):
                raise ValueError(name)
            print(name, t.data_offset, t.n_bytes)
