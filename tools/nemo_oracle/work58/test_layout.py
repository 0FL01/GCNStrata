"""Synthetic host test only. Compile the actual importer; no model, HIP or inference."""
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from compare import DSA, DENSE, HEADER, STATE_BYTES, END, selection
import hashlib
import io
from contextlib import redirect_stdout

HERE = Path(__file__).resolve().parent
DS4 = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'ds4'
# Shrink only the number of cache rows and IDs for the importer round trip.
assert HEADER == [0x3933424e, 1, 349997, 350000, 44, 349996] and STATE_BYTES == 4065030712

code = '#include "ds4.c"\n' + (HERE/'ref.c').read_text().split('int main(')[0].replace('END58=350000', 'END58=11') + r'''
static void save(const float *x,int n) { if(fwrite(x,4,n,stdout)!=n) abort(); }
int main(void) {
    g_ds4_shape=DS4_SHAPE_MISTRAL5_NANO;
    g_ds4_shape.n_nextn_predict=1;
    g_ds4_m5=(ds4_mistral5_cfg){.n_blocks=44,.gdp_qk_head=24,.gdp_v_head=24,
        .gdp_qk_head_dim=128,.gdp_v_head_dim=64,.gdp_conv_kernel=4,.gdp_num_householder=3,
        .dsa_n_head=4,.dsa_head_dim=128,.dsa_top_k=2048};
    for(int l=0;l<44;l++) g_ds4_m5.block[l].mixer='M';
    int a[]={5,9,14,19,24,29,34,38},d[]={1,3,41,43};
    for(int l=0;l<8;l++) g_ds4_m5.block[a[l]].mixer='*';
    for(int l=0;l<4;l++) g_ds4_m5.block[d[l]].mixer=0;
    mistral5_ref_state s;
    int ids[11];
    mistral5_ref_state_init(&s,11);
    inject58(stdin,&s,ids);
    if(s.mtp_pos!=7 || ids[10]!=10) abort();
    save(s.last_h,3072);
    for(int l=0;l<44;l++) {
        if(ds4_m5_is_gdp(l)) {
            save(s.gdp_q_hist[l],3*3072); save(s.gdp_k_hist[l],3*9216);
            save(s.gdp_v_hist[l],3*4608); save(s.gdp_state[l],24*128*64);
        } else if(ds4_m5_is_attn(l)) {
            save(s.kv_k[l],11*256); save(s.kv_v[l],11*256); save(s.idx_k[l],11*128);
        }
    }
    save(s.mtp_kv_k,11*256); save(s.mtp_kv_v,11*256); save(s.mtp_idx_k,11*128);
    mistral5_ref_state_free(&s);
}
'''
with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    root = Path(tmp)
    exe = root/'layout'
    subprocess.run(['gcc', '-x', 'c', '-', '-I', DS4, '-DDS4_NO_GPU', '-std=gnu11', '-O1',
                    '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections', '-pthread',
                    '-lm', '-o', exe], input=code.encode(), check=True)
    rng = np.random.default_rng(39)
    want = hashlib.sha256()
    with (root/'in').open('wb') as f:
        np.array([0x3933424e, 1, 8, 11, 44, 7, *range(11)], '<i4').tofile(f)
        hidden = rng.standard_normal(3072, dtype=np.float32)
        hidden.tofile(f)
        want.update(hidden)
        for l in range(45):
            if l < 44:
                np.array([l, 0 if l in DENSE else 2 if l in DSA else 1], '<i4').tofile(f)
            if l in DENSE:
                continue
            if l in DSA or l == 44:
                n = 7 if l == 44 else 8
                kv = rng.normal(size=(n, 512)).astype('<f2')
                ik = rng.normal(size=(n, 128)).astype('<f2')
                kv.tofile(f)
                ik.tofile(f)
                for x in (kv[:, :256], kv[:, 256:], ik):
                    want.update(np.pad(x.astype('<f4'), ((0, 11-n), (0, 0))))
            else:
                planes = [rng.standard_normal((3, c), dtype=np.float32) for c in (3072, 9216, 4608)]
                np.concatenate(planes, axis=1).tofile(f)
                for x in planes:
                    want.update(x)
                m = rng.standard_normal((24, 128, 64), dtype=np.float32)
                m.transpose(0, 2, 1).tofile(f)
                want.update(m)
    got = hashlib.sha256()
    with (root/'in').open('rb') as f, subprocess.Popen([exe], stdin=f, stdout=subprocess.PIPE) as proc:
        for chunk in iter(lambda: proc.stdout.read(1 << 20), b''):
            got.update(chunk)
        if proc.wait() or got.digest() != want.digest():
            raise RuntimeError('layout mismatch')
    print('layout byte-exact including zero tails; reduced fixture bytes', (root/'in').stat().st_size)
    g, c = root/'gpu', root/'cpu'
    g.mkdir()
    c.mkdir()
    a = rng.integers(-20, 20, END).astype('<f4')
    ids = np.argsort(-a, kind='stable')[:2048].astype('<u4')
    bits = a.view('<u4')
    np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000)).tofile(g/'keys05.u32')
    a.tofile(c/'score05.f32')
    ids.tofile(c/'sel05.u32')
    ids[::-1].tofile(g/'sel05.u32')
    x, y = selection(c, g, '', 5, END)
    np.testing.assert_array_equal(x, y)
    # Force the last context row into just one of the two stable top-k sets.
    gpu = a.copy()
    gpu[-1] = -100 if END-1 in ids else 100
    bits = gpu.view('<u4')
    np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000)).tofile(g/'keys05.u32')
    ids = np.argsort(-gpu, kind='stable')[:2048].astype('<u4')
    ids.tofile(g/'sel05.u32')
    with redirect_stdout(io.StringIO()) as report:
        x, y = selection(c, g, '', 5, END)
    assert 'overlap=2047/2048' in report.getvalue() and '349999' in report.getvalue()
    np.testing.assert_array_equal(y, gpu)
    print(report.getvalue(), end='')
    ids[0] = ids[1]
    ids.tofile(g/'sel05.u32')
    try:
        selection(c, g, '', 5, END)
    except ValueError as e:
        if 'invalid IDs' not in str(e):
            raise
    else:
        raise RuntimeError('duplicate ID not rejected')
