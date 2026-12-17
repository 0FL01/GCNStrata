"""Synthetic host test only. Compile the actual importer; no model, HIP or inference."""
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from compare import DSA, DENSE, selection

HERE = Path(__file__).resolve().parent
DS4 = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'ds4'
# ds4 allocation, real importer, then write native ds4 arrays in a different order.
code = '#include "ds4.c"\n' + (HERE/'ref.c').read_text().split('int main(')[0] + r'''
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
    int ids[2050];
    mistral5_ref_state_init(&s,2050);
    inject39(stdin,&s,ids);
    if(s.mtp_pos!=2046 || ids[2049]!=2049) abort();
    save(s.last_h,3072);
    for(int l=0;l<44;l++) {
        if(ds4_m5_is_gdp(l)) {
            save(s.gdp_q_hist[l],3*3072); save(s.gdp_k_hist[l],3*9216);
            save(s.gdp_v_hist[l],3*4608); save(s.gdp_state[l],24*128*64);
        } else if(ds4_m5_is_attn(l)) {
            save(s.kv_k[l],2050*256); save(s.kv_v[l],2050*256); save(s.idx_k[l],2050*128);
        }
    }
    save(s.mtp_kv_k,2050*256); save(s.mtp_kv_v,2050*256); save(s.mtp_idx_k,2050*128);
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
    with (root/'in').open('wb') as f, (root/'want').open('wb') as want:
        np.array([0x3933424e, 1, 2047, 2050, 44, 2046, *range(2050)], '<i4').tofile(f)
        hidden = rng.standard_normal(3072, dtype=np.float32)
        hidden.tofile(f)
        hidden.tofile(want)
        for l in range(45):
            if l < 44:
                np.array([l, 0 if l in DENSE else 2 if l in DSA else 1], '<i4').tofile(f)
            if l in DENSE:
                continue
            if l in DSA or l == 44:
                n = 2046 if l == 44 else 2047
                kv = rng.normal(size=(n, 512)).astype('<f2')
                ik = rng.normal(size=(n, 128)).astype('<f2')
                kv.tofile(f)
                ik.tofile(f)
                for x in (kv[:, :256], kv[:, 256:], ik):
                    np.pad(x.astype('<f4'), ((0, 2050-n), (0, 0))).tofile(want)
            else:
                planes = [rng.standard_normal((3, c), dtype=np.float32) for c in (3072, 9216, 4608)]
                np.concatenate(planes, axis=1).tofile(f)
                for x in planes:
                    x.tofile(want)
                m = rng.standard_normal((24, 128, 64), dtype=np.float32)
                m.transpose(0, 2, 1).tofile(f)
                m.tofile(want)
    with (root/'in').open('rb') as f, (root/'got').open('wb') as got:
        subprocess.run([exe], stdin=f, stdout=got, check=True)
    subprocess.run(['cmp', root/'got', root/'want'], check=True)
    print('layout byte-exact including zero tails; snapshot bytes', (root/'in').stat().st_size)
    g, c = root/'gpu', root/'cpu'
    g.mkdir()
    c.mkdir()
    a = rng.integers(-20, 20, 2050).astype('<f4')
    ids = np.argsort(-a, kind='stable')[:2048].astype('<u4')
    bits = a.view('<u4')
    np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000)).tofile(g/'keys05.u32')
    a.tofile(c/'score05.f32')
    ids.tofile(c/'sel05.u32')
    ids[::-1].tofile(g/'sel05.u32')
    x, y = selection(c, g, '', 5, 2050)
    np.testing.assert_array_equal(x, y)
    ids[0] = ids[1]
    ids.tofile(g/'sel05.u32')
    try:
        selection(c, g, '', 5, 2050)
    except ValueError as e:
        if 'invalid IDs' not in str(e):
            raise
    else:
        raise RuntimeError('duplicate ID not rejected')
