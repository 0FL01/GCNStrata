// Appended to ds4.c by build.sh. Native little endian Linux, IEEE half/float.
enum { LIMIT36=4097, TOP36=2048, IL36=5 };
static float x36[3072], q36[4096], kv36[512], ik36[128], iq36[512], iw36[4], o36[4096], y36[3072];
static float cache36[LIMIT36][512], index36[LIMIT36][128], sc36[LIMIT36];
static uint32_t keys36[LIMIT36], ids36[TOP36];
static void read36(FILE *f, void *p, size_t n) {
    if(fread(p,1,n,f)!=n) ds4_die("short capture");
}
static void half36(FILE *f,float *dst,int n) {
    _Float16 row[512];
    read36(f,row,n*sizeof *row);
    for(int i=0;i<n;i++) {
        dst[i]=row[i];
        if(!isfinite(dst[i])) ds4_die("nonfinite history");
    }
}
static void compare36(const char *label,const float *cpu,const float *gpu,int n) {
    double d2=0,r2=0,peak=0;
    for(int i=0;i<n;i++) {
        double r=cpu[i], d=r-gpu[i];
        if(!isfinite(d)) ds4_die("nonfinite comparison");
        d2+=d*d; r2+=r*r; peak=fmax(peak,fabs(d));
    }
    printf("  %-15s relL2=%.9g maxAbs=%.9g refL2=%.9g\n",label,sqrt(d2/fmax(r2,1e-60)),peak,sqrt(r2));
}
static int rank36(const void *a,const void *b) {
    int i=*(const int*)a,j=*(const int*)b;
    return keys36[i]==keys36[j]? i-j : keys36[i]>keys36[j]?-1:1;
}
static void selector36(int n) {
    int order[LIMIT36], gpu[LIMIT36]={0}, ref[LIMIT36]={0};
    for(int j=0;j<n;j++) {
        order[j]=j;
        uint32_t u=keys36[j] ^ (keys36[j]>>31 ? 0x80000000u : UINT32_MAX);
        memcpy(sc36+j,&u,4);
    }
    compare36("index_scores",ref_sc,sc36,n);
    qsort(order,n,sizeof *order,rank36);
    int overlap=0;
    for(int i=0;i<TOP36;i++) {
        if(ids36[i]>=(unsigned)n || gpu[ids36[i]]++) ds4_die("duplicate or noncausal GPU ID");
        if(ref_ids[i]>=(unsigned)n || ref[ref_ids[i]]++) ds4_die("bad ds4 ID");
    }
    for(int i=0;i<TOP36;i++) {
        if(!gpu[order[i]]) ds4_die("GPU selector disagrees with sorted GPU keys");
        overlap+=gpu[ref_ids[i]];
    }
    const float cut=ref_sc[ref_ids[TOP36-1]];
    float worst=0;
    for(int j=0;j<n;j++) if(gpu[j]!=ref[j]) worst=fmaxf(worst,fabsf(ref_sc[j]-cut));
    printf("  causal_unique=yes exact_gpu_topk=yes ds4_overlap=%d/2048 self_gpu=%d self_ds4=%d ds4_cut=%.9g max_disputed_distance_from_cut=%.9g\n",overlap,gpu[n-1],ref[n-1],cut,worst);
}
// Condition only this extra control on actual GPU Q, IDs and rounded KV.
static void mqa36(void) {
    float out[4096];
    for(int h=0;h<16;h++) {
        double logits[TOP36], peak=-INFINITY, den=0, acc[256]={0};
        for(int i=0;i<TOP36;i++) {
            double dot=0;
            for(int d=0;d<256;d++) dot+=(double)q36[h*256+d]*cache36[ids36[i]][d];
            logits[i]=dot/16; peak=fmax(peak,logits[i]);
        }
        for(int i=0;i<TOP36;i++) {
            double a=exp(logits[i]-peak); den+=a;
            for(int d=0;d<256;d++) acc[d]+=a*cache36[ids36[i]][256+d];
        }
        for(int d=0;d<256;d++) out[h*256+d]=(float)(acc[d]/den);
    }
    compare36("same_ids_fp64",out,o36,4096);
}
static void replay36(const ds4_model *m,const ds4_weights *w,const char *path) {
    FILE *f=fopen(path,"rb");
    if(!f) ds4_die_errno("opening",path);
    uint32_t hdr[4];
#define GET36(a) read36(f,a,sizeof(a))
    GET36(hdr);
    if(hdr[0]!=0x36335344 || hdr[1]!=1 || hdr[2]!=IL36 || hdr[3]<2047 || hdr[3]>=LIMIT36) ds4_die("bad capture header");
    int pos=hdr[3], n=pos+1;
    GET36(x36); GET36(q36); GET36(kv36); GET36(ik36);
    for(int j=0;j<n;j++) half36(f,cache36[j],512);
    for(int j=0;j<n;j++) half36(f,index36[j],128);
    if(n>TOP36) {
        GET36(iq36); GET36(iw36); read36(f,keys36,n*4); GET36(ids36);
    } else for(int i=0;i<n;i++) ids36[i]=i;
    GET36(o36); GET36(y36);
#undef GET36
    if(fgetc(f)!=EOF || ferror(f)) ds4_die("bad capture length");
    fclose(f);
    printf("%s blk=5 pos=%d causal_n=%d\n",path,pos,n);
    mistral5_ref_state st={.cap=n};
    float *k=st.kv_k[IL36]=xcalloc(n,256*sizeof(float));
    float *v=st.kv_v[IL36]=xcalloc(n,256*sizeof(float));
    float *ik=st.idx_k[IL36]=xcalloc(n,128*sizeof(float));
    for(int j=0;j<pos;j++) {
        memcpy(k+j*256,cache36[j],256*4); memcpy(v+j*256,cache36[j]+256,256*4);
        memcpy(ik+j*128,index36[j],128*4);
    }
    float y[3072];
    mistral5_ref_attention(m,&w->layer[IL36],IL36,&st,x36,pos,y);
    compare36("Q",ref_q,q36,4096);
    compare36("K_raw",k+pos*256,kv36,256);
    compare36("V_raw",v+pos*256,kv36+256,256);
    compare36("idxK_raw",ref_ik,ik36,128);
    compare36("K_cache",k+pos*256,cache36[pos],256);
    compare36("V_cache",v+pos*256,cache36[pos]+256,256);
    compare36("idxK_cache",ik+pos*128,index36[pos],128);
    if(n>TOP36) {
        compare36("idxQ",ref_iq,iq36,512); compare36("idxW",ref_iw,iw36,4);
        selector36(n);
    }
    compare36("MQA_ds4",ref_o,o36,4096);
    compare36("WO_ds4",y,y36,3072);
    mqa36();
    free(k); free(v); free(ik);
}
int main(int argc,char **argv) {
    if(argc<3) ds4_die("usage: check MODEL.gguf CAPTURE.ds36 [...]");
    static ds4_model m;
    static ds4_weights w;
    model_open(&m,argv[1],false,false);
    config_validate_model(&m);
    if(!ds4_model_is_mistral5() || DS4_N_EMBD!=3072 || DS4_N_HEAD!=16 || DS4_N_HEAD_DIM!=256 || DS4_N_HEAD_KV!=1 ||
       !ds4_m5_is_attn(IL36) || g_ds4_m5.dsa_n_head!=4 || g_ds4_m5.dsa_head_dim!=128 || g_ds4_m5.dsa_top_k!=TOP36)
        ds4_die("expected Mistral5 Nano DSA");
    weights_bind(&w,&m,false,0,UINT32_MAX,true,false);
    for(int i=2;i<argc;i++) replay36(&m,&w,argv[i]);
    ds4_threads_shutdown(); model_close(&m);
    return 0;
}
