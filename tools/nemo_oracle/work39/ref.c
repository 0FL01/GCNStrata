// Appended to ds4.c, little-endian Linux. No reads of the GPU suffix.
_Static_assert(sizeof(_Float16)==2 && sizeof(float)==4 && sizeof(int)==4,"unsupported host");
enum { PRE39=2047, END39=2050, Q39=3072, K39=9216, V39=4608, C39=16896, S39=24*128*64 };
static void dump39(unsigned pos,const char *tag,int il,const void *ptr,unsigned words) {
    char path[80];
    const char *ext=!strcmp(tag,"sel")?"u32":"f32";
    if(il<0) snprintf(path,sizeof path,"p%u_%s.%s",pos,tag,ext);
    else snprintf(path,sizeof path,"p%u_%s%02d.%s",pos,tag,il,ext);
    FILE *f=fopen(path,"wbx");
    if(!f || fwrite(ptr,4,words,f)!=words || fclose(f)) ds4_die_errno("writing",path);
}
static void read39(FILE *f,void *dst,size_t bytes) {
    if(fread(dst,1,bytes,f)!=bytes) ds4_die("short bridge39 snapshot");
}
static void floats39(FILE *f,float *dst,size_t n) {
    read39(f,dst,n*4);
    for(size_t i=0;i<n;i++) if(!isfinite(dst[i])) ds4_die("nonfinite GDP or hidden");
}
static void half39(FILE *f,float *dst,int n) {
    _Float16 row[256];
    read39(f,row,2*n);
    for(int i=0;i<n;i++) {
        dst[i]=row[i];
        if(!isfinite(dst[i])) ds4_die("nonfinite cache");
    }
}
static void cache39(FILE *f,int n,float *k,float *v,float *ik) {
    if(!k || !v || !ik) ds4_die("expected DSA cache");
    for(int t=0;t<n;t++) {
        half39(f,k+t*256,256);
        half39(f,v+t*256,256);
    }
    for(int t=0;t<n;t++) half39(f,ik+t*128,128);
}
static void gdp39(FILE *f,mistral5_ref_state *s,int l) {
    for(int t=0;t<3;t++) {
        floats39(f,s->gdp_q_hist[l]+t*Q39,Q39);
        floats39(f,s->gdp_k_hist[l]+t*K39,K39);
        floats39(f,s->gdp_v_hist[l]+t*V39,V39);
    }
    float head[64][128];
    for(int h=0;h<24;h++) {
        for(int j=0;j<64;j++) floats39(f,head[j],128);
        for(int i=0;i<128;i++) for(int j=0;j<64;j++)
            s->gdp_state[l][(h*128+i)*64+j]=head[j][i];
    }
}
static void inject39(FILE *f,mistral5_ref_state *s,int *ids) {
    const int expected[]={0x3933424e,1,PRE39,END39,44,PRE39-1};
    int header[6];
    read39(f,header,sizeof header);
    if(memcmp(header,expected,sizeof header)) ds4_die("bad bridge39 header");
    read39(f,ids,END39*4);
    for(int t=0;t<END39;t++) if(ids[t]<0 || ids[t]>=262144) ds4_die("bad ID");
    floats39(f,s->last_h,Q39);
    int ng=0,na=0;
    for(int l=0;l<44;l++) {
        int record[2];
        read39(f,record,sizeof record);
        int kind=ds4_m5_is_gdp(l)?1:ds4_m5_is_attn(l)?2:0;
        if(record[0]!=l || record[1]!=kind) ds4_die("wrong layer or mixer");
        if(kind==1) { gdp39(f,s,l); ng++; }
        if(kind==2) { cache39(f,PRE39,s->kv_k[l],s->kv_v[l],s->idx_k[l]); na++; }
    }
    if(ng!=32 || na!=8) ds4_die("unexpected GDP/DSA count");
    s->mtp_pos=PRE39-1;
    cache39(f,s->mtp_pos,s->mtp_kv_k,s->mtp_kv_v,s->mtp_idx_k);
    if(fgetc(f)!=EOF || ferror(f)) ds4_die("wrong snapshot length");
}
static void row39(int p,int l,int t,float *k,float *v,float *ik) {
    float kv[512];
    memcpy(kv,k+t*256,256*4);
    memcpy(kv+256,v+t*256,256*4);
    dump39(p,"kv",l,kv,512);
    dump39(p,"ik",l,ik+t*128,128);
}
int main(int argc,char **argv) {
    if(argc!=4) ds4_die("usage: ref39 MC.gguf GPU_DIR/state.bin NEW_CPU_DIR");
    static ds4_model m;
    static ds4_weights w;
    static mistral5_ref_state s;
    model_open(&m,argv[1],false,false);
    config_validate_model(&m);
    if(!ds4_model_is_mistral5() || DS4_N_EMBD!=3072 || DS4_N_VOCAB!=262144 || DS4_N_NEXTN_PREDICT!=1 ||
       DS4_N_HEAD!=16 || DS4_N_HEAD_KV!=1 || DS4_N_HEAD_DIM!=256 || g_ds4_m5.n_blocks!=44 ||
       g_ds4_m5.wide_residual_count!=3 || g_ds4_m5.gdp_qk_head!=24 || g_ds4_m5.gdp_v_head!=24 ||
       g_ds4_m5.gdp_qk_head_dim!=128 || g_ds4_m5.gdp_v_head_dim!=64 || g_ds4_m5.gdp_conv_kernel!=4 ||
       g_ds4_m5.gdp_num_householder!=3 || g_ds4_m5.dsa_head_dim!=128 || g_ds4_m5.dsa_n_head!=4 ||
       g_ds4_m5.dsa_top_k!=2048) ds4_die("expected MC Nano + MTP");
    weights_bind(&w,&m,false,0,UINT32_MAX,true,false);
    if(!w.m5_mtp_attn_q || !w.m5_mtp_idx_wq_b) ds4_die("missing MTP DSA");
    mistral5_ref_state_init(&s,END39);
    FILE *f=fopen(argv[2],"rb");
    if(!f) ds4_die_errno("reading",argv[2]);
    int ids[END39];
    inject39(f,&s,ids);
    fclose(f);
    if(mkdir(argv[3],0700) || chdir(argv[3])) ds4_die_errno("creating",argv[3]);
    float *scores=xmalloc(DS4_N_VOCAB*4);
    for(unsigned p=PRE39;p<END39;p++) {
        printf("pos=%u id=%d mtp_pos=%u\n",p,ids[p],s.mtp_pos);
        mistral5_ref_mtp_predict(&m,&w,&s,s.last_h,ids[p],scores);
        if(s.mtp_pos!=p) ds4_die("MTP cursor mismatch");
        dump39(p,"mtp",-1,scores,DS4_N_VOCAB);
        row39(p,44,p-1,s.mtp_kv_k,s.mtp_kv_v,s.mtp_idx_k);
        mistral5_ref_forward_token(&m,&w,&s,ids[p],p,scores);
        dump39(p,"logits",-1,scores,DS4_N_VOCAB);
        for(int l=0;l<44;l++) {
            if(ds4_m5_is_attn(l)) row39(p,l,p,s.kv_k[l],s.kv_v[l],s.idx_k[l]);
            if(p==END39-1 && ds4_m5_is_gdp(l)) {
                // Leave in native CPU order; comparison independently converts GPU layout.
                dump39(p,"matrix",l,s.gdp_state[l],S39);
                dump39(p,"qh",l,s.gdp_q_hist[l],3*Q39);
                dump39(p,"kh",l,s.gdp_k_hist[l],3*K39);
                dump39(p,"vh",l,s.gdp_v_hist[l],3*V39);
            }
        }
    }
    free(scores);
    mistral5_ref_state_free(&s);
    ds4_threads_shutdown(); model_close(&m);
    return 0;
}
