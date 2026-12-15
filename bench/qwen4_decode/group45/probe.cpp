// Appended to the extracted kernels by generate.py. One synthetic first MICRO pair.
#define HIP(expr) do { auto err = (expr); if (err != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(err)); exit(1); } } while (0)

struct Inputs {
    Q80Block w[8192*64], wz[4096*64];
    Q81Block xq[2*64];
    float x[4096], history[8192*3], conv[8192*4], state[128*4096];
    uint16_t wa[32*2048], wb[32*2048];
    float dt[32], a[32], gamma[128];
};
struct Scratch {
    float qkv[16384], z[8192], h[16384], gate[64], beta[64], tape[8192], y[8192];
    GdnQ81 out[256];
};
static_assert(sizeof(Q80Block)==34 && sizeof(Q81Block)==36 && sizeof(GdnQ81)==36);

void fill(Inputs& i) {
    std::mt19937 gen(45);
    auto sample = [&] { return int(gen()%255)-127; };
    auto weights = [&](auto& blocks) {
        for (auto& b : blocks) {
            b.d = __float2half((128 + sample()) / 524288.f);
            for (auto& q : b.qs) q = sample();
        }
    };
    weights(i.w); weights(i.wz);
    int n = 0;
    for (auto& b : i.xq) {
        float sum = 0;
        for (auto& q : b.qs) {
            q = sample();
            sum += i.x[n++] = q / 128.f;
        }
        b.ds = make_half2(__float2half(1.f/128), __float2half(sum));
    }
    for (auto p : {i.wa, i.wb}) for (int j=0; j<32*2048; ++j) {
        float f = sample()/4096.f;
        uint32_t bits;
        memcpy(&bits, &f, 4);
        p[j] = bits >> 16;
    }
    for (auto& f : i.state) f = sample()/2048.f;
    for (auto& f : i.history) f = sample()/128.f;
    for (auto& f : i.conv) f = sample()/256.f;
    for (auto& f : i.dt) f = sample()/128.f;
    for (auto& f : i.a) f = -(128 + sample())/256.f;
    for (auto& f : i.gamma) f = 1 + sample()/256.f;
}

enum Arm { Raw, Ordered, Split, Overlap };
const char* names[] = {"raw", "ordered", "split-control", "overlap"};
struct Trial {
    Inputs* i;
    Scratch* o;
    hipStream_t p, c;
    hipEvent_t begin, ready0, ready1, done, end;
    hipGraphExec_t exec[4]{};
    Trial() {
        HIP(hipMalloc((void**)&i, sizeof(Inputs)));
        HIP(hipMalloc((void**)&o, sizeof(Scratch)));
        std::vector<Inputs> host(1);
        fill(host[0]);
        HIP(hipMemcpy(i, host.data(), sizeof(Inputs), hipMemcpyHostToDevice));
        for (auto s : {&p,&c}) HIP(hipStreamCreateWithFlags(s, hipStreamNonBlocking));
        for (auto e : {&ready0,&ready1,&done}) HIP(hipEventCreateWithFlags(e, hipEventDisableTiming));
        HIP(hipEventCreate(&begin)); HIP(hipEventCreate(&end));
    }
    void capture() {
        for (int k=0;k<4;++k) {
            hipGraph_t graph;
            HIP(hipStreamBeginCapture(p,hipStreamCaptureModeGlobal));
            run(Arm(k));
            HIP(hipStreamEndCapture(p,&graph));
            HIP(hipGraphInstantiate(&exec[k],graph,nullptr,nullptr,0));
            HIP(hipGraphDestroy(graph));
        }
    }
    ~Trial() {
        for (auto g:exec) if(g) HIP(hipGraphExecDestroy(g));
        for (auto e : {begin,ready0,ready1,done,end}) HIP(hipEventDestroy(e));
        HIP(hipStreamDestroy(p)); HIP(hipStreamDestroy(c));
        HIP(hipFree(i)); HIP(hipFree(o));
    }
    void run(Arm arm) {
        if(exec[arm]) { HIP(hipGraphLaunch(exec[arm],p)); return; }
        constexpr float eps = 1.e-6f;
        auto front = [&](int base, int blocks) {
            ordered_front<2><<<blocks,256,0,p>>>(base,i->w,i->wz,i->xq,o->qkv,o->z);
        };
        auto consume = [&](int offset) {
            half_conv<<<96,128,0,c>>>(offset,i->history,o->qkv,i->conv,o->h,eps,0,
                i->x,i->wa,i->wb,i->dt,i->a,o->gate,o->beta);
            half_burst<<<dim3(16,8),64,0,c>>>(offset,i->state,o->h,o->gate,o->beta,o->y,0,o->tape);
        };
        if (arm <= Ordered) {
            if (arm == Raw) gdn_front_wave<2><<<1024,256,0,p>>>(i->w,i->wz,i->xq,o->qkv,o->z);
            else front(0,1024);
            gdn_micro2_conv_ab_kernel<<<192,128,0,p>>>(i->history,o->qkv,i->conv,o->h,eps,0,
                i->x,i->wa,i->wb,i->dt,i->a,o->gate,o->beta);
            gdn_burst_kernel<<<dim3(32,8),64,0,p>>>(i->state,o->h,o->gate,o->beta,o->y,0,o->tape);
        } else {
            front(0,512);
            if (arm == Overlap) HIP(hipEventRecord(ready0,p));
            front(512,512);
            if (arm == Split) HIP(hipEventRecord(ready0,p));
            HIP(hipEventRecord(ready1,p));
            HIP(hipStreamWaitEvent(c,ready0,0));
            consume(0);
            HIP(hipStreamWaitEvent(c,ready1,0));
            consume(8);
            HIP(hipEventRecord(done,c));
            HIP(hipStreamWaitEvent(p,done,0));
        }
        gdn_out_norm_kernel<true><<<dim3(32,2),dim3(S,RG),0,p>>>(
            o->z,i->gamma,eps,o->y,32,2,nullptr,0,o->out);
        HIP(hipGetLastError());
    }
    void verify(Arm arm, Scratch& ref, bool init=false) {
        Scratch got;
        HIP(hipMemsetAsync(o,0xff,sizeof(got),p));
        run(arm);
        HIP(hipStreamSynchronize(p));
        HIP(hipMemcpy(&got,o,sizeof(got),hipMemcpyDeviceToHost));
        if (init) ref = got;
        auto check = [&](const char* field, const auto& a, const auto& b) {
            if (memcmp(a,b,sizeof(a))) {
                fprintf(stderr,"%s mismatch: %s\n",names[arm],field); exit(2);
            }
        };
#define CHECK_FLOAT(field) do { for (float f : got.field) if (!std::isfinite(f)) { \
    fprintf(stderr,"%s nonfinite: %s\n",names[arm],#field); exit(2); } \
    check(#field,got.field,ref.field); } while (0)
        CHECK_FLOAT(qkv); CHECK_FLOAT(z); CHECK_FLOAT(h); CHECK_FLOAT(gate);
        CHECK_FLOAT(beta); CHECK_FLOAT(tape); CHECK_FLOAT(y);
#undef CHECK_FLOAT
        check("Q8_1",got.out,ref.out);
    }
    float time(Arm arm) {
        HIP(hipEventRecord(begin,p));
        run(arm);
        HIP(hipEventRecord(end,p));
        HIP(hipEventSynchronize(end));
        float ms;
        HIP(hipEventElapsedTime(&ms,begin,end));
        return ms*1000;
    }
};

int main() {
    Trial trial;
    Scratch ref;
    trial.verify(Raw,ref,true);
    if (getenv("GROUP45_GRAPH")) trial.capture();
    for (int j=0; j<16; ++j) trial.verify(Arm(j%4),ref);
    puts("bitwise parity passed: QKV Z H gate beta tape Y Q8_1");
    std::vector<float> us[4];
    for (int round=-40; round<400; ++round) {
        for (int j=0; j<4; ++j) {
            int k = (round+40+j)%4;
            float t = trial.time(Arm(k));
            if (round>=0) us[k].push_back(t);
        }
    }
    for (int k=0; k<4; ++k) {
        trial.verify(Arm(k),ref);
        auto& v = us[k];
        std::sort(v.begin(),v.end());
        printf("%s n=%zu us p10=%.3f p50=%.3f p90=%.3f\n",names[k],v.size(),v[40],v[200],v[360]);
    }
}
