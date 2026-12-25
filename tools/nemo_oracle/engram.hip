// Public Tekken IDs only. Recover the pre-graft S2 once, replay exactly that
// residual and donor input through both GPU paths, save bounded oracle rows.
#include "../../src/nemo/stage.hpp"

namespace {
using namespace nemo;
constexpr int stride=engram::Lookup::stride;
struct Sample {
    uint32_t pos;
    float raw, gate;
    unsigned char rows[stride];
    float h[width], delta[width];
};
static_assert(sizeof(Sample)==12+stride+8*width);
using Pool=std::map<std::pair<float,int>,Sample>;

void require(bool ok,const char* msg) { if (!ok) throw std::runtime_error(msg); }
std::vector<float> readback(const float* p,int n) {
    std::vector<float> out(n);
    HIP_OK(hipMemcpy(out.data(),p,n*sizeof(float),hipMemcpyDeviceToHost));
    return out;
}
void run(const char* path,const char* output) {
    require(mi50_plan() && !trace && std::getenv("NEMO_ENGRAM"),"set NEMO_DECODE_PLAN=mi50 and NEMO_ENGRAM; unset NEMO_TRACE");
    std::vector<int> ids;
    while (std::cin>>std::ws && !std::cin.eof()) {
        int id;
        require(bool(std::cin>>id) && unsigned(id)<vocab && ids.size()<8192,"expected <=8192 public decimal IDs");
        ids.push_back(id);
    }
    require(std::cin.eof() && ids.size()>=4 && ids.front()<1000,"include a leading control ID and public text");
    Model model(path);
    Stage s(model,0,32768);
    auto& lookup=*s.graft;
    auto& g=lookup.graft;
    // A speculative sibling that closes the segment must neither affect
    // its parent's mask nor inherit bytes from the hidden branch.
    engram::Context text{},thought{};
    int word=1000+'a'; // Tekken byte fallback
    uint32_t expected[24], actual[24];
    lookup.push(text,word,expected);
    require(expected[0]!=UINT32_MAX,"bad public byte token");
    lookup.push(thought,word);
    lookup.push(thought,model.think.open);
    lookup.push(thought,word,actual);
    require(thought.masked && thought.text.len==0 &&
            std::all_of(actual,actual+24,[](auto x){return x==UINT32_MAX;}),"hidden lookup");
    for (int end : {model.think.close,2}) {
        auto branch=thought;
        lookup.push(branch,end);
        lookup.push(branch,word,actual);
        require(!branch.masked && thought.masked && std::equal(expected,expected+24,actual),"stale mask");
    }
    // Tool-call and argument IDs start a masked span even on a direct
    // transition from scratch. Real user and tool-result text reopens it.
    for (auto start:{"[THINK]","[SYSTEM_PROMPT]","[AVAILABLE_TOOLS]","[MODEL_SETTINGS]","[TOOL_CALLS]","[ARGS]"}) {
        auto token=[&](const char* name){return int(std::find(model.pieces.begin(),model.pieces.begin()+1000,name)-model.pieces.begin());};
        auto branch=thought;
        lookup.push(branch,token(start));
        lookup.push(branch,word,actual);
        require(branch.masked && branch.text.len==0 && actual[0]==UINT32_MAX,"protocol lookup");
        auto before=lookup.skipped;
        lookup.decode(nullptr,branch,word,s.stream);
        require(lookup.skipped==before+1,"masked projection not skipped");
        for (auto end:{"[INST]","[TOOL_RESULTS]"}) {
            auto visible=branch;
            lookup.push(visible,token(end));
            lookup.push(visible,word,actual);
            require(!visible.masked && std::equal(expected,expected+24,actual),"evidence masked");
        }
    }
    engram::Context suffix{};
    float* replay=s.global.alloc(tile_rows*wide);
    float* replay_delta=s.global.alloc(tile_rows*width);
    float* replay_raw=s.global.alloc(tile_rows);
    float* replay_gate=s.global.alloc(tile_rows);
    Pool below,above,peak,invalid;
    int fired=0, zero=0;
    for (int pos=0;pos<int(ids.size());pos+=tile_rows) {
        int n=std::min(tile_rows,int(ids.size())-pos);
        auto* tokens=ids.data()+pos;
        s.embed(tokens,n);
        for (int b=0;b<2;++b)
            s.blocks[b]->run(s.r,pos,n,s.stream,n==1?s.fork.get():nullptr,n==1?s.fused():nullptr);
        flush(s.r,s.pending,s.stream);
        const auto* rows=lookup.gather(suffix,tokens,n,0);
        auto copy=[&](float* to,const float* from,int count) {
            HIP_OK(hipMemcpyAsync(to,from,count*sizeof(float),hipMemcpyDeviceToDevice,s.stream));
        };
        copy(replay,s.r,n*wide);
        HIP_OK(hipStreamSynchronize(s.stream));
        auto before=readback(s.r,n*wide);
        lookup.apply(s.r,rows,n,s.stream);
        HIP_OK(hipStreamSynchronize(s.stream));
        auto after=readback(s.r,n*wide), delta=readback(g.delta,n*width);
        auto raw=readback(g.raw,n), gate=readback(g.gate,n);
        for (int i=0;i<n;++i) {
            lookup.apply(replay+i*wide,rows+i*stride,1,s.stream);
            copy(replay_delta+i*width,g.delta,width);
            copy(replay_raw+i,g.raw,1);
            copy(replay_gate+i,g.gate,1);
        }
        HIP_OK(hipStreamSynchronize(s.stream));
        auto exact=[](const float* p,const std::vector<float>& ref,const char* what) {
            auto got=readback(p,int(ref.size()));
            require(!std::memcmp(got.data(),ref.data(),ref.size()*sizeof(float)),what);
        };
        exact(replay_raw,raw,"single/batch raw mismatch");
        exact(replay_gate,gate,"single/batch gate mismatch");
        exact(replay_delta,delta,"single/batch delta mismatch");
        exact(replay,after,"single/batch residual mismatch");
        for (int i=0;i<n;++i) {
            const auto* q=rows+i*stride;
            const float *h=before.data()+i*wide, *y=after.data()+i*wide, *d=delta.data()+i*width;
            bool empty=std::all_of(q,q+stride,[](unsigned char b){return b==0;});
            require(tokens[i]>=1000 || empty,"control got donor data");
            require(std::isfinite(raw[i]) && raw[i]>=0 && raw[i]<=1 &&
                    gate[i]==(!empty && raw[i]>=0.705f?raw[i]:0.f),"invalid sigmoid gate");
            require(!std::memcmp(h,y,(gate[i]?2*width:wide)*sizeof(float)),"unexpected residual write");
            h+=2*width; y+=2*width;
            for (int j=0;j<width;++j)
                require(std::isfinite(y[j]) && y[j]==h[j]+d[j] && (gate[i] || !d[j]),"wrong S2 delta");
            fired+=gate[i]!=0; zero+=empty;
            auto retain=[&](Pool& pool,float distance,size_t limit) {
                auto key=std::make_pair(distance,pos+i);
                if (pool.size()==limit && key>=pool.rbegin()->first) return;
                auto& a=pool[key];
                a.pos=pos+i; a.raw=raw[i]; a.gate=gate[i];
                std::memcpy(a.rows,q,stride);
                std::copy_n(h,width,a.h); std::copy_n(d,width,a.delta);
                if (pool.size()>limit) pool.erase(std::prev(pool.end()));
            };
            if (empty) retain(invalid,0,1);
            else {
                retain(gate[i]?above:below,std::abs(raw[i]-0.705f),8);
                if (gate[i]) retain(peak,-raw[i],4);
            }
        }
    }
    auto [eval,hits]=g.stats();
    std::cout<<"tokens="<<ids.size()<<" invalid="<<zero<<" fired="<<fired<<" eval="<<eval<<" hits="<<hits<<'\n';
    require(eval==2*ids.size() && hits==2ull*fired,"graft counters disagree");
    require(!invalid.empty() && !below.empty() && !above.empty(),"need invalid, valid rejected and firing rows; try longer public text");
    std::map<int,Sample> samples;
    for (const auto* pool:{&invalid,&below,&above,&peak})
        for (const auto& item:*pool) samples.emplace(item.second.pos,item.second);
    std::unique_ptr<FILE,decltype(&std::fclose)> out(std::fopen(output,"wbx"),std::fclose);
    require(bool(out),"cannot create new probe file (already exists?)");
    auto write=[&](const void* p,size_t bytes) {
        require(std::fwrite(p,1,bytes,out.get())==bytes,"probe write failed");
    };
    write("ENGRAMV3",8);
    uint32_t count=samples.size();
    write(&count,4);
    for (const auto& item:samples) write(&item.second,sizeof(Sample));
    require(!std::fclose(out.release()),"probe close failed");
    std::cout<<"GPU exact replay PASS samples="<<count<<'\n';
}
} // namespace
int main(int argc,char** argv) try {
    require(argc==3,"usage: nemo-engram H5.gguf samples.bin < public.ids");
    run(argv[1],argv[2]);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"nemo-engram: "<<e.what()<<'\n';
    return 1;
}
