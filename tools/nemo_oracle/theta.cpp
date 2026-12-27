// D19 host discriminator. Read selected Q8 matrices once from the already
// verified model mapping. No files written, no HIP, no change to serving.
// A wave consumes two rows of 32 G32s. Its 64 scale IDs also encode the
// number of extra words per lane. A 128-entry dictionary per *exact* half
// scale captures discrete source alphabets even when pooled codes look
// uniform. A literal lane needs no dictionary lookup. Each extra plane can
// use ballot + mbcnt; a rare literal does not make its whole wave literal.
#include <array>
#include <numeric>
#include <random>
#include <iostream>
#include "../../src/nemo/model.hpp"

namespace {
using Byte = uint8_t;
using Word = uint32_t;
using Counts = std::array<Word,256>;
struct Block { uint16_t scale; Byte q[32]; };
static_assert(sizeof(Block)==34);
constexpr size_t line=64;
size_t align_line(size_t n) { return (n+line-1)/line*line; }
void require(bool ok) { if (!ok) throw std::runtime_error("theta roundtrip or extent failure"); }

double bits(const Counts& counts) {
    double n=std::accumulate(counts.begin(),counts.end(),0.0), total=0;
    for (auto k:counts) if (k) total+=k*std::log2(n/k);
    return total;
}
struct Stats {
    size_t raw=0, encoded=0, selected=0, tables=0;
    double pooled=0, conditioned=0, scales=0;
    size_t min_bits=0;
    std::array<size_t,5> lanes{};
    void add(const Stats& b) {
        raw+=b.raw; encoded+=b.encoded; selected+=b.selected; tables+=b.tables;
        min_bits+=b.min_bits;
        pooled+=b.pooled; conditioned+=b.conditioned; scales+=b.scales;
        for (int i=0;i<5;++i) lanes[i]+=b.lanes[i];
    }
    void report(const std::string& name) const {
        const double groups=raw/34, codes=groups*32;
        std::printf("{\"matrix\":\"%s\",\"raw\":%zu,\"codec\":%zu,\"tables\":%zu,\"best_bytes\":%zu,"
                    "\"H_code\":%.5f,\"H_code_given_scale\":%.5f,\"H_scale\":%.5f,\"ideal_bpw\":%.5f,"
                    "\"dict_floor_bpw\":%.5f,\"lanes_4_5_6_7_literal\":[%zu,%zu,%zu,%zu,%zu]}\n",
                    name.c_str(),raw,encoded,tables,selected,pooled/codes,conditioned/codes,
                    scales/groups,(scales+conditioned)/codes,min_bits/codes,
                    lanes[0],lanes[1],lanes[2],lanes[3],lanes[4]);
    }
};

// Word 0..3 hold eight nibbles each. Higher bits occupy separate words.
// ID in the low 13 bits, count of optional words in the upper three.
struct Packed {
    std::vector<uint16_t> scales, tags;
    std::vector<std::array<Byte,128>> book;
    std::vector<Word> start, data;
    size_t bytes() const {
        return align_line(scales.size()*2)+book.size()*128+tags.size()*2+
               align_line(start.size()*4)+data.size()*4;
    }
    void verify(const std::vector<Block>& input) const {
        for (size_t w=0;w<start.size();++w) {
            size_t cursor=start[w]+256;
            Block out[64]{};
            for (int l=0;l<64;++l) {
                out[l].scale=scales.at(tags[64*w+l]&8191);
                for (int j=0;j<32;++j)
                    out[l].q[j]=(data.at(start[w]+4*l+j/8)>>(4*(j%8)))&15;
            }
            for (int p=0;p<4;++p) for (int l=0;l<64;++l) {
                if ((tags[64*w+l]>>13)<=p) continue;
                const Word high=data.at(cursor++);
                for (int j=0;j<32;++j) out[l].q[j]|=((high>>j)&1)<<(4+p);
            }
            require(align_line(cursor*4)/4==(w+1<start.size()?start[w+1]:data.size()));
            for (int l=0;l<64;++l) {
                const auto tag=tags[64*w+l];
                if ((tag>>13)<4) for (auto& q:out[l].q) q=book.at(tag&8191).at(q);
                require(!std::memcmp(&out[l],&input[64*w+l],34));
            }
        }
    }
};

Stats measure(const std::vector<Block>& input) {
    require(!input.empty() && input.size()%64==0 && input.size()<=UINT32_MAX/32);
    Stats result;
    result.raw=input.size()*34;
    std::vector<int> index(65536,-1);
    std::vector<Counts> freq;
    Counts pooled{};
    Packed packed;
    for (const auto& b:input) {
        int& id=index[b.scale];
        if (id<0) {
            id=int(freq.size()); freq.push_back({}); packed.scales.push_back(b.scale);
        }
        for (auto q:b.q) { ++freq[id][q]; ++pooled[q]; }
    }
    result.pooled=bits(pooled);
    // Bound even an optimal choice of dictionary and group widths. At
    // most floor(top 2^b code mass / 32) whole groups per scale can fit
    // width <= b in a nested dictionary. Charge each unavoidable extra
    // plane but grant free books, offsets, alignment and width metadata.
    result.min_bits=input.size()*(16+4*32);
    for (auto f:freq) {
        const double groups=std::accumulate(f.begin(),f.end(),0.0)/32;
        result.scales+=groups*std::log2(input.size()/groups);
        result.conditioned+=bits(f);
        std::sort(f.rbegin(),f.rend());
        for (int b=4;b<8;++b) {
            size_t mass=std::accumulate(f.begin(),f.begin()+(1<<b),size_t(0));
            result.min_bits+=32*(size_t(groups)-mass/32);
        }
    }
    if (freq.size()>8192) { // matrix-level raw fallback, never truncate a scale ID
        result.encoded=result.selected=result.raw;
        result.lanes[4]=input.size();
        return result;
    }
    std::vector<std::array<Byte,256>> rank(freq.size());
    packed.book.resize(freq.size());
    for (size_t i=0;i<freq.size();++i) {
        std::array<Byte,256> order;
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](Byte a,Byte b){return freq[i][a]>freq[i][b];});
        for (int j=0;j<256;++j) rank[i][order[j]]=j;
        std::copy_n(order.begin(),128,packed.book[i].begin());
    }
    packed.data.reserve(input.size()*8);
    for (size_t base=0;base<input.size();base+=64) {
        packed.start.push_back(Word(packed.data.size()));
        Word extra[4][64];
        int used[4]{};
        for (int l=0;l<64;++l) {
            const auto& b=input[base+l];
            const auto id=index[b.scale];
            Byte code[32];
            unsigned top=0;
            for (int j=0;j<32;++j) top|=(code[j]=rank[id][b.q[j]]);
            const int n=(top>=16)+(top>=32)+(top>=64)+(top>=128);
            if (n==4) std::memcpy(code,b.q,32);
            ++result.lanes[n];
            packed.tags.push_back(uint16_t(id|(n<<13)));
            for (int k=0;k<4;++k) {
                Word lo=0;
                for (int j=0;j<8;++j) lo|=Word(code[8*k+j]&15)<<(4*j);
                packed.data.push_back(lo);
            }
            for (int p=0;p<n;++p) {
                Word hi=0;
                for (int j=0;j<32;++j) hi|=Word((code[j]>>(4+p))&1)<<j;
                extra[p][used[p]++]=hi;
            }
        }
        for (int p=0;p<4;++p) packed.data.insert(packed.data.end(),extra[p],extra[p]+used[p]);
        packed.data.resize(align_line(packed.data.size()*4)/4);
    }
    packed.verify(input);
    result.tables=packed.book.size()*128+align_line(packed.scales.size()*2);
    result.encoded=packed.bytes();
    result.selected=std::min(result.raw,result.encoded);
    require(result.min_bits<=result.selected*8);
    return result;
}

// Pair adjacent rows at equal K offsets, exactly as in the q8i singleton.
std::vector<Block> pair_rows(const Byte* src,size_t k,size_t rows) {
    require(k && !(k%32) && rows && !(rows%2));
    std::vector<Block> input(k*rows);
    for (size_t i=0;i<input.size();i+=64) {
        const size_t j=i/(2*k)*(2*k)+(i%(2*k))/2;
        for (int h=0;h<2;++h) std::memcpy(&input[i+32*h],src+34*(j+h*k),32*34);
    }
    return input;
}

Stats matrix(const nemo::Model& model,const std::string& name) {
    const auto& shape=model.shape(name);
    require(model.is_q8(name) && shape.size()==2 && !(shape[0]%32));
    return measure(pair_rows(static_cast<const Byte*>(model.data(name)),shape[0]/32,shape[1]));
}

void test() {
    for (size_t k:{96,128,384}) {
        std::vector<Block> rows(24*k);
        for (size_t i=0;i<rows.size();++i) rows[i].scale=uint16_t(i);
        auto paired=pair_rows(reinterpret_cast<const Byte*>(rows.data()),k,24);
        for (size_t r=0;r<24;++r) for (size_t j=0;j<k;++j)
            require(paired[(r/2)*2*k+(j/32)*64+(r%2)*32+j%32].scale==r*k+j);
    }
    std::vector<Block> v(64*256);
    std::mt19937 rng(123);
    for (size_t i=0;i<v.size();++i) {
        Block& b=v[i];
        b.scale=uint16_t(-1-int(i%5));
        for (auto& q:b.q) q=Byte(rng()&((16u<<(i%5))-1));
    }
    auto s=measure(v);
    for (auto count:s.lanes) require(count>3000);
    require(s.selected<s.raw && s.conditioned<s.pooled);
    s.report("mixed");
    for (auto& b:v) { b.scale=0; for (auto& q:b.q) q=Byte(rng()); }
    s=measure(v);
    require(s.selected==s.raw && s.encoded>s.raw);
    s.report("uniform");
    // A reference distribution, not an assumption about MC's provenance.
    std::normal_distribution<float> gaussian;
    for (auto& b:v) {
        float x[32], peak=0;
        for (auto& z:x) { z=gaussian(rng); peak=std::max(peak,std::abs(z)); }
        b.scale=uint16_t(peak*64);
        for (int j=0;j<32;++j) b.q[j]=Byte(std::lround(127*x[j]/peak));
    }
    measure(v).report("synthetic_normal_absmax");
    for (size_t i=0;i<v.size();++i) v[i].scale=uint16_t(i);
    s=measure(v);
    require(s.selected==s.raw && s.tables==0);
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==2 && std::string_view(argv[1])=="--test") { test(); return 0; }
    if (argc!=2) throw std::runtime_error("usage: nemo-theta (--test | VERIFIED_H5.gguf)");
    nemo::Model model(argv[1]);
    Stats total;
    std::map<std::string,Stats> families;
    int i=0;
    for (auto b:nemo::architecture::graph.blocks) {
        auto take=[&](const std::string& family) {
            auto name="blk."+std::to_string(i)+"."+family+".weight";
            auto s=matrix(model,name);
            s.report(name); total.add(s); families[family].add(s);
        };
        using nemo::architecture::Mixer;
        if (b.mixer==Mixer::GDP) for (auto part:{"gdp_q","gdp_k","gdp_v","gdp_gate","gdp_decay","gdp_beta"}) take(part);
        if (b.mixer==Mixer::Dense) { take("ffn_up"); take("ffn_down"); }
        if (b.moe) { take("ffn_up_shexp"); take("ffn_down_shexp"); }
        ++i;
    }
    for (const auto& f:families) f.second.report(f.first);
    total.report("total");
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
