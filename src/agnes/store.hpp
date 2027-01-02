#pragma once
#include "moe.hpp"
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace agnes {
namespace fs=std::filesystem;
constexpr size_t MiB=1ull<<20;
constexpr int Cards=4, Layers=56;
inline int physical(int i) { return i>=24 && i<32 ? 20+i%4 : i; }
// Move one delta layer off each memory-heavy stage (five QSA banks
// on rank 1, output and drafter on rank 3). The repeated bank stays local.
inline int owner(int i) { return i<13?0:i<32?1:i<45?2:3; }
inline void require(bool test,const std::string& context) {
    if (!test) throw std::runtime_error("invalid "+context);
}
inline void progress(const std::string& message) {
    if (const char* path=std::getenv("STRATA_PROGRESS")) std::ofstream(path,std::ios::app)<<message<<'\n';
}
struct File {
    const char* data;
    size_t size;
    int fd;
    File(const fs::path& path,size_t expected,bool lock=false) {
        fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        if(fd<0) throw std::runtime_error("cannot open "+path.string());
        struct stat st{};
        if(fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<=0 || size_t(st.st_size)!=expected) {
            close(fd); throw std::runtime_error("invalid length: "+path.string());
        }
        size=expected;
        data=static_cast<const char*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0));
        if(data==MAP_FAILED) { close(fd); throw std::runtime_error("mmap failed: "+path.string()); }
        if(lock && mlock(data,size)!=0) {
            munmap(const_cast<char*>(data),size); close(fd);
            throw std::runtime_error("host weight mlock failed: "+path.string());
        }
        if(lock) { close(fd); fd=-1; } // locked tables are never repopulated
    }
    size_t resident() const {
        size_t page=size_t(sysconf(_SC_PAGESIZE));
        std::vector<unsigned char> map((size+page-1)/page);
        if(mincore(const_cast<char*>(data),size,map.data())) throw std::runtime_error("mincore failed");
        size_t count=0;
        for(unsigned char p:map) count+=p&1;
        return std::min(count*page,size);
    }
    void populate() const {
        // Lab jobs do not have the service container's unlimited RLIMIT_MEMLOCK,
        // and a clean file mapping lost pages after READY (10k major faults).
        // Private COW kept them but also held the same bytes in the page cache,
        // which pushed the tables into swap. Hold exactly one copy: replace the
        // mapping, at the same address, with anonymous pages filled by direct
        // reads from the verified descriptor. Nothing can write to the file.
        constexpr size_t step=32*MiB;
        auto* p=const_cast<char*>(data);
        if(fcntl(fd,F_SETFL,O_DIRECT)) throw std::runtime_error("direct host table read");
        if(mmap(p,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED,-1,0)!=p)
            throw std::runtime_error("lab table mapping");
        (void)posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
        size_t page=size_t(sysconf(_SC_PAGESIZE));
        for(size_t at=0,mark=0;at<size;) {
            // Only the last request may be short; mmap rounds its tail to a page.
            size_t want=std::min(step,(size-at+page-1)/page*page);
            ssize_t got=pread(fd,p+at,want,off_t(at));
            if(got<0 && errno==EINTR) continue;
            if(got<=0 || (size_t(got)%page && at+size_t(got)!=size))
                throw std::runtime_error("cannot populate PLE/embedding");
            at+=size_t(got);
            if(at==size || at-mark>=1024*MiB) { mark=at; progress("host table bytes "+std::to_string(at)); }
        }
        if(mprotect(p,size,PROT_READ)) throw std::runtime_error("protect lab tables");
    }
    // Return clean cache pages of a bank that now lives in HBM. A lab host
    // needs that memory for the unlocked tables; the service keeps its cache.
    void evict() {
        munmap(const_cast<char*>(data),size); data=nullptr;
        (void)posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
    }
    File(const File&)=delete;
    ~File(){ if(data) munmap(const_cast<char*>(data),size); if(fd>=0) close(fd); }
};

// CPU-resident sparse lookups only: no routed expert or tensor streaming.
struct Tables {
    static constexpr int64_t Rows=128ll*2500012;
    static constexpr int EOS=248044;
    File embed,grams;
    const uint16_t* words;
    const int64_t *mult,*sizes,*offsets;
    Tables(const fs::path& root,bool lock):
        embed(root/"embed.bin",size_t(V)*H*2,lock),grams(root/"ple.bin",35*8+Rows*170,lock) {

        words=reinterpret_cast<const uint16_t*>(embed.data);
        mult=reinterpret_cast<const int64_t*>(grams.data);
        sizes=mult+3; offsets=sizes+16;
        int64_t end=0;
        for(int i=0;i<16;++i) {
            require(sizes[i]>0 && sizes[i]<=Rows-end && offsets[i]==end,"PLE geometry");
            end+=sizes[i];
        }
        fprintf(stderr,"host_tables bytes=%zu locked=%d\n",embed.size+grams.size,int(lock));
    }
    void prepare(bool lock) const {
        if(!lock) { embed.populate(); grams.populate(); }
        auto bytes=embed.resident()+grams.resident();
        fprintf(stderr,"host_tables resident=%zu total=%zu\n",bytes,embed.size+grams.size);
        require(bytes==embed.size+grams.size,"host table residency");
    }
    void lookup(const int* tokens,int pos,int n,float* embedding,float* ple) const {
        for(int r=0;r<n;r++) {
            int p=pos+r, id=tokens[p];
            require(id>=0 && id<V,"token ID");
            const uint16_t* src=words+size_t(id)*H;
            for(int j=0;j<H;j++) {
                uint32_t t=uint32_t(src[j])<<16;
                std::memcpy(embedding+r*H+j,&t,4);
            }
            int prev=p?tokens[p-1]:EOS, older=(p>1 && prev!=EOS)?tokens[p-2]:EOS;
            // Low 64 bits, then signed torch.remainder with positive divisor.
            uint64_t mix=uint64_t(id)*mult[0] ^ uint64_t(prev)*mult[1];
            const int8_t* rows[16];
            for(int i=0;i<16;i++) {
                if(i==8) mix^=uint64_t(older)*mult[2];
                int64_t rem=int64_t(mix)%sizes[i];
                int64_t row=offsets[i]+rem+(rem<0?sizes[i]:0);
                rows[i]=reinterpret_cast<const int8_t*>(grams.data+35*8+170*row);
                __builtin_prefetch(rows[i]);
            }
            for(int i=0;i<16;i++) for(int g=0;g<5;g++) {
                const int8_t* q=rows[i]+g*34;
                _Float16 d;
                std::memcpy(&d,q+32,2);
                for(int j=0;j<32;j++) ple[r*H+i*160+32*g+j]=float(d)*q[j];
            }
        }
    }
};

struct Device {
    int id=-1;
    hipStream_t stream=nullptr;
    std::vector<void*> allocations;
    size_t allocated=0,weights=0,kv=0,other=0;
    float *hc=nullptr, *taps=nullptr;
    Arena tmp{};
    void select() const { check(hipSetDevice(id)); }
    void sync() const { check(hipStreamSynchronize(stream)); }
    Device()=default;
    Device(const Device&)=delete;
    ~Device() {
        if(id>=0) {
            (void)hipSetDevice(id);
            if(stream) (void)hipStreamDestroy(stream);
            for(auto p:allocations) (void)hipFree(p);
        }
    }
    void* alloc(size_t bytes,bool zero=false) {
        void* p=nullptr;
        auto rc=hipMalloc(&p,bytes);
        if(rc!=hipSuccess) {
            report();
            fprintf(stderr,"gpu=%d allocation=%zu failed\n",id,bytes);
            check(rc);
        }
        allocated+=bytes;
        allocations.push_back(p);
        if(zero) check(hipMemsetAsync(p,0,bytes,stream));
        return p;
    }
    void init(int rank) {
        id=rank; select();
        hipDeviceProp_t prop{}; check(hipGetDeviceProperties(&prop,id));
        require(std::string(prop.gcnArchName).rfind("gfx906",0)==0 && prop.warpSize==64,"GPU");
        check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        hc=static_cast<float*>(alloc(MAX_BATCH*HC*4));
        taps=static_cast<float*>(alloc(MAX_BATCH*5*H*4));
        constexpr size_t bytes=192*MiB;
        tmp={static_cast<char*>(alloc(bytes)),bytes};
    }
    void report() const {
        size_t free=0,total=0; (void)hipMemGetInfo(&free,&total);
        fprintf(stderr,"gpu=%d weights=%zu kv_index=%zu recurrent=%zu workspace=%zu allocated=%zu free=%zu total=%zu\n",
                id,weights,kv,other,allocated-weights-kv-other,allocated,free,total);
    }
};

// The index describes one contiguous allocation. Reject excess, missing or
// overlapping data even before looking up model-specific shapes.
struct Pack {
    std::map<std::string,Mat> tensors;
    Bank gu{},down{};
    void load(Device& dev,const fs::path& root,const std::string& name,bool keep_cache) {
        std::ifstream index(root/(name+".idx"));
        std::string key;
        int bits,out,in;
        size_t offset,bytes,total=0;
        std::map<std::string,size_t> offsets;
        std::map<std::string,size_t> fourth;
        while(index>>key) {
            require(bool(index>>bits>>out>>in>>offset>>bytes) && in>0 && out>0 && in<=65536 && out<=V &&
                    offset==((total+255)&~size_t(255)) && bytes>0 && bytes<=2ull*1024*MiB &&
                    offset+bytes<=2ull*1024*MiB && !offsets.count(key),name+" index");
            size_t count=size_t(out)*in;
            bool tr=key.size()>10 && key.substr(key.size()-10)==".transform";
            if(tr) require((bits==1||bits==128||bits==512) && bytes==count*4,"rotation");
            else if(bits==3) require(in%32==0 && bytes==512*(count/32*13+2*out),"U3 size");
            else if(bits==4) {
                size_t plane=count/8,base=512*(count/32*13+2*out)+2048;
                require(in%32==0 && bytes>base && (bytes-base)%plane==0 &&
                        (bytes-base)/plane<=512,"mixed bank size");
                fourth[key]=(bytes-base)/plane;
            }
            else if(bits==32) require(out==1 && bytes==count*4,"vector");
            else require(in%64==0 && ((bits==8 && bytes==count/64*68) || (bits==16 && bytes==2*count)),"dense");
            offsets.emplace(key,offset);
            tensors.emplace(key,Mat{nullptr,out,in,bits});
            total=offset+bytes;
        }
        require(index.eof() && total,name+" records");
        File f(root/(name+".bin"),total);
        for(auto& [key,hot]:fourth) {
            auto a=at(key);
            size_t end=offsets.at(key)+512*(size_t(a.in)*a.out/32*13+2*a.out);
            const int* map=reinterpret_cast<const int*>(f.data+end);
            int next=0;
            for(int e=0;e<512;e++) if(map[e]!=-1) require(map[e]==next++,"mixed slot");
            require(next==int(hot),"fourth plane count");
        }
        auto* base=static_cast<char*>(dev.alloc(total));
        dev.weights+=total;
        for(auto& entry:tensors) entry.second.data=base+offsets.at(entry.first);
        // Bound the runtime's bounce buffers and retain each map to completion.
        for(size_t i=0;i<total;i+=32*MiB)
            check(hipMemcpyAsync(base+i,f.data+i,std::min(32*MiB,total-i),hipMemcpyHostToDevice,dev.stream));
        dev.sync();
        if(!keep_cache) f.evict();
    }
    Mat at(const std::string& key) const {
        auto i=tensors.find(key);
        if(i==tensors.end()) throw std::runtime_error("missing tensor "+key);
        return i->second;
    }
    Bank bank(const std::string& key,int rows,int width) const {
        auto a=at(key),m=at(key+".transform");
        require((a.bits==3 || a.bits==4) && a.out==rows && a.in==width && m.in==width &&
                m.out==(width==H?1:512) && width%m.bits==0,"bank: "+key);
        size_t cells=size_t(512)*rows*width/32;
        auto* p=static_cast<const uint32_t*>(a.data);
        auto* s=reinterpret_cast<const uint8_t*>(p+3*cells);
        auto* sc=reinterpret_cast<const uint16_t*>(s+cells);
        auto* extra=a.bits==4?reinterpret_cast<const int*>(sc+512*rows):nullptr;
        return {p,p+cells,p+2*cells,s,sc,static_cast<const float*>(m.data),m.bits,
                extra,extra?reinterpret_cast<const uint32_t*>(extra+512):nullptr};
    }
    Weights view(const std::string& prefix={}) const { return {this,prefix}; }
    void expect(std::string name,int out,int in,int bits=8) const {
        Mat t=at(name);
        require(t.out==out && t.in==in && t.bits==bits,"geometry: "+name);
    }
    void vec(const std::string& key,int n) const { expect(key,1,n,32); }
    void hyper(const std::string& p,bool last=false) const {
        vec(p+"hc_norm.weight",HC);
        expect(p+"input_mix_weight_down.weight",320,HC);
        expect(p+"input_mix_weight_up.weight",HC,320);
        if(!last) expect(p+"block_inject_weight.weight",4,HC,16);
    }
    void layer(int i) {
        gu=bank("mlp.experts.gate_up_proj",2*FF,H);
        down=bank("mlp.experts.down_proj",H,FF);
        hyper("attn_hyper_connection."); hyper("mlp_hyper_connection.");
        expect("mlp.gate.weight",512,H,16); expect("mlp.shared_expert_gate.weight",1,H,16);
        expect("mlp.shared_expert.gate_proj.weight",FF,H);
        expect("mlp.shared_expert.up_proj.weight",FF,H);
        expect("mlp.shared_expert.down_proj.weight",H,FF);
        if(i==1) {
            expect("ple.key_proj.weight",HC,H); expect("ple.value_proj.weight",H,H);
            for(auto s:{"key","query","conv"}) vec(std::string("ple.norm_")+s+".weight",HC);
            vec("ple.conv1d.weight",HC*4);
        }
        if(i%4==3) {
            expect("self_attn.q_proj.weight",12288,H);
            expect("self_attn.k_proj.weight",512,H); expect("self_attn.v_proj.weight",512,H);
            expect("self_attn.o_proj.weight",H,6144); expect("self_attn.indexer.index_qk_proj.weight",640,H);
            for(auto s:{"q","k"}) {
                vec(std::string("self_attn.")+s+"_norm.weight",256);
                vec(std::string("self_attn.indexer.")+s+"_layernorm.weight",128);
            }
        } else {
            expect("linear_attn.in_proj_qkv.weight",10240,H);
            expect("linear_attn.in_proj_z.weight",6144,H);
            expect("linear_attn.in_proj_a.weight",48,H,16); expect("linear_attn.in_proj_b.weight",48,H,16);
            expect("linear_attn.out_proj.weight",H,6144);
            vec("linear_attn.norm.weight",128); vec("linear_attn.conv1d.weight",10240*4);
            vec("linear_attn.A_log",48); vec("linear_attn.dt_bias",48);
        }
    }
};
Mat Weights::mat(const std::string& key) const { return static_cast<const Pack*>(impl)->at(prefix+key); }
const float* Weights::vec(const std::string& key) const {
    Mat t=mat(key);
    require(t.bits==32,"vector "+key);
    return static_cast<const float*>(t.data);
}
}
