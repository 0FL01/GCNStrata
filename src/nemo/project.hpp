#pragma once
// Host-only contract for the D11 chained MTP readout distillation experiment.
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace nemo::project {
static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__ && sizeof(float)==4 && sizeof(double)==8);
constexpr int channels=3072;
using Weights=std::array<float,3*channels>;
enum class Mode { Off, Collect, T1, T2, Null };
struct Config {
    Mode mode=Mode::Off;
    std::string path;
    Config(const char* name,const char* file,bool pipe) {
        if (!name && !file) return;
        if (!pipe || !name) throw std::runtime_error("NEMO_PROJECT requires Pipe3 and explicit mode");
        if (!std::strcmp(name,"collect")) mode=Mode::Collect;
        else if (!std::strcmp(name,"t1")) mode=Mode::T1;
        else if (!std::strcmp(name,"t2")) mode=Mode::T2;
        else if (!std::strcmp(name,"null")) mode=Mode::Null;
        else throw std::runtime_error("invalid NEMO_PROJECT");
        if (mode==Mode::Null && !file) return;
        if (!file || file[0]!='/' || !file[1]) throw std::runtime_error("absolute NEMO_PROJECT_PATH required");
        path=file;
    }
    void load(Weights& out) const {
        if (mode!=Mode::T1 && mode!=Mode::T2) throw std::logic_error("not a projection model");
        int fd=::open(path.c_str(),O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
        if (fd<0) throw std::runtime_error("cannot open projection weights");
        struct stat st{};
        const bool ok=!::fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size==sizeof(out) &&
                      ::read(fd,out.data(),sizeof(out))==ssize_t(sizeof(out));
        if (::close(fd) || !ok) throw std::runtime_error("invalid projection weights file");
        for (float v:out) if (!std::isfinite(v)) throw std::runtime_error("nonfinite projection weights");
    }
};

struct Header {
    char magic[8]={'N','E','M','O','P','R','0','1'};
    uint64_t width=channels, steady=0, steady_hits=0, restart=0, restart_hits=0, reserved[2]{};
};
static_assert(sizeof(Header)==64);
struct Stats {
    Header header;
    double sums[2][channels][10]{};
    void add(const float* rows,bool restart,bool hit) {
        for (int i=0;i<channels;++i) {
            const double x=rows[i], z=rows[3*channels+i];
            for (int j=0;j<2;++j) {
                const double y=rows[(j+1)*channels+i];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    throw std::runtime_error("nonfinite projection sample");
                auto& v=sums[j][i];
                v[0]+=x*x; v[1]+=x*y; v[2]+=x; v[3]+=y*y; v[4]+=y; v[5]+=1;
                v[6]+=x*z; v[7]+=y*z; v[8]+=z; v[9]+=z*z;
            }
        }
        ++(restart?header.restart:header.steady);
        (restart?header.restart_hits:header.steady_hits)+=hit;
    }
    void save(const Config& cfg) const {
        if (cfg.mode!=Mode::Collect) throw std::logic_error("not collecting projections");
        const auto split=cfg.path.rfind('/');
        const auto dir=cfg.path.substr(0,split), name=cfg.path.substr(split+1);
        const int d=::open(dir.c_str(),O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
        struct stat st{};
        if (d<0 || ::fstat(d,&st) || st.st_uid!=::geteuid() || (st.st_mode&077)) {
            if (d>=0) ::close(d);
            throw std::runtime_error("projection output requires private directory");
        }
        const int fd=::openat(d,name.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
        if (fd<0) { ::close(d); throw std::runtime_error("cannot create unique projection stats"); }
        const bool ok=::write(fd,&header,sizeof(header))==ssize_t(sizeof(header)) &&
                      ::write(fd,sums,sizeof(sums))==ssize_t(sizeof(sums)) && !::fsync(fd);
        if (::close(fd) || !ok) {
            ::unlinkat(d,name.c_str(),0); ::close(d);
            throw std::runtime_error("cannot write projection stats");
        }
        if (::close(d)) throw std::runtime_error("cannot close projection directory");
    }
};

// At decode A, Pipe3 launches chain(A,B)->C. At B, only a primary hit
// with C still advancing retains the features. At C, previous is the target
// head input after B. Count either verdict, before accepting another row.
struct Collector {
    struct Ticket { int pos=-1, parent=-1, child=-1; bool restart=false; } issued, eligible;
    Stats stats;
    std::array<float,4*channels> rows{};
    void discard() { issued={}; eligible={}; }
    bool verify(int pos,int primary,int next,bool hit,bool advancing,const float* previous) {
        if (eligible.pos>=0) {
            if (eligible.pos+2!=pos || eligible.child!=primary) throw std::logic_error("projection child mismatch");
            for (int i=0;i<channels;++i) rows[3*channels+i]=previous[i]-rows[i];
            stats.add(rows.data(),eligible.restart,hit);
        }
        eligible={};
        if (issued.pos<0) return false;
        if (issued.pos+1!=pos || issued.parent!=primary || issued.child!=next)
            throw std::logic_error("projection parent mismatch");
        if (hit && advancing) eligible=issued;
        issued={};
        return eligible.pos>=0;
    }
};
} // namespace nemo::project
