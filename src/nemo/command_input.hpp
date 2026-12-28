// A single fd buffer for both ASCII commands and binary visual records.
// Never poll behind stdio read-ahead: a queued C, X or V may already be here.
class CommandInput {
    int fd;
    char buf[65536];
    size_t pos=0,end=0;
    bool fill() {
        if(pos<end) return true;
        ssize_t n;
        do { n=::read(fd,buf,sizeof(buf)); } while(n<0 && errno==EINTR);
        if(n<0) throw std::runtime_error("command read failed");
        pos=0; end=n;
        return n!=0;
    }
public:
    explicit CommandInput(int input):fd(input) {}
    template<class Idle> bool line(std::string& out,Idle idle,int timeout=30000) {
        out.clear();
        for(;;) {
            if(pos==end) {
                pollfd input{fd,POLLIN,0};
                int rc=::poll(&input,1,timeout);
                if(rc==0) {idle(); continue;}
                if(rc<0 && errno==EINTR) continue;
                if(rc<0) throw std::runtime_error("command poll failed");
                if(!fill()) return !out.empty();
            }
            auto nl=std::find(buf+pos,buf+end,'\n');
            out.append(buf+pos,nl);
            pos=nl-buf;
            if(pos<end) {++pos; return true;}
        }
    }
    // The next complete command, if it has already arrived. Never blocks and
    // consumes nothing: line() still returns the same bytes afterwards.
    bool peek(std::string& out) {
        const auto find=[&] { return std::find(buf+pos,buf+end,char(10)); };
        auto nl=find();
        if(nl==buf+end) {
            if(pos) {
                std::memmove(buf,buf+pos,end-pos);
                end-=pos; pos=0;
            }
            if(end==sizeof(buf)) return false;
            pollfd input{fd,POLLIN,0};
            if(::poll(&input,1,0)<1) return false;
            const ssize_t n=::read(fd,buf+end,sizeof(buf)-end);
            if(n<1) return false; // line() meets the same EOF or error
            end+=size_t(n);
            nl=find();
            if(nl==buf+end) return false;
        }
        out.assign(buf+pos,nl);
        return true;
    }
    bool read(char* dst,size_t count) {
        while(count) {
            if(!fill()) return false;
            size_t n=std::min(count,end-pos);
            std::memcpy(dst,buf+pos,n);
            dst+=n; pos+=n; count-=n;
        }
        return true;
    }
};
