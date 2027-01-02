#include "pipeline.hpp"
#include "proof.hpp"
#include <poll.h>
#include <sstream>
#include <iomanip>
#include <cstdlib>

namespace agnes {
// No read-ahead: the owner may send a STOP immediately after the request
// while a previous command is still being parsed. Only one request in flight.
class Input {
    std::string pending;
    bool closed=false;
    bool read_more(bool block) {
        pollfd p{STDIN_FILENO,POLLIN,0};
        int rc;
        do rc=poll(&p,1,block?-1:0); while(rc<0 && errno==EINTR);
        if(rc<0) throw std::runtime_error("stdin poll failed");
        if(!rc) return false;
        char buf[16384];
        ssize_t n=read(STDIN_FILENO,buf,sizeof buf);
        if(n<0 && errno==EINTR) return true;
        if(n<1) { closed=true; return false; }
        pending.append(buf,n);
        require(pending.size()<=4194304,"protocol line length");
        return true;
    }
public:
    bool next(std::string& line) {
        for(;;) {
            size_t end=pending.find('\n');
            if(end!=std::string::npos) {
                line=pending.substr(0,end); pending.erase(0,end+1);
                if(line=="STOP") continue;
                return true;
            }
            if(!read_more(true)) return false;
        }
    }
    bool stop() {
        if(pending.size()<5 && std::string("STOP\n").find(pending)==0) read_more(false);
        if(pending.compare(0,5,"STOP\n")==0) { pending.erase(0,5); return true; }
        return closed && pending.empty();
    }
};

int serve(int argc,char** argv) {
    fs::path root;
    int ctx=500000,draft=7,batch=256;
    bool diagnostics=false,lock=false;
    for(int i=1;i<argc;i++) {
        std::string key=argv[i];
        if(key=="--diagnostics") diagnostics=true;
        else if(key=="--lock-host") lock=true;
        else {
            require(i+1<argc,"options");
            std::string value=argv[++i];
            if(key=="--weights") root=value;
            else if(key=="--ctx") ctx=std::stoi(value);
            else if(key=="--draft") draft=std::stoi(value);
            else if(key=="--batch") batch=std::stoi(value);
            else throw std::invalid_argument("unknown argument: "+key);
        }
    }
    require(!root.empty() && ctx>=2 && ctx<=500000 && draft>=0 && draft<=7 && batch>0 && batch<=MAX_BATCH,"configuration");
    auto t=Clock::now();
    Pipeline model(root,ctx,draft,batch,lock);
    fprintf(stderr,"Agnes 3.1 Pro context=%d KV=INT8 batch=%d draft=%d load_s=%.4f\n",ctx,batch,draft,seconds(t));
    Input input;
    std::cout<<std::setprecision(10)<<"READY"<<std::endl;
    std::string line;
    while(input.next(line)) {
        std::istringstream s(line);
        std::string tag;
        s>>tag;
        if(diagnostics && tag=="PROFILE") {
            int width,rounds;
            require(bool(s>>width>>rounds),"profile arguments");
            model.profile(width,rounds);
        } else if(diagnostics && tag=="TILE") {
            int tile;
            require(bool(s>>tile),"test width");
            model.set_tile(tile); std::cout<<"TILE"<<std::endl;
        } else if(diagnostics && tag=="PROOF") {
            model.proof(); std::cout<<"PROOF 9"<<std::endl;
        } else if(diagnostics && tag=="RESET") {
            model.reset(); std::cout<<"RESET"<<std::endl;
        } else if(diagnostics && tag=="L") {
            int n,m;
            require(bool(s>>n>>m) && n>0 && n<=std::min(ctx,128000) && m>0 && m<=n,"evaluation");
            Tokens ids(n),positions(m);
            for(int& id:ids) require(bool(s>>id) && id>=0 && id<V,"evaluation input");
            int last=-1;
            for(int& p:positions) {
                require(bool(s>>p) && p>last && p<n,"logit position");
                last=p;
            }
            std::cout<<"L "<<m<<std::endl;
            model.evaluate(ids,positions,std::cout); std::cout.flush();
        } else if(tag=="G") {
            bool cancel=false;
            std::unique_ptr<Request> req;
            try {
                req=std::make_unique<Request>(s,diagnostics?std::min(ctx,128000):ctx,draft);
            } catch(const std::runtime_error&) {
                std::cout<<"E invalid request"<<std::endl;
                continue;
            }
            auto stats=model.generate(*req,[&] { return cancel=cancel||input.stop(); });
            fprintf(stderr,"request rows=%zu generated=%d steps=%d window_s=%.6f commit_s=%.6f cancelled=%d\n",
                    req->ids.size(),stats.generated,stats.steps,stats.verify,stats.commit,int(cancel));
            if(stats.proposed_rounds)
                fprintf(stderr,"draft rounds=%d first_hit=%d offered=%d verified=%d accepted=%d\n",
                        stats.proposed_rounds,stats.first_hit,stats.offered,stats.verified,stats.accepted);
            progress("request complete "+std::to_string(stats.generated));
            std::cout<<"D "<<stats.generated<<' '<<stats.accepted<<' '<<stats.offered<<' '<<stats.pp<<' '<<stats.decode<<std::endl;
        } else std::cout<<"E unknown command"<<std::endl;
    }
    return 0;
}
}
int main(int argc,char** argv) {
    setenv("HSA_SCRATCH_SINGLE_LIMIT","8388608",0);
    try { return agnes::serve(argc,argv); }
    catch(const std::exception& e) { fprintf(stderr,"Agnes fatal: %s\n",e.what()); return 1; }
}
