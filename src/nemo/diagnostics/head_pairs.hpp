#pragma once
// State-test only. The caller arms one uninterrupted run of H draws after P/C.
// A worker snapshots each proposal before the next projection reuses pinned.
// B and C occupy different slots; the sampler runs only after both joins.
struct HeadPairs {
    struct Row {
        int pos=-1, kind=0, parent=-1, first=-1, runner=-1, proposal=-1;
        int actual=-1, top=-1, full=0;
        float gap=0;
        double hint=-1, uniform=-1;
        float x[width]={}, h[width]={};
    } rows[3];
    static_assert(sizeof(Row)==56+8*width);
    int fd=-1;
    explicit HeadPairs(int index) {
        const char* dir=std::getenv("NEMO_HEAD_DIR");
        if(!dir || *dir!='/') throw std::runtime_error("expected absolute NEMO_HEAD_DIR");
        const auto name=std::to_string(index)+".head";
        int root=::open(dir,O_DIRECTORY|O_NOFOLLOW|O_RDONLY|O_CLOEXEC);
        struct stat st{};
        if(root>=0) {
            if(!::fstat(root,&st) && st.st_uid==::geteuid() && !(st.st_mode&0077))
                fd=::openat(root,name.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
            ::close(root);
        }
        if(fd<0) throw std::runtime_error("head capture requires private directory and unused index");
    }
    ~HeadPairs() { ::close(fd); }
    void offer(int pos,int kind,int parent,int proposal,double hint,const DraftHead* head=nullptr,int first=-1) {
        auto& r=rows[pos%3];
        r.pos=pos; r.kind=kind; r.parent=parent; r.proposal=proposal; r.hint=hint;
        if(head) {
            r.first=first; r.runner=head->runner; r.gap=head->gap;
            r.full=head->restart || head->foreign>0;
            std::copy_n(head->pinned,width,r.x);
        }
    }
    void confirm(int pos,int ctx,int parent,int primary,int actual,int top,double u,const float* previous) {
        auto& r=rows[pos%3];
        if(r.proposal!=primary || (primary>=0 && (r.pos!=pos || r.parent!=parent)))
            throw std::runtime_error("head capture proposal mismatch");
        // A rejected primary also kills its child, even on a sibling win.
        // At the context boundary Pipe3 drops even a correctly parented child.
        if(primary!=actual || pos+2>=ctx) rows[(pos+1)%3]=Row{};
        r.pos=pos; r.actual=actual; r.top=top; r.uniform=u;
        std::copy_n(previous,width,r.h); // committed h[pos-1] scored this draw
        if(::write(fd,&r,sizeof(r))!=ssize_t(sizeof(r))) throw std::runtime_error("head capture write");
        r=Row{};
    }
};
