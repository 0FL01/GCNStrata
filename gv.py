from pathlib import Path
def sub(f,a,b):
 p=Path('src/nemo/'+f); s=p.read_text(); assert s.count(a)>=1,(a,s.count(a));p.write_text(s.replace(a,b,1))
m='main.hip';d='dsa.hpp';t='mtp.hpp';o='moe.hpp'
sub(m,'#include "gdp.hpp"',r'''struct GV {
 hipEvent_t ev[256]; const char* names[256]; int n=0,allocated=0;
 void add(const char* label,hipStream_t s){if(n==allocated){HIP_OK(hipEventCreate(&ev[allocated]));++allocated;} names[n]=label;HIP_OK(hipEventRecord(ev[n++],s));}
 void end(const char* tag,int pos){std::ostringstream out; out<<"GV "<<tag<<" "<<pos; for(int i=1;i<n;i++){float ms; HIP_OK(hipEventElapsedTime(&ms,ev[i-1],ev[i]));out<<" "<<names[i]<<"="<<ms*1000;}fprintf(stderr,"%s\n",out.str().c_str());n=0;}
} gv0,gvm,gvr;
thread_local GV *gv=nullptr;
#define GT(x) if(gv)gv->add(x,s)
#include "gdp.hpp"''')
sub(m,'auto s=stream;\n        if (!device)', 'auto s=stream;\n        GT("start");\n        if (!device)')
sub(m,'        for (auto& b : blocks) b->run(r,pos,n,s,n==1 ?', '        GT("input");\n        for (auto& b : blocks) b->run(r,pos,n,s,n==1 ?')
sub(m,'        HIP_OK(hipStreamSynchronize(s));\n    }\n};\n\n#include "top1', '        GT("out"); HIP_OK(hipStreamSynchronize(s));\n    }\n};\n\n#include "top1')
sub(m,'            if (moe && fork) {\n                HIP_OK','            GT("norm");\n            if (moe && fork) {\n                HIP_OK')
sub(m,'                moe->route(shortcut,fork->stream);','                if(gv)gvr.add("start",fork->stream);\n                moe->route(shortcut,fork->stream);\n                if(gv)gvr.add("route",fork->stream);')
sub(m,'            if (gdp) gdp->run(x,y,pos,s);','            GT("fork"); if (gdp) { gdp->run(x,y,pos,s); GT("gdp"); }')
sub(m,'            const float* routed=nullptr;', '            GT("norm"); const float* routed=nullptr;')
sub(m,'            p={y,routed,ffn->write,ffn->retain};','            GT(dense?"dense":"shared_join"); p={y,routed,ffn->write,ffn->retain};')
sub(m,'            stages[d]->step(&token,position,1,','            if(!d && !spec && rsn%3==0) gv=&gv0;\n            stages[d]->step(&token,position,1,')
sub(m,'            if (spec) stages[d]->settle();','            if(gv){gv->end("S",position);gvr.end("R",position);gv=nullptr;}\n            if (spec) stages[d]->settle();')
sub(m,'                    draft->step(previous,id,pos-1);\n                    draft->chain(next,pos);','                    if(p3n%3==0)gv=&gvm; draft->step(previous,id,pos-1);\n                    draft->chain(next,pos);')
sub(m,'                    g=draft->pick(pos);','                    g=draft->pick(pos); if(gv){gv->end("M",pos);gv=nullptr;}')
for a,b in [('        store<<<5,64,0,s>>>','        GT("proj"); store<<<5,64,0,s>>>'),('        project_cache<false>(x, pos, s);','        project_cache<false>(x, pos, s); GT("store");'),('        const int count = n > top ? top : n;','        GT("select"); const int count = n > top ? top : n;'),('        q8(wo, o, y, heads*dim, 3072, s);','        GT("attn"); q8(wo, o, y, heads*dim, 3072, s); GT("wo");'),('            if (last <= 131072)','            GT("score"); if (last <= 131072)'),('        if (rows == 1 && last <= 16384 && striped)', '        GT("score"); if (rows == 1 && last <= 16384 && striped)')]:sub(d,a,b)
for a,b in [('        pair_norm<<<2','        GT("start"); pair_norm<<<2'),('        q8(proj, cat, r, 2*width, width, s);','        GT("norm"); q8(proj, cat, r, 2*width, width, s); GT("pair");'),('        dsa.run(x, y, pos, s);','        GT("norm"); dsa.run(x, y, pos, s);'),('        moe.run(shortcut, x, y, s);','        GT("norm"); moe.run(shortcut, x, y, s); GT("shared");'),('        row_norm<<<1,256,0,s>>>(y, head_gain, x, r);','        row_norm<<<1,256,0,s>>>(y, head_gain, x, r); GT("norm");')]:sub(t,a,b)
sub(o,'        pair(up, down, ids, z, packed, h, rows, 1, s);','        if(gv==&gvm)gv->add("gate_compress",s); pair(up, down, ids, z, packed, h, rows, 1, s); if(gv==&gvm)gv->add("mx",s);')
sub(o,'        q8(expand, z, routed, latent, embed, s);','        q8(expand, z, routed, latent, embed, s); if(gv==&gvm)gv->add("expand_mix",s);')
