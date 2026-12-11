// CPU storage/receipt tests. Mock transport is deliberately not a GPU proof.
#include "strata/program/qwen4_affine_cache.hpp"
#include <stdexcept>
#include <cstdlib>

namespace C=strata::program::qwen4_affine_cache;
namespace K=strata::kernels;
namespace {
K::cpu::ExpertLayout layout;
int checks=0;
void need(bool b,const char* why){++checks;if(!b)throw std::runtime_error(why);}
struct Cache {
    int owner=0;uint64_t room=2424832;int copies=0,reads=0;bool corrupt=false,corrupt_last=false;
    bool exact_sized=false, skew_last_address=false, alias_first_two=false;
    size_t corrupt_offset=SIZE_MAX;
    int corrupt_read=-1;
    std::vector<std::pair<int32_t,int64_t>> writes;
    std::vector<uint8_t> image;
    int64_t slots()const{return 2560;}
    int64_t resident()const{return 2560;}
    int32_t slot_of(int64_t l,int64_t e)const{
        return l/10==owner?int32_t((l%10)*256+(alias_first_two&&l%10==0&&e==1?0:e)):strata::core::kNotResident;
    }
    int64_t slot_guard()const{return 0;}
    uint64_t slot_room(int32_t at)const{return exact_sized?C::payload_bytes(owner*10+at/256):room;}
    const uint8_t* device_slot(int32_t at)const{
        return reinterpret_cast<const uint8_t*>(uintptr_t(4096)+(uint64_t(owner)*2560+at)*(size_t(5)<<20)+
            (skew_last_address&&at==2559?256:0));
    }
    bool fill_slot_blocking(int32_t at,const uint8_t* p,std::string&,int64_t n){
        ++copies;writes.emplace_back(at,n);image.assign(p,p+n);return true;
    }
    bool verify_slot(int32_t,const uint8_t* p,std::string&,int64_t n){
        ++reads;if(corrupt)image.at(1900544+29)^=1;if(corrupt_last||reads==corrupt_read)image.back()^=1;
        if(corrupt_offset!=SIZE_MAX)image.at(corrupt_offset)^=1;
        return image.size()==size_t(n)&&!std::memcmp(p,image.data(),size_t(n));
    }
};
void fixture(){
    layout.native=true;layout.n_layers=40;layout.n_expert=256;layout.max_blob=1900544;
    layout.bytes.assign(40,1900544);layout.offset.resize(40);layout.fmt.resize(40);
    for(int l=0;l<40;++l){
        auto& f=layout.fmt[size_t(l)];
        f.gu_type=12;f.d_type=13;f.n_embd=2048;f.n_ff=512;f.gu_row=1152;f.d_row=352;
        f.up_off=589824;f.down_off=1179648;f.bytes=1900544;f.tail_off=0;
        layout.offset[size_t(l)]=uint64_t(l)*256*1900544;
    }
}

void dual_fixture() {
    using P=C::profile::ExpertLeaf;
    namespace Q=C::profile;
    constexpr int64_t phase=2359296, orig=1900544, guard=256;
    need(!std::strcmp(Q::math_identity(),Q::kResidentDualMathIdentity) && Q::modality_requested(),"dual identity");
    need(Q::parse("dot8","g16-g32pp-image-original-resident-dual").error,"overlapping dual profile");
    std::string err;
    need(C::layout_ok(strata::core::kCompiledGeometry,err),"dual native layout rejected");
    std::array<uint64_t,4> cost{};
    for(int l=0;l<40;++l){
        const bool changed=l>=8 && l<32;
        need(Q::payload_offset(l,P::Original)==(changed?phase:0) && !Q::payload_offset(l,P::Phase),"wrong dual view offset");
        need(C::payload_bytes(l)==(changed?phase+orig+guard:orig),"dual bytes or shared layer changed");
        cost[size_t(l/10)]+=256*(C::payload_bytes(l)-(changed?phase:orig));
    }
    need(cost==std::array<uint64_t,4>{512*(orig+guard),2560*(orig+guard),2560*(orig+guard),512*(orig+guard)},
         "guarded PP4 addition differs");
    std::vector<uint8_t> original(orig,0);
    for(size_t i=1179648;i<original.size();i+=176){original[i+1]=0x3c;original[i+3]=0x38;}
    original.back()=0x5a;
    const auto untouched=original;
    C::Fill fill;Cache mock;mock.exact_sized=true;
    need(fill.slot(mock,8*256,8,0,original.data(),err),"transformed dual fill failed");
    std::vector<uint8_t> expected(phase);
    need(K::qwen4_w4a4_pack_expert_v1(original.data(),original.size(),C::source_layout(8),expected.data(),expected.size(),err),"reference phase image");
    need(mock.image.size()==phase+orig+guard&&mock.reads==1&&mock.copies==1&&original==untouched,"one immutable verified combined upload required");
    need(std::equal(expected.begin(),expected.end(),mock.image.begin()) &&
         std::equal(original.begin(),original.end(),mock.image.begin()+phase) &&
         std::all_of(mock.image.end()-guard,mock.image.end(),[](auto b){return b==0;}),"phase/original/guard mismatch");
    need(fill.digest[8]!=fill.original_digest[8]&&fill.count[8]==1&&fill.bytes[8]==phase,"distinct original phase proof");
    need(fill.slot(mock,7*256,7,0,original.data(),err)&&mock.image==original&&
         fill.digest[7]==fill.original_digest[7],"unaffected original must be shared");
    for(size_t byte:{size_t(phase-1),size_t(phase+orig-1),size_t(phase+orig+guard-1)}){
        Cache bad;bad.exact_sized=true;bad.corrupt_offset=byte;C::Fill broken;
        need(!broken.slot(bad,8*256,8,0,original.data(),err)&&!broken.seen[8*256],"corrupt image or guard marked verified");
    }
    Cache short_slot;short_slot.room=phase+orig;C::Fill no_guard;
    need(!no_guard.slot(short_slot,8*256,8,0,original.data(),err)&&short_slot.copies==0,"missing guard accepted");
    C::Fill forbidden(P::Original,1);
    need(!forbidden.slot(mock,8*256,8,0,original.data(),err),"transition entered resident-dual fill");
    need(!fill.finish(err),"partial readback census was sealed");
    // Synthetic complete address census: no transport, exercises both views
    // and detects an address change even for a non-routed last slot.
    C::Fill census;
    for(int dev=0;dev<4;++dev){
        Cache cache;cache.owner=dev;cache.exact_sized=true;
        for(int l=dev*10;l<dev*10+10;++l){
            census.count[size_t(l)]=256;census.bytes[size_t(l)]=256*census.image_bytes(l);
            for(int e=0;e<256;++e){
                const size_t i=size_t(l*256+e);census.seen[i]=true;
                census.verified_addresses[i]=reinterpret_cast<uintptr_t>(cache.device_slot(cache.slot_of(l,e)));
            }
        }
        need(census.owner(cache,dev,dev*10,dev*10+10,err),"complete owner views refused");
        cache.skew_last_address=true;
        need(!census.dual_owner_view(cache,dev,dev*10,dev*10+10,P::Original,err),"moved address admitted");
        cache.skew_last_address=false;cache.alias_first_two=true;
        need(!census.dual_owner_view(cache,dev,dev*10,dev*10+10,P::Phase,err),"aliased address admitted");
        need(!cache.copies&&!cache.reads,"transition validation touched device bytes");
    }
    need(census.finish(err)&&census.resident_dual_sealed,"complete proof not sealed");
    need(Q::publish_leaf(P::Original)&&!Q::active_layer(8)&&Q::payload_offset(8,Q::active_leaf())==phase,"original view/arithmetic disagreement");
    need(Q::publish_leaf(P::Phase)&&Q::active_layer(8)&&!Q::payload_offset(8,Q::active_leaf()),"phase view/arithmetic disagreement");
}

void host_one_fixture() {
    using P=C::profile::ExpertLeaf;
    namespace Q=C::profile;
    constexpr int layer=10, dev=1;
    constexpr uint64_t phase=2359296, orig=1900544, guard=256;
    const auto phase_cfg=Q::parse("0","g16-g32pp");
    const auto hybrid_cfg=Q::parse("0",Q::kResidentDualHostOneControl);
    need(!std::strcmp(Q::math_identity(),Q::kResidentDualHostOneIdentity) && hybrid_cfg.host_one &&
         Q::resident_dual_requested() && Q::modality_requested(),"host-one identity");
    need(phase_cfg.dot==hybrid_cfg.dot && phase_cfg.w4a4==hybrid_cfg.w4a4 &&
         phase_cfg.w4a4_g16==hybrid_cfg.w4a4_g16 && phase_cfg.w4a4_prefill_g32==hybrid_cfg.w4a4_prefill_g32 &&
         Q::w4a4_use_g16(Q::W4A4Consumer::Decode) && !Q::w4a4_use_g16(Q::W4A4Consumer::Prefill),
         "host-one changed original Phase arithmetic");
    need(Q::parse("dot8",Q::kResidentDualHostOneControl).error,"host-one accepted another numeric profile");
    // Actual source geometry of the pinned weight family (R16/020 census).
    C::ModalityImages::Extents original{},packed{};
    std::array<uint64_t,4> cost{};
    for(int l=0;l<40;++l){
        const bool changed=l>=8&&l<32,dual=changed&&l!=layer;
        if(l<8) layout.bytes[l]=layout.fmt[l].bytes=1835008;
        if(l>=32) layout.bytes[l]=layout.fmt[l].bytes=2301952;
        original[l]=layout.bytes[l];packed[l]=C::payload_bytes(l);
        need(Q::payload_offset(l,P::Original)==(dual?phase:0) && !Q::payload_offset(l,P::Phase),"wrong host-one view");
        need(packed[l]==(dual?phase+orig+guard:l==layer?phase:original[l]),"wrong host-one extent");
        cost[l/10]+=256*uint64_t(strata::core::ExpertCache::slot_stride(packed[l]));
    }
    need(cost==std::array<uint64_t,4>{5939265536ull,10419240960ull,10905845760ull,6895566848ull},
         "pinned cache cost changed outside the one rebound layer");
    need(Q::resident_dual_extra(dev)==4379443200ull && Q::kHostRebindImageBytes==1090519040ull,"host-one budget differs");
    std::string err;
    need(C::layout_ok(strata::core::kCompiledGeometry,err),"host-one source layout rejected");
    std::vector<uint8_t> source(orig,0),expected(phase);
    for(size_t i=1179648;i<source.size();i+=176){source[i+1]=0x3c;source[i+3]=0x38;}
    source.back()=71;
    C::ModalityImages images;
    need(!images.open(original,packed,Q::kHostRebindImageBytes-1,0,err,layer),"admitted a short byte budget");
    need(images.open(original,packed,Q::kHostRebindImageBytes+4096,4096,err,layer) &&
         images.mapped_bytes()==Q::kHostRebindImageBytes && images.covers(layer) && !images.covers(layer+1),"wrong immutable host scope");
    Cache cache;cache.owner=dev;cache.exact_sized=true;
    C::Fill missing;
    need(!missing.slot(cache,0,layer,0,source.data(),err) && cache.copies==0,"started without a scoped host arena");
    C::Fill proof(P::Phase,0,&images);
    for(int bad_read:{1,2}){
        Cache bad=cache;bad.corrupt_read=bad_read;
        need(!proof.slot(bad,0,layer,0,source.data(),err) && !proof.seen[layer*256] &&
             !images.captured_phase_digest(layer),"corrupt startup Original or Phase was captured");
    }
    for(int e=0;e<256;++e){
        source.back()=uint8_t(e);
        need(proof.slot(cache,e,layer,e,source.data(),err),"host-one startup bank didn't get byte-verified");
        need(cache.writes[2*e]==std::pair<int32_t,int64_t>{e,orig} &&
             cache.writes[2*e+1]==std::pair<int32_t,int64_t>{e,phase},"startup did not exercise both leaf sizes at the same slot");
    }
    need(cache.reads==512 && cache.copies==512 && proof.original_digest[layer]==images.captured_original_digest(layer),
         "host-one source/comparison witness differs");
    // Census for unchanged banks is synthetic (legacy dual test exercises the
    // real combined pack/readback). Only L10 is transported by this fixture.
    for(int l=0;l<40;++l) if(l!=layer){
        Cache owner_cache;owner_cache.owner=l/10;owner_cache.exact_sized=true;
        proof.count[l]=256;proof.bytes[l]=256*proof.image_bytes(l);
        for(int e=0;e<256;++e){
            const size_t i=size_t(l)*256+e;
            proof.seen[i]=true;
            proof.verified_addresses[i]=reinterpret_cast<uintptr_t>(owner_cache.device_slot(owner_cache.slot_of(l,e)));
        }
    }
    need(proof.finish(err) && images.sealed() && proof.resident_dual_sealed,"complete scoped proof didn't seal");
    uint64_t bytes=0;
    need(!images.image(true,layer+1,0,256,bytes) && !images.image(true,layer,255,254,bytes),"foreign slot leaked an image");
    const auto beat=[]{};
    cache.writes.clear();cache.reads=0;
    need(!proof.rebind_host_one(cache,0,P::Original,beat,err) && cache.writes.empty(),"foreign owner wrote bytes");
    cache.skew_last_address=true;
    need(!proof.rebind_host_one(cache,dev,P::Original,beat,err) && cache.writes.empty(),"moved unaffected address was accepted");
    cache.skew_last_address=false;
    need(proof.rebind_host_one(cache,dev,P::Original,beat,err) && cache.image==source,"Original rebind changed source bytes");
    need(Q::active_leaf()==P::Phase,"rebind published a leaf before recapture");
    need(Q::publish_leaf(P::Original) && !Q::active_layer(layer) && Q::payload_offset(layer,P::Original)==0 &&
         Q::payload_offset(layer+1,P::Original)==phase,"Original branch/view disagrees with storage");
    need(K::qwen4_w4a4_pack_expert_v1(source.data(),source.size(),C::source_layout(layer),expected.data(),expected.size(),err),
         "reference Phase pack failed");
    need(proof.rebind_host_one(cache,dev,P::Phase,beat,err) && cache.image==expected,"Phase rebind changed packed bytes");
    need(cache.reads==512 && cache.writes.size()==512,"unexpected transition transport count");
    for(int e=0;e<256;++e)
        need(cache.writes[e]==std::pair<int32_t,int64_t>{e,orig} &&
             cache.writes[e+256]==std::pair<int32_t,int64_t>{e,phase},"transition accessed a dual/shared bank or wrong extent");
    cache.corrupt_read=cache.reads+256;
    need(!proof.rebind_host_one(cache,dev,P::Phase,beat,err) && Q::active_leaf()==P::Original,
         "failed final readback returned success or published a mixed leaf");
}
}
namespace strata::kernels::cpu {const ExpertLayout& expert_layout(){return layout;}}
namespace strata::core {
uint64_t fnv1a64(const uint8_t* p,uint64_t n,uint64_t h){for(uint64_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;}
}
int main(int argc,char** argv){
    try{
        need(argc==2,"mode required");
        if (!std::strcmp(argv[1],"resident-dual")) {
            setenv("STRATA_Q4_AFFINE_GU","0",1);
            setenv("STRATA_Q4_W4A4","g16-g32pp-image-original-resident-dual",1);
            fixture();dual_fixture();
            std::printf("CPU_RESIDENT_DUAL_PASS checks=%d mock_transport_only=1\n",checks);return 0;
        }
        if (!std::strcmp(argv[1],"resident-dual-host-one")) {
            setenv("STRATA_Q4_AFFINE_GU","0",1);
            setenv("STRATA_Q4_W4A4",C::profile::kResidentDualHostOneControl,1);
            fixture();host_one_fixture();
            std::printf("CPU_RESIDENT_DUAL_HOST_ONE_PASS checks=%d mock_transport_only=1\n",checks);return 0;
        }
        const bool modality=!std::strcmp(argv[1],"g16-g32pp-image-original");
        const bool phase_mixed=modality||!std::strcmp(argv[1],"g16-g32pp");
        const bool g16=phase_mixed||!std::strcmp(argv[1],"g16");
        const bool w4=g16||!std::strcmp(argv[1],"w4a4");
        setenv("STRATA_Q4_AFFINE_GU",w4?"0":argv[1],1);setenv("STRATA_Q4_W4A4",modality?"g16-g32pp-image-original":phase_mixed?"g16-g32pp":g16?"g16":w4?"1":"0",1);fixture();
        need(C::profile::parse("dot4","1").error,"overlapping numerical profiles admitted");
        need(C::profile::parse("0","01").error,"noncanonical W4A4 control admitted");
        need(C::profile::parse("dot8","g16").error,"G16/affine overlap admitted");
        need(C::profile::parse("0","G16").error,"noncanonical G16 control admitted");
        need(!C::profile::parse("0","g16").error&&C::profile::parse("0","g16").w4a4_g16,
             "explicit G16 profile not resolved");
        need(C::profile::parse("dot4","g16-g32pp").error,"mixed/affine overlap admitted");
        need(C::profile::parse("0","g16-g32").error,"undeclared mixed profile admitted");
        const auto mixed=C::profile::parse("0","g16-g32pp");
        need(!mixed.error&&mixed.w4a4&&mixed.w4a4_g16&&mixed.w4a4_prefill_g32,"explicit phase profile not resolved");
        const auto image=C::profile::parse("0","g16-g32pp-image-original");
        need(!image.error&&image.image_original&&image.w4a4_prefill_g32,"explicit modality profile not resolved");
        need(C::profile::parse("dot8","g16-g32pp-image-original").error,"modality/affine overlap admitted");
        need(C::profile::parse("0","g16-g32pp-image").error,"modality alias admitted");
        const bool on=C::profile::requested();std::string err;need(!C::profile::config().error,"invalid profile");
        need(C::profile::w4a4_use_g16(C::profile::W4A4Consumer::Decode)==g16&&
             C::profile::w4a4_use_g16(C::profile::W4A4Consumer::Prefill)==(g16&&!phase_mixed),"consumer arithmetic differs");
        const std::string frozen_identity=C::profile::math_identity();
        setenv("STRATA_Q4_W4A4",w4?"0":"g16-g32pp",1);
        need(C::profile::requested()==on&&C::profile::w4a4()==w4&&frozen_identity==C::profile::math_identity(),
             "request-time environment changed immutable process arithmetic");
        const uint64_t extra=w4?458752:524288,payload=1900544+extra;
        need(C::layout_ok(strata::core::kCompiledGeometry,err),err.c_str());
        uint64_t added=0;std::array<uint64_t,4> owner{};
        for(int l=0;l<40;++l){
            const uint64_t expected=1900544+(on&&l>=8&&l<32?extra:0);
            need(C::payload_bytes(l)==expected,"per-layer runtime extent");
            need(layout.blob_offset(l,255)==uint64_t(l*256+255)*1900544,"source offsets changed");
            owner[size_t(l/10)]+=256*(expected-1900544);added+=256*(expected-1900544);
        }
        need(added==(on?(w4?2818572288ull:3221225472ull):0ull),"whole target budget");
        need(owner==(on?std::array<uint64_t,4>{512*extra,2560*extra,2560*extra,512*extra}:
                         std::array<uint64_t,4>{0,0,0,0}),"PP4 expanded byte distribution");
        need(C::max_payload_bytes()==(on?payload:1900544ull),"cache max extent");
        if(on){
            layout.fmt[8].d_type=12;need(!C::layout_ok(strata::core::kCompiledGeometry,err),"wrong typed down admitted");layout.fmt[8].d_type=13;
            layout.bytes[8]-=1;need(!C::layout_ok(strata::core::kCompiledGeometry,err),"short source admitted");layout.bytes[8]+=1;
            layout.fmt[8].tail_off=1;need(!C::layout_ok(strata::core::kCompiledGeometry,err),"source tail admitted");layout.fmt[8].tail_off=0;
        }
        std::vector<uint8_t> source(1900544,0);
        for(size_t i=1179648;i<source.size();++i)source[i]=uint8_t(i*43+17);
        for(size_t i=1179648;i<source.size();i+=176){source[i]=0;source[i+1]=0x3c;source[i+2]=0;source[i+3]=0x38;}
        const auto untouched=source;Cache cache;C::Fill fill;
        need(fill.slot(cache,8*256,8,0,source.data(),err),"bounded cache fill");
        need(source==untouched,"original source mutated");
        need(cache.image.size()==(on?payload:1900544u),"fill used original prefix size");
        if(on){
            if(w4){
                std::vector<uint8_t> packed(K::kQwen4W4A4ExpertBytes);
                need(K::qwen4_w4a4_pack_expert_v1(source.data(),source.size(),C::source_layout(8),packed.data(),packed.size(),err),"reference complete pack");
                need(packed==cache.image,"complete W4A4 image omitted or truncated");
                need(C::profile::activation_bytes(8)==(g16?14336:11264)&&
                     C::profile::hidden_bytes(64)==(g16?28672:22528),"W4A4 scratch geometry");
                need(C::profile::hidden_bytes(64)<=64*(512/32)*36,"native hidden scratch bound");
                need(!std::strcmp(C::profile::math_identity(),modality?C::profile::kModalityMathIdentity:phase_mixed?C::profile::kW4A4PhaseMathIdentity:g16?K::kQwen4W4A4G16Math:K::kQwen4W4A4Math),
                     "W4A4 numerical identity");
            }else{
                std::vector<uint8_t> packed(K::kQwen4AffineGuBytes);
                need(K::qwen4_affine_pack_gu_v1(source.data(),source.size(),C::source_layout(8),packed.data(),packed.size(),err),"reference pack");
                need(!std::memcmp(packed.data(),cache.image.data(),packed.size()),"GU planes omitted");
                need(!std::memcmp(source.data()+1179648,cache.image.data()+1703936,720896),"down not relocated unchanged");
            }
            need(cache.reads==1&&fill.bytes[8]==payload&&fill.count[8]==1,"full byte readback count");
            need(!fill.slot(cache,8*256,8,0,source.data(),err),"duplicate identity accepted");
            Cache small;small.room=1900544;C::Fill short_fill;
            need(!short_fill.slot(small,8*256,8,0,source.data(),err)&&small.copies==0,"undersized slot copied");
            Cache bad;bad.corrupt=true;C::Fill bad_fill;
            need(!bad_fill.slot(bad,8*256,8,0,source.data(),err)&&!bad_fill.seen[8*256],"expanded-tail corruption missed");
            need(!fill.owner(cache,0,0,10,err),"incomplete typed readback owner accepted");
            need(!fill.finish(err),"incomplete whole-model witness accepted");
            C::Fill census;
            for(int l=0;l<40;++l){census.count[size_t(l)]=256;census.bytes[size_t(l)]=256*C::payload_bytes(l);}
            census.seen.fill(true);
            for(int d=0;d<4;++d){cache.owner=d;need(census.owner(cache,d,d*10,d*10+10,err),"complete structural census rejected");}
            need(census.finish(err),"complete structural footer rejected");
            census.seen[31*256+255]=false;need(!census.finish(err),"missing last identity accepted");
            census.seen[31*256+255]=true;census.bytes[31]-=extra;need(!census.owner(cache,3,30,40,err),"old-prefix byte census accepted");
        }else{
            need(cache.image==source&&cache.reads==0,"default-OFF fill changed");
        }
        using Leaf=C::profile::ExpertLeaf;
        for (Leaf current:{Leaf::Phase,Leaf::Original}) for (bool image_present:{false,true}) for (bool prefix:{false,true}) {
            const Leaf expected=image_present?Leaf::Original:prefix?current:Leaf::Phase;
            need(C::profile::request_leaf(current,image_present,prefix)==expected,"modality request boundary differs");
        }
        Cache original_cache;C::Fill original_fill(Leaf::Original,1);
        if(modality){
            need(C::profile::active_leaf()==Leaf::Phase&&C::profile::active_layer(8),"initial phase leaf differs");
            need(original_fill.slot(original_cache,8*256,8,0,source.data(),err),"original in-place payload rejected");
            need(original_cache.image==source&&original_cache.reads==1,"original full payload was transformed or not verified");
            need(original_fill.bytes[8]==1900544&&original_fill.staging.empty(),"original rebind allocated a packed sidecar");
            Cache corrupt_original;corrupt_original.corrupt_last=true;C::Fill corrupt_fill(Leaf::Original,1);
            need(!corrupt_fill.slot(corrupt_original,8*256,8,0,source.data(),err)&&!corrupt_fill.seen[8*256],
                 "original final-payload-byte corruption was published");
            need(!original_fill.finish(err),"partial original-bank proof accepted");
            need(C::profile::publish_leaf(Leaf::Original)&&!C::profile::active_layer(8),"original dispatch remains transformed");
            need(C::profile::selected_layer(8)&&C::payload_bytes(8)==payload&&C::max_payload_bytes()==payload,
                 "active leaf changed immutable slot geometry");
            C::Fill back(Leaf::Phase,2);Cache phase_cache;
            need(back.slot(phase_cache,8*256,8,0,source.data(),err)&&phase_cache.image.size()==payload,
                 "phase repack incorrectly used current original execution leaf");
            need(C::profile::publish_leaf(Leaf::Phase)&&C::profile::active_layer(8),"phase dispatch was not restored");
            need(!C::profile::publish_leaf(static_cast<Leaf>(2)),"invalid leaf admitted");
            need(frozen_identity==C::profile::math_identity(),"leaf rebind changed immutable policy identity");
            Cache too_small;too_small.room=1900544;C::Fill smaller(Leaf::Original,3);
            need(!smaller.slot(too_small,8*256,8,0,source.data(),err)&&too_small.copies==0,
                 "original rebind lost the fixed phase-slot capacity requirement");
        }else{
            need(!original_fill.slot(original_cache,8*256,8,0,source.data(),err)&&original_cache.copies==0,
                 "old profile admitted modality bank replacement");
            need(!C::profile::publish_leaf(Leaf::Original),"old profile admitted mutable execution math");
        }
        std::printf("CPU_AFFINE_CACHE_PASS mode=%s checks=%d mock_transport_only=1\n",argv[1],checks);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
