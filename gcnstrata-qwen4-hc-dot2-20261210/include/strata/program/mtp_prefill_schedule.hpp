#pragma once

#include <cstddef>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <utility>

namespace strata::program::mtp_schedule {

enum class Mode : int { off=0, snapshot_sync=1, snapshot_async=2 };
constexpr int64_t kRows=4096, kWidth=8192;
constexpr size_t kBytes=size_t(kRows)*kWidth*sizeof(float);
static_assert(kBytes==134217728);

inline bool inactive(const char* value) {return !value || std::strcmp(value,"0")==0;}

// Actual cache metadata, not the number of requested cache slots. Reject a hole,
// duplicate slot, foreign-owner entry, helper encoding or mismatched active map.
// The four local slot spaces are independent and need not share their ordering.
template<class Slot>
bool resident_map(const int32_t* host, size_t count, Slot slot) {
    if(!host || count!=40*256) return false;
    for(int owner=0;owner<4;++owner) {
        std::array<bool,2560> seen{};
        for(int layer=0;layer<40;++layer) for(int expert=0;expert<256;++expert) {
            const int32_t s=slot(owner,layer,expert);
            if(layer/10!=owner) {if(s!=-1) return false;continue;}
            if(s<0 || s>=2560 || seen[size_t(s)] || host[layer*256+expert]!=s) return false;
            seen[size_t(s)]=true;
        }
    }
    return true;
}

inline bool parse(const char* value, Mode& mode, std::string& err) {
    if(!value || std::strcmp(value,"0")==0) mode=Mode::off;
    else if(std::strcmp(value,"1")==0) mode=Mode::snapshot_sync;
    else if(std::strcmp(value,"2")==0) mode=Mode::snapshot_async;
    else {err="MTP prefill pipe: selector must be exactly 0, 1 or 2";return false;}
    return true;
}

// Preserve the original max_t4 skip decision BEFORE its possible T8 widening.
// Every kept input is a contiguous suffix; callers retain original T/cell0.
constexpr int64_t first_input(int64_t rows, int64_t cell0, int64_t first_needed) {
    int64_t offset=0;
    while(offset<rows) {
        const int64_t original=rows-offset<4 ? rows-offset : 4;
        if(cell0+offset+original>first_needed) break;
        offset+=original;
    }
    return offset;
}

struct Chunk {int64_t pos=0, rows=0;};
struct Counters {
    uint64_t run=0, request=0, submitted=0, published=0, copy_bytes=0, drains=0, forced_sync=0;
    int64_t begin=0, requested=0, queued=0, completed=0;
};

// At most one last-owner callback writes this state. A predecessor gets the
// successor's previous future before launching its next callback (which may be
// on a different host thread). begin() precedes every stage launch and finish()
// follows every future join. Those get() edges transfer the single ownership.
// Backend::snapshot consumes its source before returning, enqueue uses only the
// owned slot, and wait drains every operation even after a partial enqueue.
template<class Backend> class Pipeline {
    Backend& backend_;
    Mode mode_;
    bool active_=false, dirty_=false, pending_=false, failed_=false;
    Chunk chunk_{};
    Counters counts_{};
    uint64_t runs_=0;

    bool reject(std::string& err, const char* why) {
        failed_=true;
        err=std::string("MTP prefill pipe: ")+why;
        return false;
    }
public:
    Pipeline(Backend& backend, Mode mode):backend_(backend),mode_(mode) {}
    ~Pipeline() { if(active_ || dirty_ || pending_) backend_.unretired(); }
    Pipeline(const Pipeline&)=delete;
    Pipeline& operator=(const Pipeline&)=delete;
    bool enabled() const {return mode_!=Mode::off;}
    bool idle() const {return !active_ && !dirty_ && !pending_;}
    bool active() const {return active_;}
    bool pending() const {return pending_;}
    const Counters& counters() const {return counts_;}

    bool begin(int64_t pos, int64_t rows, std::string& err, uint64_t request=0) {
        if(!enabled()) return true;
        if(active_ || dirty_ || pending_ || pos<0 || rows<1 || pos>std::numeric_limits<int64_t>::max()-rows)
            return reject(err,"invalid or overlapping run");
        counts_={}; counts_.run=++runs_;counts_.request=request;counts_.begin=pos;counts_.requested=rows;
        counts_.queued=counts_.completed=pos;
        failed_=false;active_=true;
        return true;
    }

    template<class Publish> bool retire(Publish&& publish, std::string& err) {
        if(!dirty_) return !failed_;
        ++counts_.drains;
        if(!backend_.wait(err)) return reject(err,"consumer drain failed");
        dirty_=false;
        if(pending_) {
            // The event is complete before publishing its reusable frontier.
            // Clear the obligation before a user callback can fail/throw.
            pending_=false;
            counts_.completed=chunk_.pos+chunk_.rows;
            try {
                if(!publish(chunk_.rows,chunk_.pos,err)) {failed_=true;return false;}
            } catch(...) {failed_=true;throw;}
            ++counts_.published;
        }
        return !failed_;
    }

    template<class Publish> bool submit(const float* source, const int32_t* tokens, int64_t rows,
                                        int64_t pos, bool force_sync, Publish&& publish, std::string& err) {
        if(!enabled() || !active_ || failed_ || !source || !tokens || rows<1 || rows>kRows ||
            pos!=counts_.queued || pos>counts_.begin+counts_.requested-rows)
            return reject(err,"invalid callback frontier or shape");
        if(!retire(publish,err)) return false;
        // Mark dirty before either backend call: a failed/throwing operation
        // may already have queued DMA. finish() still owns the drain.
        dirty_=true;
        uint64_t copied=0;
        if(!backend_.snapshot(source,rows,pos,copied,err)) {failed_=true;return false;}
        counts_.copy_bytes+=copied;
        if(!backend_.enqueue(tokens,rows,pos,err)) {failed_=true;return false;}
        chunk_={pos,rows};pending_=true;
        counts_.queued=pos+rows;
        ++counts_.submitted;
        if(force_sync) ++counts_.forced_sync;
        if(mode_==Mode::snapshot_sync || force_sync) return retire(publish,err);
        return true;
    }

    template<class Publish> bool finish(Publish&& publish, std::string& err) {
        if(!enabled()) return true;
        struct End {bool& active;~End(){active=false;}} end{active_};
        const bool ok=retire(publish,err);
        if(dirty_ || pending_) return reject(err,"completion obligation survived drain");
        if(ok && counts_.queued!=counts_.completed) return reject(err,"completed frontier differs from queued");
        return ok;
    }
};

// These two helpers are also exercised with real host futures. Every get is
// attempted even when one future fails/throws; stream cleanup and callback
// completion still run. The first exception is rethrown only after all drains.
template<class Stage, class Next, class Join, class Drain>
bool join_chain(Stage* first, Next next, Join join, Drain drain, std::string& err) {
    bool ok=true;std::exception_ptr pending;
    for(Stage* p=first;p;p=next(p)) {
        try {if(!join(p,err)) ok=false;}
        catch(...) {if(!pending) pending=std::current_exception();ok=false;}
    }
    for(Stage* p=first;p;p=next(p)) {
        try {if(!drain(p,err)) ok=false;}
        catch(...) {if(!pending) pending=std::current_exception();ok=false;}
    }
    if(pending) std::rethrow_exception(pending);
    return ok;
}

template<class Body, class Join, class Finish>
bool complete_run(Body body, Join join, Finish finish, std::string& err) {
    bool body_ok=false,join_ok=false,finish_ok=false;
    std::exception_ptr pending;
    try {body_ok=body();} catch(...) {pending=std::current_exception();}
    try {join_ok=join();} catch(...) {if(!pending)pending=std::current_exception();}
    // Preserve the original failure text while still draining the consumer.
    std::string finish_err;
    try {finish_ok=finish(finish_err);} catch(...) {if(!pending)pending=std::current_exception();}
    if(!finish_ok && err.empty()) err=std::move(finish_err);
    if(pending) std::rethrow_exception(pending);
    return body_ok && join_ok && finish_ok;
}

} // namespace strata::program::mtp_schedule
