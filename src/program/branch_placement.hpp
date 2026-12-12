#pragma once
#include "strata/platform/aux_cpus.hpp"
#include <sched.h>
#include <time.h>
#include <stdexcept>

namespace strata::program {
// Runtime topology, not CPU-number arithmetic. Require a singleton host mask
// and a permitted off-host logical CPU on a different physical core. The aux
// plan alone may include the host's SMT sibling. Never change the host mask.
struct BranchPlacement {
    int host=-1, worker=-1, poll=-1, at_ready=-1, at_done=-1;
    aux_cpus::LogicalCpu main_core, branch_core;
    double cpu_start=0, cpu_submit=0, cpu_done=0;

    static int singleton() {
        cpu_set_t mask;
        if (sched_getaffinity(0,sizeof mask,&mask) || CPU_COUNT(&mask)!=1) return -1;
        const int c=sched_getcpu();
        return c>=0 && CPU_ISSET(c,&mask) ? c : -1;
    }
    bool prepare() {
        const int parent=singleton();
        poll=at_ready=at_done=-1;
        if (parent<0) return false;
        if (worker>=0) return host==parent;
        const char* text=std::getenv("STRATA_OFF13_CPU");
        std::vector<int> cpus;
        if (!text || !aux_cpus::parse_cpu_list(text,cpus) || cpus.size()!=1 || cpus[0]>=CPU_SETSIZE) return false;
        host=parent;
        worker=cpus[0];
        auto topology=aux_cpus::read_topology({host,worker});
        main_core=topology[0]; branch_core=topology[1];
        return main_core.pkg>=0 && branch_core.pkg>=0 && main_core.core>=0 && branch_core.core>=0 &&
               (main_core.pkg!=branch_core.pkg || main_core.core!=branch_core.core);
    }
    void pin() const {
        cpu_set_t mask;
        if (!aux_cpus::place_off_host() || sched_getaffinity(0,sizeof mask,&mask) || !CPU_ISSET(worker,&mask))
            throw std::runtime_error("branch CPU unavailable in off-host mask");
        CPU_ZERO(&mask);
        CPU_SET(worker,&mask);
        if (sched_setaffinity(0,sizeof mask,&mask) || singleton()!=worker)
            throw std::runtime_error("branch CPU pin failed");
        aux_cpus::note_owned_thread();
    }
    static double cpu_ms() {
        timespec t{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) throw std::runtime_error("branch CPU clock");
        return t.tv_sec*1000.0+t.tv_nsec*1.e-6;
    }
    bool valid(bool tp) const {
        return at_ready==worker && at_done==worker && singleton()==host && poll==(tp ? host : -1);
    }
};
} // namespace strata::program
