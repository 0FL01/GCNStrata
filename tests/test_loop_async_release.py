"""Run shared signal/drain methods; reject driver entry while any peer is waiting.

This covers fatal-path wake-up and bounded release, including optional peer
helpers. It does not execute or qualify the historical standalone Loop driver.
"""
import os
from pathlib import Path
import subprocess
import tempfile

src=(Path(__file__).resolve().parents[1]/'src/core/verify.cpp').read_text()
methods=src[src.index('void Verifier::signal_gpu_waits()'):src.index('void Verifier::trace_ev(')]
stub=r'''
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <xmmintrin.h>
using Clock=std::chrono::steady_clock; using cudaStream_t=void*;
constexpr int cudaSuccess=0,cudaErrorNotReady=1;
struct WaitPeer {
  bool signaled=false;
  void signal(){signaled=true;}
  bool drain(int timeout_ms){assert(signaled);assert(timeout_ms>=0);return true;}
};
struct Verifier {
  int device_=0,hs_triggered_=0,hs_launched_=0; uint32_t words[4]={};
  uint32_t *h_flag_=&words[0],*h_flagA_=&words[1],*h_flagB_=&words[2],*hflag_in_h_=&words[3];
  const void *loop_steps_=this; bool always_publish_=true; std::atomic<bool>released_{false};
  cudaStream_t cs_=this,copy_=nullptr;
  WaitPeer ep_helper_,dense_peers_,window_;
  std::atomic<WaitPeer*> ep_window_cancel_{&window_};
  void signal_gpu_waits(); bool release_gpu_waits(int);
  void trace_ev(const char*,int,int,int) {} void hs_poll(std::string&) {}
};
std::atomic<Verifier*> g_live[16]{}; bool grouped=true; int state=cudaSuccess,queries=0;
void checked() { for(int i:{1,8}) if(grouped || i==8) {auto* v=g_live[i].load(); assert(v->released_.load());assert(v->ep_helper_.signaled&&v->dense_peers_.signaled&&v->window_.signaled);for(auto w:v->words)assert(w==UINT32_MAX);} }
struct OnDevice {explicit OnDevice(int){checked();}};
int cudaStreamQuery(cudaStream_t){checked();++queries;return state;}
double ms_since(Clock::time_point){return 6;}
'''
test=r'''
int main(){for(int error:{0,1,2}){Verifier a,b;g_live[1]=&a;g_live[8]=&b;state=error;queries=0;
  assert(b.release_gpu_waits(5)==(error==0));assert(queries==1);}
  Verifier a,b; g_live[1]=&a;g_live[8]=&b; grouped=false;b.always_publish_=false;state=0;
  assert(b.release_gpu_waits(5));assert(!a.released_);}
'''
with tempfile.TemporaryDirectory() as d:
    exe=Path(d)/'check'
    subprocess.run([os.environ.get('CXX','c++'),'-x','c++','-std=c++17','-Wall','-Werror','-o',str(exe),'-'],input=stub+methods+test,text=True,check=True)
    subprocess.run([exe],check=True)
