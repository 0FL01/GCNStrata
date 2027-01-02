#pragma once
#include "agnes.hpp"
namespace agnes {
// n=1 only. inject==nullptr: mixer. commit!=nullptr: fold x*inject into hc first.
void hyper1(Run r, Weights w, const float* hc, float* x, float* inject, float* commit);
}
