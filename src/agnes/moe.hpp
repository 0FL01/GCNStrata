#pragma once
#include "agnes.hpp"
namespace agnes {
// U3: [expert,row,32] tiles, coalesced three uint32 planes and one uint8 plane.
// Each dword packs four byte lanes. In each lane w0={q0:3,q1:3,q6lo:2},
// w1={q2:3,q3:3,q7lo:2}, w2={q4:3,q5:3,q7hi:1,q6hi:1}, MSB first.
// qj carries signed three-bit codes for columns 4*j+[0..3]. State byte
// has four LSB-first fields a+2*s, one per 8. Operand (2*q+a)<<s.
struct Bank {
    const uint32_t *p0, *p1, *p2;
    const uint8_t* state;
    const uint16_t* scale; // BF16 [expert,row]
    const float* transform; // signed multiplier before H, GU [2560], down [512,640]
    int rotation; // 1, 128 or 512
    // Mixed: slot[e] == -1 for SQ3. For SQ4, each plane holds the
    // two signed nibbles of a G8, fourth plane indexed by slot[e].
    const int* slot=nullptr;
    const uint32_t* p3=nullptr;
};
// x [n,2560], routes & scores [n,10], output [n,2560] routed only.
void routed(Run r, Bank gu, Bank down, const float* x, const int* routes, const float* scores, float* out);
}
namespace agnes {
void routed_probe(Run,Bank,Bank,const float*,const int*,const float*,float*,int);
}
