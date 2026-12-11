// Explicit micro target only; the engine's MMQ configuration stays unchanged.
#pragma once
#include "strata/prefill/moe_mmq.hpp"
namespace strata::prefill::mmq::probe {
// false: this product is outside the narrow Q4_K GU/J64 experiment.
bool try_run_q4k_i64(const Product& product, void* stream);
}
