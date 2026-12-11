// Explicit micro target only; runtime MMQ configuration stays unchanged.
#pragma once
#include "strata/prefill/moe_mmq.hpp"
namespace strata::prefill::mmq::probe {
// false: outside Q4_K GU/original-selected-J64. Same I128/CTA grid as stock.
bool try_run_q4k_wave8(const Product& product, void* stream);
}
