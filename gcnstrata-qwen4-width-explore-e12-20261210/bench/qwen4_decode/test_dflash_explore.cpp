// Host-only causal budget/lifetime checks. No target IDs or future labels.
#include <strata/spec/dflash2_policy.hpp>
#include <array>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using strata::spec::Dflash2Policy;
static constexpr std::array<float, 7> low{-3, -3, -3, -3, -3, -3, -3};
static void need(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static Dflash2Policy policy(bool width = true, bool explore = true) {
    Dflash2Policy p(width, explore);
    // Past rejected first proposals keep the ordinary choice away from T4.
    for (int i = 0; i < 300; ++i) p.observe_accept(low.data(), 7, 0);
    return p;
}
static void ordinary(Dflash2Policy& p, int choices) {
    for (int i = 0; i < choices; ++i) {
        const int expected = p.choose(low.data(), 7, 3.0);
        const int selected = p.choose_with_exploration(low.data(), 7, 3.0);
        need(selected == expected && !p.exploration_pending(), "unexpected intervention");
        p.observe_cost(1 + selected, 15.0);
    }
}

int main() try {
    for (bool width : {false, true}) {
        auto off = policy(width, false);
        ordinary(off, 1000);
        need(off.exploration_forced() == 0 && off.exploration_choices() == 0,
             "disabled mode changes exploration history");
    }
    auto invalid_mode = policy(false, true);
    ordinary(invalid_mode, 100);
    need(invalid_mode.exploration_forced() == 0, "exploration without per-width pricing");

    auto spaced = policy();
    std::vector<int> forced_at;
    for (int i = 1; i <= 100; ++i) {
        // Request/hot-cache boundaries do not replenish the policy lifetime.
        if (i == 1 || i == 30 || i == 60 || i == 90) spaced.begin_request();
        const int selected = spaced.choose_with_exploration(low.data(), 7, 3.0);
        const bool forced = spaced.exploration_pending();
        if (forced) { need(selected == 3, "intervention is not T4"); forced_at.push_back(i); }
        spaced.observe_cost(1 + selected, forced ? 23.5 : 15.0);
    }
    need(forced_at == std::vector<int>({17, 33, 49, 65}), "spacing/initial ordinary prefix changed");
    need(spaced.exploration_forced() == 4 && spaced.exploration_completed() == 4 &&
         spaced.exploration_abandoned() == 0 && spaced.exploration_ms() == 94.0,
         "intervention accounting differs");
    need(spaced.cost_samples(4) == 3 && spaced.measured_width(4) && spaced.cost(4) == 23.5,
         "four observed visits did not train three post-first samples");

    auto natural = policy();
    for (int i = 0; i < 4; ++i) natural.observe_cost(4, 23.5);
    ordinary(natural, 1000);
    need(natural.exploration_forced() == 0 && natural.measured_width(4),
         "already measured natural T4 consumes exploration");

    auto short_prefix = policy();
    for (int i = 0; i < 100; ++i) {
        const int n = i % 3;
        const int selected = short_prefix.choose_with_exploration(low.data(), n, 3.0);
        need(selected >= 0 && selected <= n && !short_prefix.exploration_pending(),
             "short prefix was expanded beyond available proposals");
    }
    need(short_prefix.exploration_choices() == 0 && short_prefix.exploration_forced() == 0,
         "short tail consumed eligible-choice spacing");

    auto stopped = policy();
    ordinary(stopped, 16);
    need(stopped.choose_with_exploration(low.data(), 7, 3.0) == 3 && stopped.exploration_pending(),
         "expected pending T4 probe");
    stopped.begin_request(); // STOP before execution, then a different/hot request.
    need(stopped.exploration_forced() == 1 && stopped.exploration_abandoned() == 1 &&
         stopped.exploration_completed() == 0 && stopped.exploration_ms() == 0,
         "STOP refunded budget or invented elapsed cost");
    stopped.observe_cost(4, 40.0); // Natural next-request visit must not charge the stale pick.
    need(stopped.exploration_ms() == 0 && stopped.exploration_completed() == 0,
         "pending choice leaked across a request boundary");
    ordinary(stopped, 15);
    need(stopped.choose_with_exploration(low.data(), 7, 3.0) == 3 && stopped.exploration_pending(),
         "lifetime spacing restarted after STOP");
    stopped.observe_cost(2, 20.0); // A tail truncation does not masquerade as T4 training.
    need(stopped.exploration_forced() == 2 && stopped.exploration_abandoned() == 2 &&
         stopped.exploration_completed() == 0, "truncated probe counted as full T4");

    auto budget = policy();
    ordinary(budget, 16);
    need(budget.choose_with_exploration(low.data(), 7, 3.0) == 3, "missing budget test probe");
    budget.observe_cost(4, 200.0);
    ordinary(budget, 1000);
    need(budget.exploration_forced() == 1 && budget.exploration_ms() == 200.0 &&
         !budget.measured_width(4), "elapsed budget was ignored or reported as trained");
    // The timer is observed after execution; 150ms stops future interventions,
    // not the already-running call. The external gate rejects this overshoot.

    auto capped = policy();
    for (int i = 0; i < 200; ++i) {
        capped.choose_with_exploration(low.data(), 7, 3.0);
        // Repeated STOPs cannot replenish the four lifetime interventions.
        capped.begin_request();
    }
    need(capped.exploration_forced() == 4 && capped.exploration_abandoned() == 4 &&
         capped.exploration_completed() == 0 && !capped.measured_width(4),
         "repeated abandoned probes bypass the lifetime cap");

    auto invalid_time = policy();
    ordinary(invalid_time, 16);
    invalid_time.choose_with_exploration(low.data(), 7, 3.0);
    invalid_time.observe_cost(4, std::numeric_limits<double>::quiet_NaN());
    need(!invalid_time.exploration_pending() && invalid_time.exploration_abandoned() == 1 &&
         invalid_time.exploration_ms() == 0 && invalid_time.cost_samples(4) == 0,
         "invalid timing became a valid cost sample");
    std::puts("DFLASH_EXPLORE_HOST_PASS spacing/natural-training/short-prefix/lifetime/STOP/truncation/budget");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
