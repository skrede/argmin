#ifndef HPP_GUARD_ARGMIN_DETAIL_HINT_PRECEDENCE_H
#define HPP_GUARD_ARGMIN_DETAIL_HINT_PRECEDENCE_H

#include "argmin/solver/criteria_bindings.h"

#include "argmin/options/convergence_defaults.h"

#include <cstdint>
#include <optional>

namespace argmin
{
namespace detail
{

struct no_policy_hints
{
};

struct small_step_refusals
{
    std::uint32_t count;
    bool exempt;
};

// A policy that ends on its own small-step test, such as a final trust radius, declares it in its options type.
template <typename PolicyOpts>
constexpr bool ends_on_own_small_step() noexcept
{
    if constexpr(requires { PolicyOpts::ends_on_own_small_step; })
        return PolicyOpts::ends_on_own_small_step;
    else
        return false;
}

template <typename T>
std::optional<T> in_force(const std::optional<T>& caller, const std::optional<T>& hint)
{
    return caller ? caller : hint;
}

template <typename T>
T in_force(const std::optional<T>& caller, const std::optional<T>& hint, T fallback)
{
    return caller.value_or(hint.value_or(fallback));
}

template <typename S, typename PolicyOpts>
stall_hints<S> stall_hints_of(const PolicyOpts& policy_opts)
{
    stall_hints<S> hints;
    if constexpr(requires { policy_opts.stall_window; })
        hints.window = policy_opts.stall_window;
    // A moving-asymptote policy arms the stall test; one with a conservativeness rho (rho_init or raa0) judges it on
    // the best feasible objective seen, which an objective oscillating about a reached optimum cannot raise.
    if constexpr(requires { policy_opts.stall_tolerance_threshold; })
    {
        hints.threshold = policy_opts.stall_tolerance_threshold.value_or(convergence_defaults<S>::stall_threshold);
        if constexpr(requires { policy_opts.rho_init; } || requires { policy_opts.raa0; })
            hints.track_best_seen_feasible = true;
    }
    return hints;
}

// Every slot is rewritten, empty where the policy gives no hint, so an options object reused with another policy
// keeps nothing from the previous one.
template <typename Convergence, typename PolicyOpts>
void write_hints(const Convergence& convergence, const PolicyOpts& policy_opts)
{
    if constexpr(requires { convergence.small_step_refusals_; })
        convergence.small_step_refusals_.exempt = ends_on_own_small_step<PolicyOpts>();
    if constexpr(requires { convergence.criteria_run_; })
        convergence.criteria_run_.take_hints(stall_hints_of<typename Convergence::scalar_type>(policy_opts));
}

template <typename Convergence, typename PolicyOpts, typename Policy>
void write_policy_hints(const Convergence& convergence, const std::optional<PolicyOpts>& policy_opts, const Policy& policy)
{
    if(policy_opts)
        write_hints(convergence, *policy_opts);
    else if constexpr(requires { policy.options; })
        write_hints(convergence, policy.options);
    else
        write_hints(convergence, no_policy_hints{});
}

}
}

#endif
