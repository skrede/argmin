#ifndef HPP_GUARD_ARGMIN_DETAIL_CRITERIA_STATE_H
#define HPP_GUARD_ARGMIN_DETAIL_CRITERIA_STATE_H

#include "argmin/detail/criteria_run.h"
#include "argmin/detail/hint_precedence.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/solver/criteria_bindings.h"

#include "argmin/options/convergence_defaults.h"

#include <tuple>
#include <cstdint>
#include <optional>

namespace argmin
{
namespace detail
{

// The violation a claim is judged on and an iterate ranked by, over the constraint rows and the box. A NaN in either
// leg is the result, so a non-finite iterate never reads as feasible.
template <typename Scalar>
constexpr Scalar claim_violation(Scalar rows, Scalar box) noexcept
{
    return (box > rows || box != box) ? box : rows;
}

// Every claim about an iterate includes its primal feasibility, the box included (N&W 2e Definition 12.1).
template <typename Scalar>
constexpr bool feasible_within(const step_result<Scalar>& r, Scalar tolerance) noexcept
{
    return claim_violation(r.constraint_violation, r.bound_violation) <= tolerance;
}

template <typename Criterion>
void reset_criterion(const Criterion& criterion)
{
    if constexpr(requires { criterion.reset(); })
        criterion.reset();
}

template <typename... Criteria>
void reset_criteria(const std::tuple<Criteria...>& criteria)
{
    std::apply([](const auto&... each) { (reset_criterion(each), ...); }, criteria);
}

template <typename Criterion, typename Scalar>
bool criterion_within_capacity(const Criterion& criterion, const stall_hints<Scalar>& hints)
{
    if constexpr(requires {
                     Criterion::capacity;
                     criterion.window_in_force(hints);
                 })
        return criterion.window_in_force(hints) <= Criterion::capacity;
    else
        return true;
}

// A windowed criterion keeps a fixed buffer, so a window it cannot hold rejects the problem instead of being shortened.
template <typename Convergence>
bool within_capacity(const Convergence& convergence)
{
    if constexpr(requires {
                     convergence.criteria;
                     convergence.criteria_run_;
                 })
        return std::apply([&](const auto&... each) { return (criterion_within_capacity(each, convergence.criteria_run_.hints()) && ...); }, convergence.criteria);
    else
        return true;
}

template <typename Criterion, typename Scalar>
void take_window(const Criterion& criterion, const stall_hints<Scalar>& hints, std::uint32_t& window)
{
    if constexpr(requires { criterion.window_in_force(hints); })
        window = criterion.window_in_force(hints);
}

// The stall window in force, read from the windowed criterion with the caller's setting over the policy's hint; the
// library default for a convergence without one, which no hint reaches.
template <typename Scalar, typename Convergence>
std::uint32_t stall_window_of(const Convergence& convergence)
{
    std::uint32_t window = convergence_defaults<Scalar>::stall_window;
    if constexpr(requires {
                     convergence.criteria;
                     convergence.criteria_run_;
                 })
        std::apply([&](const auto&... each) { (take_window(each, convergence.criteria_run_.hints(), window), ...); }, convergence.criteria);
    return window;
}

template <typename Criterion, typename Scalar>
bool criterion_small_step(const Criterion& criterion, const step_result<Scalar>& r, std::uint32_t iteration)
{
    if constexpr(requires { criterion.small_step(r, iteration); })
        return criterion.small_step(r, iteration);
    else
        return false;
}

// Whether a step criterion's own test saw a small step, whatever feasibility then decided about the claim.
template <typename Convergence, typename Scalar>
bool takes_small_step(const Convergence& convergence, const step_result<Scalar>& r, std::uint32_t iteration)
{
    if constexpr(requires { convergence.criteria; })
        return std::apply([&](const auto&... each) { return (criterion_small_step(each, r, iteration) || ...); }, convergence.criteria);
    else
        return criterion_small_step(convergence, r, iteration);
}

// A criterion is bound in its own scalar type, which need not be the step's.
template <typename Criterion, typename Scalar>
criteria_bindings<typename Criterion::scalar_type> bindings_for(Scalar feas_tol)
{
    return {.feasibility_bound = static_cast<typename Criterion::scalar_type>(feas_tol)};
}

// A convergence, or a criterion used as the whole convergence, gates its claims at the feasibility tolerance in force
// the solver passes with the check; a convergence with only the two-argument check is called with that.
template <typename Convergence, typename Scalar>
std::optional<solver_status> check_at(const Convergence& convergence, const step_result<Scalar>& r, std::uint32_t iteration, Scalar feas_tol)
{
    if constexpr(requires { convergence.check(r, iteration, feas_tol); })
        return convergence.check(r, iteration, feas_tol);
    else if constexpr(requires { convergence.check(r, iteration, bindings_for<Convergence>(feas_tol)); })
        return convergence.check(r, iteration, bindings_for<Convergence>(feas_tol));
    else
        return convergence.check(r, iteration);
}

// A caller's options object holds the history of whatever it last ran, so an explicit solve starts it fresh unless the
// call resumes its own iteration or time budget. The current policy's hints go in first, resumes included, so the
// capacity check and the solve see the values in force. The core's stored object is reset only by reset and
// reset_clear. An object over capacity keeps its history: the solve loop rejects it before its first step.
template <typename Core, typename Options>
void enter_explicit_solve(const Core& core, const Options& opts)
{
    core.write_policy_hints(opts.convergence);
    const solver_status status = core.status();
    if(within_capacity(opts.convergence) && status != solver_status::budget_exhausted && status != solver_status::time_limit_reached)
        reset_criterion(opts.convergence);
}

}
}

#endif
