#ifndef HPP_GUARD_ARGMIN_DETAIL_STATUS_CLAIM_H
#define HPP_GUARD_ARGMIN_DETAIL_STATUS_CLAIM_H

#include "argmin/detail/criteria_state.h"
#include "argmin/detail/hint_precedence.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include <cstdint>
#include <optional>

namespace argmin
{
namespace detail
{

// A status whose stopping test accepted the final iterate is a claim about that iterate.
constexpr bool certifies_iterate(solver_status status) noexcept
{
    return status == solver_status::converged || status == solver_status::ftol_reached
        || status == solver_status::xtol_reached || status == solver_status::stalled;
}

// A stop on a negligible step, unlike a first-order stop, has not tested the point's stationarity.
constexpr bool stops_on_small_step(solver_status status) noexcept
{
    return status == solver_status::xtol_reached || status == solver_status::stalled;
}

// The violation a claim is judged on and an iterate ranked by, over the constraint rows and the box. A NaN in either
// leg is the result, so a non-finite iterate never reads as feasible.
template <typename Scalar>
constexpr Scalar claim_violation(Scalar rows, Scalar box) noexcept
{
    return (box > rows || box != box) ? box : rows;
}

// Every claim about the final iterate includes primal feasibility, the box included, by N&W 2e Definition 12.1. A
// stationarity threshold above the feasibility tolerance lets a composite KKT residual pass at an infeasible iterate,
// so the claim is gated on the violation directly, as IPOPT requires constr_viol_tol alongside its overall tol (Ipopt
// options reference, Termination).
template <typename Scalar>
constexpr std::optional<solver_status> admit_claim(std::optional<solver_status> status, Scalar violation, Scalar feas_tol) noexcept
{
    if(status && certifies_iterate(*status) && !(violation <= feas_tol))
        return std::nullopt;
    return status;
}

// A policy whose model holds a non-finite evaluation cannot vouch for the iterate that model chose, whichever stopping
// test accepted it, so the claim becomes the non-finite evaluation it rests on. A small-step stop claims an acceptable
// point, as Ipopt's Solved_To_Acceptable_Level (acceptable_tol) and Knitro's near-optimal code -100 do, so its
// first-order measure must be within the acceptable level; a NaN measure is never within it.
template <typename Scalar>
constexpr std::optional<solver_status> admit_claim(std::optional<solver_status> status, const step_result<Scalar>& r, Scalar feas_tol, Scalar acceptable) noexcept
{
    if(status && certifies_iterate(*status) && r.holds_non_finite)
        return solver_status::non_finite_evaluation;
    if(status && stops_on_small_step(*status) && !(r.kkt_residual.value_or(r.gradient_norm) <= acceptable))
        return std::nullopt;
    return admit_claim(status, claim_violation(r.constraint_violation, r.bound_violation), feas_tol);
}

// A policy reports a status from a state its own stopping test ended (COBYLA's radius at its floor, collapsed
// ISRES mutation strengths, an exhausted SQP reset), which the next step would report again, so an inadmissible
// policy claim ends the solve without the claim; a criterion is retested on the next iterate, which may be feasible.
template <typename Scalar>
constexpr solver_status admit_policy_status(solver_status status, Scalar violation, Scalar feas_tol) noexcept
{
    return admit_claim(std::optional{status}, violation, feas_tol).value_or(solver_status::objective_stalled);
}

template <typename Scalar>
constexpr solver_status admit_policy_status(solver_status status, const step_result<Scalar>& r, Scalar feas_tol, Scalar acceptable) noexcept
{
    return admit_claim(std::optional{status}, r, feas_tol, acceptable).value_or(solver_status::objective_stalled);
}

// A rejected small-step stop recurs while the iterate barely moves, and a solver with no other stop would run out its
// budget, so as many consecutive rejections as the stall window end the solve without a claim, as Ipopt counts
// consecutive iterations before its acceptable termination (acceptable_iter, Ipopt options reference, Termination). A
// policy that ends on its own small-step test is exempt: that stop bounds the run, and it refuses by design meanwhile.
template <typename Scalar, typename Convergence>
bool rejection_cap_reached(const Convergence& convergence, bool rejected)
{
    if constexpr(requires { convergence.small_step_refusals_; })
    {
        small_step_refusals& refusals = convergence.small_step_refusals_;
        refusals.count = rejected ? refusals.count + 1 : 0;
        return rejected && !refusals.exempt && refusals.count >= stall_window_of<Scalar>(convergence);
    }
    else
        return false;
}

// A policy-reported status takes precedence and skips the convergence policy, which is consulted once per step
// because its windowed criteria advance on every call.
template <typename Scalar, typename Convergence>
solver_status resolve_step_status(const step_result<Scalar>& r, const Convergence& convergence, std::uint32_t iteration, Scalar feas_tol, Scalar acceptable)
{
    if(r.policy_status)
    {
        rejection_cap_reached<Scalar>(convergence, false);
        return admit_policy_status(*r.policy_status, r, feas_tol, acceptable);
    }
    const std::optional<solver_status> stop = convergence.check(r, iteration);
    const std::optional<solver_status> admitted = admit_claim(stop, r, feas_tol, acceptable);
    if(rejection_cap_reached<Scalar>(convergence, stop && stops_on_small_step(*stop) && !admitted))
        return solver_status::objective_stalled;
    return admitted.value_or(solver_status::running);
}

}
}

#endif
