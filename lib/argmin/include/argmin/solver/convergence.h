#ifndef HPP_GUARD_ARGMIN_SOLVER_CONVERGENCE_H
#define HPP_GUARD_ARGMIN_SOLVER_CONVERGENCE_H

#include "argmin/detail/criteria_state.h"
#include "argmin/detail/hint_precedence.h"

#include "argmin/result/step_result.h"
#include "argmin/result/status.h"

#include "argmin/options/convergence_defaults.h"

#include <array>
#include <cmath>
#include <tuple>
#include <limits>
#include <cstdint>
#include <optional>
#include <algorithm>

namespace argmin
{

template <scalar S = double>
struct gradient_tolerance_criterion
{
    using scalar_type = S;
    // Direct-value literature default (no optional/inertness): a
    // default-constructed criterion is active out of the box.
    //
    // 1e-5 matches the pgtol convergence test of Byrd, Lu, Nocedal, Zhu
    // (1995), "A Limited Memory Algorithm for Bound Constrained
    // Optimization," SIAM J. Sci. Comput. 16(5):1190-1208 -- the
    // reference L-BFGS-B implementation's default gradient-norm stopping
    // tolerance, widely adopted as the conventional first-order
    // stationarity gate (e.g. scipy.optimize.fmin_l_bfgs_b default
    // pgtol=1e-5). Empirically swept against the Rosenbrock/HS regression
    // suite: fires well after L-BFGS-B reaches
    // machine-zero on Rosenbrock and does not trip prematurely on the HS
    // suite's constrained problems.
    S threshold{convergence_defaults<S>::gradient_threshold};

    // Stationarity is gated on the composite KKT residual (Lagrangian
    // stationarity + primal feasibility + dual feasibility +
    // complementarity) when populated by the policy, with a fallback to
    // gradient_norm for unconstrained / derivative-free policies that
    // leave kkt_residual nullopt. Under correct Lagrangian-gradient
    // reporting on constrained SQP policies, ||grad L|| can vanish at
    // intermediate iterates that are not yet KKT points (the multiplier
    // closure can drive the stationarity leg to zero while primal or
    // dual feasibility legs are still large). Gating on raw gradient_norm
    // there fires premature converged at non-KKT iterates; the composite
    // residual is the correct convergence quantity.
    //
    // Reference: Nocedal and Wright, "Numerical Optimization" 2e,
    //            Definition 12.1 (KKT first-order optimality conditions);
    //            eq. 12.34 (Lagrangian stationarity leg of the
    //            composite measure).
    std::optional<solver_status> check(const step_result<S>& r,
                                       std::uint32_t /*iteration*/) const
    {
        const S kkt = r.kkt_residual.value_or(r.gradient_norm);
        if(kkt < threshold)
            return solver_status::converged;
        return std::nullopt;
    }
};

template <scalar S = double>
struct objective_tolerance_criterion
{
    using scalar_type = S;
    // Direct-value literature default: 1e-10 matches the ftol convention
    // of Dennis and Schnabel's machine-precision-scaled function-value
    // stopping test (reproduced in N&W 2e Section 2.2), consistent with
    // the MINPACK default-tolerance convention (More, Garbow, Hillstrom
    // 1980, "User Guide for MINPACK-1," ANL-80-74) of sqrt(machine
    // epsilon)-to-eps^(2/3) for double precision (eps ~ 2.22e-16).
    // Empirically swept against Rosenbrock/HS.
    S threshold{convergence_defaults<S>::objective_threshold};
    S stationarity_threshold{convergence_defaults<S>::stationarity_threshold};
    // Primal feasibility is folded directly into r.kkt_residual via the
    // full first-order optimality error composition (stationarity + primal
    // equality + primal inequality + dual feasibility + complementarity).
    // A separate feasibility knob here would be two-knobs-for-one-test.
    //
    // Reference: Nocedal and Wright, "Numerical Optimization" 2e,
    //            Definition 12.1 (KKT conditions); eq. 12.34 (Lagrangian
    //            stationarity leg); max-composition across the five
    //            optimality legs.

    // K&W 2e Section 4.4: ftol convergence requires a small objective
    // change AND a small composite KKT residual (which now carries the
    // primal-feasibility information). Stationarity is evaluated against
    // kkt_residual (populated by gradient-aware policies) with a fallback
    // to gradient_norm for policies that leave kkt_residual nullopt.
    std::optional<solver_status> check(const step_result<S>& r,
                                       std::uint32_t iteration) const
    {
        if(iteration > 1 && std::abs(r.objective_change) < threshold)
        {
            const S kkt = r.kkt_residual.value_or(r.gradient_norm);
            if(kkt < stationarity_threshold)
                return solver_status::ftol_reached;
        }
        return std::nullopt;
    }
};

template <scalar S = double>
struct step_tolerance_criterion
{
    using scalar_type = S;
    // Direct-value literature default: 1e-8 matches the xtol convention
    // of sqrt(machine epsilon) (~1.49e-8 for double precision) used by
    // MINPACK / Dennis and Schnabel-style step-length stopping tests
    // (More, Garbow, Hillstrom 1980, "User Guide for MINPACK-1,"
    // ANL-80-74; N&W 2e Section 2.2). Empirically swept against
    // Rosenbrock/HS.
    S threshold{convergence_defaults<S>::step_threshold};

    // A null step (step_size == 0 because the policy intentionally made
    // no move -- SQP zero-step degeneracy, trust-region rho contraction,
    // restoration exhaustion) is not a stall: it is an algorithmic
    // signal that the policy needs more iterations, not fewer.
    //
    // A small step at an infeasible iterate (an SQP merit function can have
    // local minima there, N&W 2e Section 18.3) or far from stationarity
    // makes no claim: the solve loop admits the stall only within the
    // feasibility tolerance and the acceptable_stationarity level.
    std::optional<solver_status> check(const step_result<S>& r,
                                       std::uint32_t iteration) const
    {
        if(r.is_null_step)
            return std::nullopt;
        if(iteration > 1 && r.step_size < threshold)
            return solver_status::stalled;
        return std::nullopt;
    }
};

// Relative function decrease test (N&W 2e Section 2.2; K&W 2e Section 2.3)
template <scalar S = double>
struct objective_tolerance_rel_criterion
{
    using scalar_type = S;
    // No literature default: this is the NLopt-style ftol_rel override
    // (see slsqp_compatible_convergence below) rather than a member of
    // default_convergence, so it stays optional/inert until the caller
    // opts in via set_objective_threshold_rel(...).
    std::optional<S> threshold{};
    S stationarity_threshold{convergence_defaults<S>::stationarity_threshold};
    // Primal feasibility is folded directly into r.kkt_residual via the
    // full first-order optimality error composition (stationarity + primal
    // equality + primal inequality + dual feasibility + complementarity).
    // A separate feasibility knob here would be two-knobs-for-one-test.
    //
    // Reference: Nocedal and Wright, "Numerical Optimization" 2e,
    //            Definition 12.1 (KKT conditions); eq. 12.34 (Lagrangian
    //            stationarity leg); max-composition across the five
    //            optimality legs.

    // K&W 2e Section 4.4: ftol convergence requires a small relative
    // objective change AND a small composite KKT residual (which now
    // carries the primal-feasibility information). Stationarity is
    // evaluated against kkt_residual (populated by gradient-aware
    // policies) with a fallback to gradient_norm for policies that leave
    // kkt_residual nullopt.
    std::optional<solver_status> check(const step_result<S>& r,
                                       std::uint32_t iteration) const
    {
        if(!threshold)
            return std::nullopt;
        if(iteration > 1 &&
           std::abs(r.objective_change) / std::max(std::abs(r.objective_value), S(1)) < *threshold)
        {
            const S kkt = r.kkt_residual.value_or(r.gradient_norm);
            if(kkt < stationarity_threshold)
                return solver_status::ftol_reached;
        }
        return std::nullopt;
    }
};

// Relative step length test (N&W 2e Section 2.2; K&W 2e Section 2.3)
template <scalar S = double>
struct step_tolerance_rel_criterion
{
    using scalar_type = S;
    std::optional<S> threshold{};

    // Null steps are exempt, and the solve loop admits a claim as for
    // step_tolerance_criterion.
    std::optional<solver_status> check(const step_result<S>& r,
                                       std::uint32_t iteration) const
    {
        if(!threshold)
            return std::nullopt;
        if(r.is_null_step)
            return std::nullopt;
        if(iteration > 1 &&
           r.step_size / std::max(r.x_norm, S(1)) < *threshold)
            return solver_status::xtol_reached;
        return std::nullopt;
    }
};

// Stall detection: no progress in objective + constraint violation over a rolling window of K moves; a null step leaves
// the iterate in place, so it neither fills nor restarts the window. The combined metric catches SQP solvers that cycle
// between feasible and infeasible points, where the objective alone may appear to oscillate. K&W 2e Section 4.4.
template <scalar S = double>
struct stall_tolerance_criterion
{
    using scalar_type = S;
    // The largest shipped window (500, ISRES) rounded up to a power of two: 4096 bytes at double. A larger window is
    // rejected with invalid_problem, never shortened.
    static constexpr std::uint16_t capacity = 512;
    // An empty field is one the caller did not set: the policy's hint is then in force, else the library default.
    std::optional<S> threshold{};
    std::optional<std::uint16_t> window{};
    std::optional<bool> track_best_seen_feasible{};
    S feasibility_tolerance{convergence_defaults<S>::feasibility_tolerance};
    // Written by the solver core from the current policy at construction and at every explicit solve, never by the
    // caller, so a hint never reads back as a caller setting.
    mutable detail::stall_hints<S> policy_hints{};

    std::optional<S> threshold_in_force() const { return detail::in_force(threshold, policy_hints.threshold); }

    std::uint16_t window_in_force() const { return detail::in_force(window, policy_hints.window, convergence_defaults<S>::stall_window); }

    bool best_seen_feasible_in_force() const { return detail::in_force(track_best_seen_feasible, policy_hints.track_best_seen_feasible, false); }

    std::optional<solver_status> check(const step_result<S>& r,
                                       std::uint32_t iteration) const
    {
        const std::optional<S> tolerance = threshold_in_force();
        const std::uint16_t span = window_in_force();
        null_steps_ += static_cast<std::uint32_t>(r.is_null_step);
        if(!tolerance || span > capacity || r.is_null_step)
            return std::nullopt;
        const std::uint32_t move = iteration - null_steps_;
        const S metric = metric_of(r);
        buffer_[move % capacity] = metric;
        if(move < span)
            return std::nullopt;
        const S old_metric = buffer_[(move - span + 1) % capacity];
        if(std::abs(metric - old_metric) < *tolerance * std::max(std::abs(metric), S(1)))
            return solver_status::stalled;
        return std::nullopt;
    }

    void reset() const
    {
        buffer_.fill(S(0));
        best_seen_feasible_ = std::numeric_limits<S>::infinity();
        null_steps_ = 0;
    }

private:
    mutable std::uint32_t null_steps_{0};
    mutable std::array<S, capacity> buffer_{};
    mutable S best_seen_feasible_{std::numeric_limits<S>::infinity()};

    // The best-seen feasible objective never increases, so an objective oscillating about an optimum it already
    // reached still stalls (a heuristic for the moving-asymptote family of Svanberg 2002, SIAM J. Optim. 12(2)).
    S metric_of(const step_result<S>& r) const
    {
        if(!best_seen_feasible_in_force())
            return r.objective_value + r.constraint_violation;
        if(r.constraint_violation <= feasibility_tolerance && r.objective_value < best_seen_feasible_)
            best_seen_feasible_ = r.objective_value;
        return best_seen_feasible_;
    }
};

template <typename... Criteria>
struct convergence_policy
{
    using scalar_type = typename std::tuple_element_t<0, std::tuple<Criteria...>>::scalar_type;
    std::tuple<Criteria...> criteria;

    // Public so the struct stays an aggregate for designated-initializer construction through solver_options<>, mutable
    // because check() is const: the per-criterion statuses of the last check, and the run of consecutive small-step
    // stops the claim gate rejected, which resets with the criteria, beside the policy's exemption from capping it.
    mutable std::array<std::optional<solver_status>, sizeof...(Criteria)>
        last_check_results_{};
    mutable detail::small_step_refusals small_step_refusals_{};

    // Populates last_check_results_ with every criterion's per-iteration status, then returns the first-firing one as the
    // reported terminator. Short-circuit semantics for the return value are preserved; per-criterion outcomes are
    // available via last_check_results(). Reference: K&W 2e Section 4.4.
    std::optional<solver_status> check(const step_result<scalar_type>& r,
                                       std::uint32_t iteration) const
    {
        std::size_t idx = 0;
        auto call_one = [&](const auto& c) {
            last_check_results_[idx] = c.check(r, iteration);
            ++idx;
        };
        std::apply([&](const auto&... cs) { (call_one(cs), ...); }, criteria);

        for(const auto& status : last_check_results_)
        {
            if(status)
                return status;
        }
        return std::nullopt;
    }

    void reset() const
    {
        detail::reset_criteria(criteria);
        last_check_results_ = {};
        small_step_refusals_.count = 0;
    }

    // Index matches the declaration order of Criteria...; a nullopt entry means the criterion did not fire.
    const std::array<std::optional<solver_status>, sizeof...(Criteria)>& last_check_results() const noexcept
    {
        return last_check_results_;
    }
};

template <scalar S = double> using default_convergence = convergence_policy<
    gradient_tolerance_criterion<S>,
    objective_tolerance_criterion<S>,
    step_tolerance_criterion<S>,
    stall_tolerance_criterion<S>
>;

// NLopt-SLSQP-compatible convergence: matches NLopt's slsqp.c:1140-1220
// which only stops on ftol_rel/ftol_abs (objective_tolerance_rel_criterion)
// and xtol_rel/xtol_abs (step_tolerance_rel_criterion). NLopt SLSQP sets
// acc=0 at slsqp.c:1047 with the literal comment "we do our own convergence
// tests below", which disables its internal gradient-norm + constraint-
// violation check. Consumers who want iter-count parity with NLopt on
// IK-style workloads should instantiate step_budget_solver with this alias
// instead of default_convergence. stall_tolerance_criterion is retained
// as a safety cap -- NLopt relies on its outer max_eval for the same
// purpose and the stall detector fills the equivalent role here.
//
// Reference: K&W 2e Section 4.4 (convergence criteria), N&W 2e Section 2.2
//            (relative/absolute tolerance tests).
template <scalar S = double> using slsqp_compatible_convergence = convergence_policy<
    objective_tolerance_rel_criterion<S>,
    step_tolerance_rel_criterion<S>,
    stall_tolerance_criterion<S>
>;

}

#endif
