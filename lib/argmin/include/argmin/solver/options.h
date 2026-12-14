#ifndef HPP_GUARD_ARGMIN_SOLVER_OPTIONS_H
#define HPP_GUARD_ARGMIN_SOLVER_OPTIONS_H

#include "argmin/solver/convergence.h"

#include "argmin/options/convergence_defaults.h"
#include "argmin/options/stationarity_scaling.h"

#include <cstdint>
#include <optional>
#include <tuple>

namespace argmin
{

// Shared, wall-clock-free solver configuration: convergence policy, iteration
// budget, and the feasibility-first tolerances. This is the common core
// embedded by every driver -- the step-budget driver consumes it directly,
// and the time-budget drivers embed it as a member alongside their own
// wall-clock knobs (a deadline plus a poll cadence). Keeping the clock out of
// this struct is what makes the step-budget path structurally clock-free: a
// translation unit that only budgets by iterations never pulls in the
// standard-library clock header.
//
// The Convergence template parameter is a convergence_policy<Criteria...>
// that composes criterion types via fold expression. Individual tolerance
// thresholds live in the criterion types, not here.

template <typename Convergence = default_convergence<>>
struct solver_options
{
    using convergence_type = Convergence;
    using scalar_type = typename Convergence::scalar_type;

    static_assert(
        !requires { typename Convergence::history_type; },
        "a criterion that keeps a window history, such as stall_tolerance_criterion, cannot be the whole convergence: "
        "wrap it in a convergence_policy, as in convergence_policy<stall_tolerance_criterion<>>");

    std::uint32_t max_iterations{1000};
    std::optional<scalar_type> constraint_tolerance{};
    // Threshold used by step_budget_solver's best-seen feasibility-first
    // comparator: an iterate with constraint_violation <= this value
    // is treated as feasible when selecting the returned point.
    //
    // Default 1e-6 matches argmin's KKT primal-feasibility convention
    // (detail::kkt_residual L-infinity leg threshold). Callers whose
    // inner solver floors primal feasibility above 1e-6 (derivative-free
    // families, coarse-tolerance AL loops, ...) must widen this per-call
    // via opts.constraint_tolerance (which takes precedence) or by
    // setting opts.feasibility_tolerance directly. The namespace default
    // reflects the numerical convention, not the loosest tolerated test
    // residual.
    //
    // Reference: NLopt nlopt_optimize best-solution-returned convention
    //            (nlopt/src/api/nlopt.c); N&W 2e Definition 12.1
    //            (primal feasibility).
    scalar_type feasibility_tolerance{convergence_defaults<scalar_type>::feasibility_tolerance};
    // The first-order level a stalled or xtol_reached claim must meet, independent of the gradient threshold.
    scalar_type acceptable_stationarity{convergence_defaults<scalar_type>::acceptable_stationarity};
    // The scale the first-order tests are measured on.
    stationarity_scaling_mode stationarity_scaling{stationarity_scaling_mode::initial_gradient};
    Convergence convergence{};

    // A caller who sets constraint_tolerance expects the claims and the returned iterate to honor it, so it takes
    // precedence over the feasibility_tolerance default.
    scalar_type feasibility_tolerance_in_force() const { return constraint_tolerance.value_or(feasibility_tolerance); }

    // Convenience accessors for common convergence criteria thresholds.
    // These delegate to the corresponding criterion in the convergence policy.

    template <typename C = Convergence>
    void set_gradient_threshold(scalar_type v)
        requires requires(C& c) { std::get<gradient_tolerance_criterion<scalar_type>>(c.criteria); }
    {
        std::get<gradient_tolerance_criterion<scalar_type>>(convergence.criteria).threshold = v;
    }

    template <typename C = Convergence>
    void set_objective_threshold(scalar_type v)
        requires requires(C& c) { std::get<objective_tolerance_criterion<scalar_type>>(c.criteria); }
    {
        std::get<objective_tolerance_criterion<scalar_type>>(convergence.criteria).threshold = v;
        std::get<objective_tolerance_criterion<scalar_type>>(convergence.criteria).stationarity_threshold = v;
    }

    template <typename C = Convergence>
    void set_stationarity_threshold(scalar_type v)
        requires requires(C& c) { std::get<objective_tolerance_criterion<scalar_type>>(c.criteria); }
    {
        std::get<objective_tolerance_criterion<scalar_type>>(convergence.criteria).stationarity_threshold = v;
    }

    template <typename C = Convergence>
    void set_step_threshold(scalar_type v)
        requires requires(C& c) { std::get<step_tolerance_criterion<scalar_type>>(c.criteria); }
    {
        std::get<step_tolerance_criterion<scalar_type>>(convergence.criteria).threshold = v;
    }

    template <typename C = Convergence>
    void set_objective_threshold_rel(scalar_type v)
        requires requires(C& c) { std::get<objective_tolerance_rel_criterion<scalar_type>>(c.criteria); }
    {
        std::get<objective_tolerance_rel_criterion<scalar_type>>(convergence.criteria).threshold = v;
        std::get<objective_tolerance_rel_criterion<scalar_type>>(convergence.criteria).stationarity_threshold = v;
    }

    template <typename C = Convergence>
    void set_step_threshold_rel(scalar_type v)
        requires requires(C& c) { std::get<step_tolerance_rel_criterion<scalar_type>>(c.criteria); }
    {
        std::get<step_tolerance_rel_criterion<scalar_type>>(convergence.criteria).threshold = v;
    }

    template <typename C = Convergence>
    void set_stall_threshold(scalar_type v)
        requires requires(C& c) { std::get<stall_tolerance_criterion<scalar_type>>(c.criteria); }
    {
        std::get<stall_tolerance_criterion<scalar_type>>(convergence.criteria).threshold = v;
    }

    template <typename C = Convergence>
    void set_stall_window(std::uint16_t v)
        requires requires(C& c) { std::get<stall_tolerance_criterion<scalar_type>>(c.criteria); }
    {
        std::get<stall_tolerance_criterion<scalar_type>>(convergence.criteria).window = v;
    }
};

}

#endif
