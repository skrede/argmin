#ifndef HPP_GUARD_ARGMIN_DETAIL_LBFGSB_DIRECTION_H
#define HPP_GUARD_ARGMIN_DETAIL_LBFGSB_DIRECTION_H

// Shared direction computation for L-BFGS-B policies.
//
// Provides a unified compute_direction helper that selects the optimal
// direction computation path:
//   1. Compile-time unconstrained: two-loop recursion d = -H*g (no bounds).
//   2. Runtime all-free: two-loop recursion when all variables are interior.
//   3. GCP + subspace minimization: full L-BFGS-B direction with active bounds.
//
// The fast paths (1, 2) produce the same direction as standard L-BFGS but
// skip the O(n log n) breakpoint sort and O(nf^3) reduced Hessian factorization
// of the GCP+subspace path when no bounds are active.
//
// Reference: N&W Algorithm 9.1 (two-loop recursion),
//            N&W Section 16.6 (GCP + subspace minimization),
//            Byrd, Lu, Nocedal, Zhu (1995) "A Limited Memory Algorithm
//            for Bound Constrained Optimization".

#include "argmin/detail/cauchy_point.h"
#include "argmin/detail/bound_projection.h"
#include "argmin/detail/subspace_minimization.h"
#include "argmin/formulation/concepts.h"
#include "argmin/types.h"

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <optional>

namespace argmin::detail
{

template <scalar S>
struct lbfgsb_direction_constants;

template <>
struct lbfgsb_direction_constants<double>
{
    static constexpr double zero_guard = 1e-15;
};

template <>
struct lbfgsb_direction_constants<float>
{
    // A precision-class value keeps the double row's fraction of the available precision:
    // t_f = eps_f ^ (ln t_d / ln eps_d), rounded to one significant figure.
    static constexpr float zero_guard = 2e-7f;  // rule
};

template <typename Scalar, int N>
struct direction_result
{
    Eigen::Vector<Scalar, N> d;
    Scalar alpha_max;
};

// Check whether all variables are free (no bound is active given current x and g).
//
// A variable i has an active bound if it sits at a bound and the steepest
// descent direction -g pushes into that bound:
//   - x[i] at lower AND g[i] > 0 (descent pushes toward lower)
//   - x[i] at upper AND g[i] < 0 (descent pushes toward upper)
//
// Returns false on first active variable found (early exit).
// Only checks finite bounds (matching cauchy_point.h breakpoint generation).
//
// Reference: Byrd et al. 1995 (breakpoint definition, active set).

template <typename Scalar, int N>
bool all_variables_free(const Eigen::Vector<Scalar, N>& x,
                        const Eigen::Vector<Scalar, N>& g,
                        const Eigen::Vector<Scalar, N>& lower,
                        const Eigen::Vector<Scalar, N>& upper)
{
    constexpr Scalar eps = std::numeric_limits<Scalar>::epsilon();
    constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
    const int n = static_cast<int>(x.size());

    for(int i = 0; i < n; ++i)
    {
        if(lower[i] > -inf &&
           x[i] <= lower[i] + eps * (Scalar(1) + std::abs(lower[i])) &&
           g[i] > Scalar(0))
            return false;

        if(upper[i] < inf &&
           x[i] >= upper[i] - eps * (Scalar(1) + std::abs(upper[i])) &&
           g[i] < Scalar(0))
            return false;
    }

    return true;
}

// d = -H g by the two-loop recursion (N&W Algorithm 9.1); true when the direction is null. A non-finite d is not null:
// its step length decides.
template <typename Scalar, int N, typename Hessian>
bool null_two_loop_direction(const Hessian& B, const Eigen::Vector<Scalar, N>& g, Eigen::Vector<Scalar, N>& q,
                             Eigen::Vector<Scalar, N>& r, Eigen::Vector<Scalar, N>& d)
{
    B.two_loop_recursion_into(g, q, r);
    d = -r;
    return d.norm() < lbfgsb_direction_constants<Scalar>::zero_guard;
}

// GCP + subspace minimization (N&W Section 16.6), falling back to the Cauchy direction when the subspace step admits
// no feasible step length.
template <typename Scalar, int N, typename Hessian>
std::optional<Scalar> subspace_direction(const Eigen::Vector<Scalar, N>& x, const Eigen::Vector<Scalar, N>& g,
                                         const Eigen::Vector<Scalar, N>& lower, const Eigen::Vector<Scalar, N>& upper,
                                         const Hessian& B, cauchy_point_solver<Scalar, N>& gcp_solver,
                                         subspace_minimizer<Scalar, N>& ssm_solver, Eigen::Vector<Scalar, N>& d)
{
    constexpr Scalar guard = lbfgsb_direction_constants<Scalar>::zero_guard;
    const auto& gcp = gcp_solver.solve(x, g, lower, upper, B);
    d = ssm_solver.solve(x, gcp.x_cauchy, g, lower, upper, gcp.free_indices, B) - x;
    if(d.norm() < guard)
        return std::nullopt;
    Scalar alpha_max = compute_alpha_max<Scalar, N>(x, d, lower, upper);
    if(alpha_max < guard)
    {
        d = gcp.x_cauchy - x;
        if(d.norm() < guard)
            return std::nullopt;
        alpha_max = compute_alpha_max<Scalar, N>(x, d, lower, upper);
        if(alpha_max < guard)
            return std::nullopt;
    }
    return alpha_max;
}

// The search direction into d and its maximum feasible step, nullopt when no viable direction exists. A problem without
// bounds takes the two-loop direction with an unbounded step; a bounded one takes it while every variable is free and
// its step is not degenerate (Byrd et al. 1995 skip the breakpoint search there), else the GCP + subspace direction.
template <typename Problem, typename Scalar, int N, typename Hessian>
std::optional<Scalar> compute_direction(const Eigen::Vector<Scalar, N>& x, const Eigen::Vector<Scalar, N>& g,
                                        const Eigen::Vector<Scalar, N>& lower, const Eigen::Vector<Scalar, N>& upper,
                                        const Hessian& B, cauchy_point_solver<Scalar, N>& gcp_solver,
                                        subspace_minimizer<Scalar, N>& ssm_solver, Eigen::Vector<Scalar, N>& q,
                                        Eigen::Vector<Scalar, N>& r, Eigen::Vector<Scalar, N>& d)
{
    if constexpr(!bound_constrained<Problem, Scalar>)
    {
        if(null_two_loop_direction<Scalar, N>(B, g, q, r, d))
            return std::nullopt;
        return std::numeric_limits<Scalar>::infinity();
    }
    else
    {
        if(all_variables_free<Scalar, N>(x, g, lower, upper))
        {
            if(null_two_loop_direction<Scalar, N>(B, g, q, r, d))
                return std::nullopt;
            const Scalar alpha_max = compute_alpha_max<Scalar, N>(x, d, lower, upper);
            if(alpha_max >= lbfgsb_direction_constants<Scalar>::zero_guard)
                return alpha_max;
        }
        return subspace_direction<Scalar, N>(x, g, lower, upper, B, gcp_solver, ssm_solver, d);
    }
}

template <typename Problem, typename Scalar = double, int N = argmin::dynamic_dimension>
std::optional<direction_result<Scalar, N>> compute_direction(
    const Eigen::Vector<Scalar, N>& x,
    const Eigen::Vector<Scalar, N>& g,
    const Eigen::Vector<Scalar, N>& lower,
    const Eigen::Vector<Scalar, N>& upper,
    const auto& B,
    cauchy_point_solver<Scalar, N>& gcp_solver,
    subspace_minimizer<Scalar, N>& ssm_solver)
{
    Eigen::Vector<Scalar, N> q(x.size());
    Eigen::Vector<Scalar, N> r(x.size());
    Eigen::Vector<Scalar, N> d(x.size());
    const std::optional<Scalar> alpha_max = compute_direction<Problem, Scalar, N>(x, g, lower, upper, B, gcp_solver, ssm_solver, q, r, d);
    if(!alpha_max)
        return std::nullopt;
    return direction_result<Scalar, N>{.d = std::move(d), .alpha_max = *alpha_max};
}

}

#endif
