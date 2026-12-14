#ifndef HPP_GUARD_ARGMIN_TESTS_SUPPORT_ORACLE_TOLERANCES_H
#define HPP_GUARD_ARGMIN_TESTS_SUPPORT_ORACLE_TOLERANCES_H

#include "oracle/kkt_point.h"
#include "oracle/qp_oracle.h"
#include "oracle/kkt_measure.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/multistart_policy.h"
#include "argmin/solver/restarting_policy.h"

#include "argmin/result/solve_result.h"

#include "argmin/options/dense_qp_options.h"
#include "argmin/options/sparse_qp_options.h"
#include "argmin/options/convergence_defaults.h"
#include "argmin/options/dense_active_set_qp_options.h"

#include <Eigen/Core>

#include <cmath>
#include <tuple>
#include <limits>
#include <algorithm>
#include <type_traits>

namespace argmin::oracle
{

template <typename Criterion, typename Criteria>
struct tuple_holds;

template <typename Criterion, typename... Criteria>
struct tuple_holds<Criterion, std::tuple<Criteria...>> : std::bool_constant<(std::is_same_v<Criterion, Criteria> || ...)>
{
};

// std::get<T> on a tuple without T is a hard error inside the standard library, not a substitution
// failure, so presence is decided from the tuple's element types.
template <typename Criterion, typename Convergence>
concept has_criterion = tuple_holds<Criterion, decltype(Convergence::criteria)>::value;

template <typename Criterion, typename Convergence, typename Scalar>
Scalar stationarity_threshold_or(const Convergence& convergence, Scalar fallback)
{
    if constexpr(has_criterion<Criterion, Convergence>)
        return std::get<Criterion>(convergence.criteria).stationarity_threshold;
    else
        return fallback;
}

// ftol_reached fires only when the KKT measure is below the objective criterion's stationarity
// threshold, so that threshold is the claim's stationarity tolerance.
template <typename Convergence, typename Scalar = typename Convergence::scalar_type>
Scalar objective_stationarity_or(const Convergence& convergence, Scalar fallback)
{
    const Scalar relative = stationarity_threshold_or<objective_tolerance_rel_criterion<Scalar>>(convergence, fallback);
    return stationarity_threshold_or<objective_tolerance_criterion<Scalar>>(convergence, relative);
}

template <typename Convergence, typename Scalar = typename Convergence::scalar_type>
Scalar converged_stationarity(const Convergence& convergence)
{
    if constexpr(has_criterion<gradient_tolerance_criterion<Scalar>, Convergence>)
        return std::get<gradient_tolerance_criterion<Scalar>>(convergence.criteria).threshold;
    else
        return objective_stationarity_or(convergence, convergence_defaults<Scalar>::gradient_threshold);
}

template <typename Convergence, typename Scalar = typename Convergence::scalar_type>
tolerances<Scalar> tolerances_of(const solver_options<Convergence>& opts, Scalar scale)
{
    const Scalar feasibility = opts.constraint_tolerance.value_or(opts.feasibility_tolerance);
    const Scalar ftol = objective_stationarity_or(opts.convergence, convergence_defaults<Scalar>::stationarity_threshold);
    return tolerances<Scalar>(converged_stationarity(opts.convergence), feasibility, ftol, opts.acceptable_stationarity, scale);
}

template <typename Convergence, typename Scalar = typename Convergence::scalar_type>
tolerances<Scalar> tolerances_of(const solver_options<Convergence>& opts)
{
    return tolerances_of(opts, Scalar(1));
}

// The oracle's own bound on the start-gradient scale, spelled here so the judge reads no constant from the library.
template <typename Scalar>
inline constexpr Scalar scale_ceiling = Scalar(1000);

template <typename Scalar, typename Problem>
Scalar start_scale(const Problem& problem, const std::type_identity_t<problem_vector<Problem, Scalar>>& x0)
{
    const Eigen::VectorX<Scalar> g = objective_gradient<Scalar>(problem, x0);
    if(!g.allFinite())
        return Scalar(1);
    return std::clamp(g.template lpNorm<Eigen::Infinity>(), Scalar(1), scale_ceiling<Scalar>);
}

// A multistart or restarting solve returns the best of runs that may start elsewhere, each measured on its own start.
template <typename Policy>
inline constexpr bool restarts_elsewhere = false;

template <typename Inner>
inline constexpr bool restarts_elsewhere<multistart_policy<Inner>> = true;

template <typename Inner>
inline constexpr bool restarts_elsewhere<restarting_policy<Inner>> = true;

// A solve reporting a scale of 1 (absolute mode, a derivative-free method, a flat start) is judged unscaled. Any other
// report must equal the oracle's own recomputation at x0, except that a solve whose returned run may have started
// elsewhere keeps a report within [1, scale_ceiling]. A report that fails the check gives NaN, which judge refuses.
template <typename Scalar, typename Problem, typename Convergence>
Scalar judged_scale(const Problem& problem, const std::type_identity_t<problem_vector<Problem, Scalar>>& x0, Scalar reported, const solver_options<Convergence>& opts, bool elsewhere)
{
    constexpr Scalar refused = std::numeric_limits<Scalar>::quiet_NaN();
    if(reported == Scalar(1))
        return reported;
    if(opts.stationarity_scaling == stationarity_scaling_mode::absolute)
        return refused;
    if(elsewhere)
        return reported >= Scalar(1) && reported <= scale_ceiling<Scalar> ? reported : refused;
    const Scalar expected = start_scale<Scalar>(problem, x0);
    const bool agrees = std::abs(reported - expected) <= std::sqrt(std::numeric_limits<Scalar>::epsilon()) * expected;
    return agrees ? expected : refused;
}

template <typename Policy, typename Problem, typename Scalar, int N, typename Convergence>
tolerances<Scalar> judged_tolerances(const Problem& problem, const std::type_identity_t<problem_vector<Problem, Scalar>>& x0, const solve_result<Scalar, N>& result, const solver_options<Convergence>& opts)
{
    return tolerances_of(opts, judged_scale<Scalar>(problem, x0, result.stationarity_scale, opts, restarts_elsewhere<Policy>));
}

template <typename Scalar>
qp_tolerances<Scalar> qp_tolerances_of(const dense_qp_options<Scalar>& opts)
{
    return qp_tolerances<Scalar>(opts.eps_abs, opts.eps_rel, opts.eps_prim_inf, opts.eps_dual_inf);
}

template <typename Scalar>
qp_tolerances<Scalar> qp_tolerances_of(const sparse_qp_options<Scalar>& opts)
{
    return qp_tolerances<Scalar>(opts.eps_abs, opts.eps_rel, opts.eps_prim_inf, opts.eps_dual_inf);
}

// The active-set method has a single tolerance, which its terminal KKT check applies relative to the gradient and
// multiplier scale, so it is both the absolute and the relative term here.
template <typename Scalar>
qp_tolerances<Scalar> qp_tolerances_of(const dense_active_set_qp_options<Scalar>& opts)
{
    return qp_tolerances<Scalar>(opts.tolerance, opts.tolerance, opts.tolerance, opts.tolerance);
}

}

#endif
