#ifndef HPP_GUARD_ARGMIN_DETAIL_DUAL_SOLVE_OPTIONS_H
#define HPP_GUARD_ARGMIN_DETAIL_DUAL_SOLVE_OPTIONS_H

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"

#include "argmin/options/mma_defaults.h"

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin
{
namespace detail
{

// The moving-asymptote dual loop applies its own stopping tests and these options only reach the dual policy's init,
// so they carry no stall criterion and none of its history buffer.
template <scalar S>
using dual_convergence = convergence_policy<gradient_tolerance_criterion<S>, step_tolerance_criterion<S>>;

template <scalar S>
solver_options<dual_convergence<S>> dual_solve_options()
{
    solver_options<dual_convergence<S>> opts;
    opts.max_iterations = 100;
    opts.set_gradient_threshold(mma_defaults<S>::dual_gradient_threshold);
    opts.set_step_threshold(mma_defaults<S>::dual_step_threshold);
    return opts;
}

// The loop stops on the projected KKT residual, the box-constrained dual's stationarity measure: the raw gradient stays
// bounded away from zero at a dual solution with an inactive constraint (y_i = 0). Returns the last residual.
template <scalar Scalar, typename DualPolicy, typename DualState>
Scalar solve_dual(DualPolicy& dp, DualState& ds)
{
    Scalar residual = std::numeric_limits<Scalar>::infinity();
    for(std::int32_t k = 0; k < 100; ++k)
    {
        const auto dsr = dp.step(ds);
        residual = dsr.kkt_residual.value_or(dsr.gradient_norm);
        if(residual < mma_defaults<Scalar>::dual_gradient_threshold || dsr.step_size < mma_defaults<Scalar>::dual_step_threshold)
            break;
    }
    return residual;
}

// A dual stopped by its step size or its iteration cap still yields the subproblem's solution when its residual is
// at most sqrt(eps) times the problem's scale at the iterate, max(1, |f|, ||c||_inf); otherwise its trial is not one.
template <scalar Scalar, typename Values>
bool dual_solved(Scalar residual, Scalar f, const Values& c)
{
    const Scalar scale = std::max({Scalar(1), std::abs(f), c.template lpNorm<Eigen::Infinity>()});
    return residual <= std::max(mma_defaults<Scalar>::dual_gradient_threshold, std::sqrt(std::numeric_limits<Scalar>::epsilon()) * scale);
}

}
}

#endif
