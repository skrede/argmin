#ifndef HPP_GUARD_ARGMIN_DETAIL_INNER_FAILURE_H
#define HPP_GUARD_ARGMIN_DETAIL_INNER_FAILURE_H

#include "argmin/detail/lagrangian.h"
#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/problem_shape.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include <limits>
#include <cstddef>

namespace argmin::detail
{

// A failed inner solve leaves the iterate in place with its real objective and violation, but supplies no
// multipliers, so the step carries no stationarity measure.
template <typename Scalar, typename State>
step_result<Scalar> inner_failure_step(const State& s, typename step_result<Scalar>::solver_diagnostics diagnostics = {})
{
    return step_result<Scalar>{
        .objective_value = s.objective_value,
        .gradient_norm = std::numeric_limits<Scalar>::quiet_NaN(),
        .step_size = Scalar(0),
        .objective_change = Scalar(0),
        .improved = false,
        .is_null_step = true,
        .constraint_violation = measure_constraint_values<Scalar>(s, [](const auto& c_eq, const auto& c_ineq) { return primal_feasibility_inf(c_eq, c_ineq); }),
        .x_norm = s.x.norm(),
        .policy_status = solver_status::inner_solve_failed,
        .diagnostics = diagnostics,
    };
}

// An active-set QP point that satisfies its linearized rows still gives a step when the QP stopped at its iteration cap
// or its terminal KKT check rejected it, as major-iteration SQP codes continue from an inexact minor solve.
template <typename Result>
bool active_set_qp_failed(const Result& qp)
{
    const bool unfinished = qp.status == qp_status::max_iterations || qp.status == qp_status::unverified;
    return qp.status != qp_status::optimal && !(unfinished && qp.primal_feasible);
}

// The reset ladder retries a failed QP only after a BFGS reset that changes it: a reset cannot make an infeasible QP
// feasible, and it leaves a Hessian that is already the identity as it is.
template <typename Hessian>
bool reset_for_retry(qp_status status, Hessian& hessian, std::size_t& reset_count, std::size_t reset_max)
{
    if(status == qp_status::infeasible || hessian.at_identity() || reset_count >= reset_max)
        return false;
    hessian.reset();
    ++reset_count;
    return true;
}

}

#endif
