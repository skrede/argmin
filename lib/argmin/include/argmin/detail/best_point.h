#ifndef HPP_GUARD_ARGMIN_DETAIL_BEST_POINT_H
#define HPP_GUARD_ARGMIN_DETAIL_BEST_POINT_H

#include "argmin/detail/iterate_rank.h"
#include "argmin/detail/extreme_barrier.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include <limits>

namespace argmin
{
namespace detail
{

// A policy holding a non-finite evaluation stores it as exactly the barrier value, and its incumbent is offered
// whatever the step's status unless it sits at that value: it is then taken for the stand-in, so a genuine evaluation
// landing on the barrier exactly is forgone.
template <typename Scalar>
bool incumbent_offerable(solver_status status, const step_result<Scalar>& step)
{
    if(step.holds_non_finite)
        return step.objective_value != extreme_barrier<Scalar>();
    return status != solver_status::non_finite_evaluation;
}

// The point a solve returns is the best one it encountered, not the terminal trial, and every field reported for it
// is taken from that one iterate. The start point carries no gradient norm, since no step evaluated one there. A
// policy without a problem binding (Problem == void) seeds f at +inf, so its first accepted step becomes the baseline.
// Reference: nlopt/src/api/nlopt.c nlopt_optimize (best-solution-returned semantics); N&W 2e Def 12.1 (primal
//            feasibility, L-infinity composition).
template <typename Vector, typename Scalar>
class best_point
{
public:
    best_point(const Vector& x0, const iterate_rank<Scalar>& seed, Scalar stationarity_scale)
        : m_x{x0}
        , m_gradient_norm{std::numeric_limits<Scalar>::quiet_NaN()}
        , m_stationarity_scale{stationarity_scale}
        , m_rank{seed}
    {}

    template <typename X>
    bool offer(solver_status status, const step_result<Scalar>& step, const X& x, Scalar feas_tol)
    {
        const iterate_rank<Scalar> candidate{status, step.objective_value, step.constraint_violation, step.bound_violation};
        if(!incumbent_offerable(status, step) || !is_better(candidate, m_rank, feas_tol))
            return false;
        m_x = x;
        m_gradient_norm = step.gradient_norm;
        m_stationarity_scale = step.stationarity_scale.value_or(Scalar(1));
        m_rank = candidate;
        return true;
    }

    const Vector& x() const { return m_x; }

    Scalar objective_value() const { return m_rank.objective_value; }

    Scalar constraint_violation() const { return m_rank.constraint_violation; }

    Scalar gradient_norm() const { return m_gradient_norm; }

    Scalar stationarity_scale() const { return m_stationarity_scale; }

private:
    Vector m_x;
    Scalar m_gradient_norm;
    Scalar m_stationarity_scale;
    iterate_rank<Scalar> m_rank;
};

}
}

#endif
