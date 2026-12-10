#ifndef HPP_GUARD_ARGMIN_DETAIL_BEST_MEMBER_H
#define HPP_GUARD_ARGMIN_DETAIL_BEST_MEMBER_H

#include "argmin/detail/iterate_rank.h"
#include "argmin/detail/terminal_step.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

// The best member a decorator has run, ranked as a solve ranks its returned iterate, every field it reports taken from
// that member's last step and state.
template <typename Vector, typename Scalar>
class best_member
{
public:
    best_member()
        : m_x{}
        , m_status{solver_status::running}
        , m_step{}
        , m_c_eq{}
        , m_c_ineq{}
        , m_scale_start{Scalar(1)}
    {}

    template <typename State>
    void offer(solver_status status, const step_result<Scalar>& step, const State& s, Scalar feas_tol)
    {
        if(m_status != solver_status::running && !is_better(rank_of(status, step), rank_of(m_status, m_step), feas_tol))
            return;
        m_x = s.x;
        m_status = status;
        m_step = step;
        m_c_eq = s.c_eq;
        m_c_ineq = s.c_ineq;
        m_scale_start = s.judge.scale_start();
    }

    // Puts the member back into the decorator state, so the solve returns its point and its scale, and reports its
    // last step.
    template <typename State>
    step_result<Scalar> surface(State& s, std::uint32_t evaluations) const
    {
        s.x = m_x;
        s.c_eq = m_c_eq;
        s.c_ineq = m_c_ineq;
        s.judge.restore_scale_start(m_scale_start);
        if constexpr(requires { s.objective_value; })
            s.objective_value = m_step.objective_value;
        return member_end_step(m_step, m_status, evaluations);
    }

    const Vector& x() const { return m_x; }

    void clear() { m_status = solver_status::running; }

private:
    Vector m_x;
    solver_status m_status;
    step_result<Scalar> m_step;
    Eigen::VectorX<Scalar> m_c_eq;
    Eigen::VectorX<Scalar> m_c_ineq;
    Scalar m_scale_start;

    static iterate_rank<Scalar> rank_of(solver_status status, const step_result<Scalar>& step)
    {
        return {status, step.objective_value, step.constraint_violation, step.bound_violation};
    }
};

}

#endif
