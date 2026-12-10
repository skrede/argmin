#ifndef HPP_GUARD_ARGMIN_DETAIL_DECORATOR_VERDICT_H
#define HPP_GUARD_ARGMIN_DETAIL_DECORATOR_VERDICT_H

#include "argmin/detail/best_point.h"
#include "argmin/detail/best_member.h"
#include "argmin/detail/status_claim.h"
#include "argmin/detail/bound_measure.h"
#include "argmin/detail/problem_shape.h"
#include "argmin/detail/terminal_step.h"
#include "argmin/detail/iterate_values.h"
#include "argmin/detail/hint_precedence.h"
#include "argmin/detail/bound_projection.h"
#include "argmin/detail/stationarity_scale.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"

#include "argmin/options/stationarity_scaling.h"
#include "argmin/options/convergence_defaults.h"

#include <limits>
#include <cstdint>
#include <type_traits>

namespace argmin::detail
{

// A decorator judges each member run as a solve of the inner policy alone is judged: by the inner policy's own status,
// else by its own copy of the solve's convergence settings under the inner policy's hints, both admitted at the
// tolerance and acceptable level in force, on the scale of its own start's gradient when the caller opts in. A member
// whose objective improves on none of its earlier steps for the stagnation limit stalls. The copy is the caller's
// object when it is default_convergence of this scalar, a default one otherwise.
template <typename Scalar>
class member_judge
{
public:
    member_judge()
        : m_tolerance{convergence_defaults<Scalar>::feasibility_tolerance}
        , m_acceptable{convergence_defaults<Scalar>::acceptable_stationarity}
        , m_best_objective{std::numeric_limits<Scalar>::infinity()}
        , m_iteration{0}
        , m_stagnation{0}
        , m_stagnation_limit{std::numeric_limits<std::uint32_t>::max()}
        , m_scale{Scalar(1), stationarity_scaling_mode::absolute}
        , m_convergence{}
    {}

    template <typename Convergence, typename Inner, typename InnerState>
    member_judge(const solver_options<Convergence>& opts, const Inner& inner, const InnerState& inner_state, std::uint32_t stagnation_limit)
        : m_tolerance{static_cast<Scalar>(opts.feasibility_tolerance_in_force())}
        , m_acceptable{static_cast<Scalar>(opts.acceptable_stationarity)}
        , m_best_objective{std::numeric_limits<Scalar>::infinity()}
        , m_iteration{0}
        , m_stagnation{0}
        , m_stagnation_limit{stagnation_limit}
        , m_scale{start_scale<Scalar>(inner_state, latch_status(inner_state)), opts.stationarity_scaling}
        , m_convergence{convergence_of(opts)}
    {
        if constexpr(requires { inner.options; })
            write_hints(m_convergence, inner.options);
        m_convergence.reset();
    }

    solver_status judge(const step_result<Scalar>& r)
    {
        const solver_status verdict = resolve_step_status(r, m_convergence, ++m_iteration, m_tolerance, m_acceptable);
        if(verdict != solver_status::running)
            return verdict;
        if(r.objective_value < m_best_objective)
        {
            m_best_objective = r.objective_value;
            m_stagnation = 0;
        }
        else
            ++m_stagnation;
        return m_stagnation < m_stagnation_limit ? solver_status::running : admit_policy_status(solver_status::stalled, r, m_tolerance, m_acceptable);
    }

    template <typename InnerState>
    void stamp(step_result<Scalar>& r, const InnerState& inner_state) { m_scale.stamp(r, inner_state); }

    // The scale is the new member's own, read only when the reset that started it was accepted.
    template <typename InnerState>
    void restart(const InnerState& inner_state, solver_status member_status)
    {
        m_scale.refresh(start_scale<Scalar>(inner_state, member_status));
        m_convergence.reset();
        m_best_objective = std::numeric_limits<Scalar>::infinity();
        m_iteration = 0;
        m_stagnation = 0;
    }

    void bind_scaling(stationarity_scaling_mode mode) { m_scale.bind(mode); }

    Scalar scale_in_force() const { return m_scale.in_force(); }

    Scalar scale_start() const { return m_scale.start(); }

    void restore_scale_start(Scalar start) { m_scale.refresh(start); }

    Scalar tolerance() const { return m_tolerance; }

private:
    Scalar m_tolerance;
    Scalar m_acceptable;
    Scalar m_best_objective;
    std::uint32_t m_iteration;
    std::uint32_t m_stagnation;
    std::uint32_t m_stagnation_limit;
    stationarity_scale<Scalar> m_scale;
    default_convergence<Scalar> m_convergence;

    template <typename Convergence>
    static default_convergence<Scalar> convergence_of(const solver_options<Convergence>& opts)
    {
        if constexpr(std::is_same_v<Convergence, default_convergence<Scalar>>)
            return opts.convergence;
        else
            return {};
    }
};

// A member is never stepped from a non-finite start, and a step that leaves it at a non-finite iterate ends it, as a
// solve of the inner policy alone ends there.
template <typename Scalar, typename Inner, typename State>
step_result<Scalar> member_inner_step(Inner& policy, State& inner)
{
    if(!iterate_values_finite(inner))
        return latched_step<Scalar>(inner.x.norm(), solver_status::non_finite_evaluation);
    step_result<Scalar> result = policy.step(inner);
    flag_non_finite_iterate(result, inner);
    return result;
}

// One decorator step after the inner step: a member that has not ended keeps the solve running; an ended member is
// recorded, and either the decorator ends with its best member or the next step starts the next member.
template <typename Problem, typename State, typename Scalar, typename Ends>
step_result<Scalar> member_step(State& s, step_result<Scalar> result, Ends ends)
{
    using vector_type = std::remove_cvref_t<decltype(s.x)>;
    if constexpr(boxed_problem<Problem, Scalar>)
        result.bound_violation = box_violation_inf<Scalar, vector_type::RowsAtCompileTime>(s.x, s.lower, s.upper);
    s.judge.stamp(result, s.inner);
    const solver_status verdict = s.judge.judge(result);
    if(verdict == solver_status::running)
        return working_step(result);
    // A member end the solve's best point would refuse reports no value, so neither the best member nor that best point
    // prefers it to a finite one: a member holding a non-finite flag keeps its evaluated incumbent, never the stand-in.
    if(!incumbent_offerable(verdict, result))
        result.objective_value = result.constraint_violation = std::numeric_limits<Scalar>::quiet_NaN();
    s.best.offer(verdict, result, s, s.judge.tolerance());
    if(ends(verdict))
        return s.best.surface(s, result.evaluations);
    s.restart_pending = true;
    return working_step(result);
}

}

#endif
