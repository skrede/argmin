#ifndef HPP_GUARD_ARGMIN_DETAIL_STATIONARITY_SCALE_H
#define HPP_GUARD_ARGMIN_DETAIL_STATIONARITY_SCALE_H

// The dual-unit legs of a first-order test are measured against tol * max(1, ||grad f(x0)||_inf), the primal legs
// against tol. The test's shape follows Knitro's scaled optimality test (Knitro user guide, Termination criteria);
// fixing the scale once at the start point follows Ipopt's gradient-based NLP scaling (Ipopt options reference,
// nlp_scaling_method).

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/options/convergence_defaults.h"
#include "argmin/options/stationarity_scaling.h"

#include <Eigen/Core>

#include <cmath>
#include <optional>
#include <algorithm>

namespace argmin::detail
{

template <typename Scalar>
Scalar stationarity_scale_from(Scalar start)
{
    if(!std::isfinite(start))
        return Scalar(1);
    return std::min(std::max(Scalar(1), start), convergence_defaults<Scalar>::stationarity_scale_cap);
}

template <typename Scalar, typename Entry>
Scalar largest_magnitude(Eigen::Index count, Entry entry)
{
    Scalar largest(0);
    for(Eigen::Index i = 0; i < count; ++i)
    {
        const Scalar value = entry(i);
        if(std::isnan(value))
            return value;
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

// A state that captures its start gradient during its first step, as the augmented Lagrangian does from its first inner
// gradient, holds it in a slot that is empty until then.
template <typename State>
concept captures_start_gradient = requires(const State& s) { s.start_gradient_inf.has_value(); };

// A least-squares state's gradient J^T r is taken one column at a time, so no product is materialized.
template <typename Scalar, typename State>
std::optional<Scalar> start_gradient_inf(const State& s)
{
    if constexpr(captures_start_gradient<State>)
        return s.start_gradient_inf;
    else if constexpr(requires { s.g[0]; })
        return largest_magnitude<Scalar>(s.g.size(), [&](Eigen::Index i) -> Scalar { return s.g[i]; });
    else if constexpr(requires { s.J.col(0).dot(s.r); })
        return largest_magnitude<Scalar>(s.J.cols(), [&](Eigen::Index j) -> Scalar { return s.J.col(j).dot(s.r); });
    else
        return std::nullopt;
}

// A problem that stands for a subproblem of an enclosing solve, such as an augmented-Lagrangian subproblem, carries that
// solve's start gradient.
template <typename Scalar, typename Problem, typename State>
std::optional<Scalar> start_gradient_inf(const Problem* problem, const State& s)
{
    if constexpr(requires { problem->inherited_start_gradient_inf(); })
        return problem->inherited_start_gradient_inf();
    else
        return start_gradient_inf<Scalar>(s);
}

// A rejected start leaves the policy's gradient buffers sized but unwritten, so only a running start is read. An empty
// capture slot leaves the scale pending (nullopt) until the first step fills it.
template <typename Scalar, typename Problem, typename State>
std::optional<Scalar> start_scale(const Problem* problem, const State& s, solver_status latched)
{
    if(latched != solver_status::running)
        return Scalar(1);
    const std::optional<Scalar> start = start_gradient_inf<Scalar>(problem, s);
    if(!start && captures_start_gradient<State>)
        return std::nullopt;
    return stationarity_scale_from(start.value_or(Scalar(1)));
}

template <typename Scalar, typename State>
std::optional<Scalar> start_scale(const State& s, solver_status latched)
{
    return start_scale<Scalar>(static_cast<const void*>(nullptr), s, latched);
}

template <typename Scalar>
class stationarity_scale
{
public:
    stationarity_scale(std::optional<Scalar> start, stationarity_scaling_mode mode)
        : m_start{start}
        , m_mode{mode}
    {}

    void refresh(std::optional<Scalar> start) { m_start = start; }

    void bind(stationarity_scaling_mode mode) { m_mode = mode; }

    Scalar start() const { return m_start.value_or(Scalar(1)); }

    Scalar in_force() const { return m_mode == stationarity_scaling_mode::initial_gradient ? start() : Scalar(1); }

    // A pending scale is resolved once, from the slot the step filled. A step that already carries a scale, such as a
    // decorator member's, keeps it.
    template <typename State>
    void stamp(step_result<Scalar>& r, const State& s)
    {
        if(!m_start)
            m_start = start_scale<Scalar>(s, solver_status::running);
        if(!r.stationarity_scale)
            r.stationarity_scale = in_force();
    }

private:
    std::optional<Scalar> m_start;
    stationarity_scaling_mode m_mode;
};

// A decorator judges each member on that member's own start, so its state, not the driver, holds the scale of the run
// whose point it carries.
template <typename Scalar, typename State>
Scalar scale_in_force(const stationarity_scale<Scalar>& scale, const State& s)
{
    if constexpr(requires { s.judge.scale_in_force(); })
        return s.judge.scale_in_force();
    else
        return scale.in_force();
}

// The primal legs stay on the unscaled tolerance. At scale 1 the primal test is implied by the composite one, since
// the composite is at least its primal group, and a NaN primal leg is ignored as the composite ignores it.
template <typename Scalar>
constexpr bool first_order_below(const step_result<Scalar>& r, Scalar tol) noexcept
{
    return r.kkt_residual.value_or(r.gradient_norm) < tol * r.stationarity_scale.value_or(Scalar(1)) && !(r.kkt_primal_residual.value_or(Scalar(0)) >= tol);
}

template <typename Scalar>
constexpr bool first_order_within(const step_result<Scalar>& r, Scalar tol) noexcept
{
    return r.kkt_residual.value_or(r.gradient_norm) <= tol * r.stationarity_scale.value_or(Scalar(1)) && !(r.kkt_primal_residual.value_or(Scalar(0)) > tol);
}

}

#endif
