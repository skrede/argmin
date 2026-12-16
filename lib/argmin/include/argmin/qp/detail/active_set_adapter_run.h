#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_ACTIVE_SET_ADAPTER_RUN_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_ACTIVE_SET_ADAPTER_RUN_H

#include "argmin/qp/dense_active_set_qp.h"

#include "argmin/options/qp_options.h"
#include "argmin/options/dense_active_set_qp_options.h"

#include <Eigen/Core>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <algorithm>

namespace argmin
{

// run() rejects more than n equality rows, so the equality block needs min(m, n) rows and the delegated multipliers 2m;
// sized to those bounds here, a partition change reallocates nothing.
template <scalar Scalar, int N>
inline dense_active_set_qp_solver<Scalar, N>::dense_active_set_qp_solver(std::int32_t n, std::int32_t m)
    : n_cap_(n), m_cap_(m), held_(n, 2 * m), P_(n, n), q_(n), A_(m, n), l_(m), u_(m), A_eq_(std::min(m, n), n), b_eq_(std::min(m, n)), A_in_(2 * m, n), b_in_(2 * m), x0_(n), ax_(m), Px_(n), Aty_(n)
{
    eq_src_.reserve(static_cast<std::size_t>(std::min(m, n)));
    in_src_.reserve(static_cast<std::size_t>(2 * m));
    in_upper_.reserve(static_cast<std::size_t>(2 * m));
    held_res_.x.setZero(n);
    held_res_.lambda.setZero(2 * m);
    x0_.setZero();
}

template <scalar Scalar, int N>
inline std::optional<qp_error> dense_active_set_qp_solver<Scalar, N>::run(result_type& out, const options_type& opts)
{
    const std::int32_t m_eq = count_equality_rows(opts);
    if(m_eq > n_)
        return qp_error::invalid_problem;
    if(m_ > 0 && !start_feasible(opts))
        return qp_error::infeasible_start;
    const std::int32_t m_in = split_rows(opts);
    argmin::qp_options<Scalar> inner;
    inner.max_iterations = opts.max_iterations;
    inner.tolerance = opts.tolerance;
    held_.solve_into(P_, q_.head(n_), A_eq_.topRows(m_eq), b_eq_.head(m_eq), A_in_.topRows(m_in), b_in_.head(m_in), x0_.head(n_), inner, held_res_);
    if(held_res_.status == detail::qp_status::indefinite_hessian)
        return qp_error::invalid_problem;
    scatter_result(out);
    return std::nullopt;
}

template <scalar Scalar, int N>
inline std::int32_t dense_active_set_qp_solver<Scalar, N>::count_equality_rows(const options_type& opts) const
{
    std::int32_t m_eq = 0;
    for(std::int32_t i = 0; i < m_; ++i)
        if(is_equality_row(i, opts))
            ++m_eq;
    return m_eq;
}

// Feasible-start contract: the delegated feasibility restoration corrects only the equality manifold, so a start
// violating l <= A x0 <= u on the mapped rows is rejected before the split.
template <scalar Scalar, int N>
inline bool dense_active_set_qp_solver<Scalar, N>::start_feasible(const options_type& opts)
{
    ax_.head(m_).noalias() = A_.topRows(m_) * x0_.head(n_);
    for(std::int32_t i = 0; i < m_; ++i)
    {
        const Scalar ai = ax_[i];
        if(is_equality_row(i, opts))
        {
            if(std::abs(ai - l_[i]) > active_set_qp_defaults<Scalar>::feas_tol)
                return false;
        }
        else
        {
            if(std::isfinite(l_[i]) && ai < l_[i] - active_set_qp_defaults<Scalar>::feas_tol)
                return false;
            if(std::isfinite(u_[i]) && ai > u_[i] + active_set_qp_defaults<Scalar>::feas_tol)
                return false;
        }
    }
    return true;
}

}

#endif
