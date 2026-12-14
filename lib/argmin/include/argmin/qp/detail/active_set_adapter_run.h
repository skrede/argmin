#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_ACTIVE_SET_ADAPTER_RUN_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_ACTIVE_SET_ADAPTER_RUN_H

#include "argmin/qp/dense_active_set_qp.h"

#include "argmin/options/qp_options.h"
#include "argmin/options/dense_active_set_qp_options.h"

#include <Eigen/Core>

#include <cmath>
#include <cstdint>
#include <optional>

namespace argmin
{

template <scalar Scalar, int N>
inline std::optional<qp_error> dense_active_set_qp_solver<Scalar, N>::run(result_type& out, const options_type& opts)
{
    const std::int32_t m_eq = count_equality_rows(opts);
    if(m_eq > n_)
        return qp_error::invalid_problem;
    if(m_ > 0 && !start_feasible(opts))
        return qp_error::infeasible_start;
    split_rows(m_eq, opts);
    argmin::qp_options<Scalar> inner;
    inner.max_iterations = opts.max_iterations;
    inner.tolerance = opts.tolerance;
    held_.solve_into(P_, q_.head(n_), A_eq_, b_eq_, A_in_, b_in_, x0_.head(n_), inner, held_res_);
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
