#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_ACTIVE_SET_ROW_MAP_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_ACTIVE_SET_ROW_MAP_H

#include "argmin/qp/dense_active_set_qp.h"

#include <Eigen/Core>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace argmin
{

template <scalar Scalar, int N>
inline bool dense_active_set_qp_solver<Scalar, N>::is_equality_row(std::int32_t i, const options_type& opts) const
{
    return detail::is_equality_bound(l_[i], u_[i], Scalar(opts.equality_tolerance));
}

template <scalar Scalar, int N>
inline std::int32_t dense_active_set_qp_solver<Scalar, N>::count_inequality_rows(const options_type& opts) const
{
    std::int32_t m_in = 0;
    for(std::int32_t i = 0; i < m_; ++i)
    {
        if(is_equality_row(i, opts))
            continue;
        if(std::isfinite(l_[i]))
            ++m_in;
        if(std::isfinite(u_[i]))
            ++m_in;
    }
    return m_in;
}

// Two-pass OSQP-row split into adapter-owned buffers: count then scatter, tracking each mapped row's originating OSQP
// index (and, for inequality rows, whether it is the upper-bound reflection) so the dual sign-map can scatter
// multipliers back onto y.
template <scalar Scalar, int N>
inline void dense_active_set_qp_solver<Scalar, N>::split_rows(std::int32_t m_eq, const options_type& opts)
{
    const std::int32_t m_in = count_inequality_rows(opts);
    A_eq_.resize(m_eq, n_);
    b_eq_.resize(m_eq);
    A_in_.resize(m_in, n_);
    b_in_.resize(m_in);
    eq_src_.resize(static_cast<std::size_t>(m_eq));
    in_src_.resize(static_cast<std::size_t>(m_in));
    in_upper_.resize(static_cast<std::size_t>(m_in));
    std::int32_t re = 0;
    std::int32_t ri = 0;
    for(std::int32_t i = 0; i < m_; ++i)
    {
        if(is_equality_row(i, opts))
            copy_equality_row(i, re);
        else
            copy_inequality_rows(i, ri);
    }
}

template <scalar Scalar, int N>
inline void dense_active_set_qp_solver<Scalar, N>::copy_equality_row(std::int32_t i, std::int32_t& re)
{
    A_eq_.row(re) = A_.row(i).head(n_);
    b_eq_[re] = l_[i];
    eq_src_[static_cast<std::size_t>(re)] = i;
    ++re;
}

template <scalar Scalar, int N>
inline void dense_active_set_qp_solver<Scalar, N>::copy_inequality_rows(std::int32_t i, std::int32_t& ri)
{
    if(std::isfinite(l_[i]))
    {
        A_in_.row(ri) = A_.row(i).head(n_);
        b_in_[ri] = l_[i];
        in_src_[static_cast<std::size_t>(ri)] = i;
        in_upper_[static_cast<std::size_t>(ri)] = 0;
        ++ri;
    }
    if(std::isfinite(u_[i]))
    {
        A_in_.row(ri) = -A_.row(i).head(n_);
        b_in_[ri] = -u_[i];
        in_src_[static_cast<std::size_t>(ri)] = i;
        in_upper_[static_cast<std::size_t>(ri)] = 1;
        ++ri;
    }
}

template <scalar Scalar, int N>
inline void dense_active_set_qp_solver<Scalar, N>::scatter_result(result_type& out)
{
    out.x = held_res_.x.head(n_);
    scatter_duals(out);
    report_status(out);
    out.iterations = held_res_.iterations;
    out.polished = false;
    out.warm_started = false;
    report_residuals(out);
    // The last solution seeds the next resolve's working set.
    x0_.head(n_) = out.x.head(n_);
}

// The delegated stationarity is G x + d = A_W^T lambda with lambda >= 0 on active inequalities; OSQP wants
// P x + q + A^T y = 0 with y <= 0 lower-active, y >= 0 upper-active. Hence per original row y_i = mu_i(upper) -
// lambda_i(lower), and y_i = -lambda_i on equality rows. The delegated lambda block orders equalities first.
template <scalar Scalar, int N>
inline void dense_active_set_qp_solver<Scalar, N>::scatter_duals(result_type& out) const
{
    const std::int32_t m_eq = static_cast<std::int32_t>(eq_src_.size());
    const std::int32_t m_in = static_cast<std::int32_t>(in_src_.size());
    out.y.resize(m_);
    if(m_ > 0)
        out.y.setZero();
    for(std::int32_t k = 0; k < m_eq; ++k)
        out.y[eq_src_[static_cast<std::size_t>(k)]] = -held_res_.lambda[k];
    for(std::int32_t k = 0; k < m_in; ++k)
    {
        const Scalar lam = held_res_.lambda[m_eq + k];
        const std::int32_t src = in_src_[static_cast<std::size_t>(k)];
        if(in_upper_[static_cast<std::size_t>(k)])
            out.y[src] += lam;
        else
            out.y[src] -= lam;
    }
}

template <scalar Scalar, int N>
inline void dense_active_set_qp_solver<Scalar, N>::report_status(result_type& out) const
{
    switch(held_res_.status)
    {
    case detail::qp_status::optimal:
        out.status = qp_solve_status::solved;
        break;
    case detail::qp_status::max_iterations:
        out.status = qp_solve_status::max_iterations;
        break;
    case detail::qp_status::unverified:
        out.status = qp_solve_status::solved_inaccurate;
        break;
    case detail::qp_status::infeasible:
        out.status = qp_solve_status::primal_infeasible;
        break;
    case detail::qp_status::indefinite_hessian:
        // Unreachable (run() maps it to qp_error::invalid_problem); an indefinite P implies unbounded below on the
        // feasible set, not a primal claim.
        out.status = qp_solve_status::dual_infeasible;
        break;
    }
}

template <scalar Scalar, int N>
inline void dense_active_set_qp_solver<Scalar, N>::report_residuals(result_type& out)
{
    Px_.head(n_).noalias() = P_ * out.x.head(n_);
    Scalar rp = Scalar(0);
    if(m_ > 0)
    {
        ax_.head(m_).noalias() = A_.topRows(m_) * out.x.head(n_);
        for(std::int32_t i = 0; i < m_; ++i)
        {
            if(ax_[i] < l_[i])
                rp = std::max(rp, l_[i] - ax_[i]);
            if(ax_[i] > u_[i])
                rp = std::max(rp, ax_[i] - u_[i]);
        }
    }
    Aty_.head(n_).setZero();
    if(m_ > 0)
        Aty_.head(n_).noalias() = A_.topRows(m_).transpose() * out.y;
    const Scalar rd = (Px_.head(n_) + q_.head(n_) + Aty_.head(n_)).cwiseAbs().maxCoeff();
    out.primal_residual = rp;
    out.dual_residual = rd;
    out.objective_value = Scalar(0.5) * out.x.head(n_).dot(Px_.head(n_)) + q_.head(n_).dot(out.x.head(n_));
}

}

#endif
