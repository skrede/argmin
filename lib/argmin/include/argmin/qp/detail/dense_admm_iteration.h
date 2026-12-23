#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_ITERATION_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_ITERATION_H

// The ADMM iteration of Stellato et al. 2020, "OSQP", Algorithm 1, with convergence and the primal and dual
// infeasibility certificates evaluated on the unscaled residuals. The adaptive-rho schedule triggers on a fixed
// iteration interval, never on a measured duration, so the solver reads no clock.

#include "argmin/qp/detail/admm_termination.h"

#include "argmin/qp/dense_admm_qp.h"

#include <Eigen/Core>

#include <cstdint>
#include <optional>
#include <algorithm>

namespace argmin
{

// All products land in members with .noalias(); the z-step is the box projection cwiseMax(l).cwiseMin(u).
template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::admm_step(const dense_qp_options<Scalar>& opts)
{
    const Scalar alpha = static_cast<Scalar>(opts.alpha);
    x_iter_prev_.head(n_) = x_.head(n_);
    if(m_ > 0)
        y_iter_prev_.head(m_) = y_.head(m_);

    rhs_.head(n_) = sigma_ * x_.head(n_) - q_scaled_.head(n_);
    if(m_ > 0)
    {
        mtmp_.head(m_) = rho_vec_.head(m_).cwiseProduct(z_.head(m_)) - y_.head(m_);
        rhs_.head(n_).noalias() += A_scaled_.topRows(m_).transpose() * mtmp_.head(m_);
    }
    x_tilde_.head(n_) = llt_.solve(rhs_.head(n_));
    x_.head(n_) = alpha * x_tilde_.head(n_) + (Scalar(1) - alpha) * x_.head(n_);
    if(m_ > 0)
    {
        z_tilde_.head(m_).noalias() = A_scaled_.topRows(m_) * x_tilde_.head(n_);
        z_prev_.head(m_) = z_.head(m_);
        z_.head(m_) = (alpha * z_tilde_.head(m_) + (Scalar(1) - alpha) * z_prev_.head(m_)
                       + rho_inv_vec_.head(m_).cwiseProduct(y_.head(m_)))
                          .cwiseMax(l_scaled_.head(m_))
                          .cwiseMin(u_scaled_.head(m_));
        y_.head(m_) += rho_vec_.head(m_).cwiseProduct(
            alpha * z_tilde_.head(m_) + (Scalar(1) - alpha) * z_prev_.head(m_) - z_.head(m_));
    }
}

template <scalar Scalar, int N>
inline std::optional<qp_error> dense_admm_qp_solver<Scalar, N>::run_admm(const dense_qp_options<Scalar>& opts)
{
    status_ = qp_solve_status::max_iterations;
    iters_ = 0;
    const std::int32_t maxit = static_cast<std::int32_t>(opts.max_iterations);
    const std::int32_t check = std::max(std::int32_t{1}, static_cast<std::int32_t>(opts.check_termination));
    const std::int32_t rho_iv = static_cast<std::int32_t>(opts.adaptive_rho_interval);
    for(std::int32_t k = 0; k < maxit; ++k)
    {
        admm_step(opts);
        iters_ = k + 1;
        const bool have_resid = (k + 1) % check == 0;
        if(have_resid && reached_termination(opts))
            break;
        if(opts.adaptive_rho && rho_iv > 0 && (k + 1) % rho_iv == 0)
        {
            if(!have_resid)
                refresh_residuals();
            if(!maybe_update_rho(opts))
                return qp_error::factorization_failed;
        }
    }
    if(status_ == qp_solve_status::max_iterations)
        classify_iteration_cap(opts);
    return std::nullopt;
}

template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::reached_termination(const dense_qp_options<Scalar>& opts)
{
    refresh_residuals();
    if(detail::admm_converged(opts, rp_norm_, rd_norm_, prim_scale_, dual_scale_, m_ > 0))
        status_ = qp_solve_status::solved;
    else if(check_primal_infeasible(opts))
        status_ = qp_solve_status::primal_infeasible;
    else if(check_dual_infeasible(opts))
        status_ = qp_solve_status::dual_infeasible;
    else
        return false;
    return true;
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::classify_iteration_cap(const dense_qp_options<Scalar>& opts)
{
    refresh_residuals();
    if(detail::admm_relaxed_converged(opts, rp_norm_, rd_norm_, prim_scale_, dual_scale_, m_ > 0))
        status_ = qp_solve_status::solved_inaccurate;
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::refresh_residuals()
{
    compute_unscaled_from_scaled();
    residual_norms(x_unscaled_, y_unscaled_, z_unscaled_, rp_norm_, rd_norm_, prim_scale_, dual_scale_);
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::residual_norms(const vector<Scalar, N>& xu, const vector<Scalar>& yu, const vector<Scalar>& zu, Scalar& rpn, Scalar& rdn, Scalar& ps,
                                                            Scalar& ds)
{
    Px_buf_.head(n_).noalias() = P_ * xu.head(n_);
    rd_.head(n_) = Px_buf_.head(n_) + q_.head(n_);
    Scalar ax_inf = Scalar(0);
    Scalar z_inf = Scalar(0);
    Scalar aty_inf = Scalar(0);
    rpn = Scalar(0);
    if(m_ > 0)
    {
        Ax_buf_.head(m_).noalias() = A_.topRows(m_) * xu.head(n_);
        Aty_buf_.head(n_).noalias() = A_.topRows(m_).transpose() * yu.head(m_);
        rd_.head(n_) += Aty_buf_.head(n_);
        rp_.head(m_) = Ax_buf_.head(m_) - zu.head(m_);
        rpn = rp_.head(m_).cwiseAbs().maxCoeff();
        ax_inf = Ax_buf_.head(m_).cwiseAbs().maxCoeff();
        z_inf = zu.head(m_).cwiseAbs().maxCoeff();
        aty_inf = Aty_buf_.head(n_).cwiseAbs().maxCoeff();
    }
    rdn = rd_.head(n_).cwiseAbs().maxCoeff();
    const Scalar q_inf = q_.head(n_).cwiseAbs().maxCoeff();
    const Scalar px_inf = Px_buf_.head(n_).cwiseAbs().maxCoeff();
    ps = std::max(ax_inf, z_inf);
    ds = std::max(px_inf, std::max(aty_inf, q_inf));
}

// Each certificate has to hold in the caller's metric and in the equilibrated one: in the caller's alone, a row or column whose
// coefficients are all below the tolerance passes for a zero one.
template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::check_primal_infeasible(const dense_qp_options<Scalar>& o)
{
    if(m_ == 0)
        return false;
    mtmp_.head(m_) = E_.head(m_).cwiseProduct(y_.head(m_) - y_iter_prev_.head(m_)) / c_;
    if(!detail::primal_infeasibility_certified(mtmp_.head(m_), A_.topRows(m_), l_, u_, static_cast<Scalar>(o.eps_prim_inf), ntmp_.head(n_)))
        return false;
    mtmp_.head(m_) = y_.head(m_) - y_iter_prev_.head(m_);
    return detail::primal_infeasibility_certified(mtmp_.head(m_), A_scaled_.topRows(m_), l_scaled_, u_scaled_, static_cast<Scalar>(o.eps_prim_inf), ntmp_.head(n_));
}

template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::check_dual_infeasible(const dense_qp_options<Scalar>& o)
{
    ntmp_.head(n_) = D_.head(n_).cwiseProduct(x_.head(n_) - x_iter_prev_.head(n_));
    if(!detail::dual_infeasibility_certified(ntmp_.head(n_), P_, q_.head(n_), A_.topRows(m_), l_, u_, static_cast<Scalar>(o.eps_dual_inf), ntmp2_.head(n_), mtmp_.head(m_)))
        return false;
    ntmp_.head(n_) = x_.head(n_) - x_iter_prev_.head(n_);
    return detail::dual_infeasibility_certified(ntmp_.head(n_), P_scaled_, q_scaled_.head(n_), A_scaled_.topRows(m_), l_scaled_, u_scaled_, static_cast<Scalar>(o.eps_dual_inf), ntmp2_.head(n_),
                                                mtmp_.head(m_));
}

}

#endif
