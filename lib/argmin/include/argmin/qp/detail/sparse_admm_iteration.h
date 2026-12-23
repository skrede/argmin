#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_ITERATION_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_ITERATION_H

// The ADMM iteration of Stellato et al. 2020, "OSQP", Algorithm 1. Each iteration solves the full quasi-definite KKT
//   [[ P + sigma*I,       A^T      ]] [x_tilde]   [ sigma*x - q      ]
//   [[ A,           -diag(rho)^-1  ]] [  nu   ] = [ z - rho^-1 * y   ]
// through the no-pivot LDL^T of the pose-time pattern, so z_tilde is recovered from the dual block as
// z + rho^-1 * (nu - y) rather than by a second product with A, and an accepted adaptive-rho update is a values-only
// refactorization on that same pattern. Convergence and the infeasibility certificates are evaluated on the unscaled
// residuals. The adaptive-rho schedule triggers on a fixed iteration interval, never on a measured duration, so the
// solver reads no clock.

#include "argmin/qp/detail/admm_rho.h"
#include "argmin/qp/detail/admm_termination.h"

#include "argmin/qp/sparse_admm_qp.h"

#include <Eigen/SparseCore>

#include <cstdint>
#include <optional>
#include <algorithm>

namespace argmin
{

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::admm_step(const sparse_qp_options<Scalar>& opts)
{
    const Scalar alpha = static_cast<Scalar>(opts.alpha);
    x_iter_prev_ = x_;
    if(m_ > 0)
        y_iter_prev_ = y_;
    rhs_kkt_.head(n_) = sigma_ * x_ - q_scaled_;
    if(m_ > 0)
        rhs_kkt_.tail(m_) = z_ - rho_inv_vec_.cwiseProduct(y_);
    kkt_.solve_into(rhs_kkt_, sol_kkt_);
    x_tilde_ = sol_kkt_.head(n_);
    x_ = alpha * x_tilde_ + (Scalar(1) - alpha) * x_;
    if(m_ > 0)
    {
        z_tilde_ = z_ + rho_inv_vec_.cwiseProduct(sol_kkt_.tail(m_) - y_);
        z_prev_ = z_;
        z_ = (alpha * z_tilde_ + (Scalar(1) - alpha) * z_prev_ + rho_inv_vec_.cwiseProduct(y_)).cwiseMax(l_scaled_).cwiseMin(u_scaled_);
        y_ += rho_vec_.cwiseProduct(alpha * z_tilde_ + (Scalar(1) - alpha) * z_prev_ - z_);
    }
}

template <scalar Scalar>
inline std::optional<qp_error> sparse_admm_qp_solver<Scalar>::run_admm(const sparse_qp_options<Scalar>& opts)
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
        if(have_resid && terminated(opts))
            break;
        if(opts.adaptive_rho && rho_iv > 0 && (k + 1) % rho_iv == 0)
        {
            if(!have_resid)
                refresh_residuals();
            if(!maybe_update_rho(opts))
                return qp_error::factorization_failed;
        }
    }
    settle_at_iteration_cap(opts);
    return std::nullopt;
}

template <scalar Scalar>
inline bool sparse_admm_qp_solver<Scalar>::terminated(const sparse_qp_options<Scalar>& opts)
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

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::settle_at_iteration_cap(const sparse_qp_options<Scalar>& opts)
{
    if(status_ != qp_solve_status::max_iterations)
        return;
    refresh_residuals();
    if(detail::admm_relaxed_converged(opts, rp_norm_, rd_norm_, prim_scale_, dual_scale_, m_ > 0))
        status_ = qp_solve_status::solved_inaccurate;
}

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::refresh_residuals()
{
    compute_unscaled_from_scaled();
    residual_norms(x_unscaled_, y_unscaled_, z_unscaled_, rp_norm_, rd_norm_, prim_scale_, dual_scale_);
}

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::residual_norms(const vector<Scalar>& xu, const vector<Scalar>& yu, const vector<Scalar>& zu, Scalar& rpn, Scalar& rdn, Scalar& ps,
                                                          Scalar& ds)
{
    Px_buf_.noalias() = *P_ * xu;
    rd_ = Px_buf_ + q_;
    Scalar ax_inf = Scalar(0);
    Scalar z_inf = Scalar(0);
    Scalar aty_inf = Scalar(0);
    rpn = Scalar(0);
    if(m_ > 0)
    {
        Ax_buf_.noalias() = *A_ * xu;
        Aty_buf_.noalias() = A_->transpose() * yu;
        rd_ += Aty_buf_;
        rp_ = Ax_buf_ - zu;
        rpn = rp_.cwiseAbs().maxCoeff();
        ax_inf = Ax_buf_.cwiseAbs().maxCoeff();
        z_inf = zu.cwiseAbs().maxCoeff();
        aty_inf = Aty_buf_.cwiseAbs().maxCoeff();
    }
    rdn = rd_.cwiseAbs().maxCoeff();
    const Scalar q_inf = q_.cwiseAbs().maxCoeff();
    const Scalar px_inf = Px_buf_.cwiseAbs().maxCoeff();
    ps = std::max(ax_inf, z_inf);
    ds = std::max(px_inf, std::max(aty_inf, q_inf));
}

// Each certificate has to hold in the caller's metric and in the equilibrated one: in the caller's alone, a row or column whose
// coefficients are all below the tolerance passes for a zero one.
template <scalar Scalar>
inline bool sparse_admm_qp_solver<Scalar>::check_primal_infeasible(const sparse_qp_options<Scalar>& o)
{
    if(m_ == 0)
        return false;
    mtmp_ = E_.cwiseProduct(y_ - y_iter_prev_) / c_;
    if(!detail::primal_infeasibility_certified(mtmp_, *A_, l_, u_, static_cast<Scalar>(o.eps_prim_inf), ntmp_))
        return false;
    mtmp_ = y_ - y_iter_prev_;
    return detail::primal_infeasibility_certified(mtmp_, *A_scaled_, l_scaled_, u_scaled_, static_cast<Scalar>(o.eps_prim_inf), ntmp_);
}

template <scalar Scalar>
inline bool sparse_admm_qp_solver<Scalar>::check_dual_infeasible(const sparse_qp_options<Scalar>& o)
{
    ntmp_ = D_.cwiseProduct(x_ - x_iter_prev_);
    if(!detail::dual_infeasibility_certified(ntmp_, *P_, q_, *A_, l_, u_, static_cast<Scalar>(o.eps_dual_inf), ntmp2_, mtmp_))
        return false;
    ntmp_ = x_ - x_iter_prev_;
    return detail::dual_infeasibility_certified(ntmp_, *P_scaled_, q_scaled_, *A_scaled_, l_scaled_, u_scaled_, static_cast<Scalar>(o.eps_dual_inf), ntmp2_, mtmp_);
}

// A failed refactor has already overwritten the previous factor, so the posed state is dropped and the caller must
// pose again.
template <scalar Scalar>
inline bool sparse_admm_qp_solver<Scalar>::maybe_update_rho(const sparse_qp_options<Scalar>& o)
{
    if(m_ == 0)
        return true;
    const std::optional<Scalar> rho = detail::adapted_rho(current_rho_, rp_norm_, rd_norm_, prim_scale_, dual_scale_, static_cast<Scalar>(o.adaptive_rho_tolerance));
    if(rho)
    {
        current_rho_ = *rho;
        rebuild_rho_vec();
        if(!kkt_.refactorize(rho_inv_))
            posed_ = false;
    }
    return posed_;
}

}

#endif
