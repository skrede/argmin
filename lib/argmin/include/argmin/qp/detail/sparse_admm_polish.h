#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_POLISH_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_POLISH_H

// Delta-regularized reduced-KKT polish (Stellato et al. 2020, Section 5.3) on the active set read from the unscaled
// dual signs and corrected to a primal-dual fixed point. A factorization failure, a non-finite solve or a correction
// that does not settle within polish_max_corrections is a rejection of the polish, not an error.
// Two departures from the reference implementation's accept rule answer one observed failure: a multiplier that is
// pure round-off (|y_i| ~ 1e-17 against a dual norm of order one) has an arbitrary sign and pins its row to a bound it
// is nowhere near, yet the resulting point improves BOTH residuals, so a residual-only test returned a grossly
// suboptimal answer labeled solved. So a multiplier must clear a relative threshold before it is read as a bound
// assignment, and the polished pair must not worsen the objective.

#include "argmin/qp/detail/polish_accept.h"
#include "argmin/qp/detail/polish_passes.h"

#include "argmin/qp/sparse_admm_qp.h"

#include "argmin/options/admm_defaults.h"

#include <Eigen/SparseCore>

#include <cmath>
#include <algorithm>

namespace argmin
{

template <scalar Scalar>
inline bool sparse_admm_qp_solver<Scalar>::try_polish(const sparse_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj)
{
    // An unscaled residual cannot see a row with tiny coefficients, and the delta regularization can lose such a row, so the
    // primal residual must also hold in the equilibrated metric.
    const auto scaled_inf = [this](const vector<Scalar>& v) { return m_ > 0 ? E_.cwiseProduct(v).cwiseAbs().maxCoeff() : Scalar(0); };
    const Scalar cur_scaled_rp = scaled_inf(rp_);
    const Scalar y_inf = m_ > 0 ? y_unscaled_.cwiseAbs().maxCoeff() : Scalar(0);
    const Scalar active_tol = admm_defaults<Scalar>::polish_active_tol * std::max(Scalar(1), y_inf);
    polish_set_.select(y_unscaled_, m_, active_tol);
    const auto pass = [&] { return correction_pass(o); };
    if(!detail::run_polish_passes(pass, o.polish_max_corrections))
        return false;
    if(!polish_accepted(o, cur_rp, cur_rd, cur_obj, y_inf))
        return false;
    const Scalar tol = static_cast<Scalar>(o.eps_abs) + static_cast<Scalar>(o.eps_rel) * scaled_inf(mtmp2_);
    return scaled_inf(rp_) <= std::max(cur_scaled_rp, tol);
}

template <scalar Scalar>
inline detail::polish_pass sparse_admm_qp_solver<Scalar>::correction_pass(const sparse_qp_options<Scalar>& o)
{
    if(!polish_kkt_.prepare(*P_, *A_, kkt_, polish_set_, static_cast<Scalar>(o.delta)))
        return detail::polish_pass::failed;
    if(!polish_kkt_.solve(q_, l_, u_, polish_set_, o.polish_refine_iter, o.polish_refine_max))
        return detail::polish_pass::failed;
    px_x_ = polish_kkt_.solution().head(n_);
    if(m_ > 0)
    {
        polish_set_.scatter(polish_kkt_.solution().tail(polish_set_.size()), px_y_, m_);
        Ax_buf_.noalias() = *A_ * px_x_;
        mtmp2_ = Ax_buf_.cwiseMax(l_).cwiseMin(u_);
    }
    // Relative to the polished multipliers, not to the iterate's: along a dependence between rows the iterate's dual can be
    // arbitrarily large without showing in a residual.
    const Scalar y_inf = m_ > 0 ? px_y_.cwiseAbs().maxCoeff() : Scalar(0);
    const Scalar sign_tol = admm_defaults<Scalar>::polish_active_tol * std::max(Scalar(1), y_inf);
    if(polish_set_.correct(px_y_, Ax_buf_, l_, u_, m_, sign_tol, o.polish_violation_tol, admm_defaults<Scalar>::eq_tol))
        return detail::polish_pass::corrected;
    return detail::polish_pass::settled;
}

// The iterate is accepted while still slightly infeasible, and an infeasible point can undercut the optimal objective.
// The multipliers price that violation, so the objective an accepted iterate can hide is of the order of the
// convergence tolerance scaled by the dual magnitude -- anything beyond that is a broken polish, not rounding.
template <scalar Scalar>
inline bool sparse_admm_qp_solver<Scalar>::polish_accepted(const sparse_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj, Scalar y_inf)
{
    Scalar rpn = Scalar(0);
    Scalar rdn = Scalar(0);
    Scalar ps = Scalar(0);
    Scalar ds = Scalar(0);
    residual_norms(px_x_, px_y_, mtmp2_, rpn, rdn, ps, ds);
    ntmp_.noalias() = *P_ * px_x_;
    const Scalar polished_objective = Scalar(0.5) * px_x_.dot(ntmp_) + q_.dot(px_x_);
    const Scalar tol = std::max(static_cast<Scalar>(o.eps_abs), static_cast<Scalar>(o.eps_rel) * std::abs(cur_obj));
    const Scalar slack = tol * (Scalar(1) + y_inf);
    return detail::polish_is_accepted(rpn, rdn, cur_rp, cur_rd, polished_objective, cur_obj, slack, m_ > 0);
}

}

#endif
