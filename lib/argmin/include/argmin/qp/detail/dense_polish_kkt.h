#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_POLISH_KKT_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_POLISH_KKT_H

// Delta-regularized reduced-KKT polish (Stellato et al. 2020, "OSQP", Section 5.3) on the active set read from the
// unscaled dual signs and corrected to a primal-dual fixed point. The reduced system is assembled into the leading block
// of a constant (n + m_cap) padded shape with an identity trailing block, so PartialPivLU always factors the same size
// (no reallocation). Contingency: partial pivoting CAN select a pivot from the identity trailing block; a
// padded-vs-unpadded equivalence test guards this, and if it ever fails the fallback is a fixed shape at exactly
// (n + m) with every row present and the inactive rows delta-slacked.

#include "argmin/qp/detail/polish_accept.h"
#include "argmin/qp/detail/polish_passes.h"

#include "argmin/qp/dense_admm_qp.h"

#include "argmin/options/admm_defaults.h"

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace argmin
{

// Two departures from the reference implementation's accept rule answer one observed failure: a multiplier that is
// pure round-off (|y_i| ~ 1e-17 against a dual norm of order one) has an arbitrary sign and pins its row to a bound
// it is nowhere near, yet the resulting point improves BOTH residuals, so a residual-only test returned a grossly
// suboptimal answer labeled solved. So a multiplier must clear a relative threshold before it is read as a bound
// assignment, and the polished pair must not worsen the objective.
template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::try_polish(const dense_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj)
{
    // An unscaled residual cannot see a row with tiny coefficients, and the delta regularization can lose such a row, so the
    // primal residual must also hold in the equilibrated metric.
    const auto scaled_inf = [this](const vector<Scalar>& v) { return m_ > 0 ? E_.head(m_).cwiseProduct(v.head(m_)).cwiseAbs().maxCoeff() : Scalar(0); };
    const Scalar cur_scaled_rp = scaled_inf(rp_);
    const Scalar y_inf = m_ > 0 ? y_unscaled_.head(m_).cwiseAbs().maxCoeff() : Scalar(0);
    const Scalar active_tol = admm_defaults<Scalar>::polish_active_tol * std::max(Scalar(1), y_inf);
    polish_set_.select(y_unscaled_.head(m_), m_, active_tol);
    const auto pass = [&] { return correction_pass(o); };
    if(!detail::run_polish_passes(pass, o.polish_max_corrections))
        return false;
    if(!polish_accepted(o, cur_rp, cur_rd, cur_obj, y_inf))
        return false;
    const Scalar tol = static_cast<Scalar>(o.eps_abs) + static_cast<Scalar>(o.eps_rel) * scaled_inf(mtmp2_);
    return scaled_inf(rp_) <= std::max(cur_scaled_rp, tol);
}

template <scalar Scalar, int N>
inline detail::polish_pass dense_admm_qp_solver<Scalar, N>::correction_pass(const dense_qp_options<Scalar>& o)
{
    assemble_polish_kkt(static_cast<Scalar>(o.delta));
    if(!solve_polish_kkt(o))
        return detail::polish_pass::failed;
    px_x_.head(n_) = sol_red_.head(n_);
    if(m_ > 0)
    {
        polish_set_.scatter(sol_red_.segment(n_, polish_set_.size()), px_y_, m_);
        // Scratched before the box projection so the cwise chain does not allocate.
        Ax_buf_.head(m_).noalias() = A_.topRows(m_) * px_x_.head(n_);
        mtmp2_.head(m_) = Ax_buf_.head(m_).cwiseMax(l_.head(m_)).cwiseMin(u_.head(m_));
    }
    // Relative to the polished multipliers, not to the iterate's: along a dependence between rows the iterate's dual can be
    // arbitrarily large without showing in a residual.
    const Scalar y_inf = m_ > 0 ? px_y_.head(m_).cwiseAbs().maxCoeff() : Scalar(0);
    const Scalar sign_tol = admm_defaults<Scalar>::polish_active_tol * std::max(Scalar(1), y_inf);
    if(polish_set_.correct(px_y_.head(m_), Ax_buf_.head(m_), l_.head(m_), u_.head(m_), m_, sign_tol, o.polish_violation_tol,
                           admm_defaults<Scalar>::eq_tol))
        return detail::polish_pass::corrected;
    return detail::polish_pass::settled;
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::assemble_polish_kkt(Scalar delta)
{
    const std::int32_t dim = n_ + polish_set_.size();
    const std::int32_t pad = n_ + m_cap_;
    K_red_.topLeftCorner(pad, pad).setZero();
    K_red_.topLeftCorner(n_, n_) = P_;
    place_polish_rows(polish_set_.lower(), n_);
    place_polish_rows(polish_set_.upper(), n_ + static_cast<std::int32_t>(polish_set_.lower().size()));
    for(std::int32_t j = dim; j < pad; ++j)
        K_red_(j, j) = Scalar(1);

    rhs_red_.head(pad).setZero();
    rhs_red_.head(n_) = -q_.head(n_);
    polish_set_.fill_bounds(rhs_red_.segment(n_, polish_set_.size()), l_.head(m_), u_.head(m_));

    K_red_reg_.topLeftCorner(pad, pad) = K_red_.topLeftCorner(pad, pad);
    for(std::int32_t j = 0; j < n_; ++j)
        K_red_reg_(j, j) += delta;
    for(std::int32_t j = n_; j < dim; ++j)
        K_red_reg_(j, j) -= delta;
    // K_red_reg_ is dead once the factor has copied it, so its storage takes the factorization's packing buffers.
    lu_.compute(K_red_reg_.topLeftCorner(pad, pad), K_red_reg_);
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::place_polish_rows(const std::vector<std::int32_t>& rows, std::int32_t offset)
{
    for(std::size_t k = 0; k < rows.size(); ++k)
    {
        const std::int32_t r = offset + static_cast<std::int32_t>(k);
        K_red_.block(r, 0, 1, n_) = A_.row(rows[k]).head(n_);
        K_red_.block(0, r, n_, 1) = A_.row(rows[k]).head(n_).transpose();
    }
}

template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::solve_polish_kkt(const dense_qp_options<Scalar>& o)
{
    const std::int32_t pad = n_ + m_cap_;
    sol_red_.head(pad) = lu_.solve(rhs_red_.head(pad));
    const auto residual = [this, pad] {
        refine_res_.head(pad).noalias() = rhs_red_.head(pad) - K_red_.topLeftCorner(pad, pad) * sol_red_.head(pad);
        return refine_res_.head(pad).cwiseAbs().maxCoeff();
    };
    const auto apply = [this, pad] {
        refine_corr_.head(pad) = lu_.solve(refine_res_.head(pad));
        sol_red_.head(pad) += refine_corr_.head(pad);
    };
    const Scalar floor = std::numeric_limits<Scalar>::epsilon() * std::max(Scalar(1), rhs_red_.head(pad).cwiseAbs().maxCoeff());
    detail::refine_polish(residual, apply, o.polish_refine_iter, o.polish_refine_max, floor);
    return sol_red_.head(pad).allFinite();
}

// The iterate is accepted while still slightly infeasible, and an infeasible point can undercut the optimal objective.
// The multipliers price that violation, so the amount of objective an accepted iterate can hide is of the order of the
// convergence tolerance scaled by the dual magnitude -- anything beyond that is a broken polish, not rounding.
template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::polish_accepted(const dense_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj, Scalar y_inf)
{
    Scalar rpn = Scalar(0);
    Scalar rdn = Scalar(0);
    Scalar ps = Scalar(0);
    Scalar ds = Scalar(0);
    residual_norms(px_x_, px_y_, mtmp2_, rpn, rdn, ps, ds);
    const Scalar polished_objective =
        Scalar(0.5) * px_x_.head(n_).dot(Px_buf_.head(n_)) + q_.head(n_).dot(px_x_.head(n_));
    const Scalar tol = std::max(static_cast<Scalar>(o.eps_abs),
                                static_cast<Scalar>(o.eps_rel) * std::abs(cur_obj));
    const Scalar slack = tol * (Scalar(1) + y_inf);
    return detail::polish_is_accepted(rpn, rdn, cur_rp, cur_rd,
                                      polished_objective, cur_obj, slack, m_ > 0);
}

}

#endif
