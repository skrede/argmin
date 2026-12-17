#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_KKT_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_KKT_H

// The condensed SPD system of the "indirect method", K = P + sigma I + A^T diag(rho) A, factored with Eigen::LLT on a
// constant n x n shape and refactored only when an accepted adaptive-rho update changes rho.
// Reference: Stellato et al. 2020, "OSQP", Section 3 (Algorithm 1) and Section 5.2 (adaptive rho).

#include "argmin/qp/detail/admm_rho.h"

#include "argmin/qp/dense_admm_qp.h"

#include "argmin/detail/caller_blocking.h"

#include <Eigen/Core>
#include <Eigen/Cholesky>

#include <optional>

namespace argmin
{

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::init_rho(const dense_qp_options<Scalar>& opts)
{
    current_rho_ = static_cast<Scalar>(opts.rho);
    detail::equality_rho_multipliers(l_, u_, base_mult_, m_);
    rebuild_rho_vec();
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::rebuild_rho_vec()
{
    detail::clamped_rho_vector(current_rho_, base_mult_, rho_vec_, m_);
    if(m_ > 0)
        rho_inv_vec_.head(m_) = rho_vec_.head(m_).cwiseInverse();
}

// llt_ reads only the lower triangle of K_, which agrees with the full-matrix uses of P_ in the dual residual and the
// objective because pose rejects an asymmetric P; with validate_convexity off, that symmetry is the caller's obligation.
template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::build_and_factor_K()
{
    K_ = P_scaled_;
    K_.diagonal().array() += sigma_;
    if(m_ > 0)
    {
        scratch_mn_.topRows(m_).noalias() =
            rho_vec_.head(m_).asDiagonal() * A_scaled_.topRows(m_);
        // K_red_reg_ is live only inside the polish assembly, so its storage takes the product's packing buffers.
        detail::accumulate_product<false>(K_, A_scaled_.topRows(m_).transpose(), scratch_mn_.topRows(m_), K_red_reg_);
    }
    llt_.compute(K_);
    return llt_.info() == Eigen::Success;
}

// A failed refactor has already overwritten the previous factor, so the posed state is dropped and the caller must
// pose again.
template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::maybe_update_rho(const dense_qp_options<Scalar>& o)
{
    if(m_ == 0)
        return true;
    const std::optional<Scalar> rho = detail::adapted_rho(current_rho_, rp_norm_, rd_norm_, prim_scale_, dual_scale_, static_cast<Scalar>(o.adaptive_rho_tolerance));
    if(rho)
    {
        current_rho_ = *rho;
        rebuild_rho_vec();
        posed_ = build_and_factor_K();
    }
    return posed_;
}

}

#endif
