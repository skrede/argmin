#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_KKT_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_KKT_H

// The condensed SPD system of the "indirect method", K = P + sigma I + A^T diag(rho) A, factored with Eigen::LLT on a
// constant n x n shape and refactored only when an accepted adaptive-rho update changes rho. rho takes one value on
// the equality rows and one on the others, so K is rebuilt from the two classes' Gram blocks, formed once at pose.
// Reference: Stellato et al. 2020, "OSQP", Section 3 (Algorithm 1) and Section 5.2 (adaptive rho).

#include "argmin/qp/detail/admm_rho.h"

#include "argmin/qp/dense_admm_qp.h"

#include "argmin/detail/caller_blocking.h"

#include "argmin/options/admm_defaults.h"

#include <Eigen/Core>
#include <Eigen/Cholesky>

#include <cstdint>
#include <optional>

namespace argmin::detail
{

// The equality rows (boosted multiplier) go on top and the others below, each class in its original order; returns
// the equality row count.
template <class AD, class MD, class GD>
std::int32_t group_rows_by_class(const Eigen::MatrixBase<AD>& A, const Eigen::MatrixBase<MD>& base_mult, Eigen::MatrixBase<GD>& grouped)
{
    using Scalar = typename MD::Scalar;
    const std::int32_t m = static_cast<std::int32_t>(A.rows());
    std::int32_t eq = 0;
    for(std::int32_t i = 0; i < m; ++i)
        eq += base_mult[i] == admm_defaults<Scalar>::eq_boost ? 1 : 0;
    std::int32_t top = 0;
    std::int32_t rest = eq;
    for(std::int32_t i = 0; i < m; ++i)
        grouped.row(base_mult[i] == admm_defaults<Scalar>::eq_boost ? top++ : rest++) = A.row(i);
    return eq;
}

}

namespace argmin
{

// K_red_ and K_red_reg_ are live only inside the polish assembly, so they hold the grouped rows and the Gram products'
// packing buffers.
template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::init_rho(const dense_qp_options<Scalar>& opts)
{
    current_rho_ = static_cast<Scalar>(opts.rho);
    detail::equality_rho_multipliers(l_, u_, base_mult_, m_);
    rebuild_rho_vec();
    auto grouped = K_red_.topLeftCorner(m_, n_);
    const std::int32_t m_eq = detail::group_rows_by_class(A_scaled_.topRows(m_), base_mult_, grouped);
    gram_eq_.setZero();
    gram_in_.setZero();
    detail::accumulate_product<false>(gram_eq_, grouped.topRows(m_eq).transpose(), grouped.topRows(m_eq), K_red_reg_);
    detail::accumulate_product<false>(gram_in_, grouped.bottomRows(m_ - m_eq).transpose(), grouped.bottomRows(m_ - m_eq), K_red_reg_);
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::rebuild_rho_vec()
{
    detail::clamped_rho_vector(current_rho_, base_mult_, rho_vec_, m_);
    if(m_ > 0)
        rho_inv_vec_.head(m_) = rho_vec_.head(m_).cwiseInverse();
}

// llt_ reads only the lower triangle of K, which agrees with the full-matrix uses of P_ in the dual residual and the
// objective because pose rejects an asymmetric P.
template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::build_and_factor_K()
{
    const Scalar rho_eq = detail::clamped_rho(current_rho_, admm_defaults<Scalar>::eq_boost);
    const Scalar rho_in = detail::clamped_rho(current_rho_, Scalar(1));
    llt_.compute(P_scaled_ + sigma_ * matrix<Scalar, N, N>::Identity(n_, n_) + rho_eq * gram_eq_ + rho_in * gram_in_);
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
