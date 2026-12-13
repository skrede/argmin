#ifndef HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_AUGMENTATION_H
#define HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_AUGMENTATION_H

// The augmented subproblem of Kraft 1988, Section 3.4, in the step p and the slack s:
//   min 0.5 [p; s]^T diag(B, rho) [p; s] + g^T p
//   s.t. A_eq p + b_eq s = b_eq,  A_ineq p + max(b_ineq, 0) s >= b_ineq,  p_lo <= p <= p_hi,  0 <= s <= 1.
// The outer SQP passes b = -c, so the slack columns are Kraft's -c_j and max(-c_j, 0). At s = 0 this is the original
// subproblem; at s = 1 every row holds at p = 0.

#include "argmin/detail/kraft_lsq_qp_recovery.h"

#include <Eigen/Core>

#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

template <typename Scalar, int N>
inline void kraft_lsq_qp_recovery_solver<Scalar, N>::augment_rows_(std::int32_t n, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq,
                                                                   const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq,
                                                                   const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq,
                                                                   const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq)
{
    const std::int32_t m_eq = static_cast<std::int32_t>(A_eq.rows());
    const std::int32_t m_ineq = static_cast<std::int32_t>(A_ineq.rows());
    if(A_eq_aug_.rows() != m_eq || A_eq_aug_.cols() != n + 1)
        A_eq_aug_.resize(m_eq, n + 1);
    if(A_ineq_aug_.rows() != m_ineq || A_ineq_aug_.cols() != n + 1)
        A_ineq_aug_.resize(m_ineq, n + 1);
    if(m_eq > 0)
    {
        A_eq_aug_.leftCols(n) = A_eq;
        A_eq_aug_.col(n) = b_eq;
    }
    if(m_ineq > 0)
    {
        A_ineq_aug_.leftCols(n) = A_ineq;
        for(std::int32_t j = 0; j < m_ineq; ++j)
            A_ineq_aug_(j, n) = std::max(b_ineq[j], Scalar(0));
    }
}

// The rho entry of the block-diagonal Hessian is set by each attempt.
template <typename Scalar, int N>
inline void kraft_lsq_qp_recovery_solver<Scalar, N>::augment_objective_(std::int32_t n, const Eigen::Matrix<Scalar, N, N>& B, const Eigen::Vector<Scalar, N>& g,
                                                                        const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
{
    const std::int32_t n_aug = n + 1;
    if(B_aug_.rows() != n_aug || B_aug_.cols() != n_aug)
        B_aug_.resize(n_aug, n_aug);
    if(g_aug_.size() != n_aug) g_aug_.resize(n_aug);
    augment_box_(n, p_lo, p_hi);
    g_aug_.head(n) = g;
    g_aug_[n] = Scalar(0);
    B_aug_.setZero();
    B_aug_.topLeftCorner(n, n) = B;
}

template <typename Scalar, int N>
inline void kraft_lsq_qp_recovery_solver<Scalar, N>::augment_box_(std::int32_t n, const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
{
    if(p_lo_aug_.size() != n + 1) p_lo_aug_.resize(n + 1);
    if(p_hi_aug_.size() != n + 1) p_hi_aug_.resize(n + 1);
    p_lo_aug_.head(n) = p_lo;
    p_lo_aug_[n] = Scalar(0);
    p_hi_aug_.head(n) = p_hi;
    p_hi_aug_[n] = Scalar(1);
}

}

#endif
