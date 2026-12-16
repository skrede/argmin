#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_ASSEMBLY_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_ASSEMBLY_H

#include "argmin/detail/active_set_qp.h"

#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

// Equalities occupy the first m_eq rows of the member constraint block; inequalities follow.
template <typename Scalar, int N, int M>
template <typename AEqD, typename BEqD, typename AInD, typename BInD>
inline void active_set_qp_solver<Scalar, N, M>::assemble_constraints(std::int32_t m_eq,
                                                                     std::int32_t m_ineq,
                                                                     const Eigen::MatrixBase<AEqD>& A_eq,
                                                                     const Eigen::MatrixBase<BEqD>& b_eq,
                                                                     const Eigen::MatrixBase<AInD>& A_ineq,
                                                                     const Eigen::MatrixBase<BInD>& b_ineq)
{
    if(m_eq > 0)
    {
        A_full_.topRows(m_eq) = A_eq;
        b_full_.head(m_eq) = b_eq;
    }
    if(m_ineq > 0)
    {
        A_full_.middleRows(m_eq, m_ineq) = A_ineq;
        b_full_.segment(m_eq, m_ineq) = b_ineq;
    }
}

// [A_eq; A_ineq; I; -I] against [b_eq; b_ineq; l; -u], returning the augmented inequality count m_ineq + 2n. The
// identity blocks are written as nullary expressions, so no dynamic temporary is formed.
template <typename Scalar, int N, int M>
template <int Meq, int Mineq>
inline std::int32_t active_set_qp_solver<Scalar, N, M>::assemble_box(std::int32_t n,
                                                                     const Eigen::Matrix<Scalar, Meq, N>& A_eq,
                                                                     const Eigen::Vector<Scalar, Meq>& b_eq,
                                                                     const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
                                                                     const Eigen::Vector<Scalar, Mineq>& b_ineq,
                                                                     const Eigen::Vector<Scalar, N>& lower,
                                                                     const Eigen::Vector<Scalar, N>& upper)
{
    const std::int32_t m_eq = static_cast<std::int32_t>(A_eq.rows());
    const std::int32_t m_ineq = static_cast<std::int32_t>(A_ineq.rows());
    const std::int32_t m_aug = m_ineq + 2 * n;

    if(m_eq > 0)
    {
        A_full_.topRows(m_eq) = A_eq;
        b_full_.head(m_eq) = b_eq;
    }
    if(m_ineq > 0)
    {
        A_full_.middleRows(m_eq, m_ineq) = A_ineq;
        b_full_.segment(m_eq, m_ineq) = b_ineq;
    }
    A_full_.middleRows(m_eq + m_ineq, n) =
        Eigen::Matrix<Scalar, N, N>::Identity(n, n);
    b_full_.segment(m_eq + m_ineq, n) = lower;
    A_full_.middleRows(m_eq + m_ineq + n, n) =
        -Eigen::Matrix<Scalar, N, N>::Identity(n, n);
    b_full_.segment(m_eq + m_ineq + n, n) = -upper;
    return m_aug;
}

}

#endif
