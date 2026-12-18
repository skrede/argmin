#ifndef HPP_GUARD_ARGMIN_DETAIL_QP_INFEASIBILITY_CERTIFICATE_H
#define HPP_GUARD_ARGMIN_DETAIL_QP_INFEASIBILITY_CERTIFICATE_H

#include "argmin/detail/householder_apply.h"

#include <Eigen/Core>

#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// Farkas certificates of rows A_eq x = b_eq, A_in x >= b_in that have no common point, in the active-set multiplier
// convention: lambda_in >= 0, A^T lambda = 0 and b^T lambda > 0. This is the primal infeasibility certificate of
// Stellato et al. (2020), "OSQP: An operator splitting solver for quadratic programs", Section 3.4, with y = -lambda.

// qr factors A_eq^T D P = Q R, padded to n x n, at rank r. With t = P^T D b, s = R11^-T t1 and beta = t2 - R12^T s,
// c = P [-R11^-1 R12 beta; beta] has A_eq^T D c = Q [0; R22 beta], which the rank cut makes negligible, and
// b^T D c = |beta|^2, so lambda_eq = D c. Rows of full rank have beta = 0 and get no certificate.
template <typename QR, typename DerivedB, typename DerivedS, typename DerivedW, typename DerivedL>
void certify_equality_rows(const QR& qr, Eigen::Index rank, const Eigen::MatrixBase<DerivedB>& b,
                           const Eigen::MatrixBase<DerivedS>& scale, std::int32_t m_eq, std::int32_t m_total,
                           Eigen::MatrixBase<DerivedW>& t, Eigen::MatrixBase<DerivedW>& z, Eigen::MatrixBase<DerivedL>& lambda)
{
    const Eigen::Index n = qr.cols();
    const auto R11 = qr.matrixQR().topLeftCorner(rank, rank).template triangularView<Eigen::Upper>();
    const auto R12 = qr.matrixQR().topRightCorner(rank, n - rank);
    z.head(n).setZero();
    z.head(m_eq) = b.head(m_eq).cwiseProduct(scale.head(m_eq));
    t.head(n).noalias() = qr.colsPermutation().transpose() * z.head(n);
    R11.transpose().solveInPlace(t.head(rank));
    z.tail(n - rank) = t.tail(n - rank);
    z.tail(n - rank).noalias() -= R12.transpose() * t.head(rank);
    t.head(rank).noalias() = R12 * z.tail(n - rank);
    R11.solveInPlace(t.head(rank));
    z.head(rank) = -t.head(rank);
    t.head(n).noalias() = qr.colsPermutation() * z.head(n);
    lambda.head(m_total).setZero();
    lambda.head(m_eq) = t.head(m_eq).cwiseProduct(scale.head(m_eq));
}

// The claim test of Stellato et al. (2020), Section 3.4, in this convention: a nonzero lambda with lambda_in >= 0,
// |A^T lambda|_inf <= tol |lambda|_inf and b^T lambda > tol |lambda|_inf. A row without weight adds nothing, so the
// infinite right-hand side of an absent bound is skipped.
template <typename DerivedA, typename DerivedB, typename DerivedL, typename DerivedW, typename Scalar>
bool farkas_certificate_holds(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b, const Eigen::MatrixBase<DerivedL>& lambda,
                              std::int32_t m_eq, std::int32_t m_total, Scalar tol, Eigen::MatrixBase<DerivedW>& work)
{
    const auto lam = lambda.head(m_total);
    const Scalar norm = lam.template lpNorm<Eigen::Infinity>();
    if(!lam.allFinite() || !(norm > Scalar(0)) || (m_total > m_eq && lam.tail(m_total - m_eq).minCoeff() < Scalar(0)))
        return false;
    work.noalias() = A.topRows(m_total).transpose() * lam;
    Scalar support = Scalar(0);
    for(std::int32_t i = 0; i < m_total; ++i)
        if(lam[i] != Scalar(0))
            support += b[i] * lam[i];
    return work.template lpNorm<Eigen::Infinity>() <= tol * norm && support > tol * norm;
}

// The part of a row in the null space of the equality rows, in the coordinates of qr's factor of A_eq^T; a row whose
// part vanishes is fixed by the equality rows.
template <typename QR, typename DerivedA, typename DerivedR, typename DerivedW>
bool null_space_part_vanishes(const QR& qr, Eigen::Index rank, const Eigen::MatrixBase<DerivedA>& a,
                              Eigen::MatrixBase<DerivedR>& part, Eigen::MatrixBase<DerivedW>& scaled)
{
    using Scalar = typename DerivedR::Scalar;
    part = a.transpose();
    if(rank > 0)
        apply_householder_q_on_the_left(qr, rank, true, part, scaled);
    part.head(rank).setZero();
    return part.norm() <= std::numeric_limits<Scalar>::epsilon() * Scalar(part.size()) * a.norm();
}

// A u >= 0 with G^T u = 0 and h^T u > allowance^T u proves that every point violates some row beyond its
// allowance (Farkas' lemma). u is from a failed solve, so G^T u must vanish within the NNLS's own
// max(m, n) epsilon |G| |u| band.
template <typename DerivedG, typename DerivedH, typename DerivedU, typename DerivedW>
bool dual_certifies_inconsistency(const Eigen::MatrixBase<DerivedG>& G, const Eigen::MatrixBase<DerivedH>& h,
                                  const Eigen::MatrixBase<DerivedH>& allowance, const Eigen::MatrixBase<DerivedU>& u,
                                  Eigen::MatrixBase<DerivedW>& work)
{
    using Scalar = typename DerivedG::Scalar;
    work.noalias() = G.transpose() * u;
    const Scalar band = Scalar(std::max(G.rows(), G.cols() + 1)) * std::numeric_limits<Scalar>::epsilon() * G.norm();
    return u.minCoeff() >= Scalar(0) && work.norm() <= band * u.norm() && h.dot(u) > allowance.dot(u);
}

// u weighs each inequality slot on the rows of the least-distance program, the null-space parts scaled to unit norm;
// a fixed row enters as it is. The equality multipliers then cancel what the weighted rows leave in the range of
// A_eq^T, which qr factors at the rank the null space was taken at.
template <typename DerivedA, typename QR, typename DerivedU, typename DerivedW, typename DerivedL>
void certify_inequality_rows(const Eigen::MatrixBase<DerivedA>& A, const QR& qr, Eigen::Index rank,
                             const Eigen::MatrixBase<DerivedU>& u, std::int32_t m_eq, std::int32_t m_total,
                             Eigen::MatrixBase<DerivedW>& part, Eigen::MatrixBase<DerivedW>& scaled,
                             Eigen::MatrixBase<DerivedW>& sum, Eigen::MatrixBase<DerivedL>& lambda)
{
    using Scalar = typename DerivedW::Scalar;
    lambda.head(m_total).setZero();
    for(std::int32_t i = m_eq; i < m_total; ++i)
        if(u[i - m_eq] != Scalar(0))
            lambda[i] = null_space_part_vanishes(qr, rank, A.row(i), part, scaled) ? u[i - m_eq] : u[i - m_eq] / part.norm();
    if(m_eq == 0)
        return;
    sum.noalias() = -A.middleRows(m_eq, m_total - m_eq).transpose() * lambda.segment(m_eq, m_total - m_eq);
    apply_householder_q_on_the_left(qr, rank, true, sum, scaled);
    qr.matrixQR().topLeftCorner(rank, rank).template triangularView<Eigen::Upper>().solveInPlace(sum.head(rank));
    sum.tail(sum.size() - rank).setZero();
    part.noalias() = qr.colsPermutation() * sum;
    lambda.head(m_eq) = part.head(m_eq);
}

}

#endif
