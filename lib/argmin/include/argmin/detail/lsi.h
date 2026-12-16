#ifndef HPP_GUARD_ARGMIN_DETAIL_LSI_H
#define HPP_GUARD_ARGMIN_DETAIL_LSI_H

// Inequality-constrained least squares, min ||E x - f||^2 s.t. G x >= h, reduced to a least distance problem through a
// column-pivoted QR of E: with x' = R P^T x - Q^T f the problem becomes min ||x'||^2 s.t. G P R^-1 x' >= h - G P R^-1 Q^T f.
// Lawson, C.L. & Hanson, R.J. (1974). Solving Least Squares Problems. Prentice-Hall. Chapter 23, Section 23.5.

#include "argmin/detail/ldp.h"
#include "argmin/detail/lsi_workspace.h"
#include "argmin/detail/householder_apply.h"
#include "argmin/types.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// E is factored as a runtime-sized copy: the dynamic ColPivHouseholderQR kernel is measurably faster than the fixed
// N x N specialization (about 20% per step on HS071 and a synthetic 6-DoF problem). Returns false when E is rank
// deficient.
template <typename Scalar, int N, int MaxN>
bool lsi_factor(const Eigen::Matrix<Scalar, N, N>& E, const Eigen::Vector<Scalar, N>& f, lsi_workspace<Scalar, MaxN>& ws, std::int32_t n)
{
    if(ws.E_dyn.rows() != n || ws.E_dyn.cols() != n) ws.E_dyn.resize(n, n);
    ws.E_dyn = E;
    ws.qr.compute(ws.E_dyn);
    // setThreshold scales its argument by the largest pivot magnitude, so the relative factor eps * n gives the rank
    // cutoff eps * n * |maxPivot|.
    const Scalar thresh = std::numeric_limits<Scalar>::epsilon() * Scalar(n);
    ws.qr.setThreshold(thresh);
    if(static_cast<std::int32_t>(ws.qr.rank()) < n)
        return false;
    if(ws.R.rows() != n || ws.R.cols() != n) ws.R.resize(n, n);
    ws.R = ws.qr.matrixR().template triangularView<Eigen::Upper>();
    if(ws.y1.size() != n) ws.y1.resize(n);
    ws.y1 = f;
    if(ws.hseq_y1.size() != n) ws.hseq_y1.resize(n);
    apply_householder_q_on_the_left(ws.qr, n, true, ws.y1, ws.hseq_y1);
    return true;
}

// G_t = G P R^-1, computed as the solve R^T G_t^T = (G P)^T, and h_t = h - G_t Q^T f.
template <typename Scalar, int N, int MaxN>
void lsi_transform_constraints(const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& G,
                               const Eigen::Vector<Scalar, Eigen::Dynamic>& h,
                               lsi_workspace<Scalar, MaxN>& ws,
                               std::int32_t n,
                               std::int32_t m_ineq)
{
    if(ws.G_perm.rows() != m_ineq || ws.G_perm.cols() != n)
        ws.G_perm.resize(m_ineq, n);
    ws.G_perm.noalias() = G * ws.qr.colsPermutation();
    if(ws.G_tT.rows() != n || ws.G_tT.cols() != m_ineq)
        ws.G_tT.resize(n, m_ineq);
    ws.G_tT = ws.R.transpose().template triangularView<Eigen::Lower>().solve(ws.G_perm.transpose());
    if(ws.G_t.rows() != m_ineq || ws.G_t.cols() != n)
        ws.G_t.resize(m_ineq, n);
    ws.G_t = ws.G_tT.transpose();
    if(ws.h_t.size() != m_ineq) ws.h_t.resize(m_ineq);
    ws.h_t.noalias() = h - ws.G_t * ws.y1;
}

// The band is relative to ||h_t||_inf (floored at 1): h_t carries the scale of h and of the QR back-transform, so an
// absolute band rejects the origin on problems whose natural units exceed 1.
template <typename Scalar, int MaxN>
bool lsi_origin_feasible(const lsi_workspace<Scalar, MaxN>& ws, std::int32_t n, std::int32_t m_ineq)
{
    const Scalar feas_eps = std::numeric_limits<Scalar>::epsilon() * Scalar(n) * Scalar(10) * std::max(Scalar(1), ws.h_t.cwiseAbs().maxCoeff());
    for(std::int32_t i = 0; i < m_ineq; ++i)
    {
        if(ws.h_t[i] > feas_eps)
            return false;
    }
    return true;
}

// The change of variables leaves the constraint rows in place, so the LDP multipliers are the LSI multipliers
// (Lawson and Hanson 1974, eq. 23.18); they are forwarded even when the LDP fails and x' = 0 is taken instead.
template <typename Scalar, int MaxN>
std::int32_t lsi_solve_ldp(lsi_workspace<Scalar, MaxN>& ws,
                           Eigen::Vector<Scalar, Eigen::Dynamic>& lambda_ineq,
                           Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& nnls_A,
                           Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_b,
                           Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_x_vec,
                           Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_w,
                           nnls_workspace<Scalar>& nnls_ws,
                           std::int32_t n,
                           std::int32_t m_ineq)
{
    if(ws.x_prime.size() != n) ws.x_prime.resize(n);
    ws.x_prime.setZero();
    if(ws.ldp_lambda.size() != m_ineq) ws.ldp_lambda.resize(m_ineq);
    const std::int32_t ldp_mode =
        ldp<Scalar, Eigen::Dynamic, Eigen::Dynamic>(ws.G_t, ws.h_t, ws.x_prime, ws.ldp_lambda, nnls_A, nnls_b, nnls_x_vec, nnls_w, nnls_ws, m_ineq, n);
    lambda_ineq = ws.ldp_lambda;
    if(ldp_mode == 1)
        return 1;
    if(!lsi_origin_feasible(ws, n, m_ineq))
        return 4;
    ws.x_prime.setZero();
    return 1;
}

template <typename Scalar, int N, int MaxN, typename Derived>
void lsi_back_transform(lsi_workspace<Scalar, MaxN>& ws, const Eigen::MatrixBase<Derived>& rhs, Eigen::Vector<Scalar, N>& x, std::int32_t n)
{
    if(ws.y.size() != n) ws.y.resize(n);
    ws.y = ws.R.template triangularView<Eigen::Upper>().solve(rhs);
    x.noalias() = ws.qr.colsPermutation() * ws.y;
}

// E is (n x n), f (n), G (m_ineq x n), h (m_ineq); x receives the solution and lambda_ineq the multipliers (>= 0,
// complementary with G x >= h). The caller sizes ws with resize() and the NNLS scratch as ldp() documents.
// Returns 1 on success, 4 when the inequalities are incompatible and 6 when E is rank deficient.
template <typename Scalar, int N, int MaxN>
std::int32_t lsi(Eigen::Matrix<Scalar, N, N>& E,
                 Eigen::Vector<Scalar, N>& f,
                 const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& G,
                 const Eigen::Vector<Scalar, Eigen::Dynamic>& h,
                 Eigen::Vector<Scalar, N>& x,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& lambda_ineq,
                 lsi_workspace<Scalar, MaxN>& ws,
                 Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& nnls_A,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_b,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_x_vec,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_w,
                 nnls_workspace<Scalar>& nnls_ws,
                 std::int32_t n,
                 std::int32_t m_ineq)
{
    if(!lsi_factor(E, f, ws, n))
        return 6;
    if(m_ineq <= 0)
    {
        lsi_back_transform(ws, ws.y1, x, n);
        if(lambda_ineq.size() != 0) lambda_ineq.setZero();
        return 1;
    }
    if(lambda_ineq.size() != m_ineq) lambda_ineq.resize(m_ineq);
    lambda_ineq.setZero();
    lsi_transform_constraints(G, h, ws, n, m_ineq);
    if(lsi_solve_ldp(ws, lambda_ineq, nnls_A, nnls_b, nnls_x_vec, nnls_w, nnls_ws, n, m_ineq) != 1)
        return 4;
    if(ws.rhs.size() != n) ws.rhs.resize(n);
    ws.rhs.noalias() = ws.x_prime + ws.y1;
    lsi_back_transform(ws, ws.rhs, x, n);
    return 1;
}

}

#endif
