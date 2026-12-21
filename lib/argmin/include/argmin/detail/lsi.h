#ifndef HPP_GUARD_ARGMIN_DETAIL_LSI_H
#define HPP_GUARD_ARGMIN_DETAIL_LSI_H

// Inequality-constrained least squares, min ||E x - f||^2 s.t. G x >= h with E upper triangular, reduced to a least
// distance problem: with x' = E x - f the problem becomes min ||x'||^2 s.t. G E^-1 x' >= h - G E^-1 f.
// Lawson, C.L. & Hanson, R.J. (1974). Solving Least Squares Problems. Prentice-Hall. Chapter 23, Section 23.5.

#include "argmin/detail/ldp.h"
#include "argmin/detail/lsi_workspace.h"
#include "argmin/types.h"

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// The rank rule of Eigen's ColPivHouseholderQR at the threshold eps n, read off the diagonal of the triangular E: a
// pivot counts when its magnitude exceeds eps n times the largest one. A NaN pivot counts as deficient.
template <typename Scalar, int N>
bool lsi_rank_deficient(const Eigen::Matrix<Scalar, N, N>& E, std::int32_t n)
{
    using std::abs;
    Scalar max_pivot = Scalar(0);
    for(std::int32_t i = 0; i < n; ++i)
        max_pivot = std::max(max_pivot, abs(E(i, i)));
    const Scalar cutoff = std::numeric_limits<Scalar>::epsilon() * Scalar(n) * max_pivot;
    for(std::int32_t i = 0; i < n; ++i)
    {
        if(!(abs(E(i, i)) > cutoff))
            return true;
    }
    return false;
}

// G_t = G E^-1, computed as the solve E^T G_t^T = G^T, and h_t = h - G_t f.
template <typename Scalar, int N>
void lsi_transform_constraints(const Eigen::Matrix<Scalar, N, N>& E,
                               const Eigen::Vector<Scalar, N>& f,
                               const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& G,
                               const Eigen::Vector<Scalar, Eigen::Dynamic>& h,
                               lsi_workspace<Scalar>& ws,
                               std::int32_t n,
                               std::int32_t m_ineq)
{
    if(ws.G_tT.rows() != n || ws.G_tT.cols() != m_ineq)
        ws.G_tT.resize(n, m_ineq);
    ws.G_tT = E.transpose().template triangularView<Eigen::Lower>().solve(G.transpose());
    if(ws.G_t.rows() != m_ineq || ws.G_t.cols() != n)
        ws.G_t.resize(m_ineq, n);
    ws.G_t = ws.G_tT.transpose();
    if(ws.h_t.size() != m_ineq) ws.h_t.resize(m_ineq);
    ws.h_t.noalias() = h - ws.G_t * f;
}

// The band is relative to ||h_t||_inf (floored at 1): h_t carries the scale of h and of G E^-1 f, so an absolute band
// rejects the origin on problems whose natural units exceed 1.
template <typename Scalar>
bool lsi_origin_feasible(const lsi_workspace<Scalar>& ws, std::int32_t n, std::int32_t m_ineq)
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
template <typename Scalar>
std::int32_t lsi_solve_ldp(lsi_workspace<Scalar>& ws,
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

// E is (n x n) upper triangular (its strict lower triangle is not read), f (n), G (m_ineq x n), h (m_ineq); x receives
// the solution and lambda_ineq the multipliers (>= 0, complementary with G x >= h). The caller sizes ws with resize()
// and the NNLS scratch as ldp() documents. Returns 1 on success, 4 when the inequalities are incompatible and 6 when E
// is rank deficient.
template <typename Scalar, int N>
std::int32_t lsi(const Eigen::Matrix<Scalar, N, N>& E,
                 const Eigen::Vector<Scalar, N>& f,
                 const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& G,
                 const Eigen::Vector<Scalar, Eigen::Dynamic>& h,
                 Eigen::Vector<Scalar, N>& x,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& lambda_ineq,
                 lsi_workspace<Scalar>& ws,
                 Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& nnls_A,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_b,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_x_vec,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_w,
                 nnls_workspace<Scalar>& nnls_ws,
                 std::int32_t n,
                 std::int32_t m_ineq)
{
    if(lsi_rank_deficient(E, n))
        return 6;
    if(m_ineq <= 0)
    {
        x = E.template triangularView<Eigen::Upper>().solve(f);
        if(lambda_ineq.size() != 0) lambda_ineq.setZero();
        return 1;
    }
    if(lambda_ineq.size() != m_ineq) lambda_ineq.resize(m_ineq);
    lambda_ineq.setZero();
    lsi_transform_constraints(E, f, G, h, ws, n, m_ineq);
    if(lsi_solve_ldp(ws, lambda_ineq, nnls_A, nnls_b, nnls_x_vec, nnls_w, nnls_ws, n, m_ineq) != 1)
        return 4;
    x = ws.x_prime + f;
    E.template triangularView<Eigen::Upper>().solveInPlace(x);
    return 1;
}

}

#endif
