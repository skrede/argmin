#ifndef HPP_GUARD_ARGMIN_DETAIL_LSEI_H
#define HPP_GUARD_ARGMIN_DETAIL_LSEI_H

// Equality and inequality constrained least squares, min ||E x - f||^2 s.t. C x = d, G x >= h: a Householder QR of C^T
// eliminates the equalities, a second QR compresses the reduced objective, and lsi solves the inequality-only rest.
// Kraft, D. (1988). A Software Package for Sequential Quadratic Programming. DFVLR-FB 88-28, Section 3.2.
// Lawson, C.L. & Hanson, R.J. (1974). Solving Least Squares Problems. Prentice-Hall. Chapter 23, Section 23.6.

#include "argmin/detail/lsi.h"
#include "argmin/detail/lsei_workspace.h"
#include "argmin/detail/lsei_elimination.h"
#include "argmin/detail/householder_apply.h"
#include "argmin/types.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

template <typename Scalar, int MaxN>
std::int32_t lsei_solve_reduced_lsi(lsei_workspace<Scalar, MaxN>& ws,
                                    Eigen::Vector<Scalar, Eigen::Dynamic>& lambda_ineq,
                                    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& nnls_A,
                                    Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_b,
                                    Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_x_vec,
                                    Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_w,
                                    nnls_workspace<Scalar>& nnls_ws,
                                    std::int32_t n2,
                                    std::int32_t m_ineq)
{
    if(ws.f_small_vec.size() != n2) ws.f_small_vec.resize(n2);
    ws.f_small_vec = ws.Qt_f.head(n2);
    if(ws.G_small.rows() != m_ineq || ws.G_small.cols() != n2)
        ws.G_small.resize(m_ineq, n2);
    ws.G_small = ws.G_tilde.bottomRows(n2).transpose();
    ws.y2_dyn.setZero();
    if(lambda_ineq.size() != m_ineq) lambda_ineq.resize(m_ineq);
    return lsi<Scalar, Eigen::Dynamic>(ws.R_e, ws.f_small_vec, ws.G_small, ws.h_red, ws.y2_dyn, lambda_ineq, ws.lsi_ws, nnls_A, nnls_b, nnls_x_vec, nnls_w, nnls_ws, n2, m_ineq);
}

template <typename Scalar, int MaxN>
std::int32_t lsei_solve_reduced(lsei_workspace<Scalar, MaxN>& ws,
                                Eigen::Vector<Scalar, Eigen::Dynamic>& lambda_ineq,
                                Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& nnls_A,
                                Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_b,
                                Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_x_vec,
                                Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_w,
                                nnls_workspace<Scalar>& nnls_ws,
                                std::int32_t n,
                                std::int32_t n2,
                                std::int32_t m_ineq)
{
    lsei_reduced_qr(ws, n, n2);
    if(m_ineq > 0)
        return lsei_solve_reduced_lsi(ws, lambda_ineq, nnls_A, nnls_b, nnls_x_vec, nnls_w, nnls_ws, n2, m_ineq);
    if(lsei_rank_deficient(ws.R_e, n2, n))
        return 6;
    ws.y2_dyn = ws.R_e.template triangularView<Eigen::Upper>().solve(ws.Qt_f.head(n2));
    return 1;
}

template <typename Scalar, int N, int MaxN>
void lsei_back_transform(lsei_workspace<Scalar, MaxN>& ws, Eigen::Vector<Scalar, N>& x, std::int32_t n, std::int32_t m_eq, std::int32_t n2)
{
    if(ws.y.size() != n) ws.y.resize(n);
    ws.y.head(m_eq) = ws.y1;
    if(n2 > 0)
        ws.y.tail(n2) = ws.y2_dyn;
    apply_householder_q_on_the_left(ws.qr_c, m_eq, false, ws.y, ws.hseq_qc);
    x = ws.y;
}

// When C x = d determines x, the LSI branch, the only place G x >= h is enforced, is skipped; a violation is reported as
// incompatible so the outer solver enters the infeasible-QP recovery (Kraft 1988, Section 3.4). The sqrt(eps) band is
// relative to ||h||_inf (floored at 1), since a determined x carries the scale of the equality solve.
template <typename Scalar, int N>
bool lsei_determined_feasible(const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& G, const Eigen::Vector<Scalar, Eigen::Dynamic>& h, const Eigen::Vector<Scalar, N>& x)
{
    using std::sqrt;
    constexpr Scalar eps = std::numeric_limits<Scalar>::epsilon();
    const Scalar feas_tol = sqrt(eps) * std::max(Scalar(1), h.cwiseAbs().maxCoeff());
    if((G.lazyProduct(x) - h).minCoeff() < -feas_tol)
        return false;
    return true;
}

// E^T (E x - f) = C^T lambda_eq + G^T lambda_ineq and (C Q_c)^T = [R_c; 0] give
// R_c lambda_eq = (Q_c^T (E^T (E x - f) - G^T lambda_ineq))[0..m_eq].
// Nocedal, J. & Wright, S.J. (2006). Numerical Optimization, 2nd ed. Section 16.5, eq. 16.50.
template <typename Scalar, int N, int MaxN>
void lsei_multipliers(const Eigen::Matrix<Scalar, N, N>& E,
                      const Eigen::Vector<Scalar, N>& f,
                      const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& G,
                      const Eigen::Vector<Scalar, N>& x,
                      Eigen::Vector<Scalar, Eigen::Dynamic>& lambda_eq,
                      const Eigen::Vector<Scalar, Eigen::Dynamic>& lambda_ineq,
                      lsei_workspace<Scalar, MaxN>& ws,
                      std::int32_t n,
                      std::int32_t m_eq,
                      std::int32_t m_ineq)
{
    if(ws.lambda_eq_resid.size() != n) ws.lambda_eq_resid.resize(n);
    if(ws.lambda_eq_qgrad.size() != n) ws.lambda_eq_qgrad.resize(n);
    ws.lambda_eq_resid.noalias() = E * x;
    ws.lambda_eq_resid -= f;
    ws.lambda_eq_qgrad.noalias() = E.transpose() * ws.lambda_eq_resid;
    if(m_ineq > 0)
        ws.lambda_eq_qgrad.noalias() -= G.transpose() * lambda_ineq;
    ws.lambda_eq_resid = ws.lambda_eq_qgrad;
    apply_householder_q_on_the_left(ws.qr_c, m_eq, true, ws.lambda_eq_resid, ws.hseq_qc);
    lambda_eq = ws.R_c_upper.template triangularView<Eigen::Upper>().solve(ws.lambda_eq_resid.head(m_eq));
}

// C is (m_eq x n), d (m_eq), E (n x n, upper triangular when m_eq is 0, since lsi reads only that triangle), f (n), G
// (m_ineq x n), h (m_ineq); x receives the solution, lambda_eq the sign-free equality multipliers and lambda_ineq the
// inequality multipliers (>= 0, complementary with G x >= h). The caller sizes ws with resize() and the NNLS scratch as
// ldp() documents. Returns 1 on success, 2 when C has more rows than variables, 4 when the inequalities are
// incompatible and 6 when C (or, without inequalities, the reduced E) is rank deficient: the MODE codes of LSEI in
// Kraft's SLSQP (ACM TOMS Algorithm 733, 1994), 2 being "wrong dimensions".
template <typename Scalar, int N, int MaxN>
std::int32_t lsei(const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& C,
                  const Eigen::Vector<Scalar, Eigen::Dynamic>& d,
                  Eigen::Matrix<Scalar, N, N>& E,
                  Eigen::Vector<Scalar, N>& f,
                  const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& G,
                  const Eigen::Vector<Scalar, Eigen::Dynamic>& h,
                  Eigen::Vector<Scalar, N>& x,
                  Eigen::Vector<Scalar, Eigen::Dynamic>& lambda_eq,
                  Eigen::Vector<Scalar, Eigen::Dynamic>& lambda_ineq,
                  lsei_workspace<Scalar, MaxN>& ws,
                  Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& nnls_A,
                  Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_b,
                  Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_x_vec,
                  Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_w,
                  nnls_workspace<Scalar>& nnls_ws,
                  std::int32_t n,
                  std::int32_t m_eq,
                  std::int32_t m_ineq)
{
    if(m_eq <= 0)
    {
        if(lambda_eq.size() != 0) lambda_eq.setZero();
        return lsi<Scalar, N>(E, f, G, h, x, lambda_ineq, ws.lsi_ws, nnls_A, nnls_b, nnls_x_vec, nnls_w, nnls_ws, n, m_ineq);
    }
    if(m_eq > n)
        return 2;
    if(lambda_eq.size() != m_eq) lambda_eq.resize(m_eq);
    lambda_eq.setZero();
    if(lambda_ineq.size() != m_ineq) lambda_ineq.resize(m_ineq);
    lambda_ineq.setZero();
    lsei_constraint_qr(C, ws, n, m_eq);
    if(lsei_rank_deficient(ws.R_c_upper, m_eq, n))
        return 6;
    lsei_reduce(d, E, f, G, h, ws, n, m_eq, m_ineq);
    const std::int32_t n2 = n - m_eq;
    const std::int32_t reduced_mode = n2 > 0 ? lsei_solve_reduced(ws, lambda_ineq, nnls_A, nnls_b, nnls_x_vec, nnls_w, nnls_ws, n, n2, m_ineq) : 1;
    if(reduced_mode != 1)
        return reduced_mode;
    lsei_back_transform(ws, x, n, m_eq, n2);
    if(n2 == 0 && m_ineq > 0 && !lsei_determined_feasible(G, h, x))
        return 4;
    lsei_multipliers(E, f, G, x, lambda_eq, lambda_ineq, ws, n, m_eq, m_ineq);
    return 1;
}

}

#endif
