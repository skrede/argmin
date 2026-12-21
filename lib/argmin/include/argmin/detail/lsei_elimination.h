#ifndef HPP_GUARD_ARGMIN_DETAIL_LSEI_ELIMINATION_H
#define HPP_GUARD_ARGMIN_DETAIL_LSEI_ELIMINATION_H

#include "argmin/detail/lsei_workspace.h"
#include "argmin/detail/householder_apply.h"
#include "argmin/detail/blocked_householder.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// Q_c stays implicit in the reflectors of the factorization. From 48 equality rows the QR runs by blocks, with T in
// R_c_upper and V^H A, T V^H A in the halves of E_tilde, which are written only afterwards; for m_eq <= n neither
// product exceeds n^2 / 2 coefficients.
template <typename Scalar, int N, int MaxN>
void lsei_constraint_qr(const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& C, lsei_workspace<Scalar, MaxN>& ws, std::int32_t n, std::int32_t m_eq)
{
    using storage_type = Eigen::Map<Eigen::Vector<Scalar, Eigen::Dynamic>>;
    if(ws.R_c_upper.rows() != m_eq || ws.R_c_upper.cols() != m_eq)
        ws.R_c_upper.resize(m_eq, m_eq);
    if(ws.E_tilde.rows() != n || ws.E_tilde.cols() != n) ws.E_tilde.resize(n, n);
    const Eigen::Index half = ws.E_tilde.size() / 2;
    storage_type factor(ws.R_c_upper.data(), ws.R_c_upper.size());
    storage_type product(ws.E_tilde.data(), half);
    storage_type update(ws.E_tilde.data() + half, ws.E_tilde.size() - half);
    block_reflector_workspace<storage_type> reflectors{factor, product, update};
    ws.qr_c.compute(C.transpose(), reflectors);
    ws.R_c_upper = ws.qr_c.matrixQR().topLeftCorner(m_eq, m_eq).template triangularView<Eigen::Upper>();
}

// The band is relative to the largest diagonal magnitude: a uniform column scaling multiplies every diagonal alike,
// so an absolute band flags a well-conditioned block that is not unit-scaled.
template <typename Scalar>
bool lsei_rank_deficient(const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& R, std::int32_t k, std::int32_t n)
{
    constexpr Scalar eps = std::numeric_limits<Scalar>::epsilon();
    Scalar max_abs_diag = Scalar(0);
    for(std::int32_t i = 0; i < k; ++i)
        max_abs_diag = std::max(max_abs_diag, std::abs(R(i, i)));
    const Scalar rank_tol = eps * Scalar(n) * Scalar(10) * std::max(Scalar(1), max_abs_diag);
    for(std::int32_t i = 0; i < k; ++i)
    {
        if(std::abs(R(i, i)) <= rank_tol)
            return true;
    }
    return false;
}

// With x = Q_c y the equalities become R_c^T y1 = d on the leading m_eq entries. E_tilde and G_tilde hold (E Q_c)^T
// and (G Q_c)^T, Q_c^T applied to E^T and G^T: their leading m_eq rows act on the fixed y1, the trailing rows on the
// free y2. A determined x (m_eq == n) needs y1 alone.
template <typename Scalar, int N, int MaxN>
void lsei_reduce(const Eigen::Vector<Scalar, Eigen::Dynamic>& d,
                 const Eigen::Matrix<Scalar, N, N>& E,
                 const Eigen::Vector<Scalar, N>& f,
                 const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& G,
                 const Eigen::Vector<Scalar, Eigen::Dynamic>& h,
                 lsei_workspace<Scalar, MaxN>& ws,
                 std::int32_t n,
                 std::int32_t m_eq,
                 std::int32_t m_ineq)
{
    if(ws.y1.size() != m_eq) ws.y1.resize(m_eq);
    ws.y1 = ws.R_c_upper.transpose().template triangularView<Eigen::Lower>().solve(d);
    if(m_eq == n)
        return;
    ws.E_tilde = E.transpose();
    apply_householder_adjoint_on_the_left(ws.qr_c, ws.E_tilde, ws.hseq_qc);
    if(ws.f_red.size() != n) ws.f_red.resize(n);
    ws.f_red.noalias() = f - ws.E_tilde.topRows(m_eq).transpose() * ws.y1;
    if(m_ineq <= 0)
        return;
    if(ws.G_tilde.rows() != n || ws.G_tilde.cols() != m_ineq)
        ws.G_tilde.resize(n, m_ineq);
    ws.G_tilde = G.transpose();
    if(ws.hseq_g.size() != m_ineq) ws.hseq_g.resize(m_ineq);
    apply_householder_adjoint_on_the_left(ws.qr_c, ws.G_tilde, ws.hseq_g);
    if(ws.h_red.size() != m_ineq) ws.h_red.resize(m_ineq);
    ws.h_red.noalias() = h - ws.G_tilde.topRows(m_eq).transpose() * ws.y1;
}

// E2 = Q_e [R_e; 0] compresses the reduced objective to a square n2 x n2 system.
template <typename Scalar, int MaxN>
void lsei_reduced_qr(lsei_workspace<Scalar, MaxN>& ws, std::int32_t n, std::int32_t n2)
{
    ws.qr_e.compute(ws.E_tilde.bottomRows(n2).transpose());
    if(ws.R_e.rows() != n2 || ws.R_e.cols() != n2) ws.R_e.resize(n2, n2);
    ws.R_e = ws.qr_e.matrixQR().topLeftCorner(n2, n2).template triangularView<Eigen::Upper>();
    if(ws.Qt_f.size() != n) ws.Qt_f.resize(n);
    ws.Qt_f = ws.f_red;
    if(ws.hseq_qtf.size() != n) ws.hseq_qtf.resize(n);
    apply_householder_q_on_the_left(ws.qr_e, n2, true, ws.Qt_f, ws.hseq_qtf);
    if(ws.y2_dyn.size() != n2) ws.y2_dyn.resize(n2);
}

}

#endif
