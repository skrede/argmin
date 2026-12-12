#ifndef HPP_GUARD_ARGMIN_DETAIL_LDP_H
#define HPP_GUARD_ARGMIN_DETAIL_LDP_H

// Least distance programming, min ||x||^2 s.t. G x >= h, solved through its dual NNLS min ||E u - f|| s.t. u >= 0 with
// E = [G^T; h^T] and f = [0, ..., 0, 1]; x is recovered from the dual residual.
// Lawson, C.L. & Hanson, R.J. (1974). Solving Least Squares Problems. Prentice-Hall. Chapter 23, Section 23.4.

#include "argmin/detail/nnls.h"
#include "argmin/types.h"

#include <Eigen/Core>

#include <limits>
#include <cstdint>

namespace argmin::detail
{

template <typename Scalar, int M, int N>
void ldp_dual_system(const Eigen::Matrix<Scalar, M, N>& G,
                     const Eigen::Vector<Scalar, M>& h,
                     Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& nnls_A,
                     Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_b,
                     Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_x_vec,
                     Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_w,
                     std::int32_t m,
                     std::int32_t n)
{
    nnls_A.resize(n + 1, m);
    nnls_b.resize(n + 1);
    nnls_x_vec.resize(m);
    nnls_w.resize(m);
    for(std::int32_t i = 0; i < n; ++i)
        for(std::int32_t j = 0; j < m; ++j)
            nnls_A(i, j) = G(j, i);
    for(std::int32_t j = 0; j < m; ++j)
        nnls_A(n, j) = h[j];
    nnls_b.setZero();
    nnls_b[n] = Scalar(1);
    nnls_x_vec.setZero();
    nnls_w.setZero();
}

// G is (m x n) and h (m); x receives the solution and lambda the multipliers (>= 0, complementary with G x >= h),
// which the LSI, LSEI and Kraft QP chains use directly. The dual NNLS scratch is resized to E = [G^T; h^T] ((n + 1) x m).
// Returns 1 on success and 4 when the constraints are incompatible.
template <typename Scalar, int M, int N>
std::int32_t ldp(const Eigen::Matrix<Scalar, M, N>& G,
                 const Eigen::Vector<Scalar, M>& h,
                 Eigen::Vector<Scalar, N>& x,
                 Eigen::Vector<Scalar, M>& lambda,
                 Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& nnls_A,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_b,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_x_vec,
                 Eigen::Vector<Scalar, Eigen::Dynamic>& nnls_w,
                 nnls_workspace<Scalar>& nnls_ws,
                 std::int32_t m,
                 std::int32_t n)
{
    if(m <= 0)
    {
        x.setZero();
        if(lambda.size() != 0) lambda.setZero();
        return 1;
    }
    if(lambda.size() != m) lambda.resize(m);
    lambda.setZero();
    ldp_dual_system(G, h, nnls_A, nnls_b, nnls_x_vec, nnls_w, m, n);
    auto result = nnls<Scalar, Eigen::Dynamic, Eigen::Dynamic>(nnls_A, nnls_b, nnls_x_vec, nnls_w, nnls_ws, n + 1, m);
    if(result.mode != 1)
        return 4;
    // r = E u - f with f = [0, ..., 0, 1]; x = (G^T u) / fac and lambda = u / fac with fac = 1 - h^T u = -r[n]
    // (Lawson and Hanson 1974, eq. 23.18).
    if(nnls_ws.r_buf.size() < n + 1) nnls_ws.r_buf.resize(n + 1);
    auto r = nnls_ws.r_buf.head(n + 1);
    for(std::int32_t i = 0; i < n; ++i)
    {
        Scalar s = Scalar(0);
        for(std::int32_t j = 0; j < m; ++j)
            s += G(j, i) * nnls_x_vec[j];
        r[i] = s;
    }
    {
        Scalar s = Scalar(0);
        for(std::int32_t j = 0; j < m; ++j)
            s += h[j] * nnls_x_vec[j];
        r[n] = s - Scalar(1);
    }
    const Scalar fac = -r[n];
    // Farkas: the half-spaces are disjoint when some u >= 0 has G^T u = 0 and h^T u = 1. ||G^T u|| is measured against
    // ||G||_inf ||u||, which stays O(||u||) on a feasible solution of large norm, where an absolute test fired. Only the
    // leading m x n block of G is read: callers may pass worst-case-sized scratch with stale trailing rows.
    constexpr Scalar eps = std::numeric_limits<Scalar>::epsilon();
    const Scalar u_norm = nnls_x_vec.head(m).norm();
    const Scalar G_scale = G.topLeftCorner(m, n).cwiseAbs().maxCoeff();
    Scalar primal_resid_sq = Scalar(0);
    for(std::int32_t i = 0; i < n; ++i)
        primal_resid_sq += r[i] * r[i];
    const Scalar farkas_ref = G_scale * u_norm;
    const bool farkas_incompatible = (u_norm > Scalar(0)) && (primal_resid_sq <= eps * farkas_ref * farkas_ref);
    if(farkas_incompatible || fac <= Scalar(0))
        return 4;
    for(std::int32_t i = 0; i < n; ++i)
        x[i] = r[i] / fac;
    for(std::int32_t j = 0; j < m; ++j)
        lambda[j] = nnls_x_vec[j] / fac;
    return 1;
}

}

#endif
