#ifndef HPP_GUARD_ARGMIN_DETAIL_NNLS_H
#define HPP_GUARD_ARGMIN_DETAIL_NNLS_H

// Lawson-Hanson non-negative least squares, min ||A x - b||^2 s.t. x >= 0: the largest positive dual in the zero set Z
// enters the positive set P, the least-squares problem over P is solved by back substitution on the maintained
// factor, and an interpolation toward the positive orthant returns components that turn non-positive to Z.
// Lawson, C.L. & Hanson, R.J. (1974). Solving Least Squares Problems. Prentice-Hall. Chapter 23, Section 23.3.

#include "argmin/detail/nnls_workspace.h"
#include "argmin/detail/nnls_factorization.h"
#include "argmin/types.h"

#include <Eigen/Core>

#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

inline constexpr std::int32_t nnls_max_iter_factor = 3;

// A column in P has a zero tail below the pivots and x solves R x_P = (Q^T b)_P, so the dual over Z needs only the
// rows below the pivots. Returns -1 when no dual exceeds kkt_tol.
template <typename Scalar, int N>
std::int32_t nnls_entering_index(nnls_workspace<Scalar>& ws, Eigen::Vector<Scalar, N>& w, std::int32_t m, std::int32_t n, std::int32_t nsetp, Scalar kkt_tol)
{
    auto A_factored = ws.A_buf.topLeftCorner(m, n);
    auto b_factored = ws.b_buf.head(m);
    auto in_P = ws.in_P_buf.head(n);
    Scalar wmax = Scalar(0);
    std::int32_t t = -1;
    for(std::int32_t j = 0; j < n; ++j)
    {
        if(in_P[j])
        {
            w[j] = Scalar(0);
            continue;
        }
        const Scalar wj = A_factored.col(j).segment(nsetp, m - nsetp).dot(b_factored.segment(nsetp, m - nsetp));
        w[j] = wj;
        if(wj > wmax)
        {
            wmax = wj;
            t = j;
        }
    }
    return (t < 0 || wmax <= kkt_tol) ? -1 : t;
}

// alpha becomes the shortest step from x toward z at which a P component reaches zero; returns that component's
// position in indx, or -1 when none blocks.
template <typename Scalar, int N>
std::int32_t nnls_blocking_position(nnls_workspace<Scalar>& ws, Eigen::Vector<Scalar, N>& x, std::int32_t n, std::int32_t nsetp, Scalar nnls_scale, Scalar& alpha)
{
    constexpr Scalar eps = std::numeric_limits<Scalar>::epsilon();
    auto z = ws.z_buf.head(n);
    auto indx = ws.indx_buf.head(n);
    alpha = std::numeric_limits<Scalar>::max();
    std::int32_t q = -1;
    for(std::int32_t k = 0; k < nsetp; ++k)
    {
        const std::int32_t j = indx[k];
        if(z[j] <= Scalar(0))
        {
            const Scalar denom = x[j] - z[j];
            if(denom > eps * nnls_scale)
            {
                const Scalar ratio = x[j] / denom;
                if(ratio < alpha)
                {
                    alpha = ratio;
                    q = k;
                }
            }
        }
    }
    return q;
}

// Drops run from the last P position down, so each Givens sweep is independent of the drops after it.
template <typename Scalar, int N>
std::int32_t nnls_interpolate(nnls_workspace<Scalar>& ws, Eigen::Vector<Scalar, N>& x, std::int32_t m, std::int32_t n, std::int32_t nsetp, Scalar nnls_scale, Scalar alpha)
{
    constexpr Scalar eps = std::numeric_limits<Scalar>::epsilon();
    auto z = ws.z_buf.head(n);
    for(std::int32_t j = 0; j < n; ++j)
        x[j] += alpha * (z[j] - x[j]);
    for(std::int32_t drop_pos = nsetp - 1; drop_pos >= 0; --drop_pos)
    {
        const std::int32_t j_drop = ws.indx_buf[drop_pos];
        if(x[j_drop] > eps * Scalar(10) * nnls_scale)
            continue;
        x[j_drop] = Scalar(0);
        nnls_remove_column(ws, m, n, nsetp, drop_pos);
        nsetp -= 1;
    }
    return nsetp;
}

template <typename Scalar, int N>
std::int32_t nnls_feasibility_loop(nnls_workspace<Scalar>& ws, Eigen::Vector<Scalar, N>& x, std::int32_t m, std::int32_t n, std::int32_t nsetp, Scalar nnls_scale)
{
    auto z = ws.z_buf.head(n);
    auto indx = ws.indx_buf.head(n);
    std::int32_t inner_iter = 0;
    while(inner_iter++ < 3 * n)
    {
        nnls_back_substitute(ws, m, n, nsetp);
        Scalar alpha;
        if(nnls_blocking_position(ws, x, n, nsetp, nnls_scale, alpha) < 0)
        {
            for(std::int32_t k = 0; k < nsetp; ++k)
                x[indx[k]] = z[indx[k]];
            for(std::int32_t k = nsetp; k < n; ++k)
                x[indx[k]] = Scalar(0);
            return nsetp;
        }
        nsetp = nnls_interpolate(ws, x, m, n, nsetp, nnls_scale, alpha);
        if(nsetp == 0)
            return nsetp;
    }
    return nsetp;
}

// Q is orthogonal, so the residual norm is that of the rows below the pivots; the dual there is zero on P.
template <typename Scalar, int N>
void nnls_finish(nnls_workspace<Scalar>& ws, Eigen::Vector<Scalar, N>& w, nnls_result<Scalar>& result, std::int32_t m, std::int32_t n, std::int32_t nsetp)
{
    auto A_factored = ws.A_buf.topLeftCorner(m, n);
    auto b_factored = ws.b_buf.head(m);
    result.residual_norm = b_factored.segment(nsetp, m - nsetp).norm();
    for(std::int32_t j = 0; j < n; ++j)
        w[j] = A_factored.col(j).segment(nsetp, m - nsetp).dot(b_factored.segment(nsetp, m - nsetp));
}

template <typename Scalar, int N>
std::int32_t nnls_iterate(nnls_workspace<Scalar>& ws, Eigen::Vector<Scalar, N>& x, Eigen::Vector<Scalar, N>& w, std::int32_t m, std::int32_t n, std::int32_t max_iter, Scalar nnls_scale, std::int32_t& nsetp)
{
    constexpr Scalar eps = std::numeric_limits<Scalar>::epsilon();
    const Scalar kkt_tol = Scalar(std::max(m, n)) * eps * nnls_scale;
    std::int32_t iter = 0;
    for(; iter < max_iter; ++iter)
    {
        const std::int32_t t = nnls_entering_index(ws, w, m, n, nsetp, kkt_tol);
        if(t < 0)
            break;
        nnls_add_column(ws, m, n, nsetp, t);
        nsetp = nnls_feasibility_loop(ws, x, m, n, nsetp + 1, nnls_scale);
    }
    return iter;
}

// A and b are (m x n) and (m); the caller must not rely on their contents afterwards. x receives the solution and w
// the dual (w_j <= 0 on Z at convergence). The default limit of 3n iterations follows Lawson-Hanson, NLopt and SciPy.
// The dual and x inherit the column scale of A, so the KKT, ratio and drop thresholds scale with ||A||_inf, floored at 1
// so unit-scaled problems keep an absolute band (the scipy.optimize.nnls convention).
template <typename Scalar, int M, int N>
nnls_result<Scalar>
nnls(Eigen::Matrix<Scalar, M, N>& A, Eigen::Vector<Scalar, M>& b, Eigen::Vector<Scalar, N>& x, Eigen::Vector<Scalar, N>& w, nnls_workspace<Scalar>& ws, std::int32_t m, std::int32_t n, std::int32_t max_iter_override = -1)
{
    nnls_result<Scalar> result;
    if(m <= 0 || n <= 0)
    {
        result.mode = 2;
        return result;
    }
    const std::int32_t max_iter = (max_iter_override >= 0) ? max_iter_override : nnls_max_iter_factor * n;
    const Scalar A_inf = A.cwiseAbs().rowwise().sum().maxCoeff();
    const Scalar nnls_scale = std::max(A_inf, Scalar(1));
    nnls_factor_start(A, b, ws, m, n);
    x.setZero();
    w.setZero();
    std::int32_t nsetp = 0;
    result.iterations = nnls_iterate(ws, x, w, m, n, max_iter, nnls_scale, nsetp);
    if(result.iterations >= max_iter)
        result.mode = 3;
    nnls_finish(ws, w, result, m, n, nsetp);
    return result;
}

}

#endif
