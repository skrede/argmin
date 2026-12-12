#ifndef HPP_GUARD_ARGMIN_DETAIL_NNLS_FACTORIZATION_H
#define HPP_GUARD_ARGMIN_DETAIL_NNLS_FACTORIZATION_H

// The NNLS factorization Q^T A = [R_P; 0], its columns permuted by indx so the positive set P leads, kept current as
// columns enter and leave P (Golub & Van Loan, Matrix Computations 4e, Algorithm 12.5.4 and Algorithm 5.1.3).

#include "argmin/detail/nnls_workspace.h"
#include "argmin/detail/givens_qr_update.h"

#include <Eigen/Core>

#include <cstdint>
#include <utility>

namespace argmin::detail
{

template <typename Scalar, int M, int N>
void nnls_factor_start(const Eigen::Matrix<Scalar, M, N>& A, const Eigen::Vector<Scalar, M>& b, nnls_workspace<Scalar>& ws, std::int32_t m, std::int32_t n)
{
    ws.ensure(m, n);
    ws.A_buf.topLeftCorner(m, n) = A;
    ws.b_buf.head(m) = b;
    ws.in_P_buf.head(n).setZero();
    for(std::int32_t j = 0; j < n; ++j)
        ws.indx_buf[j] = j;
}

// The reflector zeroes column t below row nsetp and is applied to every Z column and to Q^T b.
template <typename Scalar>
void nnls_reflect_column(nnls_workspace<Scalar>& ws, std::int32_t m, std::int32_t n, std::int32_t nsetp, std::int32_t t)
{
    const std::int32_t tail_len = m - nsetp;
    if(tail_len <= 1)
        return;
    auto A_factored = ws.A_buf.topLeftCorner(m, n);
    auto b_factored = ws.b_buf.head(m);
    auto indx = ws.indx_buf.head(n);
    auto tail_t = A_factored.col(t).segment(nsetp, tail_len);
    auto essential = ws.hh_buf.head(tail_len - 1);
    Scalar tau = Scalar(0);
    Scalar beta = Scalar(0);
    tail_t.makeHouseholder(essential, tau, beta);
    tail_t[0] = beta;
    tail_t.tail(tail_len - 1).setZero();
    for(std::int32_t k = nsetp; k < n; ++k)
    {
        const std::int32_t j = indx[k];
        if(j == t) continue;
        auto col_seg = A_factored.col(j).segment(nsetp, tail_len);
        col_seg.applyHouseholderOnTheLeft(essential, tau, ws.hh_buf.data() + (tail_len - 1));
    }
    auto b_seg = b_factored.segment(nsetp, tail_len);
    b_seg.applyHouseholderOnTheLeft(essential, tau, ws.hh_buf.data() + (tail_len - 1));
}

template <typename Scalar>
void nnls_add_column(nnls_workspace<Scalar>& ws, std::int32_t m, std::int32_t n, std::int32_t nsetp, std::int32_t t)
{
    auto indx = ws.indx_buf.head(n);
    auto in_P = ws.in_P_buf.head(n);
    std::int32_t t_pos = nsetp;
    while(indx[t_pos] != t)
        ++t_pos;
    nnls_reflect_column(ws, m, n, nsetp, t);
    std::swap(indx[t_pos], indx[nsetp]);
    in_P[t] = 1;
}

// Moving the column at drop_pos to the end of indx leaves a subdiagonal spike in each later P column; the sweep runs
// over the nsetp columns P held before the drop.
template <typename Scalar>
void nnls_remove_column(nnls_workspace<Scalar>& ws, std::int32_t m, std::int32_t n, std::int32_t nsetp, std::int32_t drop_pos)
{
    auto A_factored = ws.A_buf.topLeftCorner(m, n);
    auto b_factored = ws.b_buf.head(m);
    auto indx = ws.indx_buf.head(n);
    const std::int32_t j_drop = indx[drop_pos];
    ws.in_P_buf.head(n)[j_drop] = 0;
    for(std::int32_t k = drop_pos; k < n - 1; ++k)
        indx[k] = indx[k + 1];
    indx[n - 1] = j_drop;
    for(std::int32_t i = drop_pos; i < nsetp - 1; ++i)
    {
        const std::int32_t j_pivot = indx[i];
        auto g = givens_rotation<Scalar>::compute(A_factored(i, j_pivot), A_factored(i + 1, j_pivot));
        g.apply_left(A_factored, i, i + 1);
        Scalar bi = b_factored[i];
        Scalar bi1 = b_factored[i + 1];
        b_factored[i] = g.c * bi + g.s * bi1;
        b_factored[i + 1] = -g.s * bi + g.c * bi1;
    }
}

template <typename Scalar>
void nnls_back_substitute(nnls_workspace<Scalar>& ws, std::int32_t m, std::int32_t n, std::int32_t nsetp)
{
    auto A_factored = ws.A_buf.topLeftCorner(m, n);
    auto b_factored = ws.b_buf.head(m);
    auto z = ws.z_buf.head(n);
    auto indx = ws.indx_buf.head(n);
    for(std::int32_t k = 0; k < nsetp; ++k)
        z[indx[k]] = b_factored[k];
    for(std::int32_t k = nsetp - 1; k >= 0; --k)
    {
        const std::int32_t jk = indx[k];
        Scalar s = z[jk];
        for(std::int32_t kp = k + 1; kp < nsetp; ++kp)
            s -= A_factored(k, indx[kp]) * z[indx[kp]];
        z[jk] = s / A_factored(k, jk);
    }
    for(std::int32_t k = nsetp; k < n; ++k)
        z[indx[k]] = Scalar(0);
}

}

#endif
