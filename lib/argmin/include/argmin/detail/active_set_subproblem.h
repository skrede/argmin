#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_SUBPROBLEM_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_SUBPROBLEM_H

#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/householder_apply.h"
#include "argmin/detail/qp_equality_projection.h"

#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

// Null-space method (N&W Section 16.2, eq. 16.16-16.19) on an explicit Q/R kept current by Givens updates (N&W Algorithm
// 16.3) and refactorized periodically against their drift.
template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::solve_equality_subproblem_into(const Eigen::Ref<const n_square_matrix>& G, const Eigen::Ref<const n_vector>& g_k,
                                                                               const Eigen::Ref<const constraint_matrix>& A_W, std::int32_t n, std::int32_t m, bool* reduced_hessian_ok)
{
    if(reduced_hessian_ok) *reduced_hessian_ok = true;

    if(m == 0)
    {
        llt_reduced_.compute(G);
        if(reduced_hessian_ok && !cholesky_is_definite(llt_reduced_, n))
            *reduced_hessian_ok = false;
        p_sub_.head(n) = llt_reduced_.solve(-g_k);
        qr_valid_ = false;
        return;
    }

    if(m >= n)
    {
        solve_vertex_multipliers(A_W, g_k, n, m);
        return;
    }

    if(!qr_valid_ || givens_update_count_ >= refactorization_interval)
        full_qr_factorize(A_W, n, m);

    const std::int32_t rank = m;
    const std::int32_t nz = n - rank;
    auto Y_block = Q_explicit_.leftCols(rank);
    auto Z_block = Q_explicit_.rightCols(nz);

    ZtG_.topLeftCorner(nz, n).noalias() = Z_block.transpose() * G;
    ZtGZ_.topLeftCorner(nz, nz).noalias() = ZtG_.topLeftCorner(nz, n) * Z_block;
    // Factor a fixed n x n block-diagonal system [Z^T G Z, 0; 0, I] so the reduced-Hessian LLT always computes the same
    // shape (no resize realloc). The identity trailing block does not couple into the top-left solve, so the
    // reduced-space direction is bit-identical to factoring Z^T G Z alone.
    ZtGZ_padded_.setZero(n, n);
    ZtGZ_padded_.topLeftCorner(nz, nz) = ZtGZ_.topLeftCorner(nz, nz);
    if(nz < n)
        ZtGZ_padded_.bottomRightCorner(n - nz, n - nz).setIdentity();
    llt_reduced_.compute(ZtGZ_padded_);
    if(reduced_hessian_ok && !cholesky_is_definite(llt_reduced_, nz))
        *reduced_hessian_ok = false;

    rhs_.head(nz).noalias() = Z_block.transpose() * g_k;
    rhs_padded_.head(n).setZero();
    rhs_padded_.head(nz) = -rhs_.head(nz);
    p_z_.head(n) = llt_reduced_.solve(rhs_padded_.head(n));
    p_sub_.head(n).noalias() = Z_block * p_z_.head(nz);

    rhs_.head(n).noalias() = G * p_sub_.head(n);
    rhs_.head(n) += g_k;
    // With A_W^T = Q R, A_W Y = R^T: the multipliers solve the triangular system R lambda = Y^T (G p + g).
    lambda_sub_.head(m).noalias() = Y_block.transpose() * rhs_.head(n);
    R_.topLeftCorner(m, m).template triangularView<Eigen::Upper>().solveInPlace(lambda_sub_.head(m));
}

// Rank-revealing solve: a dependent working-set row would make the unpivoted QR produce NaN multipliers, and
// ColPivHouseholderQR keeps the least-squares multipliers finite on a degenerate vertex. Its rank decision compares
// column norms, so equilibrated rows are solved on A_W^T S for S^-1 lambda.
template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::solve_vertex_multipliers(const Eigen::Ref<const constraint_matrix>& A_W, const Eigen::Ref<const n_vector>& g_k, std::int32_t n, std::int32_t m)
{
    p_sub_.head(n).setZero();
    if(rows_equilibrated_)
    {
        equality_row_scales<Scalar>(A_W, equality_scale_, m);
        qr_rr_.compute(A_W.transpose() * equality_scale_.head(m).asDiagonal());
    }
    else
    {
        qr_rr_.compute(A_W.transpose());
    }
    rhs_padded_.head(n) = g_k;
    col_piv_qr_solve_in_place(qr_rr_, rhs_padded_.head(n), lambda_sub_.head(m), residual_);
    if(rows_equilibrated_)
        lambda_sub_.head(m).array() *= equality_scale_.head(m).array();
}

}

#endif
