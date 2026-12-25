#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_WORKING_SET_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_WORKING_SET_H

#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/givens_qr_update.h"
#include "argmin/detail/qp_equality_projection.h"

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <vector>
#include <cstdint>
#include <utility>
#include <algorithm>

namespace argmin::detail
{

// Bland's rule (Bland 1977, via N&W Section 13.5): the eligible constraint of lowest global index, which cannot cycle on a
// degenerate vertex.
template <typename Scalar, int Mw>
std::int32_t bland_leaving_constraint(const Eigen::Vector<Scalar, Mw>& lambda_W, const std::vector<std::int32_t>& working_set, std::int32_t n_eq, Scalar tolerance)
{
    const std::int32_t wsize = static_cast<std::int32_t>(working_set.size());
    std::int32_t drop_idx = -1;
    std::int32_t best_global = std::numeric_limits<std::int32_t>::max();
    for(std::int32_t k = 0; k < wsize; ++k)
    {
        if(working_set[static_cast<std::size_t>(k)] < n_eq) continue;
        if(k < lambda_W.size() && lambda_W[k] < -tolerance
           && working_set[static_cast<std::size_t>(k)] < best_global)
        {
            best_global = working_set[static_cast<std::size_t>(k)];
            drop_idx = k;
        }
    }
    return drop_idx;
}

// The working-set entry to drop, or -1 when every inequality multiplier is at least -tolerance; equality rows (indices
// below n_eq) never leave. The most negative multiplier (N&W Algorithm 16.1), or Bland's rule when bland is set.
template <typename Scalar, int Mw>
std::int32_t most_negative_multiplier(const Eigen::Vector<Scalar, Mw>& lambda_W, const std::vector<std::int32_t>& working_set, std::int32_t n_eq, Scalar tolerance, bool bland)
{
    if(bland)
        return bland_leaving_constraint(lambda_W, working_set, n_eq, tolerance);
    const std::int32_t wsize = static_cast<std::int32_t>(working_set.size());
    Scalar min_val = -tolerance;
    std::int32_t drop_idx = -1;
    for(std::int32_t k = 0; k < wsize; ++k)
    {
        if(working_set[static_cast<std::size_t>(k)] < n_eq) continue;
        if(k < lambda_W.size() && lambda_W[k] < min_val)
        {
            min_val = lambda_W[k];
            drop_idx = k;
        }
    }
    return drop_idx;
}

// Writes the leading total_constraints entries of a vector at least that long, keeping its storage.
template <typename Scalar, int Mw, int M>
void build_full_lambda(const Eigen::Vector<Scalar, Mw>& lambda_W, const std::vector<std::int32_t>& working_set, std::int32_t total_constraints, Eigen::Vector<Scalar, M>& lambda_full)
{
    lambda_full.head(total_constraints).setZero();
    const std::int32_t wsize = static_cast<std::int32_t>(working_set.size());
    for(std::int32_t k = 0; k < wsize && k < lambda_W.size(); ++k)
        lambda_full[working_set[static_cast<std::size_t>(k)]] = lambda_W[k];
}

// A start the loop is handed is held to its residual; a start the projection moved meets its rows only to rounding and
// is held to its distance, so no row of small norm is admitted from far.
// blueNorm scales against overflow without stableNorm's copy of a strided row into a stack block.
template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::compute_initial_working_set(const Eigen::Ref<const n_vector>& x, std::int32_t m_total, std::int32_t n, std::int32_t m_eq, Scalar tol, admission rule)
{
    W_.clear();
    iws_candidates_.clear();
    for(std::int32_t i = 0; i < m_eq; ++i)
        iws_candidates_.push_back(i);
    for(std::int32_t i = m_eq; i < m_total; ++i)
    {
        Scalar residual = A_full_.row(i).head(n).dot(x) - b_full_[i];
        if(std::abs(residual) < (rule == admission::distance ? tol * A_full_.row(i).head(n).blueNorm() : tol))
            iws_candidates_.push_back(i);
    }
    admit_independent_rows(n);
}

// Pad the (rank + 1) x n candidate block to a fixed n x n input with zero rows (which add no rank) so the rank-revealing
// QR factorizes a constant shape. The prescribed threshold reproduces the (rank + 1)-row default (epsilon * diagonalSize),
// so rank() returns the same integer as the unpadded decomposition and the admission decision is unchanged.
template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::admit_independent_rows(std::int32_t n)
{
    std::int32_t rank = 0;
    for(std::int32_t idx : iws_candidates_)
    {
        if(rank >= n) break;
        iws_trial_.row(rank) = A_full_.row(idx);
        if(rows_equilibrated_)
            iws_trial_.row(rank) *= power_of_two_row_scale<Scalar>(A_full_.row(idx).head(n));
        iws_pad_.setZero(n, n);
        iws_pad_.topRows(rank + 1) = iws_trial_.topRows(rank + 1);
        iws_qr_.setThreshold(Eigen::NumTraits<Scalar>::epsilon() * Scalar(rank + 1));
        iws_qr_.compute(iws_pad_);
        const std::int32_t new_rank = static_cast<std::int32_t>(iws_qr_.rank());
        if(new_rank > rank)
        {
            rank = new_rank;
            W_.push_back(idx);
        }
    }
}

// Nearest blocking row (N&W eq. 16.29) outside the working set, read in place so no working-set matrix is copied,
// ordered by (ratio, index) and strictly after floor. Returns the ratio and the row, or -1 when none is below 1.
template <typename Scalar, typename AMatrix, typename BVector, typename XVector, typename PVector>
std::pair<Scalar, std::int32_t>
nearest_blocking_row(const AMatrix& A, const BVector& b, const std::vector<std::int32_t>& W, const XVector& x_k, const PVector& p_k, std::int32_t m_total, std::int32_t n, std::int32_t n_eq, std::pair<Scalar, std::int32_t> floor)
{
    std::pair<Scalar, std::int32_t> nearest{Scalar(1), -1};
    for(std::int32_t i = n_eq; i < m_total; ++i)
    {
        if(std::find(W.begin(), W.end(), i) != W.end())
            continue;
        const Scalar atp = A.row(i).head(n).dot(p_k);
        if(!(atp < Scalar(0)))
            continue;
        const Scalar ratio = -(A.row(i).head(n).dot(x_k) - b[i]) / atp;
        if(ratio < nearest.first && (ratio > floor.first || (ratio == floor.first && i > floor.second)))
            nearest = {ratio, i};
    }
    return nearest;
}

// A row dependent on the working set has a^T p = 0 in exact arithmetic, so it cannot block (N&W Section 16.5): it is
// passed over for the next blocking row or the full step, which keeps the working set at full row rank. Returns the
// step and the blocking row, or -1 when no row blocks.
template <typename Scalar, int N, int M>
inline std::pair<Scalar, std::int32_t>
active_set_qp_solver<Scalar, N, M>::blocking_step_length_member(const Eigen::Ref<const n_vector>& x_k, const Eigen::Ref<const n_vector>& p_k, std::int32_t m_total, std::int32_t n, std::int32_t n_eq)
{
    const auto rank = static_cast<std::int32_t>(W_.size());
    std::pair<Scalar, std::int32_t> blocking{-std::numeric_limits<Scalar>::infinity(), -1};
    for(;;)
    {
        blocking = nearest_blocking_row(A_full_, b_full_, W_, x_k, p_k, m_total, n, n_eq, blocking);
        if(blocking.second < 0)
            return {Scalar(1), -1};
        if(!qr_valid_ || extends_working_set_rank<Scalar>(Q_explicit_, R_, A_full_.row(blocking.second).head(n), rank, rhs_lam_))
            return {std::max(blocking.first, Scalar(0)), blocking.second};
    }
}

}

#endif
