#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_WORKING_SET_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_WORKING_SET_H

#include "argmin/detail/active_set_qp.h"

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

// Blocking step length (N&W eq. 16.29) over the rows outside the working set, read in place so no working-set matrix is
// copied. Returns the step and the blocking row, or -1 when no row blocks.
template <typename Scalar, int N, int M>
inline std::pair<Scalar, std::int32_t> active_set_qp_solver<Scalar, N, M>::blocking_step_length_member(const Eigen::Ref<const n_vector>& x_k, const Eigen::Ref<const n_vector>& p_k,
                                                                                                       std::int32_t m_total, std::int32_t n, std::int32_t n_eq) const
{
    Scalar alpha = Scalar(1);
    std::int32_t blocking_idx = -1;
    for(std::int32_t i = n_eq; i < m_total; ++i)
    {
        bool in_W = false;
        for(std::int32_t w : W_)
            if(w == i) { in_W = true; break; }
        if(in_W) continue;

        Scalar atp = A_full_.row(i).head(n).dot(p_k);
        if(atp < Scalar(0))
        {
            Scalar slack = A_full_.row(i).head(n).dot(x_k) - b_full_[i];
            Scalar ratio = -slack / atp;
            if(ratio < alpha)
            {
                alpha = ratio;
                blocking_idx = i;
            }
        }
    }
    alpha = std::max(alpha, Scalar(0));
    return {alpha, blocking_idx};
}

}

#endif
