#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_PHASE1_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_PHASE1_H

#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/householder_apply.h"
#include "argmin/detail/blocked_householder.h"
#include "argmin/detail/qp_equality_projection.h"
#include "argmin/detail/qp_terminal_verification.h"
#include "argmin/detail/qp_feasibility_projection.h"
#include "argmin/detail/qp_infeasibility_certificate.h"

#include <Eigen/Core>

#include <cassert>
#include <cstdint>

namespace argmin::detail
{

// The active-set loop needs an iterate feasible for its working set (N&W 2e Section 16.1). An infeasible start is
// moved onto the equality rows as given and, when they show no common point, again equilibrated, so a row of small
// norm is not dropped as dependent. The rows as given come first because primal_feasible's absolute floor can excuse
// a small row the equilibrated rows find inconsistent; an infeasible verdict returns their minimum-norm solution and
// their certificate.
// A moved start gets its working set rebuilt where it landed: a row active at the raw start may be slack there, and
// a slack row left in the set can hold a positive multiplier that stops the loop short of the optimum.
template <typename Scalar, int N, int M>
inline bool active_set_qp_solver<Scalar, N, M>::restore_equality_rows(std::int32_t n, std::int32_t m_eq, std::int32_t m_total, Scalar tol, Scalar verify_tol)
{
    if(m_eq == 0)
        return true;
    assert(m_eq <= n && "active_set_qp_solver: m_eq must be <= n for phase-1 feasibility projection");
    residual_.head(m_eq).noalias() = b_full_.head(m_eq) - A_full_.topRows(m_eq).leftCols(n) * x_.head(n);
    if(!(residual_.head(m_eq).cwiseAbs().maxCoeff() > tol))
        return true;
    equality_scale_.head(m_eq).setOnes();
    if(!project_equalities(n, m_eq, tol, verify_tol))
    {
        x_.head(n) = rhs_padded_.head(n);
        equality_row_scales<Scalar>(A_full_.leftCols(n), equality_scale_, m_eq);
        if(!project_equalities_equilibrated(n, m_eq, verify_tol))
        {
            certify_equalities(n, m_eq, m_total, verify_tol);
            return false;
        }
    }
    compute_initial_working_set(x_.head(n), m_total, n, m_eq, verify_tol, admission::distance);
    return true;
}

// The minimum-norm correction (Lemma 16.5), escalated to the pivoted factor when the unpivoted one is unreliable or
// misses tol. Escalated rows are judged on the minimum-norm solution rather than on the landing, whose rounding grows
// with the start; the unpivoted screen cannot exempt them, as it ranks a larger dependent row against a smaller first.
template <typename Scalar, int N, int M>
inline bool active_set_qp_solver<Scalar, N, M>::project_equalities(std::int32_t n, std::int32_t m_eq, Scalar tol, Scalar verify_tol)
{
    // Only the equality subproblem reads these, and it writes each before reading it.
    block_reflector_workspace<n_square_matrix> reflectors{ZtGZ_, ZtG_, ZtGZ_padded_};
    qr_lambda_.compute(A_full_.topRows(m_eq).leftCols(n).transpose(), reflectors);
    const bool independent = equality_projection_is_reliable(qr_lambda_.matrixQR().diagonal(), m_eq, Eigen::NumTraits<Scalar>::epsilon());
    if(independent && project_equalities_unpivoted(n, m_eq, tol, equality_row_magnitude<Scalar>(A_full_.leftCols(n), x_.head(n), m_eq)))
        return true;
    const std::int32_t rank = factor_equalities_pivoted(n, m_eq);
    if(!equality_rows_consistent(n, m_eq, rank, verify_tol))
        return false;
    residual_.head(m_eq).noalias() = b_full_.head(m_eq) - A_full_.topRows(m_eq).leftCols(n) * x_.head(n);
    solve_minimum_norm(n, m_eq, rank);
    x_.head(n) += rhs_padded_.head(n);
    return true;
}

// A scaled right-hand side can overflow, so the equilibrated rows are judged on their minimum-norm solution, not on
// the unpivoted screen, and an overflowing landing fails. It lands from x_, the as-given minimum-norm solution.
template <typename Scalar, int N, int M>
inline bool active_set_qp_solver<Scalar, N, M>::project_equalities_equilibrated(std::int32_t n, std::int32_t m_eq, Scalar verify_tol)
{
    const std::int32_t rank = factor_equalities_pivoted(n, m_eq);
    if(!equality_rows_consistent(n, m_eq, rank, verify_tol))
        return false;
    residual_.head(m_eq).noalias() = b_full_.head(m_eq) - A_full_.topRows(m_eq).leftCols(n) * x_.head(n);
    solve_minimum_norm(n, m_eq, rank);
    rhs_padded_.head(n) += x_.head(n);
    if(!rhs_padded_.head(n).allFinite())
        return false;
    x_.head(n) = rhs_padded_.head(n);
    return true;
}

// An unpivoted diagonal can miss a near-singular factor (Kahan's matrix), so the landed residual is the second
// escalation trigger.
template <typename Scalar, int N, int M>
inline bool active_set_qp_solver<Scalar, N, M>::project_equalities_unpivoted(std::int32_t n, std::int32_t m_eq, Scalar tol, Scalar magnitude)
{
    auto x = x_.head(n);
    rhs_.head(n).setZero();
    rhs_.head(m_eq) = qr_lambda_.matrixQR()
        .topLeftCorner(m_eq, m_eq)
        .template triangularView<Eigen::Upper>()
        .transpose()
        .solve(residual_.head(m_eq));
    apply_householder_q_on_the_left(qr_lambda_, m_eq, false, rhs_.head(n), residual_);
    x += rhs_.head(n);
    return equality_residual_within(A_full_.leftCols(n), b_full_, x, residual_, m_eq, tol, magnitude);
}

// A start the projection leaves in place enters the loop with the working set it had.
template <typename Scalar, int N, int M>
inline bool active_set_qp_solver<Scalar, N, M>::restore_inequality_rows(std::int32_t n, std::int32_t m_eq, std::int32_t m_total, Scalar tol, Scalar verify_tol)
{
    auto x = x_.head(n);
    if(!violates_inequality_rows(A_full_.leftCols(n), b_full_, x, m_eq, m_total, tol))
        return true;
    const projection_outcome outcome = feasibility_.project(A_full_.leftCols(n), b_full_, x, m_eq, m_total, tol, verify_tol);
    if(outcome == projection_outcome::moved)
        compute_initial_working_set(x, m_total, n, m_eq, verify_tol, admission::distance);
    if(outcome != projection_outcome::inconsistent || terminal_primal_within(A_full_.leftCols(n), b_full_, x, m_eq, m_total, verify_tol))
        return true;
    feasibility_.certify(A_full_.leftCols(n), m_eq, m_total, lambda_full_);
    return false;
}

// The equilibrated factor can reach full rank where the rows as given are rank-deficient within rounding, which leaves
// it no null direction to certify with; the rows as given are then certified instead.
template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::certify_equalities(std::int32_t n, std::int32_t m_eq, std::int32_t m_total, Scalar verify_tol)
{
    certify_equality_rows(qr_rr_, factor_equalities_pivoted(n, m_eq), b_full_, equality_scale_, m_eq, m_total, rhs_, residual_, lambda_full_);
    if(farkas_certificate_holds(A_full_.leftCols(n), b_full_, lambda_full_, m_eq, m_total, verify_tol, rhs_))
        return;
    equality_scale_.head(m_eq).setOnes();
    certify_equality_rows(qr_rr_, factor_equalities_pivoted(n, m_eq), b_full_, equality_scale_, m_eq, m_total, rhs_, residual_, lambda_full_);
}

// Column-pivoted factor of A_eq^T padded to n x n (zero columns add no rank), so a dependent row is dropped instead of
// divided by. The padded diagonal size is n, so the unpadded epsilon * m_eq threshold is prescribed; qr_rr_ is shared
// with the multiplier solves, which rely on the default, so it is restored.
template <typename Scalar, int N, int M>
inline std::int32_t active_set_qp_solver<Scalar, N, M>::factor_equalities_pivoted(std::int32_t n, std::int32_t m_eq)
{
    iws_pad_.setZero(n, n);
    iws_pad_.leftCols(m_eq) = A_full_.topRows(m_eq).leftCols(n).transpose() * equality_scale_.head(m_eq).asDiagonal();
    qr_rr_.setThreshold(Eigen::NumTraits<Scalar>::epsilon() * Scalar(m_eq));
    qr_rr_.compute(iws_pad_);
    const std::int32_t rank = static_cast<std::int32_t>(qr_rr_.rank());
    qr_rr_.setThreshold(Eigen::Default);
    return rank;
}

// Rank-truncated minimum-norm solution of the weighted A_eq y = residual_.head(m_eq), into rhs_padded_.
template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::solve_minimum_norm(std::int32_t n, std::int32_t m_eq, std::int32_t rank)
{
    residual_.head(m_eq).array() *= equality_scale_.head(m_eq).array();
    residual_.segment(m_eq, n - m_eq).setZero();
    rhs_padded_.head(n).noalias() = qr_rr_.colsPermutation().transpose() * residual_.head(n);
    qr_rr_.matrixQR().topLeftCorner(rank, rank).template triangularView<Eigen::Upper>().transpose()
        .solveInPlace(rhs_padded_.head(rank));
    rhs_padded_.segment(rank, n - rank).setZero();
    apply_householder_q_on_the_left(qr_rr_, n, false, rhs_padded_.head(n), residual_);
}

template <typename Scalar, int N, int M>
inline bool active_set_qp_solver<Scalar, N, M>::equality_rows_consistent(std::int32_t n, std::int32_t m_eq, std::int32_t rank, Scalar verify_tol)
{
    residual_.head(m_eq) = b_full_.head(m_eq);
    solve_minimum_norm(n, m_eq, rank);
    return terminal_primal_within(A_full_.leftCols(n), b_full_, rhs_padded_.head(n), m_eq, m_eq, verify_tol);
}

}

#endif
