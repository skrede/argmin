#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_CANONICAL_VALIDATION_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_CANONICAL_VALIDATION_H

// Input validation shared by the QP solvers over the canonical form min 0.5 x^T P x + q^T x s.t. l <= A x <= u. The
// first failing test decides the reported error, so each caller composes these checks in a fixed order.

#include "argmin/qp/qp_types.h"

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <optional>
#include <algorithm>

namespace argmin::detail
{

template <class Scalar>
bool positive_finite(Scalar v)
{
    return std::isfinite(v) && v > Scalar(0);
}

template <class Scalar>
bool nonnegative_finite(Scalar v)
{
    return std::isfinite(v) && v >= Scalar(0);
}

inline bool iteration_budget_valid(std::uint32_t max_iterations)
{
    return max_iterations > 0 && max_iterations <= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
}

template <class Scalar>
bool over_relaxation_valid(Scalar alpha)
{
    return std::isfinite(alpha) && alpha > Scalar(0) && alpha < Scalar(2);
}

template <class Scalar>
bool adaptive_rho_tolerance_valid(Scalar tolerance)
{
    return std::isfinite(tolerance) && tolerance >= Scalar(1);
}

template <class Scalar>
bool convergence_tolerances_valid(Scalar eps_abs, Scalar eps_rel)
{
    return nonnegative_finite(eps_abs) && nonnegative_finite(eps_rel) && (eps_abs > Scalar(0) || eps_rel > Scalar(0));
}

template <class Options>
std::optional<qp_error> validate_admm_options(const Options& o)
{
    const bool penalties = positive_finite(o.rho) && positive_finite(o.sigma) && positive_finite(o.delta);
    const bool polish = nonnegative_finite(o.polish_violation_tol);
    const bool relaxation = over_relaxation_valid(o.alpha);
    const bool adaptive = adaptive_rho_tolerance_valid(o.adaptive_rho_tolerance);
    const bool convergence = convergence_tolerances_valid(o.eps_abs, o.eps_rel);
    const bool certificates = positive_finite(o.eps_prim_inf) && positive_finite(o.eps_dual_inf);
    const bool budget = iteration_budget_valid(o.max_iterations);
    if(penalties && polish && relaxation && adaptive && convergence && certificates && budget)
        return std::nullopt;
    return qp_error::invalid_options;
}

template <class PD, class QD, class AD, class LD, class UD>
std::optional<qp_error> validate_dense_form(const Eigen::MatrixBase<PD>& P, const Eigen::MatrixBase<QD>& q, const Eigen::MatrixBase<AD>& A,
                                            const Eigen::MatrixBase<LD>& l, const Eigen::MatrixBase<UD>& u, std::int32_t n_cap, std::int32_t m_cap)
{
    const std::int32_t n = static_cast<std::int32_t>(P.rows());
    const std::int32_t m = static_cast<std::int32_t>(A.rows());
    if(P.cols() != n || A.cols() != n || q.size() != n || static_cast<std::int32_t>(l.size()) != m || static_cast<std::int32_t>(u.size()) != m)
        return qp_error::dimension_mismatch;
    if(n <= 0)
        return qp_error::dimension_mismatch;
    if(n != n_cap || m > m_cap)
        return qp_error::capacity_exceeded;
    if(!P.allFinite() || !q.allFinite() || !A.allFinite())
        return qp_error::non_finite_input;
    return std::nullopt;
}

// Walks the stored entries rather than the value array, because the caller is not required to hand over a compressed
// matrix and coeffs() asserts on an uncompressed one.
template <class SparseMatrix>
bool stored_entries_finite(const SparseMatrix& M)
{
    for(std::int32_t j = 0; j < static_cast<std::int32_t>(M.cols()); ++j)
        for(typename SparseMatrix::InnerIterator it(M, j); it; ++it)
            if(!std::isfinite(it.value()))
                return false;
    return true;
}

// The column-major sparse form: shapes, then n > 0, then finiteness. There is no capacity, since the storage follows
// the problem.
template <class SparseMatrix, class QD, class LD, class UD>
std::optional<qp_error> validate_sparse_form(const SparseMatrix& P, const Eigen::MatrixBase<QD>& q, const SparseMatrix& A, const Eigen::MatrixBase<LD>& l,
                                             const Eigen::MatrixBase<UD>& u)
{
    const std::int32_t n = static_cast<std::int32_t>(P.rows());
    const std::int32_t m = static_cast<std::int32_t>(A.rows());
    if(static_cast<std::int32_t>(P.cols()) != n || static_cast<std::int32_t>(A.cols()) != n || static_cast<std::int32_t>(q.size()) != n
       || static_cast<std::int32_t>(l.size()) != m || static_cast<std::int32_t>(u.size()) != m)
        return qp_error::dimension_mismatch;
    if(n <= 0)
        return qp_error::dimension_mismatch;
    if(!stored_entries_finite(P) || !stored_entries_finite(A) || !q.allFinite())
        return qp_error::non_finite_input;
    return std::nullopt;
}

// The system factors read only the lower triangle of P while the residuals and the objective read all of it, so an
// asymmetric P would be solved as one problem and reported as another. A P assembled from floating-point products
// carries asymmetry of order 10 n eps relative to its largest entry, which is accepted.
template <class PD>
bool objective_is_symmetric(const Eigen::MatrixBase<PD>& P)
{
    using Scalar = typename PD::Scalar;
    const std::int32_t n = static_cast<std::int32_t>(P.rows());
    const Scalar tol = Scalar(10) * static_cast<Scalar>(n) * std::numeric_limits<Scalar>::epsilon();
    Scalar asymmetry = Scalar(0);
    for(std::int32_t j = 0; j < n; ++j)
        for(std::int32_t i = j + 1; i < n; ++i)
            asymmetry = std::max(asymmetry, std::abs(P(i, j) - P(j, i)));
    return !(asymmetry > tol * std::max(Scalar(1), P.cwiseAbs().maxCoeff()));
}

template <class SD>
bool objective_is_symmetric(const Eigen::SparseMatrixBase<SD>& P)
{
    using Scalar = typename SD::Scalar;
    const SD& M = P.derived();
    const SD transposed = M.transpose();
    const SD difference = M - transposed;
    Scalar asymmetry = Scalar(0);
    for(std::int32_t j = 0; j < static_cast<std::int32_t>(difference.cols()); ++j)
        for(typename SD::InnerIterator it(difference, j); it; ++it)
            asymmetry = std::max(asymmetry, std::abs(it.value()));
    Scalar magnitude = Scalar(1);
    for(std::int32_t j = 0; j < static_cast<std::int32_t>(M.cols()); ++j)
        for(typename SD::InnerIterator it(M, j); it; ++it)
            magnitude = std::max(magnitude, std::abs(it.value()));
    const Scalar n = static_cast<Scalar>(M.rows());
    return asymmetry <= Scalar(10) * n * std::numeric_limits<Scalar>::epsilon() * magnitude;
}

// Eigen's LDLT leaves the column below an exact zero pivot unscaled and drops it from L D L^T, so lambda_min(P) is
// bounded below by -(sum of |D_k| |l_k|^2 over negative pivots + sum of the dropped columns' norms), up to round-off.
template <class FD, class DD>
bool factor_is_semidefinite(const Eigen::MatrixBase<FD>& ldlt, const Eigen::MatrixBase<DD>& d, typename DD::Scalar tol)
{
    using Scalar = typename DD::Scalar;
    const Eigen::Index n = d.size();
    Scalar hidden = Scalar(0);
    for(Eigen::Index k = 0; k < n; ++k)
    {
        if(!std::isfinite(d[k]))
            return false;
        if(d[k] < Scalar(0))
            hidden -= d[k] * (Scalar(1) + ldlt.col(k).tail(n - k - 1).squaredNorm());
        else if(d[k] == Scalar(0))
            hidden += ldlt.col(k).tail(n - k - 1).norm();
    }
    return std::isfinite(hidden) && hidden <= tol;
}

// A lower bound of -inf or an upper bound of +inf leaves the row one-sided; a lower bound of +inf or an upper bound of
// -inf admits no point, and a NaN bound is not a bound.
template <class LD, class UD>
std::optional<qp_error> validate_bound_rows(const Eigen::MatrixBase<LD>& l, const Eigen::MatrixBase<UD>& u)
{
    constexpr typename LD::Scalar inf = std::numeric_limits<typename LD::Scalar>::infinity();
    for(Eigen::Index i = 0; i < l.size(); ++i)
    {
        if(std::isnan(l[i]) || std::isnan(u[i]))
            return qp_error::non_finite_input;
        if(l[i] > u[i] || l[i] == inf || u[i] == -inf)
            return qp_error::invalid_bounds;
    }
    return std::nullopt;
}

}

#endif
