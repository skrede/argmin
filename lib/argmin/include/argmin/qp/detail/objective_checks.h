#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_OBJECTIVE_CHECKS_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_OBJECTIVE_CHECKS_H

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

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

}

#endif
