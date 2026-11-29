#ifndef HPP_GUARD_ARGMIN_DETAIL_QP_EQUALITY_PROJECTION_H
#define HPP_GUARD_ARGMIN_DETAIL_QP_EQUALITY_PROJECTION_H

#include <Eigen/Core>

#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// Rank screen on an unpivoted QR factor: the standard rank decision |R_kk| <= tol |R_11| with tol
// proportional to dimension times machine epsilon (LAPACK xGEQP3 convention; Golub and Van Loan
// section 5.4), the same epsilon-times-dimension form initial_working_set prescribes.
template <typename Scalar, typename Derived>
bool equality_projection_is_reliable(const Eigen::MatrixBase<Derived>& r_diag,
                                     std::int32_t m_eq,
                                     Scalar eps)
{
    const Scalar smallest = r_diag.head(m_eq).cwiseAbs().minCoeff();
    return smallest > eps * Scalar(m_eq) * r_diag.head(m_eq).cwiseAbs().maxCoeff();
}

// Componentwise backward-error scale max_i sum_j |a_ij||x_j| (Higham, Accuracy and Stability of
// Numerical Algorithms, 2nd ed., section 7.1): the rounding a residual inherits from the iterate.
template <typename Scalar, typename DerivedA, typename DerivedX>
Scalar equality_row_magnitude(const Eigen::MatrixBase<DerivedA>& A,
                              const Eigen::MatrixBase<DerivedX>& x,
                              std::int32_t m_eq)
{
    Scalar magnitude{0};
    for(std::int32_t i = 0; i < m_eq; ++i)
        magnitude = std::max(magnitude, A.row(i).cwiseAbs().dot(x.cwiseAbs()));
    return magnitude;
}

// The magnitude is taken at the iterate before projection, whose cancellation the landed
// residual carries.
template <typename Scalar, typename DerivedA, typename DerivedB, typename DerivedX, typename DerivedR>
bool equality_residual_within(const Eigen::MatrixBase<DerivedA>& A,
                              const Eigen::MatrixBase<DerivedB>& b,
                              const Eigen::MatrixBase<DerivedX>& x,
                              Eigen::MatrixBase<DerivedR>& residual,
                              std::int32_t m_eq,
                              Scalar tol,
                              Scalar magnitude)
{
    residual.head(m_eq).noalias() = b.head(m_eq) - A.topRows(m_eq) * x;
    const Scalar scale = std::max(b.head(m_eq).template lpNorm<Eigen::Infinity>(), magnitude);
    return residual.head(m_eq).template lpNorm<Eigen::Infinity>() <= tol * (Scalar(1) + scale);
}

}

#endif
