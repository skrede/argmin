#ifndef HPP_GUARD_ARGMIN_DETAIL_QP_EQUALITY_PROJECTION_H
#define HPP_GUARD_ARGMIN_DETAIL_QP_EQUALITY_PROJECTION_H

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// Row equilibration (Golub and Van Loan, Matrix Computations, 4th ed., section 3.5.2) by a power of two is exact barring
// underflow of an entry or overflow of a right-hand side, so it changes the rank decisions of a factor of the rows and
// not the rounding of its solves.
// A zero, subnormal or non-finite norm leaves its row unscaled, held to the verification tolerance as it is.
template <typename Scalar, typename DerivedRow>
Scalar power_of_two_row_scale(const Eigen::MatrixBase<DerivedRow>& row)
{
    const Scalar norm = row.blueNorm();
    return std::isnormal(norm) ? std::ldexp(Scalar(1), -std::ilogb(norm)) : Scalar(1);
}

template <typename Scalar, typename DerivedA, typename DerivedS>
void equality_row_scales(const Eigen::MatrixBase<DerivedA>& A, Eigen::MatrixBase<DerivedS>& scale, std::int32_t m_eq)
{
    for(std::int32_t i = 0; i < m_eq; ++i)
        scale[i] = power_of_two_row_scale<Scalar>(A.row(i));
}

// Rank screen on an unpivoted QR factor: the standard rank decision |R_kk| <= tol |R_11| with tol
// proportional to dimension times machine epsilon (LAPACK xGEQP3 convention; Golub and Van Loan
// section 5.4), the same epsilon-times-dimension form the working-set rank scan uses.
template <typename Scalar, typename Derived>
bool equality_projection_is_reliable(const Eigen::MatrixBase<Derived>& r_diag,
                                     std::int32_t m_eq,
                                     Scalar eps)
{
    const Scalar smallest = r_diag.head(m_eq).cwiseAbs().minCoeff();
    return smallest > eps * Scalar(m_eq) * r_diag.head(m_eq).cwiseAbs().maxCoeff();
}

// The same rank decision on a Cholesky factor, whose pivot L_kk^2 is judged against max_i G_ii = max_i ||L_i||^2: a
// matrix singular to round-off can factor with a rounding-level last pivot, and its solve is not a step.
template <typename Llt>
bool cholesky_is_definite(const Llt& llt, std::int32_t n)
{
    using Scalar = typename Llt::Scalar;
    if(llt.info() != Eigen::Success)
        return false;
    const auto& L = llt.matrixLLT();
    Scalar smallest = std::numeric_limits<Scalar>::infinity();
    Scalar largest{0};
    for(std::int32_t i = 0; i < n; ++i)
    {
        smallest = std::min(smallest, L(i, i) * L(i, i));
        largest = std::max(largest, L.row(i).head(i + 1).squaredNorm());
    }
    return smallest > Eigen::NumTraits<Scalar>::epsilon() * Scalar(n) * largest;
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
