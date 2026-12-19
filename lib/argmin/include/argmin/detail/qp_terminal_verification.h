#ifndef HPP_GUARD_ARGMIN_DETAIL_QP_TERMINAL_VERIFICATION_H
#define HPP_GUARD_ARGMIN_DETAIL_QP_TERMINAL_VERIFICATION_H

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// The terminal verification floor is sqrt(epsilon): a backward-stable null-space step on a working set conditioned
// beyond about 1e4 cannot meet the 1e-12 accurate-mode tolerance, while the floor admits conditioning to about 1e8 and
// matches the order of the public adapter's entry feasibility tolerance, so this check is never stricter than that
// contract.
template <typename Scalar>
Scalar terminal_verification_tolerance(Scalar tol)
{
    return std::max(tol, std::sqrt(Eigen::NumTraits<Scalar>::epsilon()));
}

template <typename Scalar, typename DerivedA, typename DerivedB, typename DerivedX>
bool terminal_primal_within(const Eigen::MatrixBase<DerivedA>& A,
                            const Eigen::MatrixBase<DerivedB>& b,
                            const Eigen::MatrixBase<DerivedX>& x,
                            std::int32_t m_eq,
                            std::int32_t m_total,
                            Scalar tol)
{
    // Each row is held to its own componentwise backward error (Oettli and Prager 1964), so a far
    // bound on one row cannot excuse the violation of another.
    for(std::int32_t i = 0; i < m_total; ++i)
    {
        // A -inf right-hand side is an absent bound: always satisfied.
        if(i >= m_eq && b[i] == -std::numeric_limits<Scalar>::infinity())
            continue;
        const Scalar r = A.row(i).dot(x) - b[i];
        if(!std::isfinite(r))
            return false;
        const Scalar violation = i < m_eq ? std::abs(r) : std::max(Scalar(0), -r);
        if(violation > tol * (Scalar(1) + A.row(i).cwiseAbs().dot(x.cwiseAbs()) + std::abs(b[i])))
            return false;
    }
    return true;
}

template <typename DerivedA, typename DerivedB, typename DerivedX, typename Scalar>
bool violates_inequality_rows(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b,
                              const Eigen::MatrixBase<DerivedX>& x, std::int32_t m_eq, std::int32_t m_total, Scalar tol)
{
    for(std::int32_t i = m_eq; i < m_total; ++i)
        if(std::isfinite(b[i]) && A.row(i).dot(x) - b[i] < -tol)
            return true;
    return false;
}

// The terminal claim holds each row to its componentwise backward error, taken at the larger of x and the start x0:
// a start the solve cancels leaves rounding of order epsilon |a_i| |x0| that x no longer shows. On a row whose terms
// cancel that band can be orders wider than its evaluation rounding n epsilon (|a_i| |x| + |b_i|). There it is capped
// at ten times the OSQP primal residual test tol (1 + |A x|_inf) (Stellato et al. 2020, Section 3.3), and never below
// that rounding.
template <typename Scalar, typename DerivedR, typename DerivedX, typename DerivedS>
Scalar claim_band(const Eigen::MatrixBase<DerivedR>& a, Scalar b, const Eigen::MatrixBase<DerivedX>& x, const Eigen::MatrixBase<DerivedS>& x0, Scalar tol,
                  Scalar normwise)
{
    const Scalar magnitude = a.cwiseAbs().dot(x.cwiseAbs()) + std::abs(b);
    const Scalar start = a.cwiseAbs().dot(x0.cwiseAbs()) + std::abs(b);
    const Scalar rounding = Scalar(x.size()) * std::numeric_limits<Scalar>::epsilon() * magnitude;
    return std::min(tol * (Scalar(1) + std::max(magnitude, start)), std::max(normwise, rounding));
}

template <typename Scalar, typename DerivedA, typename DerivedB, typename DerivedX>
Scalar normwise_claim_band(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b, const Eigen::MatrixBase<DerivedX>& x,
                           std::int32_t m_total, Scalar tol)
{
    Scalar ax = Scalar(0);
    for(std::int32_t i = 0; i < m_total; ++i)
        if(b[i] != -std::numeric_limits<Scalar>::infinity())
            ax = std::max(ax, std::abs(A.row(i).dot(x)));
    return Scalar(10) * tol * (Scalar(1) + ax);
}

template <typename Scalar, typename DerivedA, typename DerivedB, typename DerivedX, typename DerivedS>
bool terminal_claim_primal_within(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b, const Eigen::MatrixBase<DerivedX>& x,
                                  const Eigen::MatrixBase<DerivedS>& x0, std::int32_t m_eq, std::int32_t m_total, Scalar tol, Scalar normwise)
{
    for(std::int32_t i = 0; i < m_total; ++i)
    {
        if(i >= m_eq && b[i] == -std::numeric_limits<Scalar>::infinity())
            continue;
        const Scalar r = A.row(i).dot(x) - b[i];
        if(!std::isfinite(r))
            return false;
        const Scalar violation = i < m_eq ? std::abs(r) : std::max(Scalar(0), -r);
        if(violation > claim_band(A.row(i), b[i], x, x0, tol, normwise))
            return false;
    }
    return true;
}

// A multiplier counts as zero when its row's share of A^T lambda lies within the stationarity band, a test invariant to
// row scaling; a floor relative to the largest multiplier would let ill-determined equality multipliers hide any other.
// A significant inequality multiplier must be nonnegative, and active within the band the primal check allows, since a
// working row can be slack at the returned point.
template <typename Scalar, typename DerivedR, typename DerivedX, typename DerivedS>
bool inequality_multiplier_holds(const Eigen::MatrixBase<DerivedR>& a, Scalar b, const Eigen::MatrixBase<DerivedX>& x,
                                 const Eigen::MatrixBase<DerivedS>& x0, Scalar lam, Scalar tol, Scalar dual_band, Scalar normwise)
{
    if(!(std::abs(lam) * a.template lpNorm<Eigen::Infinity>() > dual_band))
        return true;
    if(lam < Scalar(0))
        return false;
    return b == -std::numeric_limits<Scalar>::infinity() || a.dot(x) - b <= claim_band(a, b, x, x0, tol, normwise);
}

// The evaluated residual G x + d - A^T lambda carries rounding of order (n + m) epsilon times
// |G| |x| + |d| + |A^T| |lambda| per row (Higham 2002, Section 3.5), which a band on the norms misses where those
// terms cancel. That rounding is admitted up to ten times the OSQP dual residual test (Stellato et al. 2020,
// Section 3.3), and the band is never below dual_band.
template <typename Scalar, typename DerivedA, typename DerivedH, typename DerivedD, typename DerivedX, typename DerivedL, typename DerivedR>
bool stationarity_within(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedH>& G, const Eigen::MatrixBase<DerivedD>& d,
                         const Eigen::MatrixBase<DerivedX>& x, const Eigen::MatrixBase<DerivedL>& lam, const Eigen::MatrixBase<DerivedR>& residual,
                         Scalar tol, Scalar dual_band, Scalar atl_inf)
{
    Scalar gx = Scalar(0);
    for(Eigen::Index j = 0; j < x.size(); ++j)
        gx = std::max(gx, std::abs(G.row(j).dot(x)));
    const Scalar cap = Scalar(10) * tol * (Scalar(1) + std::max({gx, d.template lpNorm<Eigen::Infinity>(), atl_inf}));
    const Scalar k = Scalar(x.size() + lam.size()) * std::numeric_limits<Scalar>::epsilon();
    for(Eigen::Index j = 0; j < x.size(); ++j)
    {
        const Scalar terms = G.row(j).cwiseAbs().dot(x.cwiseAbs()) + std::abs(d[j]) + A.col(j).cwiseAbs().dot(lam.cwiseAbs());
        if(!(std::abs(residual[j]) <= std::max(dual_band, std::min(k * terms, cap))))
            return false;
    }
    return true;
}

template <typename Scalar, typename DerivedA, typename DerivedB, typename DerivedH, typename DerivedD, typename DerivedS, typename DerivedX,
          typename DerivedG, typename DerivedL, typename DerivedW>
bool terminal_kkt_holds(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b, const Eigen::MatrixBase<DerivedH>& G,
                        const Eigen::MatrixBase<DerivedD>& d, const Eigen::MatrixBase<DerivedS>& x0, const Eigen::MatrixBase<DerivedX>& x,
                        const Eigen::MatrixBase<DerivedG>& g, const Eigen::MatrixBase<DerivedL>& lambda, std::int32_t m_eq, std::int32_t m_total,
                        Scalar tol, Eigen::MatrixBase<DerivedW>& scratch)
{
    const auto lam = lambda.head(m_total);
    if(!(x.allFinite() && g.allFinite() && lam.allFinite()))
        return false;
    const Scalar normwise = normwise_claim_band(A, b, x, m_total, tol);
    if(!terminal_claim_primal_within(A, b, x, x0, m_eq, m_total, tol, normwise))
        return false;
    auto residual = scratch.head(x.size());
    residual.noalias() = A.topRows(m_total).transpose() * lam;
    const Scalar atl_inf = residual.template lpNorm<Eigen::Infinity>();
    const Scalar dual_band = tol * (Scalar(1) + std::max(g.template lpNorm<Eigen::Infinity>(), atl_inf));
    for(std::int32_t i = m_eq; i < m_total; ++i)
        if(!inequality_multiplier_holds(A.row(i), b[i], x, x0, lam[i], tol, dual_band, normwise))
            return false;
    residual = g - residual;
    return stationarity_within(A.topRows(m_total), G, d, x, lam, residual, tol, dual_band, atl_inf);
}

}

#endif
