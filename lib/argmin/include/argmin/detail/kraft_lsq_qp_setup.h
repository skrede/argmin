#ifndef HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_SETUP_H
#define HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_SETUP_H

#include <Eigen/Core>
#include <Eigen/Cholesky>

#include <cstdint>

namespace argmin::detail
{

template <typename Scalar, int N>
std::int32_t finite_count(const Eigen::Vector<Scalar, N>& v)
{
    return static_cast<std::int32_t>(v.array().isFinite().count());
}

// Casts min 0.5 p^T B p + g^T p as min 0.5 ||E p - f||^2 through B = L L^T: E = L^T and f = -L^{-1} g, from E^T f = -g.
// f = -B^{-1} g would shrink the step by an extra L^{-T}. False when B is not positive definite. Declared inline because
// GCC otherwise inlines it later than the body it replaced, which moves the fixed-size results in the last bits.
template <typename Scalar, int N>
inline bool kraft_least_squares_cast(const Eigen::Matrix<Scalar, N, N>& B, const Eigen::Vector<Scalar, N>& g, Eigen::Matrix<Scalar, N, N>& E, Eigen::Vector<Scalar, N>& f)
{
    Eigen::LLT<Eigen::Matrix<Scalar, N, N>> llt(B);
    if(llt.info() != Eigen::Success)
        return false;
    const std::int32_t n = static_cast<std::int32_t>(B.rows());
    if(E.rows() != n || E.cols() != n) E.resize(n, n);
    if(f.size() != n) f.resize(n);
    // The lower triangle of the factorization's own storage is L; reading it in place avoids a dense copy of L.
    const auto& LM = llt.matrixLLT();
    E.setZero();
    for(std::int32_t i = 0; i < n; ++i)
        for(std::int32_t j = i; j < n; ++j)
            E(i, j) = LM(j, i);
    f = -LM.template triangularView<Eigen::Lower>().solve(g);
    return true;
}

}

#endif
