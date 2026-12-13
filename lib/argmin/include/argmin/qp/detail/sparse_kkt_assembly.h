#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_KKT_ASSEMBLY_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_KKT_ASSEMBLY_H

// The lower triangle of the quasi-definite KKT matrix [[P + sigma I, A^T], [A, -diag(rho)^-1]], and the position of
// each trailing diagonal entry in its compressed value array.

#include <Eigen/SparseCore>

#include <vector>
#include <cstddef>
#include <cstdint>

namespace argmin::detail
{

template <class Scalar, class Index>
using column_major_sparse = Eigen::SparseMatrix<Scalar, Eigen::ColMajor, Index>;

// P arrives full symmetric, so only its lower triangle is taken. Every leading row gets a sigma entry, so the pattern
// stays independent of P's diagonal fill.
template <class Scalar, class Index>
inline void assemble_lower_kkt(const column_major_sparse<Scalar, Index>& P, const column_major_sparse<Scalar, Index>& A, Scalar sigma, const std::vector<Scalar>& rho_inv,
                               column_major_sparse<Scalar, Index>& K)
{
    const std::int32_t n = static_cast<std::int32_t>(P.rows());
    const std::int32_t m = static_cast<std::int32_t>(A.rows());
    std::vector<Eigen::Triplet<Scalar, Index>> triplets;
    triplets.reserve(static_cast<std::size_t>(P.nonZeros() + A.nonZeros() + n + m));
    for(std::int32_t j = 0; j < n; ++j)
        for(typename column_major_sparse<Scalar, Index>::InnerIterator it(P, j); it; ++it)
            if(it.row() >= j)
                triplets.emplace_back(static_cast<Index>(it.row()), static_cast<Index>(j), it.value());
    for(std::int32_t i = 0; i < n; ++i)
        triplets.emplace_back(static_cast<Index>(i), static_cast<Index>(i), sigma);
    for(std::int32_t j = 0; j < n; ++j)
        for(typename column_major_sparse<Scalar, Index>::InnerIterator it(A, j); it; ++it)
            triplets.emplace_back(static_cast<Index>(n + it.row()), static_cast<Index>(j), it.value());
    for(std::int32_t i = 0; i < m; ++i)
        triplets.emplace_back(static_cast<Index>(n + i), static_cast<Index>(n + i), -rho_inv[static_cast<std::size_t>(i)]);
    K.setFromTriplets(triplets.begin(), triplets.end());
    K.makeCompressed();
}

// The slots stay valid while the compressed pattern is fixed, which makes a rho update a values-only write. False when
// a trailing diagonal entry is missing from the pattern.
template <class Scalar, class Index>
inline bool locate_dual_diagonal(const column_major_sparse<Scalar, Index>& K, std::int32_t n, std::int32_t m, std::vector<std::int32_t>& slots)
{
    slots.assign(static_cast<std::size_t>(m), -1);
    const Index* outer = K.outerIndexPtr();
    const Index* inner = K.innerIndexPtr();
    for(std::int32_t i = 0; i < m; ++i)
    {
        const Index col = static_cast<Index>(n + i);
        for(Index k = outer[col]; k < outer[col + 1]; ++k)
            if(inner[k] == col)
            {
                slots[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(k);
                break;
            }
        if(slots[static_cast<std::size_t>(i)] < 0)
            return false;
    }
    return true;
}

}

#endif
