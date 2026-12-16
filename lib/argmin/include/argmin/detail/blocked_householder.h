#ifndef HPP_GUARD_ARGMIN_DETAIL_BLOCKED_HOUSEHOLDER_H
#define HPP_GUARD_ARGMIN_DETAIL_BLOCKED_HOUSEHOLDER_H

#include <Eigen/QR>
#include <Eigen/Core>

#include <memory>
#include <cassert>
#include <cstddef>
#include <algorithm>

namespace argmin::detail
{

// Caller storage for one block reflector application: the triangular factor T, V^H A and T V^H A. Each holds at least
// n x n coefficients, n the order of the factorized matrix.
template <typename Storage>
struct block_reflector_workspace
{
    Storage& factor;
    Storage& product;
    Storage& update;
};

// Eigen allocates T at its default alignment and the row updates that build T peel to their addresses, so T is placed
// on the same boundary.
template <typename Storage>
Eigen::Map<Eigen::Matrix<typename Storage::Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> triangular_factor_in(Storage& storage, Eigen::Index size)
{
    using Scalar = typename Storage::Scalar;
    using factor_type = Eigen::Map<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
    constexpr std::size_t alignment = std::max<std::size_t>(EIGEN_DEFAULT_ALIGN_BYTES, alignof(Scalar));
    void* data = storage.data();
    std::size_t space = static_cast<std::size_t>(storage.size()) * sizeof(Scalar);
    data = std::align(alignment, static_cast<std::size_t>(size * size) * sizeof(Scalar), data, space);
    assert(data != nullptr && "block reflector workspace too small for the triangular factor");
    return factor_type(static_cast<Scalar*>(data), size, size);
}

// Eigen 3.4 apply_block_householder_on_the_left (Householder/BlockHouseholder.h) with Eigen's operations in Eigen's
// order, so the result is bit-identical; T, V^H A and the aliasing T V^H A go into the caller's workspace.
template <typename MatrixType, typename VectorsType, typename CoeffsType, typename Storage>
void apply_block_reflector_on_the_left(MatrixType& mat, const VectorsType& vectors, const CoeffsType& coeffs, bool forward, block_reflector_workspace<Storage>& ws)
{
    using Scalar = typename MatrixType::Scalar;
    constexpr Eigen::StorageOptions order = (VectorsType::MaxColsAtCompileTime == 1 && MatrixType::MaxColsAtCompileTime != 1) ? Eigen::RowMajor : Eigen::ColMajor;
    using product_type = Eigen::Matrix<Scalar, VectorsType::ColsAtCompileTime, MatrixType::ColsAtCompileTime, order, VectorsType::MaxColsAtCompileTime, MatrixType::MaxColsAtCompileTime>;
    const Eigen::Index vector_count = vectors.cols();
    assert(ws.product.size() >= vector_count * mat.cols() && ws.update.size() >= vector_count * mat.cols());
    auto T = triangular_factor_in(ws.factor, vector_count);
    if(forward)
        Eigen::internal::make_block_householder_triangular_factor(T, vectors, coeffs);
    else
        Eigen::internal::make_block_householder_triangular_factor(T, vectors, coeffs.conjugate());
    const Eigen::TriangularView<const VectorsType, Eigen::UnitLower> V(vectors);
    Eigen::Map<product_type> product(ws.product.data(), vector_count, mat.cols());
    product.noalias() = V.adjoint() * mat;
    using update_type = typename decltype(T.template triangularView<Eigen::Upper>() * product)::PlainObject;
    Eigen::Map<update_type> update(ws.update.data(), vector_count, mat.cols());
    if(forward)
        update.noalias() = T.template triangularView<Eigen::Upper>() * product;
    else
        update.noalias() = T.template triangularView<Eigen::Upper>().adjoint() * product;
    mat.noalias() -= V * update;
}

// Eigen 3.4 HouseholderQR::compute and householder_qr_inplace_blocked (QR/HouseholderQR.h), panel by 48-column panel,
// with the trailing update's block reflector in caller storage. The packed factor stays where Eigen keeps it.
template <typename MatrixType>
class blocked_householder_qr : public Eigen::HouseholderQR<MatrixType>
{
public:
    using Eigen::HouseholderQR<MatrixType>::HouseholderQR;

    template <typename InputType, typename Storage>
    void compute(const Eigen::EigenBase<InputType>& matrix, block_reflector_workspace<Storage>& ws)
    {
        static_assert(!Eigen::NumTraits<typename MatrixType::Scalar>::IsInteger);
        this->m_qr = matrix.derived();
        const Eigen::Index rows = this->m_qr.rows();
        const Eigen::Index cols = this->m_qr.cols();
        const Eigen::Index size = std::min(rows, cols);
        this->m_hCoeffs.resize(size);
        this->m_temp.resize(cols);
        factor_panels(rows, cols, size, ws);
        this->m_isInitialized = true;
    }

private:
    template <typename Storage>
    void factor_panels(Eigen::Index rows, Eigen::Index cols, Eigen::Index size, block_reflector_workspace<Storage>& ws)
    {
        using block_type = Eigen::Block<MatrixType, Eigen::Dynamic, Eigen::Dynamic>;
        using coeffs_type = typename Eigen::HouseholderQR<MatrixType>::HCoeffsType;
        const Eigen::Index block_size = std::min<Eigen::Index>(48, size);
        for(Eigen::Index k = 0; k < size; k += block_size)
        {
            const Eigen::Index width = std::min(size - k, block_size);
            const Eigen::Index trailing_cols = cols - k - width;
            const Eigen::Index panel_rows = rows - k;
            block_type panel = this->m_qr.block(k, k, panel_rows, width);
            Eigen::Block<coeffs_type, Eigen::Dynamic, 1> panel_coeffs = this->m_hCoeffs.segment(k, width);
            Eigen::internal::householder_qr_inplace_unblocked(panel, panel_coeffs, this->m_temp.data());
            if(trailing_cols)
            {
                block_type trailing = this->m_qr.block(k, k + width, panel_rows, trailing_cols);
                apply_block_reflector_on_the_left(trailing, panel, panel_coeffs, false, ws);
            }
        }
    }
};

}

#endif
