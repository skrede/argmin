#ifndef HPP_GUARD_ARGMIN_DETAIL_LEADING_LDLT_H
#define HPP_GUARD_ARGMIN_DETAIL_LEADING_LDLT_H

#include "argmin/types.h"

#include <Eigen/Core>
#include <Eigen/Cholesky>

#include <cmath>
#include <limits>

namespace argmin::detail
{

// Eigen's LDLT::compute and LDLT::_solve_impl_transposed (Cholesky/LDLT.h, unchanged from 3.4 to 5) with Eigen's
// operations in Eigen's order, over the leading size x size block of the decomposition's own storage. The storage keeps
// the order it was constructed for, so a smaller order does not reallocate it.
template <typename MatrixType>
class leading_ldlt : public defined_decomposition<Eigen::LDLT<MatrixType>>
{
    using Scalar = typename MatrixType::Scalar;
    using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
    using StorageIndex = typename Eigen::LDLT<MatrixType>::TranspositionType::StorageIndex;
    using matrix_map = Eigen::Map<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>, Eigen::AlignedMax>;
    using const_matrix_map = Eigen::Map<const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>, Eigen::AlignedMax>;
    using index_map = Eigen::Map<Eigen::Matrix<StorageIndex, Eigen::Dynamic, 1>>;

    // The kernel reads only these members of a transposition sequence; Eigen's own Map of one is read-only.
    struct transposition_view
    {
        using StorageIndex = typename leading_ldlt::StorageIndex;

        void setIdentity()
        {
            for(StorageIndex i = 0; i < indices.size(); ++i)
                indices.coeffRef(i) = i;
        }

        StorageIndex& coeffRef(Eigen::Index i) { return indices.coeffRef(i); }

        index_map indices;
    };

public:
    using defined_decomposition<Eigen::LDLT<MatrixType>>::defined_decomposition;

    template <typename Input>
    void compute_leading(const Eigen::MatrixBase<Input>& a)
    {
        static_assert(!Eigen::NumTraits<Scalar>::IsInteger);
        const Eigen::Index size = a.rows();
        if(this->m_matrix.rows() < size)
            reserve(size);
        matrix_map matrix(this->m_matrix.data(), size, size);
        matrix = a.derived();
        this->m_l1_norm = lower_l1_norm(matrix);
        transposition_view transpositions{index_map(this->m_transpositions.indices().data(), size)};
        this->m_isInitialized = false;
        Eigen::Map<Eigen::Matrix<Scalar, Eigen::Dynamic, 1>, Eigen::AlignedMax> temporary(this->m_temporary.data(), size);
        this->m_sign = Eigen::internal::ZeroSign;
        const bool ok = Eigen::internal::ldlt_inplace<Eigen::Lower>::unblocked(matrix, transpositions, temporary, this->m_sign);
        this->m_info = ok ? Eigen::Success : Eigen::NumericalIssue;
        this->m_isInitialized = true;
    }

    template <typename Rhs, typename Dst>
    void solve_leading(const Eigen::MatrixBase<Rhs>& rhs, Eigen::MatrixBase<Dst>& dst) const
    {
        const Eigen::Index size = rhs.rows();
        const const_matrix_map matrix(this->m_matrix.data(), size, size);
        dst = rhs;
        swap_rows(dst, size, false);
        matrix.template triangularView<Eigen::UnitLower>().solveInPlace(dst);
        const RealScalar tolerance = (std::numeric_limits<RealScalar>::min)();
        for(Eigen::Index i = 0; i < size; ++i)
        {
            if(std::abs(matrix.coeff(i, i)) > tolerance)
                dst.row(i) /= matrix.coeff(i, i);
            else
                dst.row(i).setZero();
        }
        matrix.template triangularView<Eigen::UnitLower>().transpose().solveInPlace(dst);
        swap_rows(dst, size, true);
    }

private:
    void reserve(Eigen::Index size)
    {
        this->m_matrix.resize(size, size);
        this->m_transpositions.resize(size);
        this->m_temporary.resize(size);
    }

    static RealScalar lower_l1_norm(const matrix_map& matrix)
    {
        const Eigen::Index size = matrix.rows();
        RealScalar norm(0);
        for(Eigen::Index col = 0; col < size; ++col)
        {
            const RealScalar abs_col_sum = matrix.col(col).tail(size - col).template lpNorm<1>() + matrix.row(col).head(col).template lpNorm<1>();
            if(abs_col_sum > norm)
                norm = abs_col_sum;
        }
        return norm;
    }

    template <typename Dst>
    void swap_rows(Eigen::MatrixBase<Dst>& dst, Eigen::Index size, bool transposed) const
    {
        const Eigen::Map<const Eigen::Matrix<StorageIndex, Eigen::Dynamic, 1>> indices(this->m_transpositions.indices().data(), size);
        for(Eigen::Index step = 0; step < size; ++step)
        {
            const Eigen::Index k = transposed ? size - 1 - step : step;
            const Eigen::Index j = indices[k];
            if(j != k)
                dst.row(k).swap(dst.row(j));
        }
    }
};

}

#endif
