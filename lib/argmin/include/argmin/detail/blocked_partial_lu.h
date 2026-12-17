#ifndef HPP_GUARD_ARGMIN_DETAIL_BLOCKED_PARTIAL_LU_H
#define HPP_GUARD_ARGMIN_DETAIL_BLOCKED_PARTIAL_LU_H

#include "argmin/detail/caller_blocking.h"

#include <Eigen/LU>
#include <Eigen/Core>

#include <algorithm>

namespace argmin::detail
{

// Eigen's PartialPivLU::compute and partial_lu_impl::blocked_lu (LU/PartialPivLU.h, unchanged from 3.4 to 5) with
// Eigen's operations in Eigen's order, so the factor is bit-identical; the panel solves and trailing updates pack into
// the caller's workspace instead of Eigen's stack or heap buffers.
template <typename MatrixType>
class blocked_partial_lu : public Eigen::PartialPivLU<MatrixType>
{
    using base = Eigen::PartialPivLU<MatrixType>;
    using Scalar = typename MatrixType::Scalar;
    using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
    using pivot_index = typename base::TranspositionType::StorageIndex;
    using impl = Eigen::internal::partial_lu_impl<Scalar, Eigen::ColMajor, pivot_index, Eigen::Dynamic>;
    using block_ref = typename impl::BlockType;
    using pivot_ref = Eigen::Ref<Eigen::Matrix<pivot_index, Eigen::Dynamic, 1>>;

    static_assert(MatrixType::RowsAtCompileTime == Eigen::Dynamic && MatrixType::ColsAtCompileTime == Eigen::Dynamic && !(MatrixType::Flags & Eigen::RowMajorBit));

public:
    using base::base;

    // The input is copied before the workspace is written, so the two may share storage.
    template <typename InputType, typename Storage>
    void compute(const Eigen::EigenBase<InputType>& matrix, Storage& workspace)
    {
        static_assert(!Eigen::NumTraits<Scalar>::IsInteger);
        this->m_lu = matrix.derived();
        this->m_l1_norm = this->m_lu.cols() > 0 ? this->m_lu.cwiseAbs().colwise().sum().maxCoeff() : RealScalar(0);
        const Eigen::Index size = this->m_lu.rows();
        this->m_rowsTranspositions.resize(size);
        pivot_index transpositions = 0;
        if(size > 0)
        {
            block_ref lu(this->m_lu);
            factor(lu, pivot_ref(this->m_rowsTranspositions.indices()), transpositions, 256, workspace);
        }
        this->m_det_p = (transpositions % 2) ? -1 : 1;
        this->m_p = this->m_rowsTranspositions;
        this->m_isInitialized = true;
    }

private:
    template <typename Storage>
    static Eigen::Index factor(block_ref& lu, pivot_ref pivots, pivot_index& transpositions, Eigen::Index max_block, Storage& workspace)
    {
        const Eigen::Index size = std::min(lu.rows(), lu.cols());
        if(size <= impl::UnBlockedBound)
            return impl::unblocked_lu(lu, pivots.data(), transpositions);
        Eigen::Index block = size / 8;
        block = (block / 16) * 16;
        block = std::min(std::max(block, Eigen::Index(8)), max_block);
        transpositions = 0;
        Eigen::Index first_zero_pivot = -1;
        for(Eigen::Index k = 0; k < size; k += block)
        {
            const Eigen::Index ret = factor_panel(lu, pivots, transpositions, k, std::min(size - k, block), workspace);
            if(ret >= 0 && first_zero_pivot == -1)
                first_zero_pivot = k + ret;
        }
        return first_zero_pivot;
    }

    template <typename Storage>
    static Eigen::Index factor_panel(block_ref& lu, pivot_ref pivots, pivot_index& transpositions, Eigen::Index k, Eigen::Index bs, Storage& workspace)
    {
        const Eigen::Index rows = lu.rows();
        const Eigen::Index trows = rows - k - bs;
        const Eigen::Index tsize = std::min(rows, lu.cols()) - k - bs;
        block_ref A_0 = lu.block(0, 0, rows, k);
        block_ref A_2 = lu.block(0, k + bs, rows, tsize);
        block_ref panel = lu.block(k, k, trows + bs, bs);
        pivot_index in_panel;
        const Eigen::Index ret = factor(panel, pivots.segment(k, bs), in_panel, 16, workspace);
        transpositions += in_panel;
        for(Eigen::Index i = k; i < k + bs; ++i)
        {
            const Eigen::Index piv = (pivots[i] += Eigen::internal::convert_index<pivot_index>(k));
            A_0.row(i).swap(A_0.row(piv));
        }
        if(trows)
        {
            for(Eigen::Index i = k; i < k + bs; ++i)
                A_2.row(i).swap(A_2.row(pivots[i]));
            block_ref A12 = lu.block(k, k + bs, bs, tsize);
            solve_unit_lower_in_place(block_ref(lu.block(k, k, bs, bs)), A12, workspace);
            accumulate_product<true>(block_ref(lu.block(k + bs, k + bs, trows, tsize)), block_ref(lu.block(k + bs, k, trows, bs)), A12, workspace);
        }
        return ret;
    }
};

}

#endif
