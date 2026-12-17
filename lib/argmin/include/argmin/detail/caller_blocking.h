#ifndef HPP_GUARD_ARGMIN_DETAIL_CALLER_BLOCKING_H
#define HPP_GUARD_ARGMIN_DETAIL_CALLER_BLOCKING_H

#include <Eigen/Core>

#include <memory>
#include <cstddef>
#include <algorithm>
#include <type_traits>

namespace argmin::detail
{

// Eigen's level-3 packing buffers carved from caller storage, at the cache block sizes gemm_blocking_space computes
// (products/GeneralMatrixMatrix.h, unchanged from 3.4 to 5), so Eigen's kernels run with Eigen's own blocking.
template <typename Scalar>
class caller_blocking : public Eigen::internal::level3_blocking<Scalar, Scalar>
{
public:
    template <int KcFactor>
    static caller_blocking eigen_sizes(Eigen::Index rows, Eigen::Index cols, Eigen::Index depth, bool l3_blocking)
    {
        caller_blocking b;
        b.m_mc = rows;
        b.m_nc = cols;
        b.m_kc = depth;
        Eigen::Index n = cols;
        Eigen::internal::computeProductBlockingSizes<Scalar, Scalar, KcFactor>(b.m_kc, b.m_mc, l3_blocking ? b.m_nc : n);
        return b;
    }

    template <typename Storage>
    bool bind(Storage& storage, std::size_t size_a, std::size_t size_b)
    {
        constexpr std::size_t alignment = std::max<std::size_t>(EIGEN_DEFAULT_ALIGN_BYTES, alignof(Scalar));
        void* data = storage.data();
        std::size_t space = static_cast<std::size_t>(storage.size()) * sizeof(Scalar);
        if(!std::align(alignment, size_a * sizeof(Scalar), data, space))
            return false;
        this->m_blockA = static_cast<Scalar*>(data);
        data = this->m_blockA + size_a;
        space -= size_a * sizeof(Scalar);
        if(!std::align(alignment, size_b * sizeof(Scalar), data, space))
            return false;
        this->m_blockB = static_cast<Scalar*>(data);
        return true;
    }
};

// The sequential branch of gemm_functor over general_matrix_matrix_product::run, as scaleAndAddTo reaches it.
template <bool Subtract, typename Dst, typename Lhs, typename Rhs, typename Storage>
bool packed_product(Dst& dst, const Lhs& a_lhs, const Rhs& a_rhs, Storage& storage)
{
    using Scalar = typename Dst::Scalar;
    using lhs_traits = Eigen::internal::blas_traits<Lhs>;
    using rhs_traits = Eigen::internal::blas_traits<Rhs>;
    caller_blocking<Scalar> blocking = caller_blocking<Scalar>::template eigen_sizes<1>(dst.rows(), dst.cols(), a_lhs.cols(), true);
    const std::size_t kc = static_cast<std::size_t>(blocking.kc());
    if(!blocking.bind(storage, kc * static_cast<std::size_t>(std::min(dst.rows(), blocking.mc())), kc * static_cast<std::size_t>(std::min(dst.cols(), blocking.nc()))))
        return false;
    const auto& lhs = lhs_traits::extract(a_lhs);
    const auto& rhs = rhs_traits::extract(a_rhs);
    constexpr int lhs_order = (std::remove_cvref_t<decltype(lhs)>::Flags & Eigen::RowMajorBit) ? Eigen::RowMajor : Eigen::ColMajor;
    constexpr int rhs_order = (std::remove_cvref_t<decltype(rhs)>::Flags & Eigen::RowMajorBit) ? Eigen::RowMajor : Eigen::ColMajor;
    using gemm = Eigen::internal::
        general_matrix_matrix_product<Eigen::Index, Scalar, lhs_order, bool(lhs_traits::NeedToConjugate), Scalar, rhs_order, bool(rhs_traits::NeedToConjugate), Eigen::ColMajor, Dst::InnerStrideAtCompileTime>;
    const Scalar alpha = Eigen::internal::combine_scalar_factors(Scalar(Subtract ? -1 : 1), a_lhs, a_rhs);
    gemm::run(dst.rows(), dst.cols(), lhs.cols(), &lhs.coeffRef(0, 0), lhs.outerStride(), &rhs.coeffRef(0, 0), rhs.outerStride(), &dst.coeffRef(0, 0), dst.innerStride(), dst.outerStride(), alpha, blocking);
    return true;
}

// dst.noalias() += a_lhs * a_rhs (or -=) as generic_product_impl<..., GemmProduct>::addTo / subTo dispatches it: the
// coefficient-based, empty and matrix-vector branches and every other product kind run as Eigen's own expression; the
// matrix-matrix kernel packs into storage, or runs as Eigen's expression when the buffers do not fit.
template <bool Subtract, typename Dst, typename Lhs, typename Rhs, typename Storage>
void accumulate_product(Dst&& dst, const Lhs& a_lhs, const Rhs& a_rhs, Storage& storage)
{
    using dst_type = std::remove_cvref_t<Dst>;
    constexpr bool gemm = static_cast<int>(Eigen::internal::product_type<Lhs, Rhs>::value) == static_cast<int>(Eigen::GemmProduct) && !(dst_type::Flags & Eigen::RowMajorBit) &&
                          (dst_type::MaxRowsAtCompileTime == Eigen::Dynamic || dst_type::MaxColsAtCompileTime == Eigen::Dynamic);
    if constexpr(gemm)
    {
        const bool lazy = a_rhs.rows() + dst.rows() + dst.cols() < EIGEN_GEMM_TO_COEFFBASED_THRESHOLD && a_rhs.rows() > 0;
        const bool narrow = a_lhs.cols() == 0 || a_lhs.rows() == 0 || a_rhs.cols() == 0 || dst.cols() == 1 || dst.rows() == 1;
        if(!lazy && !narrow && packed_product<Subtract>(dst, a_lhs, a_rhs, storage))
            return;
    }
    if constexpr(Subtract)
        dst.noalias() -= a_lhs * a_rhs;
    else
        dst.noalias() += a_lhs * a_rhs;
}

// triangular_solver_selector's matrix branch (SolveTriangular.h) of tri.triangularView<UnitLower>().solveInPlace(other)
// on column-major operands, packing into storage, or Eigen's own solve when the buffers do not fit.
template <typename Tri, typename Other, typename Storage>
void solve_unit_lower_in_place(const Tri& tri, Other& other, Storage& storage)
{
    using Scalar = typename Other::Scalar;
    static_assert(!(Tri::Flags & Eigen::RowMajorBit) && !(Other::Flags & Eigen::RowMajorBit));
    if(tri.cols() == 0 || other.size() == 0)
        return;
    const Eigen::Index size = tri.rows();
    caller_blocking<Scalar> blocking = caller_blocking<Scalar>::template eigen_sizes<4>(other.rows(), other.cols(), size, false);
    const std::size_t kc = static_cast<std::size_t>(blocking.kc());
    if(!blocking.bind(storage, kc * static_cast<std::size_t>(std::min(size, blocking.mc())), kc * static_cast<std::size_t>(other.cols())))
    {
        tri.template triangularView<Eigen::UnitLower>().solveInPlace(other);
        return;
    }
    using trsm = Eigen::internal::triangular_solve_matrix<Scalar, Eigen::Index, Eigen::OnTheLeft, Eigen::UnitLower, false, Eigen::ColMajor, Eigen::ColMajor, Other::InnerStrideAtCompileTime>;
    trsm::run(size, other.cols(), &tri.coeffRef(0, 0), tri.outerStride(), &other.coeffRef(0, 0), other.innerStride(), other.outerStride(), blocking);
}

}

#endif
