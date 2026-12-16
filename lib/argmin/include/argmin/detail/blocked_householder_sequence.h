#ifndef HPP_GUARD_ARGMIN_DETAIL_BLOCKED_HOUSEHOLDER_SEQUENCE_H
#define HPP_GUARD_ARGMIN_DETAIL_BLOCKED_HOUSEHOLDER_SEQUENCE_H

#include "argmin/detail/blocked_householder.h"

#include <Eigen/Core>

#include <algorithm>
#include <type_traits>

namespace argmin::detail
{

// Eigen 3.4 HouseholderSequence::applyThisOnTheLeft (Householder/HouseholderSequence.h) of qr.householderQ() on dst.
// Under 48 reflectors or on one column Eigen's unblocked path runs as it is; the blocked branch is transcribed with
// its block reflectors in the caller's workspace.
template <typename QR, typename Dest, typename Workspace, typename Storage>
void apply_householder_sequence_on_the_left(const QR& qr, Dest& dst, Workspace& workspace, block_reflector_workspace<Storage>& ws, bool input_is_identity = false)
{
    constexpr Eigen::Index max_block = 48;
    const auto& vectors = qr.matrixQR();
    const Eigen::Index length = vectors.diagonalSize();
    if(length < max_block || dst.cols() <= 1)
    {
        qr.householderQ().applyThisOnTheLeft(dst, workspace, input_is_identity);
        return;
    }
    using sub_vectors_type = Eigen::Block<std::remove_cvref_t<decltype(vectors)>, Eigen::Dynamic, Eigen::Dynamic>;
    const Eigen::Index rows = vectors.rows();
    const Eigen::Index block_size = length < 2 * max_block ? (length + 1) / 2 : max_block;
    for(Eigen::Index i = 0; i < length; i += block_size)
    {
        const Eigen::Index end = length - i;
        const Eigen::Index k = std::max<Eigen::Index>(0, end - block_size);
        const Eigen::Index width = end - k;
        const Eigen::Index dst_start = dst.rows() - rows + k;
        sub_vectors_type block_vectors(vectors.const_cast_derived(), k, k, rows - k, width);
        Eigen::Block<Dest, Eigen::Dynamic, Eigen::Dynamic> block_dst(dst, dst_start, input_is_identity ? dst_start : 0, rows - k, input_is_identity ? rows - k : dst.cols());
        apply_block_reflector_on_the_left(block_dst, block_vectors, qr.hCoeffs().conjugate().segment(k, width), true, ws);
    }
}

}

#endif
