#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_NULL_SPACE_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_NULL_SPACE_H

#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/blocked_householder_sequence.h"

#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

// Refactorized when the Givens-updated factor is stale and periodically against the updates' accumulated drift.
// A_W^T (n x m) is padded with (n - m) zero columns to a fixed n x n input. A zero column yields an identity Householder
// reflector, so Q and the first m columns of R are bit-identical to factorizing A_W^T alone, while the constant shape
// reuses the decomposition storage (no resize realloc).
template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::full_qr_factorize(const Eigen::Ref<const constraint_matrix>& A_W, std::int32_t n, std::int32_t m)
{
    qr_full_in_.setZero(n, n);
    qr_full_in_.leftCols(m) = A_W.transpose();
    // The subproblem writes each of these before it reads it, so they are free while the factor is formed.
    block_reflector_workspace<n_square_matrix> reflectors{ZtGZ_, ZtG_, ZtGZ_padded_};
    qr_full_.compute(qr_full_in_, reflectors);
    Q_explicit_.setIdentity(n, n);
    apply_householder_sequence_on_the_left(qr_full_, Q_explicit_, residual_, reflectors);
    R_.topLeftCorner(n, m).setZero();
    // matrixQR() returns the decomposition's internal matrix by const reference; a copy would materialize a full n x n
    // heap matrix every refactorization.
    const auto& R_upper = qr_full_.matrixQR();
    for(std::int32_t j = 0; j < m; ++j)
        for(std::int32_t i = 0; i <= j && i < n; ++i)
            R_(i, j) = R_upper(i, j);
    qr_valid_ = true;
    givens_update_count_ = 0;
}

}

#endif
