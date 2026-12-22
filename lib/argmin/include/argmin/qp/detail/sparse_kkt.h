#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_KKT_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_KKT_H

// Assembly and factorization of the full quasi-definite KKT matrix
//
//   K = [[ P + sigma*I,      A^T        ],
//        [ A,           -diag(rho)^-1   ]]
//
// used by the sparse operator-splitting QP solver. Only the lower triangle is
// stored; the leading block is positive definite and the trailing block is
// negative definite, so K is quasi-definite and therefore indefinite.
//
// Eigen documents its simplicial LDL^T decomposition for symmetric positive
// definite input, whereas this matrix is indefinite: the reliance is deliberate
// and rests on quasi-definite matrices being strongly factorizable under any
// symmetric permutation (Vanderbei 1995), together with the fact that the
// simplicial decomposition performs no pivoting and therefore computes an
// LDL^T with sign-indefinite D -- the same no-pivot factorization the reference
// implementation of the algorithm uses. Because that is off Eigen's documented
// contract it is verified by an in-tree numeric witness rather than assumed,
// and the single factorization_type alias below is the one site at which the
// decomposition would be swapped for a general sparse LU should the witness
// ever fail.
//
// Reference: Vanderbei (1995), "Symmetric quasi-definite matrices," SIAM J.
//            Optim. 5(1):100-113; Stellato, Banjac, Goulart, Bemporad, Boyd
//            (2020), "OSQP: An operator splitting solver for quadratic
//            programs," Math. Prog. Comp. 12:637-672, Section 5.

#include "argmin/qp/detail/reset_on_move_flag.h"
#include "argmin/qp/detail/sparse_kkt_assembly.h"
#include "argmin/qp/detail/sparse_ldlt_refactor.h"

#include "argmin/types.h"

#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <Eigen/OrderingMethods>

#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace argmin::detail
{

template <typename Scalar>
class sparse_kkt
{
public:
    using sparse_type = Eigen::SparseMatrix<Scalar, Eigen::ColMajor>;
    using index_type = typename sparse_type::StorageIndex;
    using factorization_type =
        Eigen::SimplicialLDLT<sparse_type, Eigen::Lower, Eigen::AMDOrdering<index_type>>;
    using ordering_type = Eigen::Matrix<index_type, Eigen::Dynamic, 1>;

    // Re-pose contract: analyze() may be called again with a DIFFERENT sparsity pattern, and it rebuilds the assembly,
    // the diagonal-slot table and the symbolic analysis. A slot table surviving a re-pose would silently corrupt the
    // value-array writes in refactorize(), so no prior state may persist. This is the only route by which the pattern
    // may change.
    bool analyze(const sparse_type& P, const sparse_type& A, Scalar sigma, const std::vector<Scalar>& rho_inv)
    {
        const std::int32_t n = static_cast<std::int32_t>(P.rows());
        const std::int32_t m = static_cast<std::int32_t>(A.rows());
        discard_analysis(n + m);
        if(static_cast<std::int32_t>(P.cols()) != n || static_cast<std::int32_t>(A.cols()) != n)
            return false;
        if(rho_inv.size() != static_cast<std::size_t>(m))
            return false;
        assemble_lower_kkt(P, A, sigma, rho_inv, *K_);
        if(!locate_dual_diagonal(*K_, n, m, diag_slot_))
            return false;
        ++symbolic_analyses_;
        ldlt_->analyze_twisted(*K_);
        if(ldlt_->info() != Eigen::Success || !ldlt_->twisted_diagonal_slots(static_cast<index_type>(n), m, twisted_slot_))
            return false;
        n_ = n;
        m_ = m;
        work_.resize(n + m);
        dinv_.resize(n + m);
        analyzed_ = true;
        return true;
    }

    // K_ and its twisted copy are compressed and their patterns are fixed for the lifetime of the analysis, so a rho
    // update is a values-only write through the slots captured in analyze() and no symbolic work is redone.
    bool refactorize(const std::vector<Scalar>& rho_inv)
    {
        factorized_ = false;
        if(!analyzed_ || rho_inv.size() != static_cast<std::size_t>(m_))
            return false;

        Scalar* values = K_->valuePtr();
        Scalar* twisted = ldlt_->twisted_values();
        for(std::size_t i = 0; i < rho_inv.size(); ++i)
        {
            values[diag_slot_[i]] = -rho_inv[i];
            twisted[twisted_slot_[i]] = -rho_inv[i];
        }

        ++numeric_factorizations_;
        ldlt_->refactor_twisted();
        factorized_ = ldlt_->info() == Eigen::Success;
        // A rho update recomputes D, so the cached reciprocal is refreshed here or solve_into would scale by the old
        // diagonal.
        if(factorized_)
            dinv_ = ldlt_->diagonal().cwiseInverse();
        return factorized_;
    }

    // Manual permuted LDL^T solve into pre-sized member scratch, faithful to Eigen's internal
    // SimplicialCholeskyBase::_solve_impl except that every step targets a reused buffer instead of a temporary:
    //   work = P * rhs; L y = work; work *= 1/D; L^T z = work; out = Pinv * work.
    // The final un-permute writes into the distinct out, which keeps it on Eigen's non-aliased scatter branch; an
    // in-place permutation would heap-allocate a mask every call. Given a warm factorization this allocates nothing.
    // Sizing out is a no-op on the warm resolve path, but it is the only place the polish sizes its solution vectors.
    void solve_into(const argmin::vector<Scalar>& rhs, argmin::vector<Scalar>& out) const
    {
        out.resize(rows());
        if(!ldlt_ || ldlt_->info() != Eigen::Success)
            return;
        // The guard for a fully diagonal factor (L == I) mirrors _solve_impl's own.
        const bool has_off_diagonal = ldlt_->matrixL().nestedExpression().nonZeros() > 0;

        work_ = ldlt_->permutationP() * rhs;
        if(has_off_diagonal)
            ldlt_->matrixL().solveInPlace(work_);
        work_.array() *= dinv_.array();
        if(has_off_diagonal)
            ldlt_->matrixU().solveInPlace(work_);
        out = ldlt_->permutationPinv() * work_;
    }

    const sparse_type& matrix() const
    {
        eigen_assert(K_ && "sparse_kkt::matrix() requires a prior analyze()");
        return *K_;
    }

    // Exposes the signs the factorization actually computed, which is the only
    // way to assert that the indefinite path was exercised.
    auto diagonal_factor() const
    {
        eigen_assert(ldlt_ && "sparse_kkt::diagonal_factor() requires a prior analyze()");
        return ldlt_->vectorD();
    }

    // Monotone across re-poses and never reset: the factor-once contract of the
    // owning solver is a statement about work performed over a lifetime, and a
    // counter that a re-pose zeroed could not express it.
    std::size_t symbolic_analyses() const { return symbolic_analyses_; }
    std::size_t numeric_factorizations() const { return numeric_factorizations_; }

    // Entry k of the order is the column of K eliminated k-th; the nonzeros are those of L below its unit diagonal.
    const ordering_type& pivot_order() const { return ldlt_->permutationPinv().indices(); }
    index_type factor_nonzeros() const { return analyzed_ ? ldlt_->factor_nonzeros() : index_type(0); }

    // The sizes follow analyzed_, so a moved-from instance reports none of the analysis that moved.
    std::int32_t rows() const { return analyzed_ ? n_ + m_ : 0; }
    std::int32_t primal_size() const { return analyzed_ ? n_ : 0; }
    std::int32_t dual_size() const { return analyzed_ ? m_ : 0; }
    bool analyzed() const { return analyzed_; }
    bool factorized() const { return factorized_; }

private:
    // Both are heap-boxed because Eigen 3.4's SparseMatrix has no move members and SimplicialLDLT
    // is not movable at all, so by-value members would make every owner copy on move or not move.
    std::unique_ptr<sparse_type> K_;
    std::unique_ptr<sparse_ldlt_refactor<factorization_type>> ldlt_;
    std::vector<std::int32_t> diag_slot_;
    std::vector<std::int32_t> twisted_slot_;
    // Resolve-path scratch, sized in analyze() and (dinv_) value-refreshed in refactorize(); mutable so solve_into
    // stays const for its const callers.
    mutable argmin::vector<Scalar> work_;
    mutable argmin::vector<Scalar> dinv_;
    std::size_t symbolic_analyses_{0};
    std::size_t numeric_factorizations_{0};
    std::int32_t n_{0};
    std::int32_t m_{0};
    reset_on_move_flag analyzed_{false};
    reset_on_move_flag factorized_{false};

    void discard_analysis(std::int32_t dim)
    {
        analyzed_ = false;
        factorized_ = false;
        n_ = 0;
        m_ = 0;
        diag_slot_.clear();
        twisted_slot_.clear();
        K_ = std::make_unique<sparse_type>(dim, dim);
        if(!ldlt_)
            ldlt_ = std::make_unique<sparse_ldlt_refactor<factorization_type>>();
    }
};

}

#endif
