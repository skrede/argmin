#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_LDLT_REFACTOR_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_LDLT_REFACTOR_H

#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>

#include <vector>
#include <cstddef>
#include <cstdint>

namespace argmin::detail
{

// Eigen 3.4's SimplicialCholeskyBase::factorize (SparseCholesky/SimplicialCholesky.h) twists its input into a fresh
// temporary on every call. This keeps the twisted copy as a member, so a values-only update is written into it in
// place and refactored through the same factorize_preordered, on the same values, with no temporary.
template <class Decomposition>
class sparse_ldlt_refactor : public Decomposition
{
public:
    using chol_type = typename Decomposition::CholMatrixType;
    using index_type = typename Decomposition::StorageIndex;
    using scalar_type = typename Decomposition::Scalar;
    using vector_type = typename Decomposition::VectorType;

    sparse_ldlt_refactor()
        : Decomposition()
        , m_twisted()
    {
    }

    template <class Matrix>
    void analyze_twisted(const Matrix& a)
    {
        this->analyzePattern(a);
        m_twisted.resize(a.rows(), a.cols());
        m_twisted.template selfadjointView<Eigen::Upper>() = a.template selfadjointView<Decomposition::UpLo>().twistedBy(this->m_P);
    }

    bool twisted_diagonal_slots(index_type first, std::int32_t count, std::vector<std::int32_t>& slots) const
    {
        slots.assign(static_cast<std::size_t>(count), -1);
        for(std::int32_t i = 0; i < count; ++i)
        {
            const index_type k = static_cast<index_type>(first + i);
            const index_type p = this->m_P.size() > 0 ? this->m_P.indices()[k] : k;
            for(index_type s = m_twisted.outerIndexPtr()[p]; s < m_twisted.outerIndexPtr()[p + 1]; ++s)
                if(m_twisted.innerIndexPtr()[s] == p)
                    slots[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(s);
            if(slots[static_cast<std::size_t>(i)] < 0)
                return false;
        }
        return true;
    }

    scalar_type* twisted_values() { return m_twisted.valuePtr(); }

    void refactor_twisted()
    {
#if EIGEN_VERSION_AT_LEAST(3, 4, 90)
        this->template factorize_preordered<true, false>(m_twisted);
#else
        this->template factorize_preordered<true>(m_twisted);
#endif
    }

    const vector_type& diagonal() const { return this->m_diag; }

    index_type factor_nonzeros() const { return static_cast<index_type>(this->m_matrix.nonZeros()); }

private:
    chol_type m_twisted;
};

}

#endif
