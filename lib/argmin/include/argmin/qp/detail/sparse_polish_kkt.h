#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_POLISH_KKT_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_POLISH_KKT_H

// The delta-regularized reduced KKT of the sparse ADMM polish (Stellato et al. 2020, Section 5.3), sized to the
// active set. P, A and delta are frozen across a resolve, so an unchanged set yields a bit-identical reduced KKT
// and its analysis and factor are reused. The cache records the set each pass actually factored, compared by
// exact element-wise equality and never by a hash, so a hit always serves the factor of the set being solved.
// The reduced KKT is a principal submatrix of the iteration KKT and is eliminated in the order the iteration KKT's
// ordering induces on it, so its filled graph is a subgraph of the full one (the path lemma of Rose, Tarjan and
// Lueker, SIAM J. Comput. 5(2), 1976) and its factor fits the storage reserved from the full factor.

#include "argmin/qp/detail/sparse_kkt.h"
#include "argmin/qp/detail/polish_passes.h"
#include "argmin/qp/detail/polish_active_set.h"
#include "argmin/qp/detail/reset_on_move_flag.h"
#include "argmin/qp/detail/sparse_ldl_numeric.h"
#include "argmin/qp/detail/sparse_ldl_symbolic.h"
#include "argmin/qp/detail/sparse_polish_assembly.h"

#include "argmin/types.h"

#include <Eigen/SparseCore>

#include <limits>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

template <scalar Scalar>
class sparse_polish_kkt
{
public:
    using sparse_type = Eigen::SparseMatrix<Scalar, Eigen::ColMajor>;
    using index_type = typename sparse_type::StorageIndex;

    sparse_polish_kkt()
        : m_reuse(true)
        , m_delta(0)
        , m_analyses(0)
        , m_factorizations(0)
        , m_valid(false)
    {
    }

    bool prepare(const sparse_type& P, const sparse_type& A, const sparse_kkt<Scalar>& full, const polish_active_set<Scalar>& set, Scalar delta)
    {
        if(m_reuse && m_valid && m_delta == delta && m_lower == set.lower() && m_upper == set.upper())
            return true;
        m_valid = false;
        mark_active_rows(set);
        ++m_analyses;
        if(!m_assembly.assemble(P, A, m_act_row, static_cast<index_type>(set.size())))
            return false;
        induce_order(full, static_cast<index_type>(P.cols()));
        if(!m_symbolic.analyze(m_assembly.matrix(), m_order))
            return false;
        ++m_factorizations;
        if(m_numeric.factor(m_symbolic, m_assembly.matrix(), static_cast<index_type>(P.cols()), delta) != ldl_outcome::factored)
            return false;
        m_lower = set.lower();
        m_upper = set.upper();
        m_delta = delta;
        m_valid = true;
        return true;
    }

    // Sized once per pose: the analyzed iteration KKT bounds every reduced system's dimension and factor, and a reduced
    // system stores at most every entry of P and each entry of A twice.
    void reserve(const sparse_type& P, const sparse_type& A, const sparse_kkt<Scalar>& full)
    {
        const Eigen::Index dim = full.rows();
        m_rhs.resize(dim);
        m_sol.resize(dim);
        m_res.resize(dim);
        m_corr.resize(dim);
        m_order.resize(dim);
        m_assembly.reserve(static_cast<index_type>(dim), static_cast<index_type>(P.nonZeros() + 2 * A.nonZeros()));
        m_symbolic.reserve(static_cast<index_type>(dim));
        m_numeric.reserve(static_cast<index_type>(dim), full.factor_nonzeros());
    }

    bool solve(const vector<Scalar>& q, const vector<Scalar>& l, const vector<Scalar>& u, const polish_active_set<Scalar>& set,
               std::int32_t refine_iter, std::int32_t refine_max)
    {
        const Eigen::Index n = q.size();
        const Eigen::Index dim = n + set.size();
        m_rhs.head(n) = -q;
        set.fill_bounds(m_rhs.segment(n, set.size()), l, u);
        m_numeric.solve(m_symbolic, m_rhs, m_sol);
        const auto residual = [this, dim] {
            m_res.head(dim).noalias() = m_assembly.matrix() * m_sol.head(dim);
            m_res.head(dim) = m_rhs.head(dim) - m_res.head(dim);
            return m_res.head(dim).cwiseAbs().maxCoeff();
        };
        const auto apply = [this, dim] {
            m_numeric.solve(m_symbolic, m_res, m_corr);
            m_sol.head(dim) += m_corr.head(dim);
        };
        const Scalar floor = std::numeric_limits<Scalar>::epsilon() * std::max(Scalar(1), m_rhs.head(dim).cwiseAbs().maxCoeff());
        refine_polish(residual, apply, refine_iter, refine_max, floor);
        return m_sol.head(dim).allFinite();
    }

    void resize(std::int32_t m)
    {
        m_act_row.assign(static_cast<std::size_t>(m), -1);
        m_lower.reserve(static_cast<std::size_t>(m));
        m_upper.reserve(static_cast<std::size_t>(m));
    }

    void invalidate() { m_valid = false; }

    void set_reuse(bool enabled) { m_reuse = enabled; }

    bool reuse() const { return m_reuse; }

    Eigen::VectorBlock<const vector<Scalar>> solution() const { return m_sol.head(m_assembly.dimension()); }

    std::size_t analyses() const { return m_analyses; }

    std::size_t factorizations() const { return m_factorizations; }

    index_type factor_nonzeros() const { return m_symbolic.nonzeros(); }

private:
    bool m_reuse;
    Scalar m_delta;
    vector<Scalar> m_rhs;
    vector<Scalar> m_sol;
    vector<Scalar> m_res;
    vector<Scalar> m_corr;
    std::size_t m_analyses;
    std::size_t m_factorizations;
    reset_on_move_flag m_valid;
    ldl_index_vector<index_type> m_order;
    sparse_ldl_symbolic<index_type> m_symbolic;
    sparse_ldl_numeric<Scalar, index_type> m_numeric;
    sparse_polish_assembly<Scalar, index_type> m_assembly;
    std::vector<std::int32_t> m_lower;
    std::vector<std::int32_t> m_upper;
    std::vector<std::int32_t> m_act_row;

    void mark_active_rows(const polish_active_set<Scalar>& set)
    {
        const std::int32_t nl = static_cast<std::int32_t>(set.lower().size());
        std::fill(m_act_row.begin(), m_act_row.end(), -1);
        for(std::int32_t k = 0; k < nl; ++k)
            m_act_row[static_cast<std::size_t>(set.lower()[static_cast<std::size_t>(k)])] = k;
        for(std::size_t k = 0; k < set.upper().size(); ++k)
            m_act_row[static_cast<std::size_t>(set.upper()[k])] = nl + static_cast<std::int32_t>(k);
    }

    void induce_order(const sparse_kkt<Scalar>& full, index_type n)
    {
        index_type next = 0;
        for(const index_type column : full.pivot_order())
        {
            if(column < n)
                m_order[next++] = column;
            else if(const std::int32_t row = m_act_row[static_cast<std::size_t>(column - n)]; row >= 0)
                m_order[next++] = n + static_cast<index_type>(row);
        }
    }
};

}

#endif
