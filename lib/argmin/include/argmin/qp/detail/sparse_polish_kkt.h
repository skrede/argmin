#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_POLISH_KKT_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_POLISH_KKT_H

// The delta-regularized reduced KKT of the sparse ADMM polish (Stellato et al. 2020, Section 5.3), sized to the
// active set. P, A and delta are frozen across a resolve, so an unchanged set yields a bit-identical reduced KKT
// and its analysis and factor are reused. The cache records the set each pass actually factored, compared by
// exact element-wise equality and never by a hash, so a hit always serves the factor of the set being solved.

#include "argmin/qp/detail/sparse_kkt.h"
#include "argmin/qp/detail/polish_passes.h"
#include "argmin/qp/detail/polish_active_set.h"
#include "argmin/qp/detail/reset_on_move_flag.h"

#include "argmin/types.h"

#include <Eigen/SparseCore>

#include <limits>
#include <memory>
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
        , m_valid(false)
    {
    }

    bool prepare(const sparse_type& P, const sparse_type& A, const polish_active_set<Scalar>& set, Scalar delta)
    {
        if(m_reuse && m_valid && m_delta == delta && m_lower == set.lower() && m_upper == set.upper())
            return true;
        assemble_active_rows(A, set);
        m_delta_diag.assign(static_cast<std::size_t>(set.size()), delta);
        if(!(m_kkt.analyze(P, *m_A_act, delta, m_delta_diag) && m_kkt.refactorize(m_delta_diag)))
        {
            m_valid = false;
            return false;
        }
        assemble_unregularized(P);
        m_lower = set.lower();
        m_upper = set.upper();
        m_delta = delta;
        m_valid = true;
        return true;
    }

    bool solve(const vector<Scalar>& q, const vector<Scalar>& l, const vector<Scalar>& u, const polish_active_set<Scalar>& set,
               std::int32_t refine_iter, std::int32_t refine_max)
    {
        const Eigen::Index n = q.size();
        m_rhs.resize(n + set.size());
        m_rhs.head(n) = -q;
        set.fill_bounds(m_rhs.tail(set.size()), l, u);
        m_kkt.solve_into(m_rhs, m_sol);
        const auto residual = [this] {
            m_res.noalias() = *m_K_unreg * m_sol;
            m_res = m_rhs - m_res;
            return m_res.cwiseAbs().maxCoeff();
        };
        const auto apply = [this] {
            m_kkt.solve_into(m_res, m_corr);
            m_sol += m_corr;
        };
        const Scalar floor = std::numeric_limits<Scalar>::epsilon() * std::max(Scalar(1), m_rhs.cwiseAbs().maxCoeff());
        refine_polish(residual, apply, refine_iter, refine_max, floor);
        return m_sol.allFinite();
    }

    void resize(std::int32_t m) { m_act_row.assign(static_cast<std::size_t>(m), -1); }

    void invalidate() { m_valid = false; }

    void set_reuse(bool enabled) { m_reuse = enabled; }

    bool reuse() const { return m_reuse; }

    const vector<Scalar>& solution() const { return m_sol; }

    std::size_t analyses() const { return m_kkt.symbolic_analyses(); }

    std::size_t factorizations() const { return m_kkt.numeric_factorizations(); }

private:
    bool m_reuse;
    Scalar m_delta;
    vector<Scalar> m_rhs;
    vector<Scalar> m_sol;
    vector<Scalar> m_res;
    vector<Scalar> m_corr;
    sparse_kkt<Scalar> m_kkt;
    reset_on_move_flag m_valid;
    std::vector<Scalar> m_delta_diag;
    std::vector<std::int32_t> m_lower;
    std::vector<std::int32_t> m_upper;
    std::vector<std::int32_t> m_act_row;
    std::unique_ptr<sparse_type> m_A_act;
    std::unique_ptr<sparse_type> m_K_unreg;
    std::vector<Eigen::Triplet<Scalar, index_type>> m_triplets;

    void assemble_active_rows(const sparse_type& A, const polish_active_set<Scalar>& set)
    {
        const std::int32_t nl = static_cast<std::int32_t>(set.lower().size());
        std::fill(m_act_row.begin(), m_act_row.end(), -1);
        for(std::int32_t k = 0; k < nl; ++k)
            m_act_row[static_cast<std::size_t>(set.lower()[static_cast<std::size_t>(k)])] = k;
        for(std::size_t k = 0; k < set.upper().size(); ++k)
            m_act_row[static_cast<std::size_t>(set.upper()[k])] = nl + static_cast<std::int32_t>(k);
        m_A_act = std::make_unique<sparse_type>(set.size(), A.cols());
        m_triplets.clear();
        for(Eigen::Index j = 0; j < A.cols(); ++j)
            for(typename sparse_type::InnerIterator it(A, j); it; ++it)
            {
                const std::int32_t r = m_act_row[static_cast<std::size_t>(it.row())];
                if(r >= 0)
                    m_triplets.emplace_back(static_cast<index_type>(r), static_cast<index_type>(j), it.value());
            }
        m_A_act->setFromTriplets(m_triplets.begin(), m_triplets.end());
        m_A_act->makeCompressed();
    }

    void assemble_unregularized(const sparse_type& P)
    {
        const Eigen::Index n = P.cols();
        const Eigen::Index dim = n + m_A_act->rows();
        m_K_unreg = std::make_unique<sparse_type>(dim, dim);
        m_triplets.clear();
        for(Eigen::Index j = 0; j < n; ++j)
            for(typename sparse_type::InnerIterator it(P, j); it; ++it)
                m_triplets.emplace_back(static_cast<index_type>(it.row()), static_cast<index_type>(j), it.value());
        for(Eigen::Index j = 0; j < n; ++j)
            for(typename sparse_type::InnerIterator it(*m_A_act, j); it; ++it)
            {
                const index_type r = static_cast<index_type>(n + it.row());
                const index_type cj = static_cast<index_type>(j);
                m_triplets.emplace_back(r, cj, it.value());
                m_triplets.emplace_back(cj, r, it.value());
            }
        m_K_unreg->setFromTriplets(m_triplets.begin(), m_triplets.end());
        m_K_unreg->makeCompressed();
    }
};

}

#endif
