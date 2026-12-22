#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_LDL_SYMBOLIC_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_LDL_SYMBOLIC_H

// Elimination tree and column counts of L in P K P^T = L D L^T for a symmetric K stored with both triangles, under a
// caller-given ordering: ldl_symbolic of Davis, "Algorithm 849: A concise sparse Cholesky factorization package",
// ACM TOMS 31(4), 2005. The storage is sized once by reserve and never grows: a larger matrix is refused.

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <cstdint>

namespace argmin::detail
{

template <class Index>
using ldl_index_vector = Eigen::Matrix<Index, Eigen::Dynamic, 1>;

template <class Index>
class sparse_ldl_symbolic
{
public:
    sparse_ldl_symbolic()
        : m_dim(0)
        , m_flag()
        , m_order()
        , m_parent()
        , m_counts()
        , m_columns()
        , m_position()
    {
    }

    void reserve(Index capacity)
    {
        m_dim = 0;
        m_flag.resize(capacity);
        m_order.resize(capacity);
        m_parent.resize(capacity);
        m_counts.resize(capacity);
        m_columns.setZero(capacity + 1);
        m_position.resize(capacity);
    }

    // order[k] is the column of K eliminated k-th. False on a non-square or uncompressed K, a dimension above the
    // reservation, or an order that is not a permutation of the columns.
    template <class Scalar>
    bool analyze(const Eigen::SparseMatrix<Scalar, Eigen::ColMajor, Index>& K, const ldl_index_vector<Index>& order)
    {
        m_dim = 0;
        const Eigen::Index dim = K.cols();
        if(!K.isCompressed() || K.rows() != dim || dim > m_parent.size() || order.size() < dim || !place(order, static_cast<Index>(dim)))
            return false;
        for(Index k = 0; k < m_dim; ++k)
            visit_column(K, k);
        for(Index k = 0; k < m_dim; ++k)
            m_columns[k + 1] = m_columns[k] + m_counts[k];
        return true;
    }

    Index dimension() const { return m_dim; }

    Index nonzeros() const { return m_dim > 0 ? m_columns[m_dim] : Index(0); }

    const ldl_index_vector<Index>& order() const { return m_order; }

    const ldl_index_vector<Index>& parent() const { return m_parent; }

    const ldl_index_vector<Index>& counts() const { return m_counts; }

    const ldl_index_vector<Index>& columns() const { return m_columns; }

    const ldl_index_vector<Index>& position() const { return m_position; }

private:
    Index m_dim;
    ldl_index_vector<Index> m_flag;
    ldl_index_vector<Index> m_order;
    ldl_index_vector<Index> m_parent;
    ldl_index_vector<Index> m_counts;
    ldl_index_vector<Index> m_columns;
    ldl_index_vector<Index> m_position;

    bool place(const ldl_index_vector<Index>& order, Index dim)
    {
        m_position.head(dim).setConstant(Index(-1));
        for(Index k = 0; k < dim; ++k)
        {
            const Index column = order[k];
            if(column < 0 || column >= dim || m_position[column] >= 0)
                return false;
            m_position[column] = k;
            m_order[k] = column;
        }
        m_dim = dim;
        return true;
    }

    template <class Scalar>
    void visit_column(const Eigen::SparseMatrix<Scalar, Eigen::ColMajor, Index>& K, Index k)
    {
        m_parent[k] = -1;
        m_flag[k] = k;
        m_counts[k] = 0;
        const Index column = m_order[k];
        for(Index p = K.outerIndexPtr()[column]; p < K.outerIndexPtr()[column + 1]; ++p)
            for(Index i = m_position[K.innerIndexPtr()[p]]; i < k && m_flag[i] != k; i = m_parent[i])
            {
                if(m_parent[i] == -1)
                    m_parent[i] = k;
                ++m_counts[i];
                m_flag[i] = k;
            }
    }
};

}

#endif
