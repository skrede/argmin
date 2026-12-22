#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_POLISH_ASSEMBLY_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_POLISH_ASSEMBLY_H

// The unregularized reduced KKT [P, A_s^T; A_s, 0] of the sparse ADMM polish, A_s the active rows of A, with both
// triangles stored in compressed columns sized once by reserve. Each column lists its rows in ascending order, as a
// triplet build does, because the factor's summation order follows the stored order.

#include "argmin/qp/detail/sparse_ldl_symbolic.h"

#include "argmin/types.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <vector>
#include <cstddef>
#include <cstdint>

namespace argmin::detail
{

template <scalar Scalar, class Index>
class sparse_polish_assembly
{
public:
    using sparse_type = Eigen::SparseMatrix<Scalar, Eigen::ColMajor, Index>;
    using map_type = Eigen::Map<const sparse_type>;

    sparse_polish_assembly()
        : m_dim(0)
        , m_values()
        , m_inner()
        , m_outer()
        , m_cursor()
    {
    }

    void reserve(Index dimension, Index nonzeros)
    {
        m_dim = 0;
        m_values.resize(nonzeros);
        m_inner.resize(nonzeros);
        m_outer.setZero(dimension + 1);
        m_cursor.resize(dimension);
    }

    // active[i] is the position of row i of A in the active set, negative for an inactive row. False when the reduced
    // system exceeds the reservation.
    bool assemble(const sparse_type& P, const sparse_type& A, const std::vector<std::int32_t>& active, Index rows)
    {
        m_dim = 0;
        const Index n = static_cast<Index>(P.cols());
        const Index dim = n + rows;
        if(!P.isCompressed() || !A.isCompressed() || dim >= m_outer.size())
            return false;
        count(P, A, active, n, dim);
        if(m_outer[dim] > m_inner.size())
            return false;
        fill(P, A, active, n, dim);
        m_dim = dim;
        return true;
    }

    map_type matrix() const { return map_type(m_dim, m_dim, m_outer[m_dim], m_outer.data(), m_inner.data(), m_values.data()); }

    Index dimension() const { return m_dim; }

private:
    Index m_dim;
    vector<Scalar> m_values;
    ldl_index_vector<Index> m_inner;
    ldl_index_vector<Index> m_outer;
    ldl_index_vector<Index> m_cursor;

    void count(const sparse_type& P, const sparse_type& A, const std::vector<std::int32_t>& active, Index n, Index dim)
    {
        m_outer.head(dim + 1).setZero();
        for(Index j = 0; j < n; ++j)
        {
            m_outer[j + 1] = P.outerIndexPtr()[j + 1] - P.outerIndexPtr()[j];
            for(typename sparse_type::InnerIterator it(A, j); it; ++it)
                if(const std::int32_t k = active[static_cast<std::size_t>(it.row())]; k >= 0)
                {
                    ++m_outer[j + 1];
                    ++m_outer[n + k + 1];
                }
        }
        for(Index j = 0; j < dim; ++j)
            m_outer[j + 1] += m_outer[j];
    }

    void fill(const sparse_type& P, const sparse_type& A, const std::vector<std::int32_t>& active, Index n, Index dim)
    {
        m_cursor.head(dim) = m_outer.head(dim);
        for(Index j = 0; j < n; ++j)
        {
            for(typename sparse_type::InnerIterator it(P, j); it; ++it)
                place(j, static_cast<Index>(it.row()), it.value());
            for(typename sparse_type::InnerIterator it(A, j); it; ++it)
                if(const std::int32_t k = active[static_cast<std::size_t>(it.row())]; k >= 0)
                {
                    place(j, n + k, it.value());
                    place(n + k, j, it.value());
                }
            sort_column(j);
        }
    }

    void place(Index column, Index row, Scalar value)
    {
        const Index p = m_cursor[column]++;
        m_inner[p] = row;
        m_values[p] = value;
    }

    // Active positions number the lower-bound rows before the upper-bound rows, so A's row order leaves them unsorted.
    void sort_column(Index j)
    {
        for(Index p = m_outer[j] + 1; p < m_outer[j + 1]; ++p)
        {
            const Index row = m_inner[p];
            const Scalar value = m_values[p];
            Index q = p;
            for(; q > m_outer[j] && m_inner[q - 1] > row; --q)
            {
                m_inner[q] = m_inner[q - 1];
                m_values[q] = m_values[q - 1];
            }
            m_inner[q] = row;
            m_values[q] = value;
        }
    }
};

}

#endif
