#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_LDL_NUMERIC_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_LDL_NUMERIC_H

// Up-looking numeric LDL^T and the triangular solves of ldl_numeric, ldl_lsolve, ldl_dsolve and ldl_ltsolve (Davis,
// "Algorithm 849: A concise sparse Cholesky factorization package", ACM TOMS 31(4), 2005), on storage sized once by
// reserve. No pivoting, as in OSQP's QDLDL: a quasi-definite matrix factors under every symmetric ordering and each
// pivot carries the sign of its block (Vanderbei, "Symmetric quasi-definite matrices", SIAM J. Optim. 5(1), 1995), so a
// pivot that is zero, not finite or of the other sign proves the input is not quasi-definite and stops the factor.

#include "argmin/qp/detail/sparse_ldl_symbolic.h"

#include "argmin/types.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <cmath>
#include <cstdint>

namespace argmin::detail
{

enum class ldl_outcome : std::uint8_t
{
    factored,
    over_capacity,
    zero_pivot,
    wrong_sign
};

template <scalar Scalar, class Index>
class sparse_ldl_numeric
{
public:
    using symbolic_type = sparse_ldl_symbolic<Index>;

    sparse_ldl_numeric()
        : m_y()
        , m_diag()
        , m_work()
        , m_values()
        , m_fill()
        , m_flag()
        , m_rows()
        , m_pattern()
    {
    }

    void reserve(Index capacity, Index nonzeros)
    {
        m_y.setZero(capacity);
        m_diag.resize(capacity);
        m_work.resize(capacity);
        m_values.resize(nonzeros);
        m_fill.resize(capacity);
        m_flag.resize(capacity);
        m_rows.resize(nonzeros);
        m_pattern.resize(capacity);
    }

    // Factors P (K + delta S) P^T, where S is +1 on the first `positive` columns of K and -1 on the rest, and those
    // first columns form the positive definite block. K must carry the pattern the symbolic analysis saw.
    template <class Derived>
    ldl_outcome factor(const symbolic_type& s, const Eigen::SparseCompressedBase<Derived>& K, Index positive, Scalar delta)
    {
        if(s.dimension() > m_diag.size() || s.nonzeros() > m_rows.size())
            return ldl_outcome::over_capacity;
        for(Index k = 0; k < s.dimension(); ++k)
        {
            const Index top = scatter(s, K, k);
            const bool leading = s.order()[k] < positive;
            const Scalar d = eliminate(s, k, top, m_y[k] + (leading ? delta : -delta));
            m_y[k] = Scalar(0);
            m_diag[k] = d;
            if(!std::isfinite(d) || d == Scalar(0))
                return ldl_outcome::zero_pivot;
            if((d > Scalar(0)) != leading)
                return ldl_outcome::wrong_sign;
        }
        return ldl_outcome::factored;
    }

    // Solves (K + delta S) out = rhs with the factor of the last factored call. A shorter out grows to the dimension;
    // a longer one keeps its entries past it.
    void solve(const symbolic_type& s, const vector<Scalar>& rhs, vector<Scalar>& out)
    {
        const Index dim = s.dimension();
        if(out.size() < dim)
            out.resize(dim);
        for(Index k = 0; k < dim; ++k)
            m_work[k] = rhs[s.order()[k]];
        forward(s);
        for(Index k = 0; k < dim; ++k)
            m_work[k] /= m_diag[k];
        backward(s);
        for(Index k = 0; k < dim; ++k)
            out[s.order()[k]] = m_work[k];
    }

    const ldl_index_vector<Index>& rows() const { return m_rows; }

    const vector<Scalar>& values() const { return m_values; }

    const vector<Scalar>& diagonal() const { return m_diag; }

private:
    vector<Scalar> m_y;
    vector<Scalar> m_diag;
    vector<Scalar> m_work;
    vector<Scalar> m_values;
    ldl_index_vector<Index> m_fill;
    ldl_index_vector<Index> m_flag;
    ldl_index_vector<Index> m_rows;
    ldl_index_vector<Index> m_pattern;

    // Scatters column k of P K P^T into y and returns the start of the nonzero pattern of row k of L, which ends at
    // the dimension and is in topological order of the elimination tree.
    template <class Derived>
    Index scatter(const symbolic_type& s, const Eigen::SparseCompressedBase<Derived>& K, Index k)
    {
        Index top = s.dimension();
        m_y[k] = Scalar(0);
        m_flag[k] = k;
        m_fill[k] = 0;
        const Index column = s.order()[k];
        for(Index p = K.outerIndexPtr()[column]; p < K.outerIndexPtr()[column + 1]; ++p)
        {
            Index i = s.position()[K.innerIndexPtr()[p]];
            if(i > k)
                continue;
            m_y[i] += K.valuePtr()[p];
            Index len = 0;
            for(; m_flag[i] != k; i = s.parent()[i])
            {
                m_pattern[len++] = i;
                m_flag[i] = k;
            }
            while(len > 0)
                m_pattern[--top] = m_pattern[--len];
        }
        return top;
    }

    Scalar eliminate(const symbolic_type& s, Index k, Index top, Scalar d)
    {
        for(; top < s.dimension(); ++top)
        {
            const Index i = m_pattern[top];
            const Scalar yi = m_y[i];
            m_y[i] = Scalar(0);
            const Index end = s.columns()[i] + m_fill[i];
            for(Index p = s.columns()[i]; p < end; ++p)
                m_y[m_rows[p]] -= m_values[p] * yi;
            const Scalar l_ki = yi / m_diag[i];
            d -= l_ki * yi;
            m_rows[end] = k;
            m_values[end] = l_ki;
            ++m_fill[i];
        }
        return d;
    }

    void forward(const symbolic_type& s)
    {
        for(Index j = 0; j < s.dimension(); ++j)
            for(Index p = s.columns()[j]; p < s.columns()[j + 1]; ++p)
                m_work[m_rows[p]] -= m_values[p] * m_work[j];
    }

    void backward(const symbolic_type& s)
    {
        for(Index j = s.dimension() - 1; j >= 0; --j)
            for(Index p = s.columns()[j]; p < s.columns()[j + 1]; ++p)
                m_work[j] -= m_values[p] * m_work[m_rows[p]];
    }
};

}

#endif
