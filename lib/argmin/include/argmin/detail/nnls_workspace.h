#ifndef HPP_GUARD_ARGMIN_DETAIL_NNLS_WORKSPACE_H
#define HPP_GUARD_ARGMIN_DETAIL_NNLS_WORKSPACE_H

#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

template <typename Scalar>
struct nnls_result
{
    nnls_result() : mode(1), residual_norm(), iterations() {}

    std::int32_t mode; // 1 = converged, 2 = bad dimensions, 3 = max iterations
    Scalar residual_norm;
    std::int32_t iterations;
};

// Caller-owned buffers for nnls(): Q^T A, Q^T b, the back-substitution scratch, the column permutation, the
// P-membership flags and the Householder essential, plus r_buf, the LDP primal-recovery residual (length n + 1).
// ensure only enlarges, so a fixed problem shape reuses its storage without allocating.
template <typename Scalar>
struct nnls_workspace
{
    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> A_buf;
    Eigen::Vector<Scalar, Eigen::Dynamic> b_buf;
    Eigen::Vector<Scalar, Eigen::Dynamic> z_buf;
    Eigen::Vector<std::int32_t, Eigen::Dynamic> indx_buf;
    Eigen::Vector<std::int32_t, Eigen::Dynamic> in_P_buf;
    Eigen::Vector<Scalar, Eigen::Dynamic> hh_buf;
    Eigen::Vector<Scalar, Eigen::Dynamic> r_buf;

    void ensure(std::int32_t m, std::int32_t n)
    {
        if(A_buf.rows() < m || A_buf.cols() < n) A_buf.resize(m, n);
        if(b_buf.size() < m) b_buf.resize(m);
        if(z_buf.size() < n) z_buf.resize(n);
        if(indx_buf.size() < n) indx_buf.resize(n);
        if(in_P_buf.size() < n) in_P_buf.resize(n);
        if(hh_buf.size() < m) hh_buf.resize(m);
    }
};

}

#endif
