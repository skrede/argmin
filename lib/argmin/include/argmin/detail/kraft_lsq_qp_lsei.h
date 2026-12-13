#ifndef HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_LSEI_H
#define HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_LSEI_H

#include "argmin/detail/lsei.h"
#include "argmin/detail/qp_result.h"
#include "argmin/detail/kraft_lsq_qp.h"
#include "argmin/detail/kraft_lsq_qp_setup.h"

#include <Eigen/Core>

#include <cmath>
#include <cstdint>

namespace argmin::detail
{

// G p >= h stacks A_ineq p >= b_ineq, then p_i >= lo_i for each finite lower bound, then -p_i >= -hi_i for each finite
// upper bound; infinite bounds get no row, as in the NLopt 2010 SLSQP patch. The multipliers past m_ineq belong to
// those bound rows and are dropped, and iterations counts the one LSEI call, not the inner NNLS iterations.
template <typename Scalar, int N>
template <int M>
inline void kraft_lsq_qp_solver<Scalar, N>::solve_lsei_(qp_result<Scalar, N, M>& out, std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq,
                                                        const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq,
                                                        const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq,
                                                        const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
{
    using std::isfinite;
    const std::int32_t m_aug = m_ineq + finite_count(p_lo) + finite_count(p_hi);
    if(G_aug_.rows() != m_aug || G_aug_.cols() != n)
        G_aug_.resize(m_aug, n);
    if(h_aug_.size() != m_aug) h_aug_.resize(m_aug);
    G_aug_.setZero();
    if(m_ineq > 0)
    {
        G_aug_.topRows(m_ineq) = A_ineq;
        h_aug_.head(m_ineq) = b_ineq;
    }
    std::int32_t row = m_ineq;
    for(std::int32_t i = 0; i < n; ++i)
    {
        if(isfinite(p_lo[i]))
        {
            G_aug_(row, i) = Scalar(1);
            h_aug_[row] = p_lo[i];
            ++row;
        }
    }
    for(std::int32_t i = 0; i < n; ++i)
    {
        if(isfinite(p_hi[i]))
        {
            G_aug_(row, i) = Scalar(-1);
            h_aug_[row] = -p_hi[i];
            ++row;
        }
    }
    if(A_eq_buf_.rows() != m_eq || A_eq_buf_.cols() != n)
        A_eq_buf_.resize(m_eq, n);
    if(b_eq_buf_.size() != m_eq) b_eq_buf_.resize(m_eq);
    if(m_eq > 0)
    {
        A_eq_buf_ = A_eq;
        b_eq_buf_ = b_eq;
    }
    if(x_out_.size() != n) x_out_.resize(n);
    x_out_.setZero();
    if(qp_lambda_eq_.size() != m_eq) qp_lambda_eq_.resize(m_eq);
    if(qp_lambda_ineq_.size() != m_aug) qp_lambda_ineq_.resize(m_aug);
    const std::int32_t mode = lsei<Scalar, N>(A_eq_buf_, b_eq_buf_, E_, f_, G_aug_, h_aug_, x_out_, qp_lambda_eq_, qp_lambda_ineq_, lsei_ws_, nnls_A_, nnls_b_, nnls_x_vec_, nnls_w_,
                                              nnls_ws_, n, m_eq, m_aug);
    out.x = x_out_;
    out.iterations = 1;
    out.status = kraft_lsei_status(mode);
    const std::int32_t m_real = m_eq + m_ineq;
    out.lambda.setZero(m_real);
    if(mode == 1 && m_real > 0)
    {
        if(m_eq > 0)
            out.lambda.head(m_eq) = qp_lambda_eq_.head(m_eq);
        if(m_ineq > 0)
            out.lambda.segment(m_eq, m_ineq) = qp_lambda_ineq_.head(m_ineq);
    }
}

}

#endif
