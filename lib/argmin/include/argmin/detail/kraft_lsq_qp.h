#ifndef HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_H
#define HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_H

// Kraft's least-squares QP: min 0.5 p^T B p + g^T p s.t. A_eq p = b_eq, A_ineq p >= b_ineq, p_lo <= p <= p_hi, cast as
// least squares through the Cholesky factor of the positive definite B and solved by the cascade
// LSQ -> LSEI -> LSI -> LDP -> NNLS, with the finite bounds folded into the inequality rows.
// Kraft, D. (1988). A Software Package for Sequential Quadratic Programming. DFVLR-FB 88-28, eq. 2.33 and Section 3.2.
// Lawson, C.L. & Hanson, R.J. (1974). Solving Least Squares Problems. Prentice-Hall. Chapters 23.3-23.6.

#include "argmin/detail/lsei.h"
#include "argmin/detail/qp_result.h"
#include "argmin/detail/kraft_lsq_qp_setup.h"
#include "argmin/types.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <vector>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// LSEI mode 4 is an infeasible inequality block and mode 6 a rank-deficient equality block.
inline qp_status kraft_lsei_status(std::int32_t mode)
{
    switch(mode)
    {
    case 1:
        return qp_status::optimal;
    case 4:
    case 6:
        return qp_status::infeasible;
    default:
        return qp_status::max_iterations;
    }
}

template <typename Scalar = double, int N = argmin::dynamic_dimension>
class kraft_lsq_qp_solver
{
public:
    kraft_lsq_qp_solver() = default;

    // The cascade sizes its buffers to the exact augmented row count, so they are sized here for step boxes with the
    // finite entries of [lower, upper]; a box with another count of finite entries reshapes them.
    void resize(std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq, const Eigen::Vector<Scalar, N>& lower, const Eigen::Vector<Scalar, N>& upper)
    {
        const std::int32_t m_aug = m_ineq + finite_count(lower) + finite_count(upper);

        E_.resize(n, n);
        f_.resize(n);
        G_aug_.resize(m_aug, n);
        h_aug_.resize(m_aug);
        A_eq_buf_.resize(m_eq, n);
        b_eq_buf_.resize(m_eq);
        x_out_.resize(n);

        // The LDP inside lsei works in the dimension left after the equality rows are eliminated.
        const std::int32_t n_ldp = m_eq > 0 ? std::max<std::int32_t>(n - m_eq, 0) : n;
        nnls_A_.resize(n_ldp + 1, m_aug);
        nnls_b_.resize(n_ldp + 1);
        nnls_x_vec_.resize(m_aug);
        nnls_w_.resize(m_aug);
        nnls_ws_.ensure(n_ldp + 1, m_aug);
        nnls_ws_.r_buf.resize(n_ldp + 1);

        lsei_ws_.resize(n, m_eq, m_aug);
        qp_lambda_eq_.resize(m_eq);
        qp_lambda_ineq_.resize(m_aug);
    }

    // B must be symmetric positive definite (the caller ensures it, e.g. by Powell damping). The multipliers cover the
    // m_eq + m_ineq general constraints; the bound multipliers are dropped.
    template <int M = argmin::dynamic_dimension>
    qp_result<Scalar, N, M> solve(const Eigen::Matrix<Scalar, N, N>& B, const Eigen::Vector<Scalar, N>& g, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq,
                                  const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq,
                                  const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq, const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
    {
        qp_result<Scalar, N, M> out;
        solve_into<M>(out, B, g, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
        return out;
    }

    // A caller that reuses the same qp_result across solves keeps its storage, so the result does not allocate per solve.
    template <int M = argmin::dynamic_dimension>
    void solve_into(qp_result<Scalar, N, M>& out, const Eigen::Matrix<Scalar, N, N>& B, const Eigen::Vector<Scalar, N>& g,
                    const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq,
                    const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq,
                    const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
    {
        const std::int32_t n = static_cast<std::int32_t>(B.rows());
        const std::int32_t m_eq = static_cast<std::int32_t>(A_eq.rows());
        const std::int32_t m_ineq = static_cast<std::int32_t>(A_ineq.rows());
        out.x.setZero(n);
        if(!kraft_least_squares_cast<Scalar, N>(B, g, E_, f_))
        {
            out.status = qp_status::indefinite_hessian;
            return;
        }
        solve_lsei_<M>(out, n, m_eq, m_ineq, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
    }

    // E is the upper-triangular factor with E^T E = B and f solves E^T f = -g; dense_ldl_bfgs::factor_to_E_and_f forms
    // both from its packed factors in O(n^2), skipping the O(n^3 / 3) Cholesky factorization of solve().
    template <int M = argmin::dynamic_dimension>
    qp_result<Scalar, N, M> solve_with_factored_hessian(const Eigen::Matrix<Scalar, N, N>& E, const Eigen::Vector<Scalar, N>& f,
                                                        const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq,
                                                        const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq,
                                                        const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
    {
        qp_result<Scalar, N, M> out;
        solve_with_factored_hessian_into<M>(out, E, f, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
        return out;
    }

    template <int M = argmin::dynamic_dimension>
    void solve_with_factored_hessian_into(qp_result<Scalar, N, M>& out, const Eigen::Matrix<Scalar, N, N>& E, const Eigen::Vector<Scalar, N>& f,
                                          const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq,
                                          const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq,
                                          const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
    {
        const std::int32_t n = static_cast<std::int32_t>(E.rows());
        const std::int32_t m_eq = static_cast<std::int32_t>(A_eq.rows());
        const std::int32_t m_ineq = static_cast<std::int32_t>(A_ineq.rows());
        out.x.setZero(n);
        if(E_.rows() != n || E_.cols() != n) E_.resize(n, n);
        if(f_.size() != n) f_.resize(n);
        E_ = E;
        f_ = f;
        solve_lsei_<M>(out, n, m_eq, m_ineq, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
    }

private:
    Eigen::Matrix<Scalar, N, N> E_;
    Eigen::Vector<Scalar, N> f_;
    Eigen::Matrix<Scalar, Eigen::Dynamic, N> G_aug_;
    Eigen::Vector<Scalar, Eigen::Dynamic> h_aug_;
    Eigen::Matrix<Scalar, Eigen::Dynamic, N> A_eq_buf_;
    Eigen::Vector<Scalar, Eigen::Dynamic> b_eq_buf_;
    Eigen::Vector<Scalar, N> x_out_;

    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> nnls_A_;
    Eigen::Vector<Scalar, Eigen::Dynamic> nnls_b_;
    Eigen::Vector<Scalar, Eigen::Dynamic> nnls_x_vec_;
    Eigen::Vector<Scalar, Eigen::Dynamic> nnls_w_;
    nnls_workspace<Scalar> nnls_ws_;

    // Sized m_eq and m_aug: lsei sees the folded bound rows as inequalities.
    Eigen::Vector<Scalar, Eigen::Dynamic> qp_lambda_eq_;
    Eigen::Vector<Scalar, Eigen::Dynamic> qp_lambda_ineq_;

    lsei_workspace<Scalar, N> lsei_ws_;

    template <int M>
    void solve_lsei_(qp_result<Scalar, N, M>& out, std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq,
                     const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq,
                     const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq, const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi);
};

}

// Defines a member out of class, so it needs the complete class above.
#include "argmin/detail/kraft_lsq_qp_lsei.h"

#endif
