#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_SOLVE_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_SOLVE_H

#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/qp_terminal_verification.h"
#include "argmin/options/qp_options.h"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// equalities sizes the phase-1 factor; a solve with another count resizes it.
template <typename Scalar, int N, int M>
inline active_set_qp_solver<Scalar, N, M>::active_set_qp_solver(std::int32_t n, std::int32_t max_constraints, std::int32_t equalities)
    : n_(n)
    , max_m_(max_constraints)
    , A_full_(max_constraints, n)
    , b_full_(max_constraints)
    , A_W_(max_constraints, n)
    , qr_lambda_(n, std::min(equalities, n))
    , qr_rr_(n, n)
    , qr_full_(n, n)
    , llt_reduced_(n)
    , Q_explicit_(n, n)
    , R_(n, max_constraints)
    , ZtGZ_(n, n)
    , ZtGZ_padded_(n, n)
    , qr_full_in_(n, n)
    , iws_pad_(n, n)
    , rhs_(n)
    , rhs_padded_(n)
    , residual_(n)
    , p_z_(n)
    , rhs_lam_(n)
    , g_k_(n)
    , x_(n)
    , p_sub_(n)
    , lambda_sub_(max_constraints)
    , last_lambda_W_(max_constraints)
    , iws_trial_(max_constraints, n)
    , iws_qr_(n, n)
    , lambda_full_(max_constraints)
    , ZtG_(n, n)
    , feasibility_(n, max_constraints)
    , equality_scale_(n)
{
    W_.reserve(static_cast<std::size_t>(max_constraints));
    last_W_.reserve(static_cast<std::size_t>(max_constraints));
    iws_candidates_.reserve(static_cast<std::size_t>(max_constraints));
}

template <typename Scalar, int N, int M>
template <typename DD, typename AEqD, typename BEqD, typename AInD, typename BInD, typename XD>
inline typename active_set_qp_solver<Scalar, N, M>::result_type active_set_qp_solver<Scalar, N, M>::solve(const Eigen::Matrix<Scalar, N, N>& G,
                                                                                                         const Eigen::MatrixBase<DD>& d,
                                                                                                         const Eigen::MatrixBase<AEqD>& A_eq,
                                                                                                         const Eigen::MatrixBase<BEqD>& b_eq,
                                                                                                         const Eigen::MatrixBase<AInD>& A_ineq,
                                                                                                         const Eigen::MatrixBase<BInD>& b_ineq,
                                                                                                         const Eigen::MatrixBase<XD>& x0,
                                                                                                         const argmin::qp_options<Scalar>& opts)
{
    const std::int32_t n = static_cast<std::int32_t>(G.rows());
    const std::int32_t m_eq = static_cast<std::int32_t>(A_eq.rows());
    const std::int32_t m_ineq = static_cast<std::int32_t>(A_ineq.rows());
    assemble_constraints(m_eq, m_ineq, A_eq, b_eq, A_ineq, b_ineq);
    result_type res;
    solve_assembled(n, m_eq, m_ineq, G, d, x0, opts, res);
    return res;
}

template <typename Scalar, int N, int M>
template <typename DD, typename AEqD, typename BEqD, typename AInD, typename BInD, typename XD>
inline void active_set_qp_solver<Scalar, N, M>::solve_into(const Eigen::Matrix<Scalar, N, N>& G,
                                                           const Eigen::MatrixBase<DD>& d,
                                                           const Eigen::MatrixBase<AEqD>& A_eq,
                                                           const Eigen::MatrixBase<BEqD>& b_eq,
                                                           const Eigen::MatrixBase<AInD>& A_ineq,
                                                           const Eigen::MatrixBase<BInD>& b_ineq,
                                                           const Eigen::MatrixBase<XD>& x0,
                                                           const argmin::qp_options<Scalar>& opts,
                                                           result_type& out)
{
    const std::int32_t n = static_cast<std::int32_t>(G.rows());
    const std::int32_t m_eq = static_cast<std::int32_t>(A_eq.rows());
    const std::int32_t m_ineq = static_cast<std::int32_t>(A_ineq.rows());
    assemble_constraints(m_eq, m_ineq, A_eq, b_eq, A_ineq, b_ineq);
    solve_assembled(n, m_eq, m_ineq, G, d, x0, opts, out);
}

template <typename Scalar, int N, int M>
template <int Meq, int Mineq>
inline typename active_set_qp_solver<Scalar, N, M>::result_type active_set_qp_solver<Scalar, N, M>::solve(const Eigen::Matrix<Scalar, N, N>& G,
                                                                                                         const Eigen::Vector<Scalar, N>& d,
                                                                                                         const Eigen::Matrix<Scalar, Meq, N>& A_eq,
                                                                                                         const Eigen::Vector<Scalar, Meq>& b_eq,
                                                                                                         const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
                                                                                                         const Eigen::Vector<Scalar, Mineq>& b_ineq,
                                                                                                         const Eigen::Vector<Scalar, N>& lower,
                                                                                                         const Eigen::Vector<Scalar, N>& upper,
                                                                                                         const Eigen::Vector<Scalar, N>& x0,
                                                                                                         const argmin::qp_options<Scalar>& opts)
{
    const std::int32_t n = static_cast<std::int32_t>(G.rows());
    const std::int32_t m_eq = static_cast<std::int32_t>(A_eq.rows());
    const std::int32_t m_aug = assemble_box(n, A_eq, b_eq, A_ineq, b_ineq, lower, upper);
    result_type res;
    solve_assembled(n, m_eq, m_aug, G, d, x0, opts, res);
    return res;
}

template <typename Scalar, int N, int M>
template <int Meq, int Mineq>
inline void active_set_qp_solver<Scalar, N, M>::solve_into(const Eigen::Matrix<Scalar, N, N>& G,
                                                           const Eigen::Vector<Scalar, N>& d,
                                                           const Eigen::Matrix<Scalar, Meq, N>& A_eq,
                                                           const Eigen::Vector<Scalar, Meq>& b_eq,
                                                           const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
                                                           const Eigen::Vector<Scalar, Mineq>& b_ineq,
                                                           const Eigen::Vector<Scalar, N>& lower,
                                                           const Eigen::Vector<Scalar, N>& upper,
                                                           const Eigen::Vector<Scalar, N>& x0,
                                                           const argmin::qp_options<Scalar>& opts,
                                                           result_type& out)
{
    const std::int32_t n = static_cast<std::int32_t>(G.rows());
    const std::int32_t m_eq = static_cast<std::int32_t>(A_eq.rows());
    const std::int32_t m_aug = assemble_box(n, A_eq, b_eq, A_ineq, b_ineq, lower, upper);
    solve_assembled(n, m_eq, m_aug, G, d, x0, opts, out);
}

// Power-of-two row equilibration retry: a solve that ends unverified runs again with the working-set rank scan and the
// vertex multipliers on rows scaled to norms in [1, 2), and the retry's result replaces the first only when it verifies.
template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::solve_assembled(std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq, const Eigen::Ref<const n_square_matrix>& G,
                                                                const Eigen::Ref<const n_vector>& d, const Eigen::Ref<const n_vector>& x0, const argmin::qp_options<Scalar>& opts,
                                                                result_type& out)
{
    rows_equilibrated_ = false;
    run_active_set(n, m_eq, m_ineq, G, d, x0, opts);
    write_result(out, x0, n, m_eq, m_eq + m_ineq, opts.tolerance);
    if(status_ != qp_status::unverified)
        return;
    rows_equilibrated_ = true;
    run_active_set(n, m_eq, m_ineq, G, d, x0, opts);
    if(status_ == qp_status::optimal)
        write_result(out, x0, n, m_eq, m_eq + m_ineq, opts.tolerance);
}

template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::write_result(result_type& out, const Eigen::Ref<const n_vector>& x0, std::int32_t n, std::int32_t m_eq,
                                                             std::int32_t m_total, Scalar tol) const
{
    out.x = x_.head(n);
    if(out.lambda.size() >= m_total)
        out.lambda.head(m_total) = lambda_full_.head(m_total);
    else
        out.lambda = lambda_full_.head(m_total);
    out.status = status_;
    out.iterations = iters_;
    const Scalar verify_tol = terminal_verification_tolerance(tol);
    const auto x = x_.head(n);
    out.primal_feasible = terminal_primal_within(A_full_.leftCols(n), b_full_, x, m_eq, m_total, verify_tol) ||
                          terminal_claim_primal_within(A_full_.leftCols(n), b_full_, x, x0, m_eq, m_total, verify_tol,
                                                       normwise_claim_band(A_full_.leftCols(n), b_full_, x, m_total, verify_tol));
    out.relaxation_factor = Scalar(0);
}

}

#endif
