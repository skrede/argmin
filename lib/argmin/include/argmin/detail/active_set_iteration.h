#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_ITERATION_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_ITERATION_H

#include "argmin/detail/qp_result.h"
#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/givens_qr_update.h"
#include "argmin/detail/qp_terminal_verification.h"
#include "argmin/detail/qp_infeasibility_certificate.h"
#include "argmin/options/qp_options.h"

#include <Eigen/Core>

#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// Reference: N&W Section 16.1, Algorithm 16.1, pp. 460-463.
template <typename Scalar, int N, int M>
inline void active_set_qp_solver<Scalar, N, M>::run_active_set(std::int32_t n,
                                                               std::int32_t m_eq,
                                                               std::int32_t m_ineq,
                                                               const Eigen::Ref<const n_square_matrix>& G,
                                                               const Eigen::Ref<const n_vector>& d,
                                                               const Eigen::Ref<const n_vector>& x0,
                                                               const argmin::qp_options<Scalar>& opts)
{
    const std::int32_t m_total = m_eq + m_ineq;
    const std::int32_t max_iter = static_cast<std::int32_t>(std::min(opts.max_iterations, static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())));
    const auto tol = static_cast<Scalar>(opts.tolerance);
    const Scalar verify_tol = terminal_verification_tolerance(tol);

    compute_initial_working_set(x0, m_total, n, m_eq, tol, admission::residual);

    x_.head(n) = x0;
    auto x = x_.head(n);

    if(!restore_equality_rows(n, m_eq, m_total, tol, verify_tol) || !restore_inequality_rows(n, m_eq, m_total, tol, verify_tol))
    {
        status_ = farkas_certificate_holds(A_full_.leftCols(n), b_full_, lambda_full_, m_eq, m_total, verify_tol, rhs_) ? qp_status::infeasible : qp_status::unverified;
        iters_ = 0;
        return;
    }

    qr_valid_ = false;
    givens_update_count_ = 0;

    // Anti-cycling budget: switch to Bland's lowest-index leaving rule
    // after 2*(n + m) iterations (Bland 1977; N&W Section 13.5).
    const std::int32_t bland_threshold = 2 * (n + m_total);

    for(std::int32_t iter = 0; iter < max_iter; ++iter)
    {
        const bool bland = iter >= bland_threshold;
        g_k_.head(n).noalias() = G * x;
        g_k_.head(n) += d;

        const std::int32_t wsize = static_cast<std::int32_t>(W_.size());
        for(std::int32_t k = 0; k < wsize; ++k)
            A_W_.row(k) = A_full_.row(W_[static_cast<std::size_t>(k)]);

        bool reduced_hessian_ok = true;
        solve_equality_subproblem_into(
            G, g_k_.head(n), A_W_.topRows(wsize), n, wsize,
            &reduced_hessian_ok);
        auto p = p_sub_.head(n);

        // Snapshot the working-set multipliers / indices for the
        // max-iteration exit (member storage, no allocation).
        last_lambda_W_.head(wsize) = lambda_sub_.head(wsize);
        last_W_ = W_;

        if(!reduced_hessian_ok)
        {
            build_full_lambda(lambda_sub_, W_, m_total, lambda_full_);
            status_ = qp_status::indefinite_hessian;
            iters_ = iter;
            return;
        }

        // A step under tol (1 + ||x||) is rounding at the iterate's magnitude: it is still taken, so a
        // near-optimal start lands on the subproblem minimizer, and the working set is then treated as
        // stationary. The working-set multipliers already satisfy A_W^T lambda = g + G p there.
        const Scalar p_norm = p.norm();
        bool stationary = p_norm < tol;
        if(!stationary)
        {
            const bool null_step = p_norm < tol * (Scalar(1) + x.norm());
            auto [alpha, blocking_idx] = blocking_step_length_member(
                x, p_sub_.head(n), m_total, n, m_eq);
            x += alpha * p;

            if(alpha < Scalar(1) && blocking_idx >= 0)
            {
                W_.push_back(blocking_idx);
                // Add constraint: Givens QR update
                const std::int32_t new_wsize = static_cast<std::int32_t>(W_.size());
                if(qr_valid_ && new_wsize <= n)
                {
                    rhs_lam_.head(n).noalias() =
                        A_full_.row(blocking_idx).head(n).transpose();
                    add_constraint_qr<Scalar>(
                        Q_explicit_, R_, rhs_lam_.head(n), new_wsize);
                    ++givens_update_count_;
                }
                else
                {
                    qr_valid_ = false;
                }
            }
            else if(null_step)
            {
                g_k_.head(n).noalias() = G * x;
                g_k_.head(n) += d;
                stationary = true;
            }
        }

        if(stationary)
        {
            std::int32_t drop = most_negative_multiplier(lambda_sub_, W_, m_eq, tol, bland);
            if(drop == -1)
            {
                build_full_lambda(lambda_sub_, W_, m_total, lambda_full_);
                const bool verified = terminal_kkt_holds(A_full_.leftCols(n), b_full_, G, d, x0, x, g_k_.head(n),
                                                         lambda_full_, m_eq, m_total, verify_tol, rhs_);
                status_ = verified ? qp_status::optimal : qp_status::unverified;
                iters_ = iter;
                return;
            }
            // Remove constraint: Givens QR downdate
            if(qr_valid_ && wsize > 1)
            {
                remove_constraint_qr<Scalar>(
                    Q_explicit_, R_, drop, wsize);
                ++givens_update_count_;
            }
            else
            {
                qr_valid_ = false;
            }
            W_.erase(W_.begin() + drop);
        }
    }

    // Max-iteration exit: return the last computed multipliers for the
    // working set they were solved against, not a zero vector.
    build_full_lambda(last_lambda_W_, last_W_, m_total, lambda_full_);
    status_ = qp_status::max_iterations;
    iters_ = max_iter;
}

}

#endif
