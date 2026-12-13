#ifndef HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_RECOVERY_H
#define HPP_GUARD_ARGMIN_DETAIL_KRAFT_LSQ_QP_RECOVERY_H

// kraft_lsq_qp_solver with Kraft's recovery from an inconsistent linearization: when the direct solve reports mode 4
// (infeasible inequalities) or mode 6 (rank-deficient equalities), the subproblem is retried with a slack s in [0, 1]
// that relaxes every constraint, its penalty rho growing across up to five attempts. An optimal direct solve returns
// unchanged; the workspaces of both dimensions are sized by resize(), so neither path allocates.
// Kraft, D. (1988). A Software Package for Sequential Quadratic Programming. DFVLR-FB 88-28, Section 3.4.

#include "argmin/detail/qp_result.h"
#include "argmin/detail/kraft_lsq_qp.h"
#include "argmin/types.h"

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

namespace recovery_detail
{

template <int N>
struct augmented_dim { static constexpr int value = N + 1; };

template <>
struct augmented_dim<Eigen::Dynamic> { static constexpr int value = Eigen::Dynamic; };

template <int N>
inline constexpr int augmented_dim_v = augmented_dim<N>::value;

}

template <typename Scalar = double, int N = argmin::dynamic_dimension>
class kraft_lsq_qp_recovery_solver
{
public:
    static constexpr int N_aug = recovery_detail::augmented_dim_v<N>;

    kraft_lsq_qp_recovery_solver() = default;

    // Sized for step boxes with the finite entries of [lower, upper], as kraft_lsq_qp_solver::resize.
    void resize(std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq, const Eigen::Vector<Scalar, N>& lower, const Eigen::Vector<Scalar, N>& upper)
    {
        augment_box_(n, lower, upper);
        solver_.resize(n, m_eq, m_ineq, lower, upper);
        solver_aug_.resize(n + 1, m_eq, m_ineq, p_lo_aug_, p_hi_aug_);

        const std::int32_t n_aug = n + 1;
        B_aug_.resize(n_aug, n_aug);
        g_aug_.resize(n_aug);
        A_eq_aug_.resize(m_eq, n_aug);
        A_ineq_aug_.resize(m_ineq, n_aug);
        B_recover_.resize(n, n);
        aug_.x.setZero(n_aug);
        aug_.lambda.setZero(m_eq + m_ineq);
    }

    // On a recovered step x is the first n entries of the augmented solution and the multipliers are the augmented
    // ones, which approximate the original problem's while s is small.
    template <int M = argmin::dynamic_dimension>
    qp_result<Scalar, N, M> solve(const Eigen::Matrix<Scalar, N, N>& B, const Eigen::Vector<Scalar, N>& g, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq,
                                  const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq,
                                  const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq, const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
    {
        qp_result<Scalar, N, M> out;
        solve_into<M>(out, B, g, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
        return out;
    }

    // A caller reusing the same qp_result at a stable problem shape incurs no per-solve allocation on either path.
    template <int M = argmin::dynamic_dimension>
    void solve_into(qp_result<Scalar, N, M>& out, const Eigen::Matrix<Scalar, N, N>& B, const Eigen::Vector<Scalar, N>& g,
                    const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq,
                    const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq,
                    const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
    {
        out.relaxation_factor = Scalar(0);
        solver_.template solve_into<M>(out, B, g, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
        if(out.status != qp_status::optimal)
            recover_<M>(out, B, g, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
    }

    // The direct path takes the factored Hessian (E^T E = B, E^T f = -g); only the recovery rebuilds B = E^T E, in
    // O(n^3 / 2), for the augmented Hessian.
    template <int M = argmin::dynamic_dimension>
    qp_result<Scalar, N, M> solve_with_factored_hessian(const Eigen::Matrix<Scalar, N, N>& E, const Eigen::Vector<Scalar, N>& f, const Eigen::Vector<Scalar, N>& g,
                                                        const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq,
                                                        const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq,
                                                        const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
    {
        qp_result<Scalar, N, M> out;
        solve_with_factored_hessian_into<M>(out, E, f, g, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
        return out;
    }

    template <int M = argmin::dynamic_dimension>
    void solve_with_factored_hessian_into(qp_result<Scalar, N, M>& out, const Eigen::Matrix<Scalar, N, N>& E, const Eigen::Vector<Scalar, N>& f,
                                          const Eigen::Vector<Scalar, N>& g, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq,
                                          const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq,
                                          const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq, const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
    {
        // A reused qp_result must not carry a previous step's relaxation_factor into a direct-optimal solve.
        out.relaxation_factor = Scalar(0);
        solver_.template solve_with_factored_hessian_into<M>(out, E, f, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
        if(out.status == qp_status::optimal)
            return;

        const std::int32_t n = static_cast<std::int32_t>(E.rows());
        if(B_recover_.rows() != n || B_recover_.cols() != n)
            B_recover_.resize(n, n);
        B_recover_.setZero();
        B_recover_.template selfadjointView<Eigen::Lower>().rankUpdate(E.transpose());
        B_recover_.template triangularView<Eigen::StrictlyUpper>() = B_recover_.transpose();
        recover_<M>(out, B_recover_, g, A_eq, b_eq, A_ineq, b_ineq, p_lo, p_hi);
    }

private:
    // Kraft's schedule: rho_0 = 100, rho_{k+1} = 10 rho_k, at most five attempts.
    static constexpr Scalar penalty_initial_ = Scalar(100);
    static constexpr Scalar penalty_growth_  = Scalar(10);
    static constexpr std::int32_t max_attempts_ = 5;

    kraft_lsq_qp_solver<Scalar, N>     solver_;
    kraft_lsq_qp_solver<Scalar, N_aug> solver_aug_;

    Eigen::Matrix<Scalar, N_aug, N_aug>             B_aug_;
    Eigen::Vector<Scalar, N_aug>                    g_aug_;
    Eigen::Matrix<Scalar, Eigen::Dynamic, N_aug>    A_eq_aug_;
    Eigen::Matrix<Scalar, Eigen::Dynamic, N_aug>    A_ineq_aug_;
    Eigen::Vector<Scalar, N_aug>                    p_lo_aug_;
    Eigen::Vector<Scalar, N_aug>                    p_hi_aug_;
    // Held as a member so the rare recovery from solve_with_factored_hessian does not allocate.
    Eigen::Matrix<Scalar, N, N>                     B_recover_;
    qp_result<Scalar, N_aug>                        aug_;

    // On exhaustion `out` keeps the direct result, flagged with relaxation_factor = 1.
    template <int M>
    void recover_(qp_result<Scalar, N, M>& out, const Eigen::Matrix<Scalar, N, N>& B, const Eigen::Vector<Scalar, N>& g, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq,
                  const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq,
                  const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq, const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi)
    {
        const std::int32_t n = static_cast<std::int32_t>(B.rows());
        augment_rows_(n, A_eq, b_eq, A_ineq, b_ineq);
        augment_objective_(n, B, g, p_lo, p_hi);

        Scalar rho = penalty_initial_;
        for(std::int32_t attempt = 0; attempt < max_attempts_; ++attempt)
        {
            B_aug_(n, n) = rho;
            solver_aug_.template solve_into<Eigen::Dynamic>(aug_, B_aug_, g_aug_, A_eq_aug_, b_eq, A_ineq_aug_, b_ineq, p_lo_aug_, p_hi_aug_);
            if(aug_.status == qp_status::optimal)
            {
                out.x.resize(n);
                out.x = aug_.x.head(n);
                out.lambda = aug_.lambda;
                out.status = qp_status::optimal;
                out.iterations = attempt + 2;  // 1 direct + (attempt+1) augmented
                out.relaxation_factor = aug_.x[n];
                return;
            }
            rho *= penalty_growth_;
        }
        out.relaxation_factor = Scalar(1);
    }

    void augment_rows_(std::int32_t n, const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_eq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_eq,
                       const Eigen::Matrix<Scalar, Eigen::Dynamic, N>& A_ineq, const Eigen::Vector<Scalar, Eigen::Dynamic>& b_ineq);

    void augment_objective_(std::int32_t n, const Eigen::Matrix<Scalar, N, N>& B, const Eigen::Vector<Scalar, N>& g, const Eigen::Vector<Scalar, N>& p_lo,
                            const Eigen::Vector<Scalar, N>& p_hi);

    void augment_box_(std::int32_t n, const Eigen::Vector<Scalar, N>& p_lo, const Eigen::Vector<Scalar, N>& p_hi);
};

}

// These define members out of class, so they need the complete class above.
#include "argmin/detail/kraft_lsq_qp_augmentation.h"

#endif
