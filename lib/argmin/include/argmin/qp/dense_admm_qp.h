#ifndef HPP_GUARD_ARGMIN_QP_DENSE_ADMM_QP_H
#define HPP_GUARD_ARGMIN_QP_DENSE_ADMM_QP_H

// Dense operator-splitting QP solver (OSQP-class ADMM), templated over N.
//
// Solves: min 0.5 * x^T P x + q^T x  s.t.  l <= A x <= u
//
// Each ADMM iteration solves the condensed SPD "indirect method" system
//   K x_tilde = sigma*x - q + A^T (diag(rho) z - y),
//   K = P + sigma*I + A^T diag(rho) A,
// factored once with Eigen::LLT on a constant n x n shape; K is refactored
// only when an accepted adaptive-rho update changes rho. The problem data is
// Ruiz-equilibrated (diagonal D, E and a cost scalar c) at pose time; those
// factors are frozen and reused by resolve(), which is the vectors-only
// (q, l, u) control-step hot path. Convergence and the primal/dual
// infeasibility certificates are evaluated on UNSCALED residuals. The
// adaptive-rho schedule triggers on a fixed iteration interval, never on a
// measured duration, so the solver reads no clock. A delta-regularized
// reduced-KKT polish (active set from dual signs that clear a relative
// threshold, corrected to a primal-dual fixed point, Eigen::PartialPivLU with
// iterative refinement, accepted only when both residuals improve and the
// objective does not worsen) lifts the accepted iterate toward ~1e-10.
//
// Allocation contract: every buffer and decomposition object is a member sized
// at construction; no allocation occurs inside resolve() after construction at
// fixed N (the value-returning solve()/resolve() overloads allocate the result
// vectors once; the RT loop uses solve_into()/resolve_into()). The condensed K
// is a fixed n x n member, so a fixed-N instantiation is bounded by Eigen's
// EIGEN_STACK_ALLOCATION_LIMIT (default 131072 bytes): N <= 128 for double.
//
// Reference: Stellato, Banjac, Goulart, Bemporad, Boyd (2020), "OSQP: An
//            operator splitting solver for quadratic programs," Math. Prog.
//            Comp. 12:637-672 -- Algorithm 1 (Section 3), Section 5.1 (Ruiz
//            equilibration), Section 5.2 (adaptive rho), Section 5.3 (polish);
//            osqp.org/docs/solver (KKT systems, termination, infeasibility
//            certificates). The equality-row rho boost 1e3 and the clamp range
//            [1e-6, 1e6] follow Section 5.2 and the reference implementation;
//            the solved-inaccurate report uses a relaxed tolerance at factor
//            K = 10, OSQP's convention on the iteration cap.

#include "argmin/qp/detail/polish_accept.h"
#include "argmin/qp/detail/polish_passes.h"
#include "argmin/qp/detail/polish_active_set.h"
#include "argmin/qp/qp_types.h"
#include "argmin/options/admm_defaults.h"
#include "argmin/options/dense_qp_options.h"
#include "argmin/expected.h"
#include "argmin/types.h"

#include <Eigen/LU>
#include <Eigen/Core>
#include <Eigen/Cholesky>

#include <cmath>
#include <limits>
#include <vector>
#include <cstdint>
#include <optional>
#include <algorithm>

namespace argmin
{

template <scalar Scalar = double, int N = argmin::dynamic_dimension>
class dense_admm_qp_solver
{
public:
    using result_type = qp_result<Scalar, N>;

    dense_admm_qp_solver(int n, int m)
        : n_cap_(n)
        , m_cap_(m)
        , seed_consumed_(false)
        , P_(n, n)
        , q_(n)
        , A_(m, n)
        , l_(m)
        , u_(m)
        , P_scaled_(n, n)
        , q_scaled_(n)
        , A_scaled_(m, n)
        , l_scaled_(m)
        , u_scaled_(m)
        , D_(n)
        , E_(m)
        , Einv_(m)
        , scan_n_(n)
        , scan_m_(m)
        , rho_vec_(m)
        , rho_inv_vec_(m)
        , base_mult_(m)
        , K_(n, n)
        , llt_(n)
        , ldlt_P_(n)
        , scratch_mn_(m, n)
        , x_(n)
        , x_tilde_(n)
        , rhs_(n)
        , z_(m)
        , z_tilde_(m)
        , z_prev_(m)
        , y_(m)
        , x_iter_prev_(n)
        , y_iter_prev_(m)
        , x_unscaled_(n)
        , Px_buf_(n)
        , Aty_buf_(n)
        , rd_(n)
        , y_unscaled_(m)
        , z_unscaled_(m)
        , Ax_buf_(m)
        , rp_(m)
        , ntmp_(n)
        , ntmp2_(n)
        , mtmp_(m)
        , mtmp2_(m)
        , ws_x_(vector<Scalar, N>::Zero(n))
        , ws_y_(vector<Scalar>::Zero(m))
        , ws_y_len_(0)
        , K_red_(n + m, n + m)
        , K_red_reg_(n + m, n + m)
        , lu_(n + m)
        , rhs_red_(n + m)
        , sol_red_(n + m)
        , refine_res_(n + m)
        , refine_corr_(n + m)
        , polish_set_(m)
        , px_x_(n)
        , px_y_(m)
    {
    }

    dense_admm_qp_solver() : seed_consumed_(false), ws_y_len_(0), polish_set_(0) {}

    expected<result_type, qp_error>
    solve(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q,
          const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l,
          const vector<Scalar>& u, const dense_qp_options<Scalar>& opts = {})
    {
        result_type out;
        if(auto err = solve_into(P, q, A, l, u, out, opts))
            return argmin::unexpected<qp_error>{*err};
        return out;
    }

    expected<result_type, qp_error>
    resolve(const vector<Scalar, N>& q, const vector<Scalar>& l,
            const vector<Scalar>& u, const dense_qp_options<Scalar>& opts = {})
    {
        result_type out;
        if(auto err = resolve_into(q, l, u, out, opts))
            return argmin::unexpected<qp_error>{*err};
        return out;
    }

    // Fill-into sibling of solve(): poses the problem (copy + Ruiz scaling +
    // factor K) and runs warm-started ADMM into a caller-owned result. Returns
    // an error only on an argument/precondition violation; solver outcomes
    // travel in out.status.
    std::optional<qp_error>
    solve_into(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q,
               const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l,
               const vector<Scalar>& u, result_type& out, const dense_qp_options<Scalar>& opts = {})
    {
        if(auto err = validate_option_domains(opts))
            return err;
        if(auto err = validate_full(P, q, A, l, u))
            return err;
        if(auto err = pose(P, q, A, l, u, opts))
            return err;
        if(auto err = run_admm(opts))
            return err;
        finalize(opts, out);
        return std::nullopt;
    }

    // Vectors-only hot path: updates (q, l, u), reuses the frozen Ruiz factors
    // and the K factorization, warm-starts from the retained iterate. Allocates
    // nothing after construction at fixed N.
    std::optional<qp_error>
    resolve_into(const vector<Scalar, N>& q, const vector<Scalar>& l,
                 const vector<Scalar>& u, result_type& out, const dense_qp_options<Scalar>& opts = {})
    {
        if(auto err = validate_option_domains(opts))
            return err;
        if(!posed_)
            return qp_error::invalid_problem;
        if(q.size() != n_ || static_cast<int>(l.size()) != m_
           || static_cast<int>(u.size()) != m_)
            return qp_error::dimension_mismatch;
        if(!q.allFinite())
            return qp_error::non_finite_input;
        for(int i = 0; i < m_; ++i)
        {
            if(std::isnan(l[i]) || std::isnan(u[i]))
                return qp_error::non_finite_input;
            if(l[i] > u[i])
                return qp_error::invalid_bounds;
        }
        q_.head(n_) = q;
        if(m_ > 0)
        {
            l_.head(m_) = l;
            u_.head(m_) = u;
        }
        rescale_vectors();
        seed_iterates(opts);
        if(auto err = run_admm(opts))
            return err;
        finalize(opts, out);
        return std::nullopt;
    }

    // Rejects rather than clamps: a seed shorter than the primal capacity would
    // read past its end, and one longer than the dual capacity would write past
    // ws_y_'s. Both are silent in a release build. A non-finite seed is refused
    // too, since nothing downstream re-checks it before it enters the iterate.
    std::optional<qp_error> warm_start(const vector<Scalar, N>& x, const vector<Scalar>& y)
    {
        if(x.size() < n_cap_ || static_cast<int>(y.size()) > m_cap_)
            return qp_error::dimension_mismatch;
        if(!x.head(n_cap_).allFinite() || (y.size() > 0 && !y.allFinite()))
            return qp_error::non_finite_input;
        ws_x_.head(n_cap_) = x.head(n_cap_);
        if(y.size() > 0)
            ws_y_.head(static_cast<int>(y.size())) = y;
        ws_y_len_ = static_cast<std::int32_t>(y.size());
        has_warm_ = true;
        return std::nullopt;
    }

    void reset()
    {
        has_warm_ = false;
        x_.setZero();
        y_.setZero();
        z_.setZero();
    }

    // Read-only view of the Ruiz equilibration factors frozen at pose time. A
    // vectors-only resolve() reuses them verbatim (it never re-equilibrates),
    // so a caller can assert they are unchanged across a resolve.
    Scalar scaling_cost() const { return c_; }
    const vector<Scalar, N>& scaling_primal() const { return D_; }
    const vector<Scalar>& scaling_dual() const { return E_; }

private:
    static constexpr int inaccurate_factor_ = 10;

    std::optional<qp_error> validate_option_domains(const dense_qp_options<Scalar>& o) const
    {
        const auto positive = [](Scalar v) { return std::isfinite(v) && v > Scalar(0); };
        const auto nonnegative = [](Scalar v) { return std::isfinite(v) && v >= Scalar(0); };
        const bool penalties = positive(o.rho) && positive(o.sigma) && positive(o.delta);
        const bool polish = nonnegative(o.polish_violation_tol);
        const bool relaxation = std::isfinite(o.alpha) && o.alpha > Scalar(0) && o.alpha < Scalar(2);
        const bool adaptive = std::isfinite(o.adaptive_rho_tolerance) && o.adaptive_rho_tolerance >= Scalar(1);
        const bool convergence = nonnegative(o.eps_abs) && nonnegative(o.eps_rel) && (o.eps_abs > Scalar(0) || o.eps_rel > Scalar(0));
        const bool certificates = positive(o.eps_prim_inf) && positive(o.eps_dual_inf);
        const bool budget = o.max_iterations > 0 && o.max_iterations <= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
        if(penalties && polish && relaxation && adaptive && convergence && certificates && budget)
            return std::nullopt;
        return qp_error::invalid_options;
    }

    std::optional<qp_error>
    validate_full(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q,
                  const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l,
                  const vector<Scalar>& u) const
    {
        const int n = static_cast<int>(P.rows());
        const int m = static_cast<int>(A.rows());
        if(P.cols() != n || A.cols() != n || q.size() != n
           || static_cast<int>(l.size()) != m || static_cast<int>(u.size()) != m)
            return qp_error::dimension_mismatch;
        if(n <= 0)
            return qp_error::dimension_mismatch;
        if(n != n_cap_ || m > m_cap_)
            return qp_error::capacity_exceeded;
        if(!P.allFinite() || !q.allFinite() || !A.allFinite())
            return qp_error::non_finite_input;
        for(int i = 0; i < m; ++i)
        {
            if(std::isnan(l[i]) || std::isnan(u[i]))
                return qp_error::non_finite_input;
            if(l[i] > u[i])
                return qp_error::invalid_bounds;
        }
        return std::nullopt;
    }

    std::optional<qp_error> pose(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q,
                                 const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l,
                                 const vector<Scalar>& u, const dense_qp_options<Scalar>& opts)
    {
        if(opts.validate_convexity && !problem_is_convex(P))
            return qp_error::invalid_problem;
        posed_ = false;
        n_ = static_cast<int>(P.rows());
        m_ = static_cast<int>(A.rows());
        sigma_ = static_cast<Scalar>(opts.sigma);
        P_ = P;
        q_.head(n_) = q;
        if(m_ > 0)
        {
            A_.topRows(m_) = A;
            l_.head(m_) = l;
            u_.head(m_) = u;
        }
        ruiz(opts);
        if(m_ > 0)
            Einv_.head(m_) = E_.head(m_).cwiseInverse();
        init_rho(opts);
        if(!build_and_factor_K())
            return qp_error::factorization_failed;
        seed_iterates(opts);
        posed_ = true;
        return std::nullopt;
    }

    // Symmetry and inertia share one relative tolerance, 10 n eps: a P assembled from
    // floating-point products carries asymmetry and semidefinite round-off of that order.
    bool problem_is_convex(const matrix<Scalar, N, N>& P)
    {
        const int n = static_cast<int>(P.rows());
        const Scalar tol = Scalar(10) * static_cast<Scalar>(n) * std::numeric_limits<Scalar>::epsilon();
        Scalar asymmetry = Scalar(0);
        for(int j = 0; j < n; ++j)
            for(int i = j + 1; i < n; ++i)
                asymmetry = std::max(asymmetry, std::abs(P(i, j) - P(j, i)));
        if(asymmetry > tol * std::max(Scalar(1), P.cwiseAbs().maxCoeff()))
            return false;
        ldlt_P_.compute(P.template selfadjointView<Eigen::Lower>());
        if(ldlt_P_.info() != Eigen::Success)
            return false;
        const Scalar d_max = std::max(ldlt_P_.vectorD().maxCoeff(), Scalar(0));
        return ldlt_P_.vectorD().minCoeff() >= -tol * d_max;
    }

    // Modified Ruiz equilibration on the stacked KKT form [P A^T; A 0] plus a
    // cost scaling c. Reference: Stellato et al. 2020, Section 5.1.
    void ruiz(const dense_qp_options<Scalar>& opts)
    {
        P_scaled_ = P_;
        q_scaled_.head(n_) = q_.head(n_);
        if(m_ > 0)
            A_scaled_.topRows(m_) = A_.topRows(m_);
        D_.head(n_).setOnes();
        if(m_ > 0)
            E_.head(m_).setOnes();
        c_ = Scalar(1);

        for(int it = 0; it < static_cast<int>(opts.scaling); ++it)
        {
            for(int j = 0; j < n_; ++j)
            {
                Scalar d = P_scaled_.col(j).cwiseAbs().maxCoeff();
                if(m_ > 0)
                    d = std::max(d, A_scaled_.col(j).head(m_).cwiseAbs().maxCoeff());
                scan_n_[j] = d > Scalar(0) ? Scalar(1) / std::sqrt(d) : Scalar(1);
            }
            for(int i = 0; i < m_; ++i)
            {
                const Scalar e = A_scaled_.row(i).cwiseAbs().maxCoeff();
                scan_m_[i] = e > Scalar(0) ? Scalar(1) / std::sqrt(e) : Scalar(1);
            }

            P_scaled_.array().rowwise() *= scan_n_.head(n_).transpose().array();
            P_scaled_.array().colwise() *= scan_n_.head(n_).array();
            q_scaled_.head(n_).array() *= scan_n_.head(n_).array();
            if(m_ > 0)
            {
                A_scaled_.topRows(m_).array().rowwise() *= scan_n_.head(n_).transpose().array();
                A_scaled_.topRows(m_).array().colwise() *= scan_m_.head(m_).array();
            }
            D_.head(n_).array() *= scan_n_.head(n_).array();
            if(m_ > 0)
                E_.head(m_).array() *= scan_m_.head(m_).array();

            Scalar mean_pcol = Scalar(0);
            for(int j = 0; j < n_; ++j)
                mean_pcol += P_scaled_.col(j).cwiseAbs().maxCoeff();
            mean_pcol /= static_cast<Scalar>(n_);
            const Scalar qn = q_scaled_.head(n_).cwiseAbs().maxCoeff();
            const Scalar denom = std::max(mean_pcol, qn);
            const Scalar gamma = denom > Scalar(0) ? Scalar(1) / denom : Scalar(1);
            P_scaled_ *= gamma;
            q_scaled_.head(n_) *= gamma;
            c_ *= gamma;
        }

        if(m_ > 0)
        {
            l_scaled_.head(m_) = E_.head(m_).cwiseProduct(l_.head(m_));
            u_scaled_.head(m_) = E_.head(m_).cwiseProduct(u_.head(m_));
        }
    }

    void rescale_vectors()
    {
        q_scaled_.head(n_) = c_ * D_.head(n_).cwiseProduct(q_.head(n_));
        if(m_ > 0)
        {
            l_scaled_.head(m_) = E_.head(m_).cwiseProduct(l_.head(m_));
            u_scaled_.head(m_) = E_.head(m_).cwiseProduct(u_.head(m_));
        }
    }

    void init_rho(const dense_qp_options<Scalar>& opts)
    {
        current_rho_ = static_cast<Scalar>(opts.rho);
        for(int i = 0; i < m_; ++i)
        {
            const bool eq = detail::is_equality_bound(l_[i], u_[i], admm_defaults<Scalar>::eq_tol);
            base_mult_[i] = eq ? admm_defaults<Scalar>::eq_boost : Scalar(1);
        }
        rebuild_rho_vec();
    }

    void rebuild_rho_vec()
    {
        for(int i = 0; i < m_; ++i)
            rho_vec_[i] = std::clamp(current_rho_ * base_mult_[i], admm_defaults<Scalar>::rho_min, admm_defaults<Scalar>::rho_max);
        if(m_ > 0)
            rho_inv_vec_.head(m_) = rho_vec_.head(m_).cwiseInverse();
    }

    bool build_and_factor_K()
    {
        K_ = P_scaled_;
        K_.diagonal().array() += sigma_;
        if(m_ > 0)
        {
            scratch_mn_.topRows(m_).noalias() =
                rho_vec_.head(m_).asDiagonal() * A_scaled_.topRows(m_);
            K_.noalias() += A_scaled_.topRows(m_).transpose() * scratch_mn_.topRows(m_);
        }
        llt_.compute(K_);
        return llt_.info() == Eigen::Success;
    }

    // A stored seed is consumed only when its length matches the posed problem,
    // not the capacity; a dual seed that does not match is replaced by zeros.
    void seed_iterates(const dense_qp_options<Scalar>& opts)
    {
        seed_consumed_ = opts.warm_start && has_warm_ && static_cast<int>(ws_x_.size()) == n_;
        if(seed_consumed_)
        {
            x_.head(n_) = ws_x_.head(n_).cwiseQuotient(D_.head(n_));
            if(m_ > 0)
            {
                if(ws_y_len_ == m_)
                    y_.head(m_) = c_ * ws_y_.head(m_).cwiseQuotient(E_.head(m_));
                else
                    y_.head(m_).setZero();
                // The A*x product is evaluated into a scratch member first: a
                // matrix-vector product nested inside a coefficient-wise
                // cwiseMax/cwiseMin chain forces Eigen to heap-allocate the
                // intermediate, which would break the resolve() allocation
                // contract at fixed N.
                mtmp_.head(m_).noalias() = A_scaled_.topRows(m_) * x_.head(n_);
                z_.head(m_) = mtmp_.head(m_)
                                  .cwiseMax(l_scaled_.head(m_))
                                  .cwiseMin(u_scaled_.head(m_));
            }
        }
        else
        {
            x_.head(n_).setZero();
            if(m_ > 0)
            {
                y_.head(m_).setZero();
                z_.head(m_).setZero();
            }
        }
    }

    // Algorithm 1. All products land in members with .noalias(); the z-step is
    // the box projection cwiseMax(l).cwiseMin(u).
    void admm_step(const dense_qp_options<Scalar>& opts)
    {
        const Scalar alpha = static_cast<Scalar>(opts.alpha);
        x_iter_prev_.head(n_) = x_.head(n_);
        if(m_ > 0)
            y_iter_prev_.head(m_) = y_.head(m_);

        rhs_.head(n_) = sigma_ * x_.head(n_) - q_scaled_.head(n_);
        if(m_ > 0)
        {
            mtmp_.head(m_) = rho_vec_.head(m_).cwiseProduct(z_.head(m_)) - y_.head(m_);
            rhs_.head(n_).noalias() += A_scaled_.topRows(m_).transpose() * mtmp_.head(m_);
        }
        x_tilde_.head(n_) = llt_.solve(rhs_.head(n_));
        x_.head(n_) = alpha * x_tilde_.head(n_) + (Scalar(1) - alpha) * x_.head(n_);
        if(m_ > 0)
        {
            z_tilde_.head(m_).noalias() = A_scaled_.topRows(m_) * x_tilde_.head(n_);
            z_prev_.head(m_) = z_.head(m_);
            z_.head(m_) = (alpha * z_tilde_.head(m_) + (Scalar(1) - alpha) * z_prev_.head(m_)
                           + rho_inv_vec_.head(m_).cwiseProduct(y_.head(m_)))
                              .cwiseMax(l_scaled_.head(m_))
                              .cwiseMin(u_scaled_.head(m_));
            y_.head(m_) += rho_vec_.head(m_).cwiseProduct(
                alpha * z_tilde_.head(m_) + (Scalar(1) - alpha) * z_prev_.head(m_) - z_.head(m_));
        }
    }

    std::optional<qp_error> run_admm(const dense_qp_options<Scalar>& opts)
    {
        status_ = qp_solve_status::max_iterations;
        iters_ = 0;
        const int maxit = static_cast<int>(opts.max_iterations);
        const int check = std::max(1, static_cast<int>(opts.check_termination));
        const int rho_iv = static_cast<int>(opts.adaptive_rho_interval);
        for(int k = 0; k < maxit; ++k)
        {
            admm_step(opts);
            iters_ = k + 1;
            bool have_resid = false;
            if((k + 1) % check == 0)
            {
                refresh_residuals();
                have_resid = true;
                if(converged(opts))
                {
                    status_ = qp_solve_status::solved;
                    break;
                }
                if(check_primal_infeasible(opts))
                {
                    status_ = qp_solve_status::primal_infeasible;
                    break;
                }
                if(check_dual_infeasible(opts))
                {
                    status_ = qp_solve_status::dual_infeasible;
                    break;
                }
            }
            if(opts.adaptive_rho && rho_iv > 0 && (k + 1) % rho_iv == 0)
            {
                if(!have_resid)
                    refresh_residuals();
                if(!maybe_update_rho(opts))
                    return qp_error::factorization_failed;
            }
        }
        if(status_ == qp_solve_status::max_iterations)
        {
            refresh_residuals();
            if(relaxed_converged(opts))
                status_ = qp_solve_status::solved_inaccurate;
        }
        return std::nullopt;
    }

    void refresh_residuals()
    {
        compute_unscaled_from_scaled();
        residual_norms(x_unscaled_, y_unscaled_, z_unscaled_, rp_norm_, rd_norm_,
                       prim_scale_, dual_scale_);
    }

    void compute_unscaled_from_scaled()
    {
        x_unscaled_.head(n_) = D_.head(n_).cwiseProduct(x_.head(n_));
        if(m_ > 0)
        {
            y_unscaled_.head(m_) = E_.head(m_).cwiseProduct(y_.head(m_)) / c_;
            z_unscaled_.head(m_) = Einv_.head(m_).cwiseProduct(z_.head(m_));
        }
    }

    void residual_norms(const vector<Scalar, N>& xu, const vector<Scalar>& yu,
                        const vector<Scalar>& zu, Scalar& rpn, Scalar& rdn, Scalar& ps,
                        Scalar& ds)
    {
        Px_buf_.head(n_).noalias() = P_ * xu.head(n_);
        rd_.head(n_) = Px_buf_.head(n_) + q_.head(n_);
        Scalar ax_inf = Scalar(0);
        Scalar z_inf = Scalar(0);
        Scalar aty_inf = Scalar(0);
        rpn = Scalar(0);
        if(m_ > 0)
        {
            Ax_buf_.head(m_).noalias() = A_.topRows(m_) * xu.head(n_);
            Aty_buf_.head(n_).noalias() = A_.topRows(m_).transpose() * yu.head(m_);
            rd_.head(n_) += Aty_buf_.head(n_);
            rp_.head(m_) = Ax_buf_.head(m_) - zu.head(m_);
            rpn = rp_.head(m_).cwiseAbs().maxCoeff();
            ax_inf = Ax_buf_.head(m_).cwiseAbs().maxCoeff();
            z_inf = zu.head(m_).cwiseAbs().maxCoeff();
            aty_inf = Aty_buf_.head(n_).cwiseAbs().maxCoeff();
        }
        rdn = rd_.head(n_).cwiseAbs().maxCoeff();
        const Scalar q_inf = q_.head(n_).cwiseAbs().maxCoeff();
        const Scalar px_inf = Px_buf_.head(n_).cwiseAbs().maxCoeff();
        ps = std::max(ax_inf, z_inf);
        ds = std::max(px_inf, std::max(aty_inf, q_inf));
    }

    bool converged(const dense_qp_options<Scalar>& o) const
    {
        const Scalar ep = static_cast<Scalar>(o.eps_abs);
        const Scalar er = static_cast<Scalar>(o.eps_rel);
        const bool p = m_ == 0 || rp_norm_ <= ep + er * prim_scale_;
        const bool d = rd_norm_ <= ep + er * dual_scale_;
        return p && d;
    }

    bool relaxed_converged(const dense_qp_options<Scalar>& o) const
    {
        const Scalar ep = Scalar(inaccurate_factor_) * static_cast<Scalar>(o.eps_abs);
        const Scalar er = Scalar(inaccurate_factor_) * static_cast<Scalar>(o.eps_rel);
        const bool p = m_ == 0 || rp_norm_ <= ep + er * prim_scale_;
        const bool d = rd_norm_ <= ep + er * dual_scale_;
        return p && d;
    }

    // Certificates from the successive-iterate deltas dy, dx (Banjac et al.
    // 2019; Stellato et al. 2020, Section 3.4). Deltas are unscaled so the
    // bound tests use the caller's l, u.
    bool check_primal_infeasible(const dense_qp_options<Scalar>& o)
    {
        if(m_ == 0)
            return false;
        mtmp_.head(m_) = E_.head(m_).cwiseProduct(y_.head(m_) - y_iter_prev_.head(m_)) / c_;
        const Scalar dy_inf = mtmp_.head(m_).cwiseAbs().maxCoeff();
        if(dy_inf <= Scalar(0))
            return false;
        ntmp_.head(n_).noalias() = A_.topRows(m_).transpose() * mtmp_.head(m_);
        if(ntmp_.head(n_).cwiseAbs().maxCoeff() > static_cast<Scalar>(o.eps_prim_inf) * dy_inf)
            return false;
        Scalar sup = Scalar(0);
        for(int i = 0; i < m_; ++i)
        {
            const Scalar d = mtmp_[i];
            if(d > Scalar(0))
                sup += u_[i] * d;
            else if(d < Scalar(0))
                sup += l_[i] * d;
        }
        // Scaled rather than a bare sign test: when dy lands in the null space
        // of A^T -- which redundant rows produce -- sup is a round-off quantity
        // whose sign is arbitrary, and a bare test would certify a feasible
        // problem as infeasible.
        return sup < -static_cast<Scalar>(o.eps_prim_inf) * dy_inf;
    }

    bool check_dual_infeasible(const dense_qp_options<Scalar>& o)
    {
        ntmp_.head(n_) = D_.head(n_).cwiseProduct(x_.head(n_) - x_iter_prev_.head(n_));
        const Scalar dx_inf = ntmp_.head(n_).cwiseAbs().maxCoeff();
        if(dx_inf <= Scalar(0))
            return false;
        ntmp2_.head(n_).noalias() = P_ * ntmp_.head(n_);
        if(ntmp2_.head(n_).cwiseAbs().maxCoeff() > static_cast<Scalar>(o.eps_dual_inf) * dx_inf)
            return false;
        if(q_.head(n_).dot(ntmp_.head(n_)) > -static_cast<Scalar>(o.eps_dual_inf) * dx_inf)
            return false;
        if(m_ > 0)
        {
            mtmp_.head(m_).noalias() = A_.topRows(m_) * ntmp_.head(n_);
            const Scalar tol = static_cast<Scalar>(o.eps_dual_inf) * dx_inf;
            for(int i = 0; i < m_; ++i)
            {
                const Scalar adx = mtmp_[i];
                if(std::isfinite(u_[i]) && adx > tol)
                    return false;
                if(std::isfinite(l_[i]) && adx < -tol)
                    return false;
            }
        }
        return true;
    }

    // A failed refactor has already overwritten the previous factor, so the posed state is
    // dropped and the caller must pose again.
    bool maybe_update_rho(const dense_qp_options<Scalar>& o)
    {
        if(m_ == 0)
            return true;
        const Scalar num = prim_scale_ > Scalar(0) ? rp_norm_ / prim_scale_ : rp_norm_;
        const Scalar den = dual_scale_ > Scalar(0) ? rd_norm_ / dual_scale_ : rd_norm_;
        if(num <= Scalar(0) || den <= Scalar(0))
            return true;
        const Scalar ratio = std::sqrt(num / den);
        const Scalar tol = static_cast<Scalar>(o.adaptive_rho_tolerance);
        if(ratio > tol || ratio < Scalar(1) / tol)
        {
            current_rho_ = std::clamp(current_rho_ * ratio, admm_defaults<Scalar>::rho_min, admm_defaults<Scalar>::rho_max);
            rebuild_rho_vec();
            posed_ = build_and_factor_K();
        }
        return posed_;
    }

    void finalize(const dense_qp_options<Scalar>& o, result_type& out)
    {
        // The ADMM iterate's primal residual is Ax - z against the operator-
        // splitting auxiliary z (Stellato et al. 2020, Section 3.4), not the
        // feasibility violation: z and Ax generally differ, so this residual is
        // the honest metric the polish must beat.
        compute_unscaled_from_scaled();
        Scalar rpn = Scalar(0);
        Scalar rdn = Scalar(0);
        Scalar ps = Scalar(0);
        Scalar ds = Scalar(0);
        residual_norms(x_unscaled_, y_unscaled_, z_unscaled_, rpn, rdn, ps, ds);

        // residual_norms leaves P*x in Px_buf_.
        const Scalar iterate_objective = Scalar(0.5) * x_unscaled_.head(n_).dot(Px_buf_.head(n_))
                                         + q_.head(n_).dot(x_unscaled_.head(n_));

        bool polished = false;
        if(o.polish
           && (status_ == qp_solve_status::solved || status_ == qp_solve_status::solved_inaccurate))
        {
            if(try_polish(o, rpn, rdn, iterate_objective))
            {
                polished = true;
                x_unscaled_.head(n_) = px_x_.head(n_);
                if(m_ > 0)
                {
                    y_unscaled_.head(m_) = px_y_.head(m_);
                    // Scratch the A*x product before the box projection; see the
                    // note in seed_iterates on the cwise-chain allocation. Ax_buf_
                    // is overwritten by the residual_norms call below.
                    Ax_buf_.head(m_).noalias() = A_.topRows(m_) * x_unscaled_.head(n_);
                    z_unscaled_.head(m_) = Ax_buf_.head(m_)
                                               .cwiseMax(l_.head(m_))
                                               .cwiseMin(u_.head(m_));
                }
                residual_norms(x_unscaled_, y_unscaled_, z_unscaled_, rpn, rdn, ps, ds);
            }
        }

        out.x = x_unscaled_.head(n_);
        if(m_ > 0)
            out.y = y_unscaled_.head(m_);
        else
            out.y.resize(0);
        out.status = status_;
        out.iterations = iters_;
        out.polished = polished;
        out.warm_started = seed_consumed_;
        out.primal_residual = m_ > 0 ? rpn : Scalar(0);
        out.dual_residual = rdn;
        ntmp_.head(n_).noalias() = P_ * x_unscaled_.head(n_);
        out.objective_value = Scalar(0.5) * x_unscaled_.head(n_).dot(ntmp_.head(n_))
                              + q_.head(n_).dot(x_unscaled_.head(n_));

        if(o.warm_start)
        {
            ws_x_.head(n_) = x_unscaled_.head(n_);
            if(m_ > 0)
                ws_y_.head(m_) = y_unscaled_.head(m_);
            ws_y_len_ = m_;
            has_warm_ = true;
        }
    }

    // Delta-regularized reduced-KKT polish (Stellato et al. 2020, Section 5.3)
    // on the active set read from the unscaled dual signs and corrected to a
    // primal-dual fixed point. The reduced system is assembled into the leading
    // block of a constant (n + m_cap) padded shape with an identity trailing
    // block, so PartialPivLU always factors the same size (no reallocation).
    // Contingency: partial pivoting CAN select a pivot from the identity
    // trailing block; a padded-vs-unpadded equivalence test guards this, and if
    // it ever fails the fallback is a fixed shape at exactly (n + m) with every
    // row present and the inactive rows delta-slacked.
    //
    // Two departures from the reference implementation's accept rule answer one observed failure: a multiplier
    // that is pure round-off (|y_i| ~ 1e-17 against a dual norm of order one) has an arbitrary sign and pins its
    // row to a bound it is nowhere near, yet the resulting point improves BOTH residuals, so a residual-only test
    // returned a grossly suboptimal answer labeled solved. So a multiplier must clear a relative threshold before
    // it is read as a bound assignment, and the polished pair must not worsen the objective.
    bool try_polish(const dense_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj)
    {
        const Scalar y_inf = m_ > 0 ? y_unscaled_.head(m_).cwiseAbs().maxCoeff() : Scalar(0);
        const Scalar active_tol = admm_defaults<Scalar>::polish_active_tol * std::max(Scalar(1), y_inf);
        polish_set_.select(y_unscaled_.head(m_), m_, active_tol);
        const auto pass = [&] { return correction_pass(o, active_tol); };
        if(!detail::run_polish_passes(pass, o.polish_max_corrections))
            return false;
        return polish_accepted(o, cur_rp, cur_rd, cur_obj, y_inf);
    }

    detail::polish_pass correction_pass(const dense_qp_options<Scalar>& o, Scalar active_tol)
    {
        assemble_polish_kkt(static_cast<Scalar>(o.delta));
        if(!solve_polish_kkt(o))
            return detail::polish_pass::failed;
        px_x_.head(n_) = sol_red_.head(n_);
        if(m_ > 0)
        {
            polish_set_.scatter(sol_red_.segment(n_, polish_set_.size()), px_y_, m_);
            // Scratched before the box projection, as in seed_iterates, so the cwise chain does not allocate.
            Ax_buf_.head(m_).noalias() = A_.topRows(m_) * px_x_.head(n_);
            mtmp2_.head(m_) = Ax_buf_.head(m_).cwiseMax(l_.head(m_)).cwiseMin(u_.head(m_));
        }
        if(polish_set_.correct(px_y_.head(m_), Ax_buf_.head(m_), l_.head(m_), u_.head(m_), m_, active_tol, o.polish_violation_tol,
                               admm_defaults<Scalar>::eq_tol))
            return detail::polish_pass::corrected;
        return detail::polish_pass::settled;
    }

    void assemble_polish_kkt(Scalar delta)
    {
        const int dim = n_ + polish_set_.size();
        const int pad = n_ + m_cap_;
        K_red_.topLeftCorner(pad, pad).setZero();
        K_red_.topLeftCorner(n_, n_) = P_;
        place_polish_rows(polish_set_.lower(), n_);
        place_polish_rows(polish_set_.upper(), n_ + static_cast<int>(polish_set_.lower().size()));
        for(int j = dim; j < pad; ++j)
            K_red_(j, j) = Scalar(1);

        rhs_red_.head(pad).setZero();
        rhs_red_.head(n_) = -q_.head(n_);
        polish_set_.fill_bounds(rhs_red_.segment(n_, polish_set_.size()), l_.head(m_), u_.head(m_));

        K_red_reg_.topLeftCorner(pad, pad) = K_red_.topLeftCorner(pad, pad);
        for(int j = 0; j < n_; ++j)
            K_red_reg_(j, j) += delta;
        for(int j = n_; j < dim; ++j)
            K_red_reg_(j, j) -= delta;
        lu_.compute(K_red_reg_.topLeftCorner(pad, pad));
    }

    void place_polish_rows(const std::vector<std::int32_t>& rows, int offset)
    {
        for(std::size_t k = 0; k < rows.size(); ++k)
        {
            const int r = offset + static_cast<int>(k);
            K_red_.block(r, 0, 1, n_) = A_.row(rows[k]).head(n_);
            K_red_.block(0, r, n_, 1) = A_.row(rows[k]).head(n_).transpose();
        }
    }

    bool solve_polish_kkt(const dense_qp_options<Scalar>& o)
    {
        const int pad = n_ + m_cap_;
        sol_red_.head(pad) = lu_.solve(rhs_red_.head(pad));
        const auto residual = [this, pad] {
            refine_res_.head(pad).noalias() = rhs_red_.head(pad) - K_red_.topLeftCorner(pad, pad) * sol_red_.head(pad);
            return refine_res_.head(pad).cwiseAbs().maxCoeff();
        };
        const auto apply = [this, pad] {
            refine_corr_.head(pad) = lu_.solve(refine_res_.head(pad));
            sol_red_.head(pad) += refine_corr_.head(pad);
        };
        const Scalar floor = std::numeric_limits<Scalar>::epsilon() * std::max(Scalar(1), rhs_red_.head(pad).cwiseAbs().maxCoeff());
        detail::refine_polish(residual, apply, o.polish_refine_iter, o.polish_refine_max, floor);
        return sol_red_.head(pad).allFinite();
    }

    bool polish_accepted(const dense_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj, Scalar y_inf)
    {
        Scalar rpn = Scalar(0);
        Scalar rdn = Scalar(0);
        Scalar ps = Scalar(0);
        Scalar ds = Scalar(0);
        residual_norms(px_x_, px_y_, mtmp2_, rpn, rdn, ps, ds);
        const Scalar polished_objective =
            Scalar(0.5) * px_x_.head(n_).dot(Px_buf_.head(n_)) + q_.head(n_).dot(px_x_.head(n_));
        // The iterate is accepted while still slightly infeasible, and an
        // infeasible point can undercut the optimal objective. The multipliers
        // price that violation, so the amount of objective an accepted iterate
        // can hide is of the order of the convergence tolerance scaled by the
        // dual magnitude -- anything beyond that is a broken polish, not
        // rounding.
        const Scalar tol = std::max(static_cast<Scalar>(o.eps_abs),
                                    static_cast<Scalar>(o.eps_rel) * std::abs(cur_obj));
        const Scalar slack = tol * (Scalar(1) + y_inf);
        return detail::polish_is_accepted(rpn, rdn, cur_rp, cur_rd,
                                          polished_objective, cur_obj, slack, m_ > 0);
    }

    int n_cap_{0};
    int m_cap_{0};
    int n_{0};
    int m_{0};
    Scalar sigma_{admm_defaults<Scalar>::sigma};
    Scalar c_{Scalar(1)};
    Scalar current_rho_{admm_defaults<Scalar>::rho};
    bool posed_{false};
    bool has_warm_{false};
    bool seed_consumed_;

    matrix<Scalar, N, N> P_;
    vector<Scalar, N> q_;
    matrix<Scalar, dynamic_dimension, N> A_;
    vector<Scalar> l_;
    vector<Scalar> u_;

    matrix<Scalar, N, N> P_scaled_;
    vector<Scalar, N> q_scaled_;
    matrix<Scalar, dynamic_dimension, N> A_scaled_;
    vector<Scalar> l_scaled_;
    vector<Scalar> u_scaled_;

    vector<Scalar, N> D_;
    vector<Scalar> E_;
    vector<Scalar> Einv_;
    vector<Scalar, N> scan_n_;
    vector<Scalar> scan_m_;

    vector<Scalar> rho_vec_;
    vector<Scalar> rho_inv_vec_;
    vector<Scalar> base_mult_;

    matrix<Scalar, N, N> K_;
    // llt_ reads only the lower triangle of K_, which agrees with the full-matrix uses of P_ in the
    // dual residual and the objective because pose rejects an asymmetric P; with validate_convexity
    // off, that symmetry is the caller's obligation.
    detail::defined_decomposition<Eigen::LLT<matrix<Scalar, N, N>>> llt_;
    detail::defined_decomposition<Eigen::LDLT<matrix<Scalar, N, N>>> ldlt_P_;
    matrix<Scalar, dynamic_dimension, N> scratch_mn_;

    vector<Scalar, N> x_;
    vector<Scalar, N> x_tilde_;
    vector<Scalar, N> rhs_;
    vector<Scalar> z_;
    vector<Scalar> z_tilde_;
    vector<Scalar> z_prev_;
    vector<Scalar> y_;
    vector<Scalar, N> x_iter_prev_;
    vector<Scalar> y_iter_prev_;

    vector<Scalar, N> x_unscaled_;
    vector<Scalar, N> Px_buf_;
    vector<Scalar, N> Aty_buf_;
    vector<Scalar, N> rd_;
    vector<Scalar> y_unscaled_;
    vector<Scalar> z_unscaled_;
    vector<Scalar> Ax_buf_;
    vector<Scalar> rp_;

    vector<Scalar, N> ntmp_;
    vector<Scalar, N> ntmp2_;
    vector<Scalar> mtmp_;
    vector<Scalar> mtmp2_;

    vector<Scalar, N> ws_x_;
    vector<Scalar> ws_y_;
    std::int32_t ws_y_len_;

    Scalar rp_norm_{0};
    Scalar rd_norm_{0};
    Scalar prim_scale_{0};
    Scalar dual_scale_{0};

    qp_solve_status status_{qp_solve_status::solved};
    int iters_{0};

    matrix<Scalar> K_red_;
    matrix<Scalar> K_red_reg_;
    Eigen::PartialPivLU<matrix<Scalar>> lu_;
    vector<Scalar> rhs_red_;
    vector<Scalar> sol_red_;
    vector<Scalar> refine_res_;
    vector<Scalar> refine_corr_;
    detail::polish_active_set<Scalar> polish_set_;
    vector<Scalar, N> px_x_;
    vector<Scalar> px_y_;
};

}

#endif
