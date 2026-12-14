#ifndef HPP_GUARD_ARGMIN_QP_DENSE_ACTIVE_SET_QP_H
#define HPP_GUARD_ARGMIN_QP_DENSE_ACTIVE_SET_QP_H

// Read-only OSQP-form adapter over the dense active-set QP. It exposes the internal active-set solver through the
// operator-splitting solvers' interface (solve, resolve, solve_into, resolve_into, warm_start, reset) over
//   min 0.5 * x^T P x + q^T x  s.t.  l <= A x <= u
// by pure input transformation in adapter-owned buffers: a row i whose bounds coincide within the scale-aware equality
// tolerance the operator-splitting solvers also apply becomes the equality a_i^T x = l_i; otherwise a finite lower
// bound becomes a_i^T x >= l_i and a finite upper bound becomes -a_i^T x >= -u_i (infinite bounds skipped, matching the
// finite-bound fold of the LSQ/LSEI QP). The recovered multipliers are sign-mapped back onto the OSQP dual y.
// Inherited contract limits, checked up front and surfaced on the error channel, never hidden:
//   - Feasible start. The active-set method assumes a feasible x0 (N&W Alg. 16.1). A start that violates
//     l <= A x0 <= u on the mapped rows by more than the entry tolerance is rejected as qp_error::infeasible_start;
//     the delegated solver moves one within it onto the rows.
//   - Equality-row count <= n. More than n equality rows is rejected as qp_error::invalid_problem.
//   - Convexity. A non-positive-definite reduced Hessian from the delegated solver maps to qp_error::invalid_problem.
//   - Warm start is working-set-level: the retained x seeds the initial working set, not an ADMM dual trajectory.
// Reference: Nocedal & Wright, Numerical Optimization (2e), Section 16.1, Algorithm 16.1, pp. 460-463 (active-set
//            method for convex QP; feasible-start assumption).

#include "argmin/qp/detail/canonical_validation.h"

#include "argmin/qp/qp_types.h"

#include "argmin/detail/active_set_qp.h"

#include "argmin/options/qp_options.h"
#include "argmin/options/dense_active_set_qp_options.h"

#include "argmin/types.h"
#include "argmin/expected.h"

#include <Eigen/Core>

#include <cmath>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace argmin
{

template <scalar Scalar = double, int N = argmin::dynamic_dimension>
class dense_active_set_qp_solver
{
    using options_type = dense_active_set_qp_options<Scalar>;
    using held_solver = detail::active_set_qp_solver<Scalar, N, argmin::dynamic_dimension>;

public:
    using result_type = qp_result<Scalar, N>;

    // A row maps to at most two inequality rows, so the delegated solver is sized for 2m rows; that bound is a runtime
    // capacity, never a compile-time cap (the delegated M axis is dynamic).
    dense_active_set_qp_solver(std::int32_t n, std::int32_t m)
        : n_cap_(n), m_cap_(m), held_(n, 2 * m), P_(n, n), q_(n), A_(m, n), l_(m), u_(m), A_eq_(n, n), b_eq_(n), A_in_(2 * m, n), b_in_(2 * m), x0_(n), ax_(m), Px_(n), Aty_(n)
    {
        eq_src_.reserve(static_cast<std::size_t>(n));
        in_src_.reserve(static_cast<std::size_t>(2 * m));
        in_upper_.reserve(static_cast<std::size_t>(2 * m));
        x0_.setZero();
    }

    dense_active_set_qp_solver() = default;

    expected<result_type, qp_error>
    solve(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q, const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l, const vector<Scalar>& u, const options_type& opts = {})
    {
        result_type out;
        if(auto err = solve_into(P, q, A, l, u, out, opts))
            return argmin::unexpected<qp_error>{*err};
        return out;
    }

    expected<result_type, qp_error> resolve(const vector<Scalar, N>& q, const vector<Scalar>& l, const vector<Scalar>& u, const options_type& opts = {})
    {
        result_type out;
        if(auto err = resolve_into(q, l, u, out, opts))
            return argmin::unexpected<qp_error>{*err};
        return out;
    }

    std::optional<qp_error>
    solve_into(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q, const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l, const vector<Scalar>& u, result_type& out, const options_type& opts = {})
    {
        if(auto err = validate_option_domains(opts))
            return err;
        if(auto err = detail::validate_dense_form(P, q, A, l, u, n_cap_, m_cap_))
            return err;
        if(auto err = detail::validate_bound_rows(l, u))
            return err;
        n_ = static_cast<std::int32_t>(P.rows());
        m_ = static_cast<std::int32_t>(A.rows());
        P_ = P;
        q_.head(n_) = q;
        if(m_ > 0)
        {
            A_.topRows(m_) = A;
            l_.head(m_) = l;
            u_.head(m_) = u;
        }
        posed_ = true;
        return run(out, opts);
    }

    // Vectors-only resolve: reuses the retained P and A, updates (q, l, u), and warm-starts the active set from the
    // last solution (working-set-level).
    std::optional<qp_error> resolve_into(const vector<Scalar, N>& q, const vector<Scalar>& l, const vector<Scalar>& u, result_type& out, const options_type& opts = {})
    {
        if(auto err = validate_option_domains(opts))
            return err;
        if(!posed_)
            return qp_error::invalid_problem;
        if(q.size() != n_ || static_cast<std::int32_t>(l.size()) != m_ || static_cast<std::int32_t>(u.size()) != m_)
            return qp_error::dimension_mismatch;
        if(!q.allFinite())
            return qp_error::non_finite_input;
        if(auto err = detail::validate_bound_rows(l, u))
            return err;
        q_.head(n_) = q;
        if(m_ > 0)
        {
            l_.head(m_) = l;
            u_.head(m_) = u;
        }
        return run(out, opts);
    }

    // Rejects rather than clamps: a primal seed shorter than the decision capacity would be read past its end into x0_,
    // which is silent in a release build. The dual seed is validated against the constraint capacity like the
    // operator-splitting solvers' and then unused: the active-set method takes no dual start.
    std::optional<qp_error> warm_start(const vector<Scalar, N>& x, const vector<Scalar>& y)
    {
        if(x.size() < n_cap_ || static_cast<std::int32_t>(y.size()) > m_cap_)
            return qp_error::dimension_mismatch;
        if(!x.head(n_cap_).allFinite() || (y.size() > 0 && !y.allFinite()))
            return qp_error::non_finite_input;
        x0_.head(n_cap_) = x.head(n_cap_);
        return std::nullopt;
    }

    void reset() { x0_.setZero(); }

private:
    std::int32_t n_cap_{0};
    std::int32_t m_cap_{0};
    std::int32_t n_{0};
    std::int32_t m_{0};
    bool posed_{false};

    held_solver held_;
    typename held_solver::result_type held_res_;

    matrix<Scalar, N, N> P_;
    vector<Scalar, N> q_;
    matrix<Scalar, dynamic_dimension, N> A_;
    vector<Scalar> l_;
    vector<Scalar> u_;

    matrix<Scalar, dynamic_dimension, N> A_eq_;
    vector<Scalar> b_eq_;
    matrix<Scalar, dynamic_dimension, N> A_in_;
    vector<Scalar> b_in_;

    vector<Scalar, N> x0_;
    vector<Scalar> ax_;
    vector<Scalar, N> Px_;
    vector<Scalar, N> Aty_;

    std::vector<std::int32_t> eq_src_;
    std::vector<std::int32_t> in_src_;
    std::vector<std::uint8_t> in_upper_;

    std::optional<qp_error> validate_option_domains(const options_type& o) const
    {
        if(detail::iteration_budget_valid(o.max_iterations) && detail::positive_finite(o.tolerance) && detail::positive_finite(o.equality_tolerance))
            return std::nullopt;
        return qp_error::invalid_options;
    }

    std::optional<qp_error> run(result_type& out, const options_type& opts);
    std::int32_t count_equality_rows(const options_type& opts) const;
    bool start_feasible(const options_type& opts);
    bool is_equality_row(std::int32_t i, const options_type& opts) const;
    std::int32_t count_inequality_rows(const options_type& opts) const;
    void split_rows(std::int32_t m_eq, const options_type& opts);
    void copy_equality_row(std::int32_t i, std::int32_t& re);
    void copy_inequality_rows(std::int32_t i, std::int32_t& ri);
    void scatter_result(result_type& out);
    void scatter_duals(result_type& out) const;
    void report_status(result_type& out) const;
    void report_residuals(result_type& out);
};

}

#include "argmin/qp/detail/active_set_row_map.h"
#include "argmin/qp/detail/active_set_adapter_run.h"

#endif
