#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_QP_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_QP_H

// Dense active-set QP solver.
//
// Solves: min 0.5 * x^T G x + d^T x
//         s.t. A_eq x = b_eq           (equality)
//              A_ineq x >= b_ineq      (inequality)
//
// Reference: N&W Section 16.1, Algorithm 16.1, pp. 460-463 (active-set method
//            for convex QP; phase-1 feasibility invariant on x0)
//            N&W Section 16.2, eq. 16.16-16.19 (null-space method)
//            N&W eq. 16.29 (blocking step length)
//            N&W Section 16.5, Lemma 16.5 (indefinite QP extensions; minimum-
//            norm under-determined solution via thin QR)

#include "argmin/detail/qp_result.h"
#include "argmin/detail/givens_qr_update.h"
#include "argmin/detail/householder_apply.h"
#include "argmin/detail/qp_equality_projection.h"
#include "argmin/detail/qp_terminal_verification.h"
#include "argmin/detail/qp_feasibility_projection.h"
#include "argmin/types.h"
#include "argmin/options/qp_options.h"

#include <Eigen/Core>
#include <Eigen/QR>
#include <Eigen/Cholesky>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace argmin::detail
{

template <typename Scalar, int Mw>
std::int32_t most_negative_multiplier(const Eigen::Vector<Scalar, Mw>& lambda_W, const std::vector<std::int32_t>& working_set, std::int32_t n_eq, Scalar tolerance, bool bland);

template <typename Scalar, int Mw, int M>
void build_full_lambda(const Eigen::Vector<Scalar, Mw>& lambda_W, const std::vector<std::int32_t>& working_set, std::int32_t total_constraints, Eigen::Vector<Scalar, M>& lambda_full);

// Stateful dense active-set QP solver with pre-allocated workspace.
//
// Pre-allocates factorization objects and workspace matrices at construction,
// then recomputes via compute() on each solve. Eliminates per-call dynamic
// allocation for QR, LDLT, working-set matrix extraction, and intermediate
// vectors.
//
// Template parameters:
//   N — problem dimension (compile-time or dynamic_dimension)
//   M — constraint count excluding box bounds (compile-time or dynamic_dimension)
//
// When both N and M are compile-time, the result multipliers (result_type,
// bounded by max_total_constraints = M + 2*N) and the rank-scan QR get
// inline max-bounded storage, so a warm steady-state solve performs no
// heap allocation. The arithmetic workspace stays heap-backed Dynamic on
// purpose: max-bounded compute types change Eigen's kernel selection and
// are not bit-identical to the dynamic kernels (see max_total_constraints).
//
// Reference: N&W Algorithm 16.1, pp. 460-463 (active-set method for convex QP)
//            N&W Section 16.2, eq. 16.16-16.19 (null-space method)
template <typename Scalar = double, int N = argmin::dynamic_dimension, int M = argmin::dynamic_dimension>
class active_set_qp_solver
{
    // Compile-time bound on the total constraint count (M general
    // constraints + N lower + N upper box rows). Used ONLY for the result
    // multiplier storage (result_type below), never for the compute
    // workspace: giving the workspace matrices compile-time max dimensions
    // changes Eigen's kernel selection (the product and traversal choices
    // key on MaxRows/MaxCols), which was measured to drift the solve
    // trajectory bits on mid-size problems. The result multipliers see only
    // copies and order-independent max reductions, so bounding them cannot
    // perturb the solve. Bounds past Eigen's stack-allocation limit keep
    // the heap-backed dynamic result storage.
    static constexpr bool bounds_fit_inline =
        M != argmin::dynamic_dimension && N != argmin::dynamic_dimension
        && static_cast<long long>(M + 2 * N)
                   * static_cast<long long>(sizeof(Scalar))
               <= EIGEN_STACK_ALLOCATION_LIMIT;

    static constexpr int max_total_constraints =
        bounds_fit_inline ? M + 2 * N : Eigen::Dynamic;

    // Max-bounded matrix type: rows up to MaxR, cols up to MaxC.
    template <int Rows, int Cols, int MaxR, int MaxC>
    using bounded_matrix = Eigen::Matrix<Scalar, Rows, Cols, 0, MaxR, MaxC>;

    // Max-bounded vector type: size up to MaxN.
    template <int Size, int MaxN>
    using bounded_vector = Eigen::Matrix<Scalar, Size, 1, 0, MaxN, 1>;

    // Constraint-axis workspace types deliberately keep Dynamic max
    // dimensions even when M is compile-time (see max_total_constraints):
    // these matrices feed real arithmetic, and Eigen's kernel selection on
    // max-bounded types is not bit-identical to the dynamic kernels. Their
    // storage is pre-allocated once at construction, so the dynamic shape
    // costs no steady-state allocation.
    // Constraint-row matrix: Dynamic rows, N cols.
    using constraint_matrix = bounded_matrix<Eigen::Dynamic, N, Eigen::Dynamic, N>;

    // Constraint-length vector: Dynamic size.
    using constraint_vector = bounded_vector<Eigen::Dynamic, Eigen::Dynamic>;

    // N-dimension square matrix (max-bounded).
    using n_square_matrix = bounded_matrix<Eigen::Dynamic, Eigen::Dynamic, N, N>;

    using n_vector = bounded_vector<Eigen::Dynamic, N>;

    // QR input for A_W^T: always N rows, variable cols. Fixed-row when N is compile-time.
    using qr_matrix = bounded_matrix<N, Eigen::Dynamic, N, Eigen::Dynamic>;

    // QR input for multiplier solves: variable rows (up to N), variable cols.
    // Must be dynamic-row because (A_W * Y)^T has rank rows where rank <= N.
    using qr_lambda_matrix = bounded_matrix<Eigen::Dynamic, Eigen::Dynamic, N, Eigen::Dynamic>;

    // Rank-scan QR input: the working-set admission scan factorizes only
    // the fixed n x n padded block iws_pad_, so this type carries the N
    // max bound on both axes. With N compile-time the decomposition's
    // internal temporaries live in inline storage (no per-scan heap
    // allocation). The only consumed output is the integer rank(), so the
    // max bound cannot perturb the solve trajectory.
    using iws_qr_matrix = bounded_matrix<Eigen::Dynamic, N, N, N>;

    // Q matrix: N x N (max-bounded).
    using q_matrix = bounded_matrix<Eigen::Dynamic, Eigen::Dynamic, N, N>;

    enum class admission { residual, distance };

    // Periodic full refactorization interval to prevent accumulated
    // Givens rotation floating-point drift.
    static constexpr uint16_t refactorization_interval{20};

public:
    // Result type matching this solver's compile-time bounds. The lambda
    // member stays runtime-sized (box-constrained solves return
    // m_eq + m_ineq + 2n multipliers, others m_eq + m_ineq) but is
    // max-bounded by max_total_constraints, so when the bounds are
    // compile-time a per-call result local costs no heap allocation.
    using result_type =
        qp_result<Scalar, N, argmin::dynamic_dimension, max_total_constraints>;

    explicit active_set_qp_solver(int n, int max_constraints)
        : n_(n)
        , max_m_(max_constraints)
        , A_full_(max_constraints, n)
        , b_full_(max_constraints)
        , A_W_(max_constraints, n)
        , qr_lambda_(n, n)
        , qr_rr_(n, n)
        , qr_full_(n, n)
        , llt_reduced_(n)
        , Q_explicit_(n, n)
        , R_(n, max_constraints)
        , ZtGZ_(n, n)
        , ZtGZ_padded_(n, n)
        , qr_full_in_(n, n)
        , AY_pad_(n, n)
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
        , AY_(n, n)
        , last_lambda_W_(max_constraints)
        , iws_trial_(max_constraints, n)
        , iws_qr_(n, n)
        , lambda_full_(max_constraints)
        , A_aug_(max_constraints, n)
        , b_aug_(max_constraints)
        , ZtG_(n, n)
        , feasibility_(n, max_constraints)
        , equality_scale_(n)
    {
        W_.reserve(static_cast<std::size_t>(max_constraints));
        last_W_.reserve(static_cast<std::size_t>(max_constraints));
        iws_candidates_.reserve(static_cast<std::size_t>(max_constraints));
    }

    active_set_qp_solver() = default;

    // Accepts any x0: one off the equality rows is projected onto them, and one
    // that then violates a finite inequality row is moved to the nearest point
    // satisfying every row, or reported infeasible when no point does, before
    // the active-set loop begins (N&W Section 16.1's feasibility invariant).
    // The loop itself assumes an iterate feasible for its working set (the
    // m >= n branch in solve_equality_subproblem returns p = 0 only under
    // that precondition).
    //
    // Preconditions:
    //   - A_eq is of shape m_eq x n with m_eq <= n; over-determined
    //     equality systems are unsupported and will assert in debug
    //     builds (the phase-1 thin-QR projection writes into a buffer
    //     of size n and uses a topLeftCorner(m_eq, m_eq) triangular
    //     view, both of which require m_eq <= n).
    //
    // Reference: N&W Section 16.1, Algorithm 16.1, pp. 460-463.
    template <int Meq = argmin::dynamic_dimension, int Mineq = argmin::dynamic_dimension>
    result_type solve(
        const Eigen::Matrix<Scalar, N, N>& G,
        const Eigen::Vector<Scalar, N>& d,
        const Eigen::Matrix<Scalar, Meq, N>& A_eq,
        const Eigen::Vector<Scalar, Meq>& b_eq,
        const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
        const Eigen::Vector<Scalar, Mineq>& b_ineq,
        const Eigen::Vector<Scalar, N>& x0,
        const argmin::qp_options<Scalar>& opts = {})
    {
        const int n = static_cast<int>(G.rows());
        const int m_eq = static_cast<int>(A_eq.rows());
        const int m_ineq = static_cast<int>(A_ineq.rows());
        assemble_constraints(m_eq, m_ineq, A_eq, b_eq, A_ineq, b_ineq);
        run_active_set(n, m_eq, m_ineq, G, d, x0, opts);
        result_type res;
        write_result(res, n, m_eq, m_eq + m_ineq, opts.tolerance);
        return res;
    }

    // Fill-into general overload: writes the solution into a caller-owned qp_result whose x / lambda storage is reused
    // across calls, so a warm steady-state solve performs no heap allocation.
    template <int Meq = argmin::dynamic_dimension, int Mineq = argmin::dynamic_dimension>
    void solve_into(
        const Eigen::Matrix<Scalar, N, N>& G,
        const Eigen::Vector<Scalar, N>& d,
        const Eigen::Matrix<Scalar, Meq, N>& A_eq,
        const Eigen::Vector<Scalar, Meq>& b_eq,
        const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
        const Eigen::Vector<Scalar, Mineq>& b_ineq,
        const Eigen::Vector<Scalar, N>& x0,
        const argmin::qp_options<Scalar>& opts,
        result_type& out)
    {
        const int n = static_cast<int>(G.rows());
        const int m_eq = static_cast<int>(A_eq.rows());
        const int m_ineq = static_cast<int>(A_ineq.rows());
        assemble_constraints(m_eq, m_ineq, A_eq, b_eq, A_ineq, b_ineq);
        run_active_set(n, m_eq, m_ineq, G, d, x0, opts);
        write_result(out, n, m_eq, m_eq + m_ineq, opts.tolerance);
    }

    // Box-constraint overload. Folds box bounds into the augmented
    // inequality block and forwards to the general path, so it inherits the
    // phase-1 feasibility projection automatically.
    //
    // Reference: N&W Section 16.1, Algorithm 16.1, pp. 460-463.
    template <int Meq = argmin::dynamic_dimension, int Mineq = argmin::dynamic_dimension>
    result_type solve(
        const Eigen::Matrix<Scalar, N, N>& G,
        const Eigen::Vector<Scalar, N>& d,
        const Eigen::Matrix<Scalar, Meq, N>& A_eq,
        const Eigen::Vector<Scalar, Meq>& b_eq,
        const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
        const Eigen::Vector<Scalar, Mineq>& b_ineq,
        const Eigen::Vector<Scalar, N>& lower,
        const Eigen::Vector<Scalar, N>& upper,
        const Eigen::Vector<Scalar, N>& x0,
        const argmin::qp_options<Scalar>& opts = {})
    {
        const int n = static_cast<int>(G.rows());
        const int m_eq = static_cast<int>(A_eq.rows());
        const int m_aug = assemble_box(n, A_eq, b_eq, A_ineq, b_ineq, lower, upper);
        run_active_set(n, m_eq, m_aug, G, d, x0, opts);
        result_type res;
        write_result(res, n, m_eq, m_eq + m_aug, opts.tolerance);
        return res;
    }

    // Fill-into box overload (see the non-box solve_into rationale).
    template <int Meq = argmin::dynamic_dimension, int Mineq = argmin::dynamic_dimension>
    void solve_into(
        const Eigen::Matrix<Scalar, N, N>& G,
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
        const int n = static_cast<int>(G.rows());
        const int m_eq = static_cast<int>(A_eq.rows());
        const int m_aug = assemble_box(n, A_eq, b_eq, A_ineq, b_ineq, lower, upper);
        run_active_set(n, m_eq, m_aug, G, d, x0, opts);
        write_result(out, n, m_eq, m_eq + m_aug, opts.tolerance);
    }

private:
    // Assemble [A_eq; A_ineq] / [b_eq; b_ineq] into the member constraint
    // block. Equalities occupy the first m_eq rows; inequalities follow.
    template <int Meq, int Mineq>
    void assemble_constraints(
        int m_eq, int m_ineq,
        const Eigen::Matrix<Scalar, Meq, N>& A_eq,
        const Eigen::Vector<Scalar, Meq>& b_eq,
        const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
        const Eigen::Vector<Scalar, Mineq>& b_ineq)
    {
        if(m_eq > 0)
        {
            A_full_.topRows(m_eq) = A_eq;
            b_full_.head(m_eq) = b_eq;
        }
        if(m_ineq > 0)
        {
            A_full_.middleRows(m_eq, m_ineq) = A_ineq;
            b_full_.segment(m_eq, m_ineq) = b_ineq;
        }
    }

    // Assemble the box-augmented inequality system directly into A_full_ /
    // b_full_ ([A_eq; A_ineq; I; -I] against [b_eq; b_ineq; l; -u]). Returns
    // the augmented inequality count (m_ineq + 2n). No dynamic temporaries:
    // the identity blocks are written as nullary expressions.
    template <int Meq, int Mineq>
    int assemble_box(
        int n,
        const Eigen::Matrix<Scalar, Meq, N>& A_eq,
        const Eigen::Vector<Scalar, Meq>& b_eq,
        const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
        const Eigen::Vector<Scalar, Mineq>& b_ineq,
        const Eigen::Vector<Scalar, N>& lower,
        const Eigen::Vector<Scalar, N>& upper)
    {
        const int m_eq = static_cast<int>(A_eq.rows());
        const int m_ineq = static_cast<int>(A_ineq.rows());
        const int m_aug = m_ineq + 2 * n;

        if(m_eq > 0)
        {
            A_full_.topRows(m_eq) = A_eq;
            b_full_.head(m_eq) = b_eq;
        }
        if(m_ineq > 0)
        {
            A_full_.middleRows(m_eq, m_ineq) = A_ineq;
            b_full_.segment(m_eq, m_ineq) = b_ineq;
        }
        A_full_.middleRows(m_eq + m_ineq, n) =
            Eigen::Matrix<Scalar, N, N>::Identity(n, n);
        b_full_.segment(m_eq + m_ineq, n) = lower;
        A_full_.middleRows(m_eq + m_ineq + n, n) =
            -Eigen::Matrix<Scalar, N, N>::Identity(n, n);
        b_full_.segment(m_eq + m_ineq + n, n) = -upper;
        return m_aug;
    }

    void write_result(result_type& out, int n, int m_eq, int m_total, Scalar tol) const
    {
        out.x = x_.head(n);
        out.lambda = lambda_full_.head(m_total);
        out.status = status_;
        out.iterations = iters_;
        out.primal_feasible = terminal_primal_within(A_full_.leftCols(n), b_full_, x_.head(n), m_eq, m_total, terminal_verification_tolerance(tol));
        out.relaxation_factor = Scalar(0);
    }

    // Reference: N&W Section 16.1, Algorithm 16.1, pp. 460-463.
    void run_active_set(
        int n, int m_eq, int m_ineq,
        const Eigen::Ref<const n_square_matrix>& G,
        const Eigen::Ref<const n_vector>& d,
        const Eigen::Ref<const n_vector>& x0,
        const argmin::qp_options<Scalar>& opts)
    {
        const int m_total = m_eq + m_ineq;
        const int max_iter = static_cast<int>(std::min(opts.max_iterations, static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())));
        const auto tol = static_cast<Scalar>(opts.tolerance);
        const Scalar verify_tol = terminal_verification_tolerance(tol);

        compute_initial_working_set(x0, m_total, n, m_eq, tol, admission::residual);

        x_.head(n) = x0;
        auto x = x_.head(n);

        if(!restore_equality_rows(n, m_eq, tol, verify_tol) || !restore_inequality_rows(n, m_eq, m_total, tol, verify_tol))
        {
            lambda_full_.head(m_total).setZero();
            status_ = qp_status::infeasible;
            iters_ = 0;
            return;
        }

        qr_valid_ = false;
        givens_update_count_ = 0;

        // Anti-cycling budget: switch to Bland's lowest-index leaving rule
        // after 2*(n + m) iterations (Bland 1977; N&W Section 13.5).
        const int bland_threshold = 2 * (n + m_total);

        for(int iter = 0; iter < max_iter; ++iter)
        {
            const bool bland = iter >= bland_threshold;
            g_k_.head(n).noalias() = G * x;
            g_k_.head(n) += d;

            const int wsize = static_cast<int>(W_.size());
            for(int k = 0; k < wsize; ++k)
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
                    const int new_wsize = static_cast<int>(W_.size());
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
                int drop = most_negative_multiplier(lambda_sub_, W_, m_eq, tol, bland);
                if(drop == -1)
                {
                    build_full_lambda(lambda_sub_, W_, m_total, lambda_full_);
                    const bool verified = terminal_kkt_holds(A_full_.leftCols(n), b_full_, x, g_k_.head(n),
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

    // Full QR factorization of A_W^T using Householder, then extract
    // explicit Q and R matrices. Called on first iteration and
    // periodically to prevent accumulated Givens drift.
    void full_qr_factorize(
        const Eigen::Ref<const constraint_matrix>& A_W,
        int n,
        int m)
    {
        // Persistent Householder QR on a fixed n x n input: A_W^T (n x m) is
        // padded with (n - m) zero columns. A zero column yields an identity
        // Householder reflector, so Q and the first m columns of R are
        // bit-identical to factorizing A_W^T alone, while the constant shape
        // reuses the decomposition storage (no resize realloc).
        qr_full_in_.setZero(n, n);
        qr_full_in_.leftCols(m) = A_W.transpose();
        qr_full_.compute(qr_full_in_);
        Q_explicit_.setIdentity(n, n);
        qr_full_.householderQ().applyThisOnTheLeft(Q_explicit_, residual_);
        R_.topLeftCorner(n, m).setZero();
        // Reference, not a copy: matrixQR() returns the decomposition's
        // internal matrix by const reference; a by-value auto here
        // materialized a full n x n heap copy every refactorization.
        const auto& R_upper = qr_full_.matrixQR();
        for(int j = 0; j < m; ++j)
            for(int i = 0; i <= j && i < n; ++i)
                R_(i, j) = R_upper(i, j);
        qr_valid_ = true;
        givens_update_count_ = 0;
    }

    void compute_initial_working_set(const Eigen::Ref<const n_vector>& x, std::int32_t m_total, std::int32_t n, std::int32_t m_eq, Scalar tol, admission rule);
    void admit_independent_rows(std::int32_t n);
    std::pair<Scalar, std::int32_t> blocking_step_length_member(const Eigen::Ref<const n_vector>& x_k, const Eigen::Ref<const n_vector>& p_k, std::int32_t m_total, std::int32_t n, std::int32_t n_eq) const;
    bool restore_equality_rows(std::int32_t n, std::int32_t m_eq, Scalar tol, Scalar verify_tol);
    bool project_equalities(std::int32_t n, std::int32_t m_eq, Scalar tol, Scalar verify_tol);
    bool project_equalities_equilibrated(std::int32_t n, std::int32_t m_eq, Scalar verify_tol);
    bool project_equalities_unpivoted(std::int32_t n, std::int32_t m_eq, Scalar tol, Scalar magnitude);
    bool restore_inequality_rows(std::int32_t n, std::int32_t m_eq, std::int32_t m_total, Scalar tol, Scalar verify_tol);
    std::int32_t factor_equalities_pivoted(std::int32_t n, std::int32_t m_eq);
    void solve_minimum_norm(std::int32_t n, std::int32_t m_eq, std::int32_t rank);
    bool equality_rows_consistent(std::int32_t n, std::int32_t m_eq, std::int32_t rank, Scalar verify_tol);

    // Null-space method (N&W Section 16.2, eq. 16.16-16.19) on an explicit Q/R kept current by Givens updates
    // (N&W Algorithm 16.3) and refactorized periodically against their drift.
    void solve_equality_subproblem_into(
        const Eigen::Ref<const n_square_matrix>& G,
        const Eigen::Ref<const n_vector>& g_k,
        const Eigen::Ref<const constraint_matrix>& A_W,
        int n,
        int m,
        bool* reduced_hessian_ok = nullptr)
    {
        if(reduced_hessian_ok) *reduced_hessian_ok = true;

        if(m == 0)
        {
            llt_reduced_.compute(G);
            if(reduced_hessian_ok && !cholesky_is_definite(llt_reduced_, n))
                *reduced_hessian_ok = false;
            p_sub_.head(n) = llt_reduced_.solve(-g_k);
            qr_valid_ = false;
            return;
        }

        if(m >= n)
        {
            // Rank-revealing solve: a dependent working-set row would make the
            // unpivoted QR produce NaN multipliers. ColPivHouseholderQR keeps
            // the least-squares multipliers finite on a degenerate vertex.
            p_sub_.head(n).setZero();
            qr_rr_.compute(A_W.transpose());
            rhs_padded_.head(n) = g_k;
            col_piv_qr_solve_in_place(qr_rr_, rhs_padded_.head(n), lambda_sub_.head(m), residual_);
            return;
        }

        // Full refactorization if not valid or periodic drift prevention
        if(!qr_valid_ || givens_update_count_ >= refactorization_interval)
            full_qr_factorize(A_W, n, m);

        const int rank = m;
        const int nz = n - rank;
        auto Y_block = Q_explicit_.leftCols(rank);
        auto Z_block = Q_explicit_.rightCols(nz);

        ZtG_.topLeftCorner(nz, n).noalias() = Z_block.transpose() * G;
        ZtGZ_.topLeftCorner(nz, nz).noalias() = ZtG_.topLeftCorner(nz, n) * Z_block;
        // Factor a fixed n x n block-diagonal system [Z^T G Z, 0; 0, I] so the
        // reduced-Hessian LLT always computes the same shape (no resize
        // realloc). The identity trailing block does not couple into the
        // top-left solve, so the reduced-space direction is bit-identical to
        // factoring Z^T G Z alone.
        ZtGZ_padded_.setZero(n, n);
        ZtGZ_padded_.topLeftCorner(nz, nz) = ZtGZ_.topLeftCorner(nz, nz);
        if(nz < n)
            ZtGZ_padded_.bottomRightCorner(n - nz, n - nz).setIdentity();
        llt_reduced_.compute(ZtGZ_padded_);
        if(reduced_hessian_ok && !cholesky_is_definite(llt_reduced_, nz))
            *reduced_hessian_ok = false;

        rhs_.head(nz).noalias() = Z_block.transpose() * g_k;
        rhs_padded_.head(n).setZero();
        rhs_padded_.head(nz) = -rhs_.head(nz);
        p_z_.head(n) = llt_reduced_.solve(rhs_padded_.head(n));
        p_sub_.head(n).noalias() = Z_block * p_z_.head(nz);

        AY_.topLeftCorner(m, rank).noalias() = A_W * Y_block;
        rhs_.head(n).noalias() = G * p_sub_.head(n);
        rhs_.head(n) += g_k;
        rhs_lam_.head(rank).noalias() = Y_block.transpose() * rhs_.head(n);
        // Pad AY^T (rank x rank, since rank == m) to a fixed n x n block-
        // diagonal system [AY^T, 0; 0, I] and solve [rhs_lam; 0]. Column
        // pivoting decouples across the zero off-diagonal blocks, so the
        // top-block multiplier solution is bit-identical to solving AY^T alone
        // while the constant n x n shape reuses the ColPiv storage.
        AY_pad_.setZero(n, n);
        AY_pad_.topLeftCorner(rank, m) = AY_.topLeftCorner(m, rank).transpose();
        if(rank < n)
            AY_pad_.bottomRightCorner(n - rank, n - rank).setIdentity();
        rhs_padded_.head(n).setZero();
        rhs_padded_.head(rank) = rhs_lam_.head(rank);
        qr_rr_.compute(AY_pad_);
        col_piv_qr_solve_in_place(qr_rr_, rhs_padded_.head(n), p_z_.head(n), residual_);
        lambda_sub_.head(rank) = p_z_.head(rank);
    }

    int n_{0};
    int max_m_{0};

    constraint_matrix A_full_;
    constraint_vector b_full_;
    constraint_matrix A_W_;

    // Phase-1 factors the n x m_eq matrix A_eq^T with m_eq <= n, so square max-bounded storage holds any equality count.
    Eigen::HouseholderQR<n_square_matrix> qr_lambda_;
    Eigen::ColPivHouseholderQR<qr_lambda_matrix> qr_rr_;
    Eigen::HouseholderQR<qr_matrix> qr_full_;
    defined_decomposition<Eigen::LLT<n_square_matrix>> llt_reduced_;
    q_matrix Q_explicit_;
    qr_matrix R_;
    bool qr_valid_{false};
    uint16_t givens_update_count_{0};
    n_square_matrix ZtGZ_;
    n_square_matrix ZtGZ_padded_;
    // Fixed n x n padded factorization inputs so the Householder / ColPiv decompositions always compute the same shape
    // (no resize realloc). The padding is structured (zero columns / rows, identity trailing block) so the
    // factorization values consumed are bit-identical to the unpadded problem.
    n_square_matrix qr_full_in_;
    n_square_matrix AY_pad_;
    n_square_matrix iws_pad_;
    n_vector rhs_;
    n_vector rhs_padded_;
    n_vector residual_;
    n_vector p_z_;
    n_vector rhs_lam_;
    n_vector g_k_;
    // Result of the last active-set run (filled by run_active_set); the
    // solution iterate lives in x_ and the full multipliers in lambda_full_.
    qp_status status_{qp_status::optimal};
    int iters_{0};
    // Persistent iterate + equality-subproblem result buffers so the active-set loop's per-iteration step / multiplier
    // vectors and the reduced-space AY product reuse storage instead of heap-allocating.
    n_vector x_;
    n_vector p_sub_;
    constraint_vector lambda_sub_;
    q_matrix AY_;

    std::vector<int> W_;
    // Snapshot of the multipliers / working set solved against, for the
    // max-iteration exit; members so the snapshot copy reuses storage.
    constraint_vector last_lambda_W_;
    std::vector<int> last_W_;
    // Working-set-scan scratch (rank-revealing admission), member so the
    // per-solve initial working set costs no heap allocation.
    std::vector<int> iws_candidates_;
    constraint_matrix iws_trial_;
    Eigen::ColPivHouseholderQR<iws_qr_matrix> iws_qr_;
    constraint_vector lambda_full_;

    constraint_matrix A_aug_;
    constraint_vector b_aug_;
    // Both follow every other member: storage inserted ahead of existing members shifts their addresses, and Eigen's
    // alignment peeling on unaligned fixed-size storage then changes the rounding of some fixed-N sizes.
    n_square_matrix ZtG_;
    qp_feasibility_projection<Scalar> feasibility_;
    n_vector equality_scale_;
};

}

// Both define members out of class, so they need the complete class above.
#include "argmin/detail/active_set_phase1.h"
#include "argmin/detail/active_set_working_set.h"

#endif
