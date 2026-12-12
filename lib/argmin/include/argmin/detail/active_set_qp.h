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

    explicit active_set_qp_solver(std::int32_t n, std::int32_t max_constraints);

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
        const argmin::qp_options<Scalar>& opts = {});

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
        result_type& out);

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
        const argmin::qp_options<Scalar>& opts = {});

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
        result_type& out);

private:
    template <int Meq, int Mineq>
    void assemble_constraints(std::int32_t m_eq, std::int32_t m_ineq, const Eigen::Matrix<Scalar, Meq, N>& A_eq, const Eigen::Vector<Scalar, Meq>& b_eq, const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
                              const Eigen::Vector<Scalar, Mineq>& b_ineq);

    template <int Meq, int Mineq>
    std::int32_t assemble_box(std::int32_t n, const Eigen::Matrix<Scalar, Meq, N>& A_eq, const Eigen::Vector<Scalar, Meq>& b_eq, const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
                              const Eigen::Vector<Scalar, Mineq>& b_ineq, const Eigen::Vector<Scalar, N>& lower, const Eigen::Vector<Scalar, N>& upper);

    void write_result(result_type& out, std::int32_t n, std::int32_t m_eq, std::int32_t m_total, Scalar tol) const;
    void run_active_set(std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq, const Eigen::Ref<const n_square_matrix>& G, const Eigen::Ref<const n_vector>& d, const Eigen::Ref<const n_vector>& x0,
                        const argmin::qp_options<Scalar>& opts);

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

    void full_qr_factorize(const Eigen::Ref<const constraint_matrix>& A_W, std::int32_t n, std::int32_t m);
    void solve_equality_subproblem_into(const Eigen::Ref<const n_square_matrix>& G, const Eigen::Ref<const n_vector>& g_k, const Eigen::Ref<const constraint_matrix>& A_W, std::int32_t n,
                                        std::int32_t m, bool* reduced_hessian_ok = nullptr);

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

// These define members out of class, so they need the complete class above.
#include "argmin/detail/active_set_solve.h"
#include "argmin/detail/active_set_phase1.h"
#include "argmin/detail/active_set_assembly.h"
#include "argmin/detail/active_set_iteration.h"
#include "argmin/detail/active_set_null_space.h"
#include "argmin/detail/active_set_subproblem.h"
#include "argmin/detail/active_set_working_set.h"

#endif
