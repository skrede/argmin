#ifndef HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_QP_H
#define HPP_GUARD_ARGMIN_DETAIL_ACTIVE_SET_QP_H

// Dense active-set QP: min 0.5 x^T G x + d^T x  s.t.  A_eq x = b_eq,  A_ineq x >= b_ineq.
// Reference: N&W Section 16.1, Algorithm 16.1 (active-set method); Section 16.2, eq. 16.16-16.19 (null-space
// method); eq. 16.29 (blocking step length); Section 16.5, Lemma 16.5 (minimum-norm solution via thin QR).

#include "argmin/detail/qp_result.h"
#include "argmin/detail/givens_qr_update.h"
#include "argmin/detail/blocked_householder.h"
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

// M counts general constraints only; the box overloads add 2N rows. With N and M compile-time, the result
// multipliers and the rank-scan QR use inline storage and the workspace is sized at construction, so a warm
// steady-state solve does not allocate.
template <typename Scalar = double, int N = argmin::dynamic_dimension, int M = argmin::dynamic_dimension>
class active_set_qp_solver
{
    // Bounds only the result multipliers, which see copies and order-independent max reductions and so cannot
    // perturb the solve; bounds past Eigen's stack-allocation limit keep heap-backed result storage.
    static constexpr bool bounds_fit_inline =
        M != argmin::dynamic_dimension && N != argmin::dynamic_dimension
        && static_cast<long long>(M + 2 * N)
                   * static_cast<long long>(sizeof(Scalar))
               <= EIGEN_STACK_ALLOCATION_LIMIT;

    static constexpr int max_total_constraints = bounds_fit_inline ? M + 2 * N : Eigen::Dynamic;

    template <int Rows, int Cols, int MaxR, int MaxC>
    using bounded_matrix = Eigen::Matrix<Scalar, Rows, Cols, 0, MaxR, MaxC>;

    template <int Size, int MaxN>
    using bounded_vector = Eigen::Matrix<Scalar, Size, 1, 0, MaxN, 1>;

    // The constraint-axis workspace keeps Dynamic max dimensions even with M compile-time: max-bounded types change
    // Eigen's kernel selection, which was measured to drift the solve trajectory bits on mid-size problems.
    using constraint_matrix = bounded_matrix<Eigen::Dynamic, N, Eigen::Dynamic, N>;
    using constraint_vector = bounded_vector<Eigen::Dynamic, Eigen::Dynamic>;

    using n_square_matrix = bounded_matrix<Eigen::Dynamic, Eigen::Dynamic, N, N>;
    using n_vector = bounded_vector<Eigen::Dynamic, N>;
    using qr_matrix = bounded_matrix<N, Eigen::Dynamic, N, Eigen::Dynamic>;
    using qr_lambda_matrix = bounded_matrix<Eigen::Dynamic, Eigen::Dynamic, N, Eigen::Dynamic>;
    using q_matrix = bounded_matrix<Eigen::Dynamic, Eigen::Dynamic, N, N>;

    // The admission scan factorizes only the fixed n x n block iws_pad_ and consumes only rank(), so the N bound
    // gives the decomposition inline temporaries without perturbing the solve.
    using iws_qr_matrix = bounded_matrix<Eigen::Dynamic, N, N, N>;

    enum class admission { residual, distance };

    // Full refactorization every this many Givens updates bounds the accumulated rounding drift.
    static constexpr uint16_t refactorization_interval{20};

public:
    // lambda holds m_eq + m_ineq multipliers, plus 2n for the box overloads; it is max-bounded by
    // max_total_constraints, so with compile-time bounds a result local does not allocate.
    using result_type =
        qp_result<Scalar, N, argmin::dynamic_dimension, max_total_constraints>;

    explicit active_set_qp_solver(std::int32_t n, std::int32_t max_constraints, std::int32_t equalities = 0);

    active_set_qp_solver() = default;

    // Accepts any x0: it is projected onto the equality rows and, if it then violates a finite inequality row,
    // moved to the nearest point satisfying every row or reported infeasible when none exists, because the
    // active-set loop requires an iterate feasible for its working set (N&W Section 16.1).
    // Precondition: m_eq <= n; over-determined equality systems are unsupported and assert in debug builds.
    template <typename DD, typename AEqD, typename BEqD, typename AInD, typename BInD, typename XD>
    result_type solve(
        const Eigen::Matrix<Scalar, N, N>& G,
        const Eigen::MatrixBase<DD>& d,
        const Eigen::MatrixBase<AEqD>& A_eq,
        const Eigen::MatrixBase<BEqD>& b_eq,
        const Eigen::MatrixBase<AInD>& A_ineq,
        const Eigen::MatrixBase<BInD>& b_ineq,
        const Eigen::MatrixBase<XD>& x0,
        const argmin::qp_options<Scalar>& opts = {});

    // Writes into caller-owned out, reusing its x / lambda storage; a lambda already longer than the row count keeps its length.
    template <typename DD, typename AEqD, typename BEqD, typename AInD, typename BInD, typename XD>
    void solve_into(
        const Eigen::Matrix<Scalar, N, N>& G,
        const Eigen::MatrixBase<DD>& d,
        const Eigen::MatrixBase<AEqD>& A_eq,
        const Eigen::MatrixBase<BEqD>& b_eq,
        const Eigen::MatrixBase<AInD>& A_ineq,
        const Eigen::MatrixBase<BInD>& b_ineq,
        const Eigen::MatrixBase<XD>& x0,
        const argmin::qp_options<Scalar>& opts,
        result_type& out);

    // Folds the box bounds into the inequality block and forwards to the general path, feasibility projection included.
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

    bool retried_on_equilibrated_rows() const { return rows_equilibrated_; }

private:
    template <typename AEqD, typename BEqD, typename AInD, typename BInD>
    void assemble_constraints(std::int32_t m_eq, std::int32_t m_ineq, const Eigen::MatrixBase<AEqD>& A_eq, const Eigen::MatrixBase<BEqD>& b_eq, const Eigen::MatrixBase<AInD>& A_ineq,
                              const Eigen::MatrixBase<BInD>& b_ineq);

    template <int Meq, int Mineq>
    std::int32_t assemble_box(std::int32_t n, const Eigen::Matrix<Scalar, Meq, N>& A_eq, const Eigen::Vector<Scalar, Meq>& b_eq, const Eigen::Matrix<Scalar, Mineq, N>& A_ineq,
                              const Eigen::Vector<Scalar, Mineq>& b_ineq, const Eigen::Vector<Scalar, N>& lower, const Eigen::Vector<Scalar, N>& upper);

    void solve_assembled(std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq, const Eigen::Ref<const n_square_matrix>& G, const Eigen::Ref<const n_vector>& d, const Eigen::Ref<const n_vector>& x0,
                         const argmin::qp_options<Scalar>& opts, result_type& out);
    void write_result(result_type& out, const Eigen::Ref<const n_vector>& x0, std::int32_t n, std::int32_t m_eq, std::int32_t m_total, Scalar tol) const;
    void run_active_set(std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq, const Eigen::Ref<const n_square_matrix>& G, const Eigen::Ref<const n_vector>& d, const Eigen::Ref<const n_vector>& x0,
                        const argmin::qp_options<Scalar>& opts);

    void compute_initial_working_set(const Eigen::Ref<const n_vector>& x, std::int32_t m_total, std::int32_t n, std::int32_t m_eq, Scalar tol, admission rule);
    void admit_independent_rows(std::int32_t n);
    std::pair<Scalar, std::int32_t> blocking_step_length_member(const Eigen::Ref<const n_vector>& x_k, const Eigen::Ref<const n_vector>& p_k, std::int32_t m_total, std::int32_t n, std::int32_t n_eq);
    bool restore_equality_rows(std::int32_t n, std::int32_t m_eq, std::int32_t m_total, Scalar tol, Scalar verify_tol);
    bool project_equalities(std::int32_t n, std::int32_t m_eq, Scalar tol, Scalar verify_tol);
    bool project_equalities_equilibrated(std::int32_t n, std::int32_t m_eq, Scalar verify_tol);
    bool project_equalities_unpivoted(std::int32_t n, std::int32_t m_eq, Scalar tol, Scalar magnitude);
    bool restore_inequality_rows(std::int32_t n, std::int32_t m_eq, std::int32_t m_total, Scalar tol, Scalar verify_tol);
    void certify_equalities(std::int32_t n, std::int32_t m_eq, std::int32_t m_total, Scalar verify_tol);
    std::int32_t factor_equalities_pivoted(std::int32_t n, std::int32_t m_eq);
    void solve_minimum_norm(std::int32_t n, std::int32_t m_eq, std::int32_t rank);
    bool equality_rows_consistent(std::int32_t n, std::int32_t m_eq, std::int32_t rank, Scalar verify_tol);

    void full_qr_factorize(const Eigen::Ref<const constraint_matrix>& A_W, std::int32_t n, std::int32_t m);
    void solve_equality_subproblem_into(const Eigen::Ref<const n_square_matrix>& G, const Eigen::Ref<const n_vector>& g_k, const Eigen::Ref<const constraint_matrix>& A_W, std::int32_t n,
                                        std::int32_t m, bool* reduced_hessian_ok = nullptr);
    void solve_vertex_multipliers(const Eigen::Ref<const constraint_matrix>& A_W, const Eigen::Ref<const n_vector>& g_k, std::int32_t n, std::int32_t m);

    std::int32_t n_{0};
    std::int32_t max_m_{0};

    constraint_matrix A_full_;
    constraint_vector b_full_;
    constraint_matrix A_W_;

    // Phase-1 factors the n x m_eq matrix A_eq^T with m_eq <= n, so square max-bounded storage holds any equality count.
    blocked_householder_qr<n_square_matrix> qr_lambda_;
    Eigen::ColPivHouseholderQR<qr_lambda_matrix> qr_rr_;
    blocked_householder_qr<qr_matrix> qr_full_;
    defined_decomposition<Eigen::LLT<n_square_matrix>> llt_reduced_;
    q_matrix Q_explicit_;
    qr_matrix R_;
    bool qr_valid_{false};
    uint16_t givens_update_count_{0};
    bool rows_equilibrated_{false};
    n_square_matrix ZtGZ_;
    n_square_matrix ZtGZ_padded_;
    // Fixed n x n padded factorization inputs, so the decompositions never resize; the structured padding (zero
    // rows / columns, identity trailing block) keeps the consumed factorization values bit-identical.
    n_square_matrix qr_full_in_;
    n_square_matrix iws_pad_;
    n_vector rhs_;
    n_vector rhs_padded_;
    n_vector residual_;
    n_vector p_z_;
    n_vector rhs_lam_;
    n_vector g_k_;
    qp_status status_{qp_status::optimal};
    std::int32_t iters_{0};
    // Members rather than loop locals so each iteration's step and multipliers reuse storage.
    n_vector x_;
    n_vector p_sub_;
    constraint_vector lambda_sub_;

    std::vector<std::int32_t> W_;
    // Multipliers and working set last solved against, reported on the max-iteration exit.
    constraint_vector last_lambda_W_;
    std::vector<std::int32_t> last_W_;
    // Admission-scan scratch, held as members so the per-solve initial working set does not allocate.
    std::vector<std::int32_t> iws_candidates_;
    constraint_matrix iws_trial_;
    Eigen::ColPivHouseholderQR<iws_qr_matrix> iws_qr_;
    constraint_vector lambda_full_;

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
