#ifndef HPP_GUARD_ARGMIN_QP_SPARSE_ADMM_QP_H
#define HPP_GUARD_ARGMIN_QP_SPARSE_ADMM_QP_H

// Sparse operator-splitting QP solver (OSQP-class ADMM) over CSC data:
//   min 0.5 x^T P x + q^T x  s.t.  l <= A x <= u.
// P and A are column-major Eigen sparse matrices; P is expected FULL symmetric (no triangular convention is imposed on
// the caller). The solver copies and compresses its own storage, so the caller's matrices are neither mutated nor
// aliased and need not be compressed on entry. A sparsity-pattern change is a re-pose, never a resolve.
// Contract: the KKT pattern is analyzed once at pose, and pose allocates its storage -- a one-time real-time setup
// cost. resolve() performs no pattern work; an adaptive-rho update refactors the fixed pattern in place. Given a warm
// pose, a resolve performs no heap allocation, rho updates and a polish on an unchanged active set included; labeled
// allocation gates hold that. Polish re-analyzes and re-allocates its reduced KKT whenever the active set, the delta or
// the pose changes -- which a real-time tracking workload does on nearly every step -- so a real-time deployment runs
// with polish off, and this is a host-tier solver.
// Reference: Stellato, Banjac, Goulart, Bemporad, Boyd (2020), "OSQP: An operator splitting solver for quadratic
//            programs," Math. Prog. Comp. 12:637-672. The equality-row rho boost 1e3 and the clamp range [1e-6, 1e6]
//            follow Section 5.2 and the reference implementation; the solved-inaccurate report uses a relaxed
//            tolerance at factor 10, OSQP's convention on the iteration cap.

#include "argmin/qp/detail/sparse_kkt.h"
#include "argmin/qp/detail/polish_passes.h"
#include "argmin/qp/detail/polish_active_set.h"
#include "argmin/qp/detail/sparse_polish_kkt.h"
#include "argmin/qp/detail/reset_on_move_flag.h"

#include "argmin/qp/qp_types.h"

#include "argmin/options/admm_defaults.h"
#include "argmin/options/sparse_qp_options.h"

#include "argmin/types.h"
#include "argmin/expected.h"

#include <Eigen/SparseCore>

#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace argmin
{

template <scalar Scalar = double>
class sparse_admm_qp_solver
{
public:
    using sparse_type = Eigen::SparseMatrix<Scalar, Eigen::ColMajor>;
    using index_type = typename sparse_type::StorageIndex;
    using result_type = qp_result<Scalar>;

    sparse_admm_qp_solver() : seed_consumed_(false), polish_set_(0) {}

    expected<result_type, qp_error> solve(const sparse_type& P, const vector<Scalar>& q, const sparse_type& A, const vector<Scalar>& l, const vector<Scalar>& u, const sparse_qp_options<Scalar>& opts = {});

    expected<result_type, qp_error> resolve(const vector<Scalar>& q, const vector<Scalar>& l, const vector<Scalar>& u, const sparse_qp_options<Scalar>& opts = {});

    // Fill-into sibling of solve(): poses the problem (copy, compress, Ruiz scaling, analysis, factorization) and runs warm-started
    // ADMM into a caller-owned result. Returns an error only on an argument or precondition violation; outcomes travel in out.status.
    std::optional<qp_error> solve_into(const sparse_type& P, const vector<Scalar>& q, const sparse_type& A, const vector<Scalar>& l, const vector<Scalar>& u, result_type& out,
                                       const sparse_qp_options<Scalar>& opts = {});

    // Vectors-only path: updates (q, l, u), reuses the frozen Ruiz factors and the factorization, and warm-starts from the retained
    // iterate. No matrix crosses this boundary, so a pattern change requires a fresh solve_into().
    std::optional<qp_error> resolve_into(const vector<Scalar>& q, const vector<Scalar>& l, const vector<Scalar>& u, result_type& out, const sparse_qp_options<Scalar>& opts = {});

    void warm_start(const vector<Scalar>& x, const vector<Scalar>& y);

    void reset();

    // The Ruiz factors frozen at pose time, which a vectors-only resolve() reuses verbatim.
    Scalar scaling_cost() const { return c_; }
    const vector<Scalar>& scaling_primal() const { return D_; }
    const vector<Scalar>& scaling_dual() const { return E_; }

    // Lifetime counts of the linear-algebra work performed: across a resolve() the iteration counts move only for the
    // refactorization an accepted adaptive-rho update performs. The polish reuses its analysis and factor while its
    // active set, the delta and the pose are unchanged, so its counts rise once per set it actually factors.
    std::size_t iteration_analyses() const { return kkt_.symbolic_analyses(); }
    std::size_t iteration_factorizations() const { return kkt_.numeric_factorizations(); }
    std::size_t polish_analyses() const { return polish_kkt_.analyses(); }
    std::size_t polish_factorizations() const { return polish_kkt_.factorizations(); }

    // Measurement and test seam, not a solver option: disabling the polish reuse forces a re-analysis on every polish
    // call, so an A/B and the bit-identity test can compare the reusing path against the always-re-analyzing one.
    void set_polish_reuse(bool enabled) { polish_kkt_.set_reuse(enabled); }
    bool polish_reuse() const { return polish_kkt_.reuse(); }

private:
    std::int32_t n_{0};
    std::int32_t m_{0};
    Scalar sigma_{admm_defaults<Scalar>::sigma};
    Scalar c_{Scalar(1)};
    Scalar current_rho_{admm_defaults<Scalar>::rho};
    detail::reset_on_move_flag posed_{false};
    detail::reset_on_move_flag has_warm_{false};
    bool seed_consumed_;
    // Heap-boxed so the solver's move transfers storage, because Eigen 3.4's SparseMatrix has no move members and its
    // default constructor allocates.
    std::unique_ptr<sparse_type> P_;
    std::unique_ptr<sparse_type> A_;
    vector<Scalar> q_;
    vector<Scalar> l_;
    vector<Scalar> u_;
    std::unique_ptr<sparse_type> P_scaled_;
    std::unique_ptr<sparse_type> A_scaled_;
    vector<Scalar> q_scaled_;
    vector<Scalar> l_scaled_;
    vector<Scalar> u_scaled_;
    vector<Scalar> D_;
    vector<Scalar> E_;
    vector<Scalar> Einv_;
    vector<Scalar> scan_n_;
    vector<Scalar> scan_m_;
    vector<Scalar> rho_vec_;
    vector<Scalar> rho_inv_vec_;
    vector<Scalar> base_mult_;
    std::vector<Scalar> rho_inv_;
    detail::sparse_kkt<Scalar> kkt_;
    vector<Scalar> rhs_kkt_;
    vector<Scalar> sol_kkt_;
    vector<Scalar> x_;
    vector<Scalar> x_tilde_;
    vector<Scalar> z_;
    vector<Scalar> z_tilde_;
    vector<Scalar> z_prev_;
    vector<Scalar> y_;
    vector<Scalar> x_iter_prev_;
    vector<Scalar> y_iter_prev_;
    vector<Scalar> x_unscaled_;
    vector<Scalar> Px_buf_;
    vector<Scalar> Aty_buf_;
    vector<Scalar> rd_;
    vector<Scalar> y_unscaled_;
    vector<Scalar> z_unscaled_;
    vector<Scalar> Ax_buf_;
    vector<Scalar> rp_;
    vector<Scalar> ntmp_;
    vector<Scalar> ntmp2_;
    vector<Scalar> mtmp_;
    vector<Scalar> mtmp2_;
    vector<Scalar> ws_x_;
    vector<Scalar> ws_y_;
    Scalar rp_norm_{0};
    Scalar rd_norm_{0};
    Scalar prim_scale_{0};
    Scalar dual_scale_{0};
    qp_solve_status status_{qp_solve_status::solved};
    std::int32_t iters_{0};
    detail::polish_active_set<Scalar> polish_set_;
    detail::sparse_polish_kkt<Scalar> polish_kkt_;
    vector<Scalar> px_x_;
    vector<Scalar> px_y_;

    static bool factor_fresh(detail::sparse_kkt<Scalar>& kkt, const sparse_type& P, const sparse_type& A, Scalar sigma, const std::vector<Scalar>& rho_inv);
    std::optional<qp_error> validate_vectors(const vector<Scalar>& q, const vector<Scalar>& l, const vector<Scalar>& u) const;
    std::optional<qp_error> pose(const sparse_type& P, const vector<Scalar>& q, const sparse_type& A, const vector<Scalar>& l, const vector<Scalar>& u, const sparse_qp_options<Scalar>& opts);
    bool objective_is_symmetric(const sparse_type& P) const;
    void store_problem(const sparse_type& P, const vector<Scalar>& q, const sparse_type& A, const vector<Scalar>& l, const vector<Scalar>& u);
    void size_workspaces();
    void ruiz(const sparse_qp_options<Scalar>& opts);
    void rescale_vectors();
    void compute_unscaled_from_scaled();
    void init_rho(const sparse_qp_options<Scalar>& opts);
    void rebuild_rho_vec();
    bool maybe_update_rho(const sparse_qp_options<Scalar>& o);
    void seed_iterates(const sparse_qp_options<Scalar>& opts);
    void seed_from_warm_start();

    void admm_step(const sparse_qp_options<Scalar>& opts);
    std::optional<qp_error> run_admm(const sparse_qp_options<Scalar>& opts);
    bool terminated(const sparse_qp_options<Scalar>& opts);
    void settle_at_iteration_cap(const sparse_qp_options<Scalar>& opts);
    void refresh_residuals();
    void residual_norms(const vector<Scalar>& xu, const vector<Scalar>& yu, const vector<Scalar>& zu, Scalar& rpn, Scalar& rdn, Scalar& ps, Scalar& ds);
    bool check_primal_infeasible(const sparse_qp_options<Scalar>& o);
    bool check_dual_infeasible(const sparse_qp_options<Scalar>& o);

    void finalize(const sparse_qp_options<Scalar>& o, result_type& out);
    bool adopt_polish(const sparse_qp_options<Scalar>& o, Scalar iterate_objective, Scalar& rpn, Scalar& rdn, Scalar& ps, Scalar& ds);
    void write_result(result_type& out, bool polished, Scalar rpn, Scalar rdn);
    void store_warm_start();

    bool try_polish(const sparse_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj);
    detail::polish_pass correction_pass(const sparse_qp_options<Scalar>& o, Scalar active_tol);
    bool polish_accepted(const sparse_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj, Scalar y_inf);
};

}

// These define members out of class, so they need the complete class above.
#include "argmin/qp/detail/sparse_admm_pose.h"
#include "argmin/qp/detail/sparse_admm_solve.h"
#include "argmin/qp/detail/sparse_admm_polish.h"
#include "argmin/qp/detail/sparse_admm_result.h"
#include "argmin/qp/detail/sparse_admm_scaling.h"
#include "argmin/qp/detail/sparse_admm_iteration.h"

#endif
