#ifndef HPP_GUARD_ARGMIN_QP_DENSE_ADMM_QP_H
#define HPP_GUARD_ARGMIN_QP_DENSE_ADMM_QP_H

// Dense operator-splitting QP solver (OSQP-class ADMM), templated over N:
//   min 0.5 x^T P x + q^T x  s.t.  l <= A x <= u.
// Each iteration solves the condensed SPD system K x_tilde = sigma x - q + A^T (diag(rho) z - y) with
// K = P + sigma I + A^T diag(rho) A. The data is Ruiz-equilibrated at pose time and the factors are frozen for
// resolve(), the vectors-only (q, l, u) control-step hot path. A delta-regularized reduced-KKT polish lifts the
// accepted iterate toward ~1e-10.
// Allocation contract: every buffer and decomposition object is a member sized at construction, so resolve_into()
// allocates nothing after construction at fixed N (the value-returning solve()/resolve() allocate the result vectors).
// The condensed K is a fixed n x n member, so a fixed-N instantiation is bounded by Eigen's
// EIGEN_STACK_ALLOCATION_LIMIT (default 131072 bytes): N <= 128 for double.
// Reference: Stellato, Banjac, Goulart, Bemporad, Boyd (2020), "OSQP: An operator splitting solver for quadratic
//            programs," Math. Prog. Comp. 12:637-672; osqp.org/docs/solver (KKT systems, termination, infeasibility
//            certificates). The equality-row rho boost 1e3 and the clamp range [1e-6, 1e6] follow Section 5.2 and the
//            reference implementation; the solved-inaccurate report uses a relaxed tolerance at factor 10, OSQP's
//            convention on the iteration cap.

#include "argmin/qp/detail/polish_passes.h"
#include "argmin/qp/detail/polish_active_set.h"

#include "argmin/qp/qp_types.h"

#include "argmin/options/admm_defaults.h"
#include "argmin/options/dense_qp_options.h"

#include "argmin/types.h"
#include "argmin/expected.h"

#include <Eigen/LU>
#include <Eigen/Core>
#include <Eigen/Cholesky>

#include <vector>
#include <cstdint>
#include <optional>

namespace argmin
{

template <scalar Scalar = double, int N = argmin::dynamic_dimension>
class dense_admm_qp_solver
{
public:
    using result_type = qp_result<Scalar, N>;

    dense_admm_qp_solver(std::int32_t n, std::int32_t m);

    dense_admm_qp_solver();

    expected<result_type, qp_error> solve(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q, const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l,
                                          const vector<Scalar>& u, const dense_qp_options<Scalar>& opts = {});

    expected<result_type, qp_error> resolve(const vector<Scalar, N>& q, const vector<Scalar>& l, const vector<Scalar>& u, const dense_qp_options<Scalar>& opts = {});

    // Fill-into sibling of solve(): poses the problem (copy, Ruiz scaling, factor K) and runs warm-started ADMM into a
    // caller-owned result. Returns an error only on an argument or precondition violation; outcomes travel in out.status.
    std::optional<qp_error> solve_into(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q, const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l,
                                       const vector<Scalar>& u, result_type& out, const dense_qp_options<Scalar>& opts = {});

    // Vectors-only hot path: updates (q, l, u), reuses the frozen Ruiz factors and the K factorization, and warm-starts
    // from the retained iterate.
    std::optional<qp_error> resolve_into(const vector<Scalar, N>& q, const vector<Scalar>& l, const vector<Scalar>& u, result_type& out, const dense_qp_options<Scalar>& opts = {});

    // Rejects rather than clamps: a seed shorter than the primal capacity would read past its end, and one longer than
    // the dual capacity would write past ws_y_'s. Both are silent in a release build. A non-finite seed is refused too,
    // since nothing downstream re-checks it before it enters the iterate.
    std::optional<qp_error> warm_start(const vector<Scalar, N>& x, const vector<Scalar>& y);

    void reset();

    // The Ruiz factors frozen at pose time; a vectors-only resolve() reuses them verbatim, so a caller can assert they
    // are unchanged across a resolve.
    Scalar scaling_cost() const { return c_; }
    const vector<Scalar, N>& scaling_primal() const { return D_; }
    const vector<Scalar>& scaling_dual() const { return E_; }

private:
    std::int32_t n_cap_{0};
    std::int32_t m_cap_{0};
    std::int32_t n_{0};
    std::int32_t m_{0};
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
    std::int32_t iters_{0};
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

    std::optional<qp_error> pose(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q, const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l,
                                 const vector<Scalar>& u, const dense_qp_options<Scalar>& opts);
    bool problem_is_convex(const matrix<Scalar, N, N>& P);
    void ruiz(const dense_qp_options<Scalar>& opts);
    void rescale_vectors();
    void compute_unscaled_from_scaled();
    void init_rho(const dense_qp_options<Scalar>& opts);
    void rebuild_rho_vec();
    bool build_and_factor_K();
    bool maybe_update_rho(const dense_qp_options<Scalar>& o);
    void seed_iterates(const dense_qp_options<Scalar>& opts);
    void seed_from_warm_start();

    void admm_step(const dense_qp_options<Scalar>& opts);
    std::optional<qp_error> run_admm(const dense_qp_options<Scalar>& opts);
    bool reached_termination(const dense_qp_options<Scalar>& opts);
    void classify_iteration_cap(const dense_qp_options<Scalar>& opts);
    void refresh_residuals();
    void residual_norms(const vector<Scalar, N>& xu, const vector<Scalar>& yu, const vector<Scalar>& zu, Scalar& rpn, Scalar& rdn, Scalar& ps, Scalar& ds);
    bool check_primal_infeasible(const dense_qp_options<Scalar>& o);
    bool check_dual_infeasible(const dense_qp_options<Scalar>& o);

    void finalize(const dense_qp_options<Scalar>& o, result_type& out);
    bool adopt_polish(const dense_qp_options<Scalar>& o, Scalar iterate_objective, Scalar& rpn, Scalar& rdn, Scalar& ps, Scalar& ds);
    void write_result(result_type& out, bool polished, Scalar rpn, Scalar rdn);
    void store_warm_start();

    bool try_polish(const dense_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj);
    detail::polish_pass correction_pass(const dense_qp_options<Scalar>& o, Scalar active_tol);
    void assemble_polish_kkt(Scalar delta);
    void place_polish_rows(const std::vector<std::int32_t>& rows, std::int32_t offset);
    bool solve_polish_kkt(const dense_qp_options<Scalar>& o);
    bool polish_accepted(const dense_qp_options<Scalar>& o, Scalar cur_rp, Scalar cur_rd, Scalar cur_obj, Scalar y_inf);
};

}

// These define members out of class, so they need the complete class above.
#include "argmin/qp/detail/dense_admm_kkt.h"
#include "argmin/qp/detail/dense_admm_pose.h"
#include "argmin/qp/detail/dense_admm_solve.h"
#include "argmin/qp/detail/dense_admm_result.h"
#include "argmin/qp/detail/dense_polish_kkt.h"
#include "argmin/qp/detail/dense_admm_scaling.h"
#include "argmin/qp/detail/dense_admm_iteration.h"

#endif
