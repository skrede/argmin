#include "alloc_gate_support.h"

#include "sparse_ldl_support.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/sparse_admm_qp.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <set>
#include <cmath>
#include <string>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace
{

using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::window_counts;
using argmin::sparse_ldl_test::polish_system;

constexpr std::int32_t states = 8;
constexpr std::int32_t inputs = 3;
constexpr std::int32_t horizon = 20;

// A receding-horizon step: the initial-state rows move to the next measured state while P, A and the input boxes stay
// fixed, so the saturated inputs, and with them the polish set, change from step to step.
void move_initial_state(polish_system& s, std::int32_t k)
{
    for(std::int32_t i = 0; i < states; ++i)
        s.l[i] = s.u[i] = 2.0 * std::sin(0.9 * k + 0.7 * i);
}

// A polished answer's multipliers are zero exactly off the polish set, so their signs spell the set and its sides.
std::string polish_set_signs(const Eigen::VectorXd& y)
{
    std::string signs;
    for(Eigen::Index i = 0; i < y.size(); ++i)
        signs += y[i] < 0.0 ? '-' : (y[i] > 0.0 ? '+' : '.');
    return signs;
}

// OSQP's conditions: P x + q + A^T y = 0, l <= A x <= u, y_i < 0 only on a row at its lower bound, y_i > 0 only at its upper.
void check_kkt(const polish_system& s, const argmin::qp_result<double>& out, double tol)
{
    const Eigen::VectorXd ax = s.A * out.x;
    const Eigen::VectorXd stationarity = s.P * out.x + s.q + s.A.transpose() * out.y;
    double violation = 0.0, slack = 0.0;
    for(Eigen::Index i = 0; i < ax.size(); ++i)
    {
        violation = std::max({violation, s.l[i] - ax[i], ax[i] - s.u[i]});
        if(out.y[i] < -tol)
            slack = std::max(slack, ax[i] - s.l[i]);
        if(out.y[i] > tol)
            slack = std::max(slack, s.u[i] - ax[i]);
    }
    const double scale = std::max(1.0, s.l.lpNorm<Eigen::Infinity>());
    CHECK(stationarity.lpNorm<Eigen::Infinity>() < tol * std::max(1.0, s.q.lpNorm<Eigen::Infinity>()));
    CHECK(violation < tol * scale);
    CHECK(slack < tol * scale);
}

struct window_witness
{
    std::size_t polish_analyses;
    std::int32_t polished;
    std::set<std::string> polish_sets;
};

// Step 0 poses the problem and steps 1-2 warm the solver; steps 3-8 are the measured window, each one armed resolve.
// A polished answer is checked against the KKT conditions at 1e-6, an unpolished one at the solver's tolerance.
window_witness armed_resolves(polish_system s, const argmin::sparse_qp_options<>& opts)
{
    argmin::sparse_admm_qp_solver<double> solver;
    argmin::qp_result<double> out;
    move_initial_state(s, 0);
    REQUIRE_FALSE(solver.solve_into(s.P, s.q, s.A, s.l, s.u, out, opts).has_value());
    window_witness w{0, 0, {}};
    for(std::int32_t k = 1; k < 9; ++k)
    {
        move_initial_state(s, k);
        const std::size_t analyses = solver.polish_analyses();
        bool ok = false;
        const window_counts counts = run_armed([&] { ok = !solver.resolve_into(s.q, s.l, s.u, out, opts).has_value(); });
        INFO("resolve " << k);
        REQUIRE(ok);
        REQUIRE(out.status == argmin::qp_solve_status::solved);
        check_kkt(s, out, out.polished ? 1e-6 : 1e-2);
        if(k < 3)
            continue;
        CHECK(out.iterations > 0);
        CHECK(counts.eigen == 0);
        CHECK(counts.c == 0);
        w.polish_analyses += solver.polish_analyses() - analyses;
        w.polished += out.polished ? 1 : 0;
        if(out.polished)
            w.polish_sets.insert(polish_set_signs(out.y));
    }
    return w;
}

}

// ctrlpp's linear MPC cell (8 states, 3 inputs, horizon 20: 228 variables, 228 rows) at ctrlpp's settings: tolerances
// 1e-3 with polish, warm start and adaptive rho on.
TEST_CASE("the sparse ADMM QP polishes a changing active set without heap allocation", "[alloc-gate]")
{
    argmin::sparse_qp_options<> opts;
    opts.eps_abs = 1e-3;
    opts.eps_rel = 1e-3;
    REQUIRE(opts.polish);
    REQUIRE(opts.warm_start);
    REQUIRE(opts.adaptive_rho);
    const polish_system s = argmin::sparse_ldl_test::lmpc_system(states, inputs, horizon);
    REQUIRE(s.P.cols() == 228);
    const window_witness w = armed_resolves(s, opts);
    CHECK(w.polished > 0);
    CHECK(w.polish_analyses > 0);
    CHECK(w.polish_sets.size() > 1);
}
