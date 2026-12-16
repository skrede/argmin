#include "alloc_gate_support.h"
#include "alloc_gate_nmpc_fixture.h"

#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_slsqp_policy.h"
#include "argmin/solver/filter_nw_sqp_policy.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <array>
#include <cstddef>
#include <cstdint>

namespace
{

using argmin::solver_status;
using argmin::alloc_gate::nmpc_layout;
using argmin::alloc_gate::nmpc_pendulum;
using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::sqp_gate_opts;
using argmin::alloc_gate::window_counts;

template <typename Policy>
using solver_for = argmin::step_budget_solver<Policy, Eigen::Dynamic, nmpc_pendulum>;

constexpr std::size_t armed_steps = 3;
constexpr std::size_t armed_ticks = 5;

struct window_witness
{
    window_counts counts;
    std::size_t moved;
    Eigen::Index n;
    Eigen::VectorXd x;
};

template <std::size_t K>
window_witness summarize(const window_counts& counts, const std::array<argmin::step_result<double>, K>& taken, const Eigen::VectorXd& x)
{
    window_witness w{counts, 0, x.size(), x};
    for(const argmin::step_result<double>& r : taken)
    {
        if(!r.is_null_step && !r.policy_status.has_value() && r.step_size > 0.0)
            ++w.moved;
    }
    return w;
}

// The steps after a warm-up from the start, before the solution: each armed step is a real iteration.
template <typename Policy>
window_witness pre_convergence(const nmpc_pendulum& problem)
{
    const Eigen::VectorXd x0 = problem.initial_point();
    solver_for<Policy> solver{Policy{}, problem, x0, sqp_gate_opts()};
    solver.solve();
    solver.reset(x0);
    solver.step();
    solver.step();
    std::array<argmin::step_result<double>, armed_steps> taken{};
    const window_counts counts = run_armed([&] {
        for(argmin::step_result<double>& r : taken)
            r = solver.step();
    });
    const Eigen::Index n = solver.state().x.size();
    solver.solve();
    window_witness w = summarize(counts, taken, solver.state().x);
    w.n = n;
    return w;
}

// A real-time loop at its solution re-arms with reset every tick; each armed step re-runs the QP and the line search,
// and the second-order correction wherever the full step is rejected.
template <typename Policy>
window_witness at_solution(const nmpc_pendulum& problem, solver_status& status)
{
    solver_for<Policy> solver{Policy{}, problem, problem.initial_point(), sqp_gate_opts()};
    status = solver.solve().status;
    const Eigen::VectorXd solution = solver.state().x;
    window_counts counts{0, 0};
    std::array<argmin::step_result<double>, armed_ticks> taken{};
    for(argmin::step_result<double>& r : taken)
    {
        solver.reset(solution);
        const window_counts tick = run_armed([&] { r = solver.step(); });
        counts.eigen += tick.eigen;
        counts.c += tick.c;
    }
    return summarize(counts, taken, solution);
}

// Independent of the solvers: the dynamics rows hold, the box holds, and the gradient restricted to the variables off
// their bounds lies in the span of the constraint gradients (a least-squares multiplier estimate).
void check_answer(const nmpc_pendulum& problem, const Eigen::VectorXd& x)
{
    const Eigen::Index n = x.size(), m = problem.num_equality();
    Eigen::VectorXd c(m), g(n);
    Eigen::MatrixXd J(m, n);
    problem.constraints(x, c);
    problem.gradient(x, g);
    problem.constraint_jacobian(x, J);
    CHECK(c.lpNorm<Eigen::Infinity>() < 1e-8);
    CHECK((x - problem.lower_bounds()).minCoeff() > -1e-12);
    CHECK((problem.upper_bounds() - x).minCoeff() > -1e-12);
    const Eigen::ArrayXd free = ((x - problem.lower_bounds()).array().min((problem.upper_bounds() - x).array()) > 1e-8).cast<double>();
    const Eigen::MatrixXd Jf = J * free.matrix().asDiagonal();
    const Eigen::VectorXd gf = free.matrix().cwiseProduct(g);
    const Eigen::VectorXd lambda = Jf.transpose().colPivHouseholderQr().solve(gf);
    CHECK((gf - Jf.transpose() * lambda).lpNorm<Eigen::Infinity>() < 1e-6);
}

template <typename Policy>
void check_pre_convergence_zero()
{
    const nmpc_pendulum problem{nmpc_layout{20}};
    const window_witness w = pre_convergence<Policy>(problem);
    CHECK(w.counts.eigen == 0);
    CHECK(w.counts.c == 0);
    CHECK(w.moved == armed_steps);
    CHECK(w.n == 62);
    check_answer(problem, w.x);
}

template <typename Policy>
void check_at_solution_zero()
{
    const nmpc_pendulum problem{nmpc_layout{20}};
    solver_status status{};
    const window_witness w = at_solution<Policy>(problem, status);
    REQUIRE((status == solver_status::converged || status == solver_status::ftol_reached || status == solver_status::stalled));
    CHECK(w.counts.eigen == 0);
    CHECK(w.counts.c == 0);
    CHECK(w.moved == armed_ticks);
    CHECK(w.n == 62);
    check_answer(problem, w.x);
}

using nw_sqp = argmin::nw_sqp_policy<double, Eigen::Dynamic>;
using filter_nw_sqp = argmin::filter_nw_sqp_policy<double, Eigen::Dynamic>;
using kraft_slsqp = argmin::kraft_slsqp_policy<double, Eigen::Dynamic>;
using filter_slsqp = argmin::filter_slsqp_policy<double, Eigen::Dynamic>;

}

TEST_CASE("nw_sqp steps on a 62-variable pendulum without heap allocation", "[alloc-gate]")
{
    check_pre_convergence_zero<nw_sqp>();
}

TEST_CASE("nw_sqp steps at the solution of a 62-variable pendulum without heap allocation", "[alloc-gate]")
{
    check_at_solution_zero<nw_sqp>();
}

TEST_CASE("filter_nw_sqp steps on a 62-variable pendulum without heap allocation", "[alloc-gate]")
{
    check_pre_convergence_zero<filter_nw_sqp>();
}

TEST_CASE("filter_nw_sqp steps at the solution of a 62-variable pendulum without heap allocation", "[alloc-gate]")
{
    check_at_solution_zero<filter_nw_sqp>();
}

TEST_CASE("kraft_slsqp steps on a 62-variable pendulum without heap allocation", "[alloc-gate]")
{
    check_pre_convergence_zero<kraft_slsqp>();
}

TEST_CASE("kraft_slsqp steps at the solution of a 62-variable pendulum without heap allocation", "[alloc-gate]")
{
    check_at_solution_zero<kraft_slsqp>();
}

TEST_CASE("filter_slsqp steps on a 62-variable pendulum without heap allocation", "[alloc-gate]")
{
    check_pre_convergence_zero<filter_slsqp>();
}

TEST_CASE("filter_slsqp steps at the solution of a 62-variable pendulum without heap allocation", "[alloc-gate]")
{
    check_at_solution_zero<filter_slsqp>();
}
