#include "alloc_gate_support.h"
#include "alloc_gate_nmpc_fixture.h"

#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/augmented_lagrangian_policy.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace
{

using argmin::solver_status;
using argmin::alloc_gate::nmpc_layout;
using argmin::alloc_gate::nmpc_pendulum;
using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::sqp_gate_opts;
using argmin::alloc_gate::window_counts;

// A coupled quadratic on the box [-0.5, 0.5] started at 0.4, whose minimizer holds variables on both bounds and off them.
struct bounded_chain
{
    using vector_type = Eigen::VectorXd;

    static constexpr std::int32_t problem_dimension = Eigen::Dynamic;

    std::int32_t n;

    std::int32_t dimension() const { return n; }

    double value(const vector_type& x) const
    {
        double f = 0.0;
        for(std::int32_t i = 0; i < n; ++i)
            f += (x[i] - 0.1 * i) * (x[i] - 0.1 * i) + 0.2 * x[i] * x[(i + 1) % n];
        return f;
    }

    void gradient(const vector_type& x, vector_type& g) const
    {
        for(std::int32_t i = 0; i < n; ++i)
            g[i] = 2.0 * (x[i] - 0.1 * i) + 0.2 * x[(i + 1) % n] + 0.2 * x[(i + n - 1) % n];
    }

    vector_type lower_bounds() const { return vector_type::Constant(n, -0.5); }

    vector_type upper_bounds() const { return vector_type::Constant(n, 0.5); }

    vector_type initial_point() const { return vector_type::Constant(n, 0.4); }
};

using lbfgsb_dynamic = argmin::lbfgsb_policy<double, Eigen::Dynamic>;
using augmented_lagrangian_dynamic = argmin::augmented_lagrangian_policy<lbfgsb_dynamic, Eigen::Dynamic>;

template <typename Policy, typename Problem>
using solver_for = argmin::step_budget_solver<Policy, Eigen::Dynamic, Problem>;

constexpr std::size_t armed_ticks = 5;

// A real-time loop at its solution re-arms with reset every tick, then takes one step.
template <typename Solver>
window_counts at_solution(Solver& solver)
{
    const Eigen::VectorXd solution = solver.state().x;
    window_counts counts{0, 0};
    for(std::size_t tick = 0; tick < armed_ticks; ++tick)
    {
        solver.reset(solution);
        const window_counts c = run_armed([&] { solver.step(); });
        counts.eigen += c.eigen;
        counts.c += c.c;
    }
    return counts;
}

bool solved(solver_status status)
{
    return status == solver_status::converged || status == solver_status::ftol_reached || status == solver_status::stalled;
}

struct box_window
{
    window_counts counts;
    std::size_t taken;
    std::size_t bound_active;
    std::int32_t fewest_interior;
    std::int32_t most_interior;
};

// Six armed steps, the fourth from a reset to the start, so the free-variable count changes inside the window.
template <typename Solver>
box_window free_set_change(Solver& solver, const Eigen::VectorXd& x0)
{
    box_window w{{0, 0}, 0, 0, static_cast<std::int32_t>(x0.size()), 0};
    w.counts = run_armed([&] {
        for(std::size_t tick = 0; tick < 6; ++tick)
        {
            if(tick == 3)
                solver.reset(x0);
            const auto& s = solver.state();
            w.bound_active += argmin::detail::all_variables_free<double, Eigen::Dynamic>(s.x, s.g, s.lower, s.upper) ? 0u : 1u;
            const argmin::step_result<double> r = solver.step();
            w.taken += (!r.is_null_step && !r.policy_status.has_value()) ? 1u : 0u;
            const std::int32_t interior = static_cast<std::int32_t>(((s.x - s.lower).array() > 0.0 && (s.upper - s.x).array() > 0.0).count());
            w.fewest_interior = std::min(w.fewest_interior, interior);
            w.most_interior = std::max(w.most_interior, interior);
        }
    });
    return w;
}

// Independent of the solver: the dynamics rows hold and the gradient restricted to the variables off their bounds lies
// in the span of the constraint gradients (a least-squares multiplier estimate).
void check_pendulum_answer(const nmpc_pendulum& problem, const Eigen::VectorXd& x)
{
    const Eigen::Index n = x.size(), m = problem.num_equality();
    Eigen::VectorXd c(m), g(n);
    Eigen::MatrixXd J(m, n);
    problem.constraints(x, c);
    problem.gradient(x, g);
    problem.constraint_jacobian(x, J);
    CHECK(c.lpNorm<Eigen::Infinity>() < 1e-3);
    const Eigen::ArrayXd free = ((x - problem.lower_bounds()).array().min((problem.upper_bounds() - x).array()) > 1e-8).cast<double>();
    const Eigen::MatrixXd Jf = J * free.matrix().asDiagonal();
    const Eigen::VectorXd gf = free.matrix().cwiseProduct(g);
    const Eigen::VectorXd lambda = Jf.transpose().colPivHouseholderQr().solve(gf);
    CHECK((gf - Jf.transpose() * lambda).lpNorm<Eigen::Infinity>() < 1e-4);
}

}

TEST_CASE("lbfgsb steps on a 62-variable box-constrained quadratic without heap allocation", "[alloc-gate]")
{
    const bounded_chain problem{62};
    const Eigen::VectorXd x0 = problem.initial_point();
    solver_for<lbfgsb_dynamic, bounded_chain> solver{lbfgsb_dynamic{}, problem, x0, sqp_gate_opts()};
    solver.solve();
    solver.reset(x0);
    solver.step();
    solver.step();
    const box_window w = free_set_change(solver, x0);
    CHECK(w.counts.eigen == 0);
    CHECK(w.counts.c == 0);
    CHECK(solver.state().x.size() == 62);
    CHECK(w.taken == 6);
    CHECK(w.bound_active > 0);
    CHECK(w.fewest_interior < w.most_interior);
    REQUIRE(solved(solver.solve().status));
    const Eigen::VectorXd x = solver.state().x;
    const window_counts ticks = at_solution(solver);
    CHECK(ticks.eigen == 0);
    CHECK(ticks.c == 0);
    Eigen::VectorXd g(problem.n);
    problem.gradient(x, g);
    CHECK(((x - g).cwiseMax(problem.lower_bounds()).cwiseMin(problem.upper_bounds()) - x).lpNorm<Eigen::Infinity>() < 1e-6);
}

TEST_CASE("the augmented Lagrangian over lbfgsb steps on a 62-variable pendulum without heap allocation", "[alloc-gate]")
{
    const nmpc_pendulum problem{nmpc_layout{20}};
    const Eigen::VectorXd x0 = problem.initial_point();
    // Twelve armed chunks complete the first inner solve (two outer iterations). With the larger budget the closing solve
    // ends on an objective stall at the penalty floor, primal residual near 3e-4, which bounds the answer check.
    argmin::solver_options<> opts = sqp_gate_opts();
    opts.max_iterations = 4000;
    solver_for<augmented_lagrangian_dynamic, nmpc_pendulum> solver{augmented_lagrangian_dynamic{}, problem, x0, opts};
    solver.solve();
    solver.reset(x0);
    solver.step();
    solver.step();
    const std::uint32_t outer_before = solver.state().outer_iter;
    std::size_t taken = 0;
    const window_counts counts = run_armed([&] {
        for(std::size_t i = 0; i < 12; ++i)
            taken += solver.step().policy_status.has_value() ? 0u : 1u;
    });
    CHECK(counts.eigen == 0);
    CHECK(counts.c == 0);
    CHECK(solver.state().x.size() == 62);
    CHECK(taken == 12);
    CHECK(solver.state().outer_iter > outer_before);
    const solver_status status = solver.solve().status;
    REQUIRE((solved(status) || status == solver_status::objective_stalled));
    const Eigen::VectorXd x = solver.state().x;
    const window_counts ticks = at_solution(solver);
    CHECK(ticks.eigen == 0);
    CHECK(ticks.c == 0);
    check_pendulum_answer(problem, x);
}
