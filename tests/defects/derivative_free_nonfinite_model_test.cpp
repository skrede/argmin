#include "walled_bowl.h"

#include "argmin/solver/options.h"
#include "argmin/solver/bobyqa_policy.h"
#include "argmin/solver/cobyla_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"
#include "argmin/result/solve_result.h"

#include "argmin/detail/extreme_barrier.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <cstdint>

using namespace argmin;
using defects::bowl_callback;

namespace
{

template <typename Policy>
Policy with_radii(Policy policy, double initial, double final)
{
    policy.options.initial_trust_radius = initial;
    policy.options.final_trust_radius = final;
    return policy;
}

// Every finite value exceeds the moderated extreme barrier, so BOBYQA ranks the NaN past x0 = wall above all of them.
struct towering_wall
{
    static constexpr std::int32_t problem_dimension = dynamic_dimension;

    std::int32_t dimension() const { return 2; }

    std::int32_t num_equality() const { return 0; }

    std::int32_t num_inequality() const { return 0; }

    template <typename Values>
    void constraints(const Eigen::VectorXd&, Values& c) const
    {
        c.resize(0);
    }

    double value(const Eigen::VectorXd& x) const
    {
        if(x[0] > wall)
            return std::numeric_limits<double>::quiet_NaN();
        return 1e31 * ((x[0] - 3.0) * (x[0] - 3.0) + (x[1] - 3.0) * (x[1] - 3.0) + 1.0);
    }

    Eigen::VectorXd lower_bounds() const { return Eigen::VectorXd::Constant(2, -5.0); }

    Eigen::VectorXd upper_bounds() const { return Eigen::VectorXd::Constant(2, 5.0); }

    double wall;
};

// Records the lowest finite value the solve evaluated and the point it evaluated it at.
template <typename Problem>
struct recorded
{
    static constexpr std::int32_t problem_dimension = dynamic_dimension;

    std::int32_t dimension() const { return problem.dimension(); }

    std::int32_t num_equality() const { return problem.num_equality(); }

    std::int32_t num_inequality() const { return problem.num_inequality(); }

    template <typename Values>
    void constraints(const Eigen::VectorXd& x, Values& c) const
    {
        problem.constraints(x, c);
    }

    double value(const Eigen::VectorXd& x) const
    {
        const double f = problem.value(x);
        if(std::isfinite(f) && f < best_value)
        {
            best_value = f;
            best_x = x;
        }
        return f;
    }

    Eigen::VectorXd lower_bounds() const { return problem.lower_bounds(); }

    Eigen::VectorXd upper_bounds() const { return problem.upper_bounds(); }

    Problem problem;
    mutable double best_value;
    mutable Eigen::VectorXd best_x;
};

template <typename Problem>
recorded<Problem> recording(const Problem& problem)
{
    return recorded<Problem>{problem, std::numeric_limits<double>::infinity(), Eigen::VectorXd{}};
}

template <typename Policy, typename Problem>
solve_result<double> solve_under(const Policy& policy, const Problem& problem, const solver_options<>& opts)
{
    step_budget_solver solver{policy, problem, Eigen::VectorXd::Zero(2).eval(), opts};
    return solver.solve(opts);
}

template <typename Policy, typename Problem>
solver_status status_under(const Policy& policy, const Problem& problem, const solver_options<>& opts)
{
    step_budget_solver solver{policy, problem, Eigen::VectorXd::Zero(2).eval(), opts};
    return solver.solve(opts).status;
}

solver_options<> with_objective_threshold(double threshold)
{
    solver_options<> opts;
    opts.max_iterations = 2000;
    opts.set_objective_threshold(threshold);
    return opts;
}

solver_options<> with_step_threshold(double threshold)
{
    solver_options<> opts;
    opts.max_iterations = 2000;
    opts.set_step_threshold(threshold);
    return opts;
}

// Calls 2 to 2n + 1 = 5 evaluate the bootstrap's perturbed points; the solve starts at (0, 0), the minimum is (3, 3).
template <typename Policy>
solve_result<double> solve_with_nan_at_call(const Policy& policy, std::int32_t call)
{
    const defects::walled_bowl problem = defects::glitching(bowl_callback::value, call, true, std::numeric_limits<double>::quiet_NaN(), 0);
    const Eigen::VectorXd x0 = Eigen::VectorXd::Zero(2);
    solver_options<> opts;
    opts.max_iterations = 5000;
    step_budget_solver solver{policy, problem, x0, opts};
    return solver.solve(opts);
}

}

TEST_CASE("bobyqa claims no convergence from a model bootstrapped on a NaN when its initial and final radii are equal", "[derivative_free]")
{
    for(std::int32_t call = 2; call <= 5; ++call)
        CHECK(solve_with_nan_at_call(with_radii(bobyqa_policy<>{}, 0.5, 0.5), call).status == solver_status::non_finite_evaluation);
}

TEST_CASE("bobyqa claims no convergence after a NaN in its bootstrap and a single contraction to the final radius", "[derivative_free]")
{
    for(std::int32_t call = 2; call <= 5; ++call)
        CHECK(solve_with_nan_at_call(with_radii(bobyqa_policy<>{}, 0.1, 0.1 / 16.0), call).status == solver_status::non_finite_evaluation);
}

// A NaN at call 2 or 4 has left the simplex before the models that stop the solve are built.
TEST_CASE("cobyla claims no step tolerance when the models that stopped it held a vertex that evaluated NaN", "[derivative_free]")
{
    for(const std::int32_t call : {3, 5})
        CHECK(solve_with_nan_at_call(with_radii(cobyla_policy<>{}, 0.1, 0.05), call).status == solver_status::non_finite_evaluation);
}

// The NaN lands on the clean run's last evaluation, a trial at the final radius that never enters the stopping models.
TEST_CASE("cobyla claims no step tolerance when its last trial at the final radius evaluated NaN", "[derivative_free]")
{
    const cobyla_policy<> policy = with_radii(cobyla_policy<>{}, 0.1, 0.05);
    const solve_result<double> clean = solve_with_nan_at_call(policy, std::numeric_limits<std::int32_t>::max());
    REQUIRE(clean.status == solver_status::xtol_reached);
    CHECK(solve_with_nan_at_call(policy, static_cast<std::int32_t>(clean.function_evaluations)).status == solver_status::non_finite_evaluation);
}

TEST_CASE("bobyqa claims no objective tolerance while its model holds a NaN that ranks above every finite value", "[derivative_free]")
{
    for(const double wall : {0.5, 1.0, 1.5, 2.0})
        CHECK(status_under(bobyqa_policy<>{}, towering_wall{wall}, with_objective_threshold(1e10)) == solver_status::non_finite_evaluation);
}

TEST_CASE("bobyqa claims no stall while its model holds a NaN that ranks above every finite value", "[derivative_free]")
{
    for(const double wall : {0.5, 1.0, 1.5, 2.0})
        CHECK(status_under(bobyqa_policy<>{}, towering_wall{wall}, with_step_threshold(1e-3)) == solver_status::non_finite_evaluation);
}

TEST_CASE("cobyla claims no stall at a NaN wall while a trial at its current radius evaluated NaN", "[derivative_free]")
{
    CHECK(status_under(cobyla_policy<>{}, defects::wall_at(1.0, 1), with_step_threshold(1e-3)) == solver_status::non_finite_evaluation);
}

// The NaN enters the simplex in the step that halves the radius, after that step's models were built.
TEST_CASE("cobyla claims no objective tolerance at a NaN wall while its simplex holds a vertex that evaluated NaN", "[derivative_free]")
{
    CHECK(status_under(cobyla_policy<>{}, defects::wall_at(1.0, 1), with_objective_threshold(1e10)) == solver_status::non_finite_evaluation);
}

// The last step improves on every earlier incumbent, and the NaN its models hold turns its objective tolerance into the
// non-finite evaluation.
TEST_CASE("bobyqa and cobyla return their best evaluated point when a held NaN denies an objective tolerance", "[derivative_free]")
{
    const recorded<defects::walled_bowl> bobyqa_problem = recording(defects::wall_at(0.5, 0));
    const solve_result<double> b = solve_under(bobyqa_policy<>{}, bobyqa_problem, with_objective_threshold(1e10));
    CHECK(b.status == solver_status::non_finite_evaluation);
    CHECK(b.objective_value == bobyqa_problem.best_value);
    CHECK((b.x - bobyqa_problem.best_x).norm() <= 1e-12);
    const recorded<defects::walled_bowl> cobyla_problem = recording(defects::wall_at(2.0, 1));
    const solve_result<double> c = solve_under(cobyla_policy<>{}, cobyla_problem, with_objective_threshold(1e10));
    CHECK(c.status == solver_status::non_finite_evaluation);
    CHECK(c.objective_value == cobyla_problem.best_value);
    CHECK((c.x - cobyla_problem.best_x).norm() <= 1e-12);
}

TEST_CASE("bobyqa never reports the barrier value standing in for a NaN that ranks above every finite value", "[derivative_free]")
{
    for(const double wall : {0.5, 1.0, 1.5, 2.0})
        for(const solver_options<>& opts : {with_objective_threshold(1e10), with_step_threshold(1e-3)})
        {
            const solve_result<double> r = solve_under(bobyqa_policy<>{}, towering_wall{wall}, opts);
            const double value_at_x = towering_wall{wall}.value(r.x);
            CHECK(r.status == solver_status::non_finite_evaluation);
            CHECK(r.objective_value != detail::extreme_barrier<double>());
            CHECK((r.objective_value == value_at_x || (std::isnan(r.objective_value) && std::isnan(value_at_x))));
        }
}
