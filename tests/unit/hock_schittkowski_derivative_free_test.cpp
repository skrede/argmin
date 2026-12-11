#include "argmin/solver/isres_policy.h"
#include "argmin/solver/cobyla_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include <Eigen/Core>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

using Catch::Approx;
using namespace argmin;

// ---------------------------------------------------------------------------
// cobyla on HS problems (derivative-free constrained)
// ---------------------------------------------------------------------------

TEST_CASE("cobyla on hock-schittkowski problems", "[hs][cobyla]")
{
    SECTION("HS024")
    {
        // Historical hotfix baseline: f = -0.652 with cv = 0 (truthful
        // post-parmu-adaptation result). Before the fix this passed at
        // f = -0.30 silently. Tightened bar locks the gain; gap to
        // f* = -1.0 closes with the solver faithfulness rewrite.
        // Rationale duplicated at tests/unit/cobyla_test.cpp HS024.
        hs024 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 2000;
        opts.set_gradient_threshold(1e-15);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{cobyla_policy<>{}, problem, x0, opts};
        auto result = solver.solve();

        INFO("HS024 objective: " << result.objective_value);
        INFO("HS024 cv:        " << solver.constraint_violation());
        CHECK(result.objective_value < -0.5);
        CHECK(result.objective_value > -1.05);
        CHECK(solver.constraint_violation() < 1e-4);
    }

    SECTION("HS035")
    {
        hs035 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 2000;
        opts.set_gradient_threshold(1e-15);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{cobyla_policy<>{}, problem, x0, opts};
        auto result = solver.solve();

        CHECK(result.objective_value == Approx(1.0 / 9.0).margin(0.5));
        CHECK(solver.constraint_violation() < 0.5);
    }

    SECTION("HS076")
    {
        hs076 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 2000;
        opts.set_gradient_threshold(1e-15);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{cobyla_policy<>{}, problem, x0, opts};
        auto result = solver.solve();

        CHECK(result.objective_value == Approx(-4.681818).margin(1.0));
        CHECK(solver.constraint_violation() < 0.5);
    }
}

// ---------------------------------------------------------------------------
// isres on HS problems (global stochastic constrained)
// ---------------------------------------------------------------------------

TEST_CASE("isres on hock-schittkowski problems", "[hs][isres]")
{
    SECTION("HS024")
    {
        hs024 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 500;
        opts.set_gradient_threshold(1e-15);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        isres_policy<double, hs024<>::problem_dimension> policy;
        policy.options.seed = 42u;

        step_budget_solver solver{policy, problem, x0, opts};
        auto result = solver.solve();

        CHECK(result.objective_value == Approx(-1.0).margin(1.0));
    }

    SECTION("HS035")
    {
        hs035 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 500;
        opts.set_gradient_threshold(1e-15);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        isres_policy<double, hs035<>::problem_dimension> policy;
        policy.options.seed = 42u;

        step_budget_solver solver{policy, problem, x0, opts};
        auto result = solver.solve();

        CHECK(result.objective_value == Approx(1.0 / 9.0).margin(1.0));
    }
}
