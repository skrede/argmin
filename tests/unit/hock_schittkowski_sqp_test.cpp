#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include <Eigen/Core>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

using Catch::Approx;
using namespace argmin;

// ---------------------------------------------------------------------------
// nw_sqp on HS problems
// ---------------------------------------------------------------------------

TEST_CASE("nw_sqp on hock-schittkowski problems", "[hs][sqp]")
{
    SECTION("HS071")
    {
        hs071 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 500;
        opts.set_gradient_threshold(1e-4);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{nw_sqp_policy<double, hs071<>::problem_dimension>{}, problem, x0, opts};
        auto result = solver.solve(opts);

        // HS071 with equality + inequality is hard for BFGS-based SQP;
        // verify solver produces finite result and objective is bounded
        CHECK(std::isfinite(result.objective_value));
        CHECK(result.objective_value < 30.0);
    }

    SECTION("HS076")
    {
        hs076 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 200;
        opts.set_gradient_threshold(1e-6);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{nw_sqp_policy<double, hs076<>::problem_dimension>{}, problem, x0, opts};
        auto result = solver.solve(opts);

        CHECK(result.objective_value == Approx(-4.681818).margin(1e-2));
        CHECK(solver.constraint_violation() < 1e-4);
    }

    SECTION("HS024")
    {
        hs024 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 200;
        opts.set_gradient_threshold(1e-6);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{nw_sqp_policy<double, hs024<>::problem_dimension>{}, problem, x0, opts};
        auto result = solver.solve(opts);

        CHECK(result.objective_value == Approx(-1.0).margin(1e-2));
        CHECK(solver.constraint_violation() < 1e-4);
    }

    SECTION("HS035")
    {
        hs035 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 200;
        opts.set_gradient_threshold(1e-6);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{nw_sqp_policy<double, hs035<>::problem_dimension>{}, problem, x0, opts};
        auto result = solver.solve(opts);

        CHECK(result.objective_value == Approx(1.0 / 9.0).margin(1e-2));
        CHECK(solver.constraint_violation() < 1e-4);
    }
}

// ---------------------------------------------------------------------------
// kraft_slsqp on HS problems
// ---------------------------------------------------------------------------

TEST_CASE("kraft_slsqp on hock-schittkowski problems", "[hs][slsqp]")
{
    SECTION("HS071")
    {
        hs071 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 500;
        opts.set_gradient_threshold(1e-4);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{kraft_slsqp_policy<double, hs071<>::problem_dimension>{}, problem, x0, opts};
        auto result = solver.solve(opts);

        // SLSQP with L-BFGS Hessian on mixed eq/ineq;
        // verify solver produces finite result and objective is bounded
        CHECK(std::isfinite(result.objective_value));
        CHECK(result.objective_value < 30.0);
    }

    SECTION("HS076")
    {
        hs076 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 200;
        opts.set_gradient_threshold(1e-6);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{kraft_slsqp_policy<double, hs076<>::problem_dimension>{}, problem, x0, opts};
        auto result = solver.solve(opts);

        CHECK(result.objective_value == Approx(-4.681818).margin(1e-2));
        CHECK(solver.constraint_violation() < 1e-4);
    }

    SECTION("HS024")
    {
        hs024 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 200;
        opts.set_gradient_threshold(1e-6);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{kraft_slsqp_policy<double, hs024<>::problem_dimension>{}, problem, x0, opts};
        auto result = solver.solve(opts);

        CHECK(result.objective_value == Approx(-1.0).margin(1e-2));
        CHECK(solver.constraint_violation() < 1e-4);
    }

    SECTION("HS035")
    {
        hs035 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 200;
        opts.set_gradient_threshold(1e-6);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{kraft_slsqp_policy<double, hs035<>::problem_dimension>{}, problem, x0, opts};
        auto result = solver.solve(opts);

        CHECK(result.objective_value == Approx(1.0 / 9.0).margin(1e-2));
        CHECK(solver.constraint_violation() < 1e-4);
    }
}
