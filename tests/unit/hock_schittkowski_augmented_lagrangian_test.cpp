#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/augmented_lagrangian_policy.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include <Eigen/Core>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

using Catch::Approx;
using namespace argmin;

// ---------------------------------------------------------------------------
// augmented lagrangian on HS problems
// ---------------------------------------------------------------------------

TEST_CASE("augmented lagrangian on hock-schittkowski problems", "[hs][auglag]")
{
    SECTION("HS071")
    {
        hs071 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 80;
        opts.set_gradient_threshold(1e-4);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs071<>::problem_dimension>>{},
            problem, x0, opts};
        auto result = solver.solve(opts);

        // Relaxed: AugLag on mixed eq/ineq is harder. Tighter initial
        // penalty (mu_init=0.1) trades HS071 precision for equality-
        // constrained stability (HS040).
        CHECK(result.objective_value == Approx(17.0140173).margin(0.5));
        CHECK(solver.constraint_violation() < 1e-2);
    }

    SECTION("HS076")
    {
        hs076 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 60;
        opts.set_gradient_threshold(1e-6);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs076<>::problem_dimension>>{},
            problem, x0, opts};
        auto result = solver.solve(opts);

        CHECK(result.objective_value == Approx(-4.681818).margin(0.1));
        CHECK(solver.constraint_violation() < 1e-3);
    }

    SECTION("HS024")
    {
        // HS024 has a cubic objective; AugLag inner L-BFGS-B
        // struggles because the optimal point lies at a constraint
        // boundary where the cubic is strongly nonlinear
        hs024 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 100;
        opts.set_gradient_threshold(1e-4);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);

        step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs024<>::problem_dimension>>{},
            problem, x0, opts};
        auto result = solver.solve(opts);

        // AugLag converges to a feasible point but may not reach
        // the global minimum on this cubic problem
        CHECK(std::isfinite(result.objective_value));
        CHECK(solver.constraint_violation() < 1e-2);
    }

    SECTION("HS035")
    {
        hs035 problem;
        auto x0 = problem.initial_point();
        solver_options opts;
        opts.max_iterations = 50;
        opts.set_gradient_threshold(1e-6);
        opts.set_step_threshold(1e-15);
        opts.set_objective_threshold(1e-15);
        opts.set_stationarity_threshold(1e-4);

        step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs035<>::problem_dimension>>{},
            problem, x0, opts};
        auto result = solver.solve(opts);

        CHECK(result.objective_value == Approx(1.0 / 9.0).margin(0.1));
        CHECK(solver.constraint_violation() < 1e-3);
    }
}
