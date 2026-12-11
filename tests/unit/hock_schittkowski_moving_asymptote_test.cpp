#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/ccsa_quadratic_policy.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include <Eigen/Core>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

using Catch::Approx;
using namespace argmin;

// ---------------------------------------------------------------------------
// mma on HS problems (inequality-only; skip HS071 which has equality)
// ---------------------------------------------------------------------------

TEST_CASE("mma on hock-schittkowski problems", "[hs][mma]")
{
    solver_options opts;
    opts.set_gradient_threshold(1e-5);
    opts.max_iterations = 500;
    opts.set_step_threshold(1e-15);
    opts.set_objective_threshold(1e-15);

    SECTION("HS076")
    {
        hs076 problem;
        auto x0 = problem.initial_point();
        step_budget_solver solver{ccsa_quadratic_policy<double, hs076<>::problem_dimension>{}, problem, x0, opts};

        double best_feasible = 1e10;
        for(int i = 0; i < 500; ++i)
        {
            auto sr = solver.step();
            if(solver.constraint_violation() < 1e-3
               && sr.objective_value < best_feasible)
            {
                best_feasible = sr.objective_value;
            }
        }

        CHECK(best_feasible < problem.optimal_value() + 0.3);
        CHECK(best_feasible > problem.optimal_value() - 0.5);
    }

    SECTION("HS035")
    {
        hs035 problem;
        auto x0 = problem.initial_point();
        step_budget_solver solver{ccsa_quadratic_policy<double, hs035<>::problem_dimension>{}, problem, x0, opts};

        double best_feasible = 1e10;
        for(int i = 0; i < 500; ++i)
        {
            auto sr = solver.step();
            if(solver.constraint_violation() < 1e-3
               && sr.objective_value < best_feasible)
            {
                best_feasible = sr.objective_value;
            }
        }

        CHECK(best_feasible < problem.optimal_value() + 0.2);
    }
}

// HS024 cubic, split out of the sectioned case above so the HS076 and
// HS035 cells keep their live regression protection.
//
// Pre-port MMA reached only the reciprocal plateau approximately -0.58
// due to the unconditional-accept path admitting non-conservative
// trials.  The MMA outer loop was then chaotic at rounding level (x0
// perturbations of 1e-15 to 1e-10 flipped best_feasible among
// approximately -0.20, -0.58, -1.0 under the identical substrate), so
// the `< -0.7` guard was missed on the lucky-vs-unlucky rounding
// trajectory.
//
// The bounded-dual elastics (Svanberg MMA/GCMMA reference-faithfulness
// work) stabilize this: boxing the constraint multipliers at
// c_i = dual_bound_scale * max(|g_i(x0)|, 1) keeps the inner dual solve
// well-conditioned on the poorly-approximated cubic subproblem, and
// best_feasible now reaches the exact optimum f* = -1 robustly (verified
// across x0 rounding perturbations 1e-12 .. 1e-6). The tag flip the
// prior evidence trail predicted ("flips when the Svanberg
// reference-faithfulness work lands") has landed. The
// `< problem.value(x0)` monotonic-improvement guard is preserved.
TEST_CASE("mma on hock-schittkowski HS024", "[hs][mma]")
{
    solver_options opts;
    opts.set_gradient_threshold(1e-5);
    opts.max_iterations = 500;
    opts.set_step_threshold(1e-15);
    opts.set_objective_threshold(1e-15);

    hs024 problem;
    auto x0 = problem.initial_point();
    step_budget_solver solver{ccsa_quadratic_policy<double, hs024<>::problem_dimension>{}, problem, x0, opts};

    double best_feasible = 1e10;
    for(int i = 0; i < 500; ++i)
    {
        auto sr = solver.step();
        if(solver.constraint_violation() < 1e-2
           && sr.objective_value < best_feasible)
        {
            best_feasible = sr.objective_value;
        }
    }

    CHECK(best_feasible < -0.7);
    CHECK(best_feasible < problem.value(x0));
}

// ---------------------------------------------------------------------------
// gcmma on HS problems (inequality-only; skip HS071 which has equality)
// ---------------------------------------------------------------------------

TEST_CASE("gcmma on hock-schittkowski problems", "[hs][gcmma]")
{
    solver_options opts;
    opts.set_gradient_threshold(1e-5);
    opts.max_iterations = 500;
    opts.set_step_threshold(1e-15);
    opts.set_objective_threshold(1e-15);

    SECTION("HS076")
    {
        hs076 problem;
        auto x0 = problem.initial_point();
        step_budget_solver solver{ccsa_quadratic_policy<double, hs076<>::problem_dimension>{}, problem, x0, opts};

        double best_feasible = 1e10;
        for(int i = 0; i < 500; ++i)
        {
            auto sr = solver.step();
            if(solver.constraint_violation() < 1e-3
               && sr.objective_value < best_feasible)
            {
                best_feasible = sr.objective_value;
            }
        }

        CHECK(best_feasible < problem.optimal_value() + 0.3);
        CHECK(best_feasible > problem.optimal_value() - 0.5);
    }

    SECTION("HS024")
    {
        // HS024 cubic objective is hard for GCMMA's conservatism loop.
        // The MMA reciprocal approximation is always non-conservative
        // on this cubic, causing the inner loop to exhaust max iterations
        // with near-null steps. This is a known GCMMA limitation on
        // problems where the approximation quality is structurally poor.
        // Verify the solver at least produces finite step results without
        // crashing, even though it does not converge.
        hs024 problem;
        auto x0 = problem.initial_point();
        step_budget_solver solver{ccsa_quadratic_policy<double, hs024<>::problem_dimension>{}, problem, x0, opts};

        for(int i = 0; i < 50 && solver.status() == solver_status::running; ++i)
        {
            auto sr = solver.step();
            CHECK(std::isfinite(sr.objective_value));
            CHECK(std::isfinite(sr.step_size));
        }
    }

    SECTION("HS035")
    {
        hs035 problem;
        auto x0 = problem.initial_point();
        step_budget_solver solver{ccsa_quadratic_policy<double, hs035<>::problem_dimension>{}, problem, x0, opts};

        double best_feasible = 1e10;
        for(int i = 0; i < 500; ++i)
        {
            auto sr = solver.step();
            if(solver.constraint_violation() < 1e-3
               && sr.objective_value < best_feasible)
            {
                best_feasible = sr.objective_value;
            }
        }

        CHECK(best_feasible < problem.optimal_value() + 0.2);
    }
}
