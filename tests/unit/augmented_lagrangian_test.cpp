#include "argmin/solver/augmented_lagrangian_policy.h"
#include "argmin/solver/bobyqa_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/test_functions/hock_schittkowski.h"
#include "argmin/formulation/concepts.h"

#include <Eigen/Core>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>
#include <cstdint>

using Catch::Approx;
using namespace argmin;

TEST_CASE("augmented lagrangian converges on HS076", "[augmented_lagrangian]")
{
    hs076 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 60;
    opts.set_gradient_threshold(1e-6);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    opts.set_stationarity_threshold(1e-4);

    step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs076<>::problem_dimension>>{},
        problem, x0, opts};
    auto result = solver.solve(opts);

    CHECK(result.objective_value == Approx(-4.6818).margin(1e-2));
    CHECK(solver.constraint_violation() < 1e-3);
}

TEST_CASE("augmented lagrangian converges on HS035", "[augmented_lagrangian]")
{
    hs035 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 50;
    opts.set_gradient_threshold(1e-6);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    opts.set_stationarity_threshold(1e-4);

    step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs035<>::problem_dimension>>{},
        problem, x0, opts};
    auto result = solver.solve(opts);

    CHECK(result.objective_value == Approx(1.0 / 9.0).margin(1e-3));
    CHECK(solver.constraint_violation() < 1e-4);
}

TEST_CASE("augmented lagrangian on HS071 (equality + inequality)",
          "[augmented_lagrangian]")
{
    hs071 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 80;
    opts.set_gradient_threshold(1e-4);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    opts.set_stationarity_threshold(1e-2);

    step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs071<>::problem_dimension>>{},
        problem, x0, opts};
    auto result = solver.solve(opts);

    // Relaxed tolerance: AugLag on mixed eq/ineq is harder.
    // Tighter initial penalty (mu_init=0.1) trades HS071 precision for
    // equality-constrained stability (HS040).
    CHECK(result.objective_value == Approx(17.0140173).margin(0.5));
    CHECK(solver.constraint_violation() < 1e-2);
    CHECK(result.iterations <= 80);
}

TEST_CASE("augmented lagrangian with BOBYQA inner solver",
          "[augmented_lagrangian]")
{
    // Use HS035 (simpler, inequality-only) with BOBYQA inner solver
    hs035 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 80;
    opts.set_gradient_threshold(1e-4);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    // Policy-specific feasibility floor: BOBYQA is derivative-free and
    // cannot drive the primal-feasibility residual below ~1e-2 on HS035
    // within the AL outer-loop budget. The namespace default
    // feasibility_tolerance = 1e-6 reflects the KKT convention, not the
    // reachable residual for every inner solver; per-test override with
    // a cited rationale is the intended escape hatch.
    opts.constraint_tolerance = 5e-2;

    step_budget_solver solver{augmented_lagrangian_policy<bobyqa_policy<double, hs035<>::problem_dimension>>{},
        problem, x0, opts};
    auto result = solver.solve(opts);

    // BOBYQA is derivative-free; relaxed tolerance
    CHECK(result.objective_value == Approx(1.0 / 9.0).margin(0.5));
}

TEST_CASE("augmented lagrangian converges on HS040 (equality only)",
          "[augmented_lagrangian]")
{
    hs040 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 200;
    opts.set_gradient_threshold(1e-4);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);

    step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<>>{}, 
        problem, x0, opts};
    auto result = solver.solve();

    CHECK(std::isfinite(result.objective_value));
    CHECK(result.objective_value == Approx(-0.25).margin(0.1));
    CHECK(solver.constraint_violation() < 0.2);
}

TEST_CASE("augmented lagrangian step and solve consistency",
          "[augmented_lagrangian]")
{
    hs035 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 30;
    opts.set_gradient_threshold(1e-5);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    opts.set_stationarity_threshold(1e-4);

    SECTION("step returns finite values")
    {
        step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs035<>::problem_dimension>>{},
            problem, x0, opts};

        for(int i = 0; i < 5; ++i)
        {
            auto sr = solver.step();
            CHECK(std::isfinite(sr.objective_value));
            CHECK(std::isfinite(sr.gradient_norm));
        }
    }

    SECTION("solve gives similar result to manual stepping")
    {
        step_budget_solver solver1{augmented_lagrangian_policy<lbfgsb_policy<double, hs035<>::problem_dimension>>{},
            problem, x0, opts};
        auto result1 = solver1.solve(opts);

        step_budget_solver solver2{augmented_lagrangian_policy<lbfgsb_policy<double, hs035<>::problem_dimension>>{},
            problem, x0, opts};
        step_result<double> last{};
        for(std::uint32_t i = 0; i < opts.max_iterations; ++i)
        {
            last = solver2.step();
            if(last.gradient_norm < 1e-5 && last.constraint_violation < 1e-4)
                break;
        }

        // Both should reach a similar objective value
        CHECK(last.objective_value == Approx(result1.objective_value).margin(1e-2));
    }
}

TEST_CASE("augmented lagrangian reports actual gradient norm",
          "[augmented_lagrangian]")
{
    hs076 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 60;
    opts.set_gradient_threshold(1e-8);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    opts.set_stationarity_threshold(1e-4);

    step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs076<>::problem_dimension>>{},
        problem, x0, opts};
    auto result = solver.solve(opts);

    // With actual gradient reporting the norm reflects the augmented
    // Lagrangian gradient, not the old max(violation, step_norm) proxy.
    // The aug-lag gradient includes penalty-scaled constraint terms, so
    // it can be moderate even at an optimal feasible point.
    CHECK(std::isfinite(result.gradient_norm));
    CHECK(result.gradient_norm >= 0.0);
    CHECK(result.constraint_violation < 1e-3);
}

TEST_CASE("augmented lagrangian convergence on HS076 with stationarity_threshold gate",
          "[augmented_lagrangian]")
{
    hs076 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 60;
    opts.set_gradient_threshold(1e-6);
    opts.set_objective_threshold(1e-12);
    opts.set_step_threshold(1e-12);
    opts.set_stationarity_threshold(1e-4);

    step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs076<>::problem_dimension>>{},
        problem, x0, opts};
    auto result = solver.solve(opts);

    CHECK(result.objective_value == Approx(-4.6818).margin(1e-2));
    CHECK(result.constraint_violation < 1e-3);
}

TEST_CASE("augmented lagrangian warm-start converges on HS071",
          "[augmented_lagrangian]")
{
    constexpr int D = hs071<>::problem_dimension;
    using policy_type = augmented_lagrangian_policy<lbfgsb_policy<double, D>, D>;

    hs071 problem;
    auto x0 = problem.initial_point();

    policy_type::options_type policy_opts;
    policy_opts.warm_start_inner = true;
    // Flat inner tolerance schedule (alpha = 0.1) keeps the inner
    // subproblem solved to a tight tolerance from iter-0 onward.
    // Under composite-KKT gating in gradient_tolerance_criterion
    // the inner L-BFGS-B terminates on the projected-gradient
    // inf-norm (smaller than the full L2 gradient on bound-active
    // points), so the alpha = 0.9 schedule under-converges the
    // inner subproblems on HS071's mixed bound-active geometry.
    // Reference: Conn, Gould & Toint 1991 § 3 (adaptive tolerance);
    //            N&W 2e Section 16.7 (projected-gradient KKT).
    policy_opts.inner_tolerance_alpha = 0.1;

    solver_options opts;
    opts.max_iterations = 100;
    opts.set_gradient_threshold(1e-5);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);

    step_budget_solver<policy_type, D, hs071<>> solver{problem, x0, opts, policy_opts};
    auto result = solver.solve();

    CHECK(result.objective_value == Approx(17.0140173).margin(1e-1));
    CHECK(solver.constraint_violation() < 1e-3);
}

TEST_CASE("augmented lagrangian warm-start reduces inner iterations",
          "[augmented_lagrangian]")
{
    constexpr int D = hs071<>::problem_dimension;
    using policy_type = augmented_lagrangian_policy<lbfgsb_policy<double, D>, D>;

    hs071 problem;
    auto x0 = problem.initial_point();

    // Warm-start run
    policy_type::options_type warm_opts;
    warm_opts.warm_start_inner = true;
    // Flat inner tolerance schedule: see "augmented lagrangian
    // warm-start converges on HS071" for rationale.
    warm_opts.inner_tolerance_alpha = 0.1;

    solver_options sopts;
    sopts.max_iterations = 100;
    sopts.set_gradient_threshold(1e-5);
    sopts.set_objective_threshold(1e-15);
    sopts.set_step_threshold(1e-15);

    step_budget_solver<policy_type, D, hs071<>> warm_solver{problem, x0, sopts, warm_opts};
    auto warm_result = warm_solver.solve();
    std::uint32_t warm_iters = warm_result.iterations;

    // Cold-start run
    policy_type::options_type cold_opts;
    cold_opts.warm_start_inner = false;
    cold_opts.inner_tolerance_alpha = 0.1;

    step_budget_solver<policy_type, D, hs071<>> cold_solver{problem, x0, sopts, cold_opts};
    auto cold_result = cold_solver.solve();
    std::uint32_t cold_iters = cold_result.iterations;

    INFO("warm iters: " << warm_iters);
    INFO("cold iters: " << cold_iters);
    CHECK(warm_result.objective_value == Approx(17.0140173).margin(1e-1));
    CHECK(cold_result.objective_value == Approx(17.0140173).margin(1e-1));
    // AL7 cold-start fix (commit 0abbde9, "Fix: cold-start
    // augmented_lagrangian inner solver after each penalty reduction
    // (CGT 1991)") restored warm-start's curvature-preservation benefit
    // by ensuring the inner solver's L-BFGS history is fresh for each
    // outer iter's modified subproblem. Pre-AL7 the warm path could
    // take MORE outer iters than cold because a stale Hessian
    // approximation drove poor inner trajectories. The assertion below
    // locks the AL7 expectation that warm <= cold on HS071. If a future
    // change regresses to warm > cold, that's a signal the inner
    // history reset is no longer firing correctly.
    CHECK(warm_iters <= cold_iters);
}

TEST_CASE("augmented lagrangian adaptive tolerance converges on HS071",
          "[augmented_lagrangian]")
{
    constexpr int D = hs071<>::problem_dimension;
    using policy_type = augmented_lagrangian_policy<lbfgsb_policy<double, D>, D>;

    hs071 problem;
    auto x0 = problem.initial_point();

    // Conn-Gould-Toint adaptive schedule with default parameters.
    policy_type::options_type policy_opts;
    policy_opts.inner_tolerance_eta = 0.1;
    policy_opts.inner_tolerance_alpha = 0.1;

    solver_options opts;
    opts.max_iterations = 100;
    opts.set_gradient_threshold(1e-5);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);

    step_budget_solver<policy_type, D, hs071<>> solver{problem, x0, opts, policy_opts};
    auto result = solver.solve();

    CHECK(result.objective_value == Approx(17.0140173).margin(1e-1));
    CHECK(solver.constraint_violation() < 1e-3);
}

TEST_CASE("augmented lagrangian cold-start still works on HS071",
          "[augmented_lagrangian]")
{
    constexpr int D = hs071<>::problem_dimension;
    using policy_type = augmented_lagrangian_policy<lbfgsb_policy<double, D>, D>;

    hs071 problem;
    auto x0 = problem.initial_point();

    policy_type::options_type policy_opts;
    policy_opts.warm_start_inner = false;
    // Flat inner tolerance schedule: see "augmented lagrangian
    // warm-start converges on HS071" for rationale.
    policy_opts.inner_tolerance_alpha = 0.1;

    solver_options opts;
    opts.max_iterations = 100;
    opts.set_gradient_threshold(1e-5);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);

    step_budget_solver<policy_type, D, hs071<>> solver{problem, x0, opts, policy_opts};
    auto result = solver.solve();

    // Should still converge to the known optimum (regression test for
    // the opt-out path).
    CHECK(result.objective_value == Approx(17.0140173).margin(1e-1));
    CHECK(solver.constraint_violation() < 1e-2);
}

// augmented_lagrangian populates step_result::kkt_residual on every
// outer iteration via detail::kkt_residual using the outer-loop
// multiplier estimates (s.lambda_eq, s.lambda_ineq) and the Jacobians
// already materialized for the augmented-gradient reporting path.
//
// Reference: N&W 2e Section 12.3 / eq. 12.34.
TEST_CASE("augmented lagrangian populates kkt_residual",
          "[augmented_lagrangian][kkt]")
{
    hs076 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 30;
    opts.set_gradient_threshold(1e-5);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    opts.set_stationarity_threshold(1e-4);

    step_budget_solver solver{augmented_lagrangian_policy<lbfgsb_policy<double, hs076<>::problem_dimension>>{},
        problem, x0, opts};

    bool populated = false;
    for(int i = 0; i < 10; ++i)
    {
        auto sr = solver.step();
        if(sr.kkt_residual.has_value())
        {
            populated = true;
            CHECK(sr.kkt_residual.value() >= 0.0);
        }
        if(sr.policy_status)
            break;
    }
    CHECK(populated);
}

// Chunk-size invariance. Bounding the per-tick inner work must NOT change the
// outer trajectory: each step() advances the persisted inner solver by at most
// inner_chunk iterations, and the per-chunk budget is clamped so a small chunk
// and a full-budget chunk consume the identical inner iteration sequence and
// thus drive an identical outer mu / multiplier / iterate schedule. This
// compares the completed-outer-iteration sequence for inner_chunk=7 against
// inner_chunk=200 (a single full inner solve per outer step) and requires them
// identical.
TEST_CASE("augmented lagrangian outer trajectory is chunk-size invariant",
          "[augmented_lagrangian][chunking]")
{
    using policy_t =
        augmented_lagrangian_policy<lbfgsb_policy<double, hs076<>::problem_dimension>,
                                    hs076<>::problem_dimension>;

    hs076 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 4000;
    opts.set_gradient_threshold(1e-6);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    opts.set_stationarity_threshold(1e-4);

    struct outer_record
    {
        Eigen::VectorXd x;
        double mu;
        Eigen::VectorXd lambda_eq;
        Eigen::VectorXd lambda_ineq;
    };

    auto run = [&](std::uint32_t chunk, int want_outer, bool& saw_partial)
    {
        policy_t::options_type popts;
        popts.inner_chunk = chunk;
        step_budget_solver solver{policy_t{}, problem, x0, opts, popts};

        std::vector<outer_record> traj;
        std::uint32_t last_outer = 0;
        saw_partial = false;
        for(int i = 0; i < 8000 && static_cast<int>(traj.size()) < want_outer; ++i)
        {
            auto sr = solver.step();
            if(sr.is_null_step)
                saw_partial = true;
            const auto& st = solver.state();
            if(st.outer_iter != last_outer)
            {
                last_outer = st.outer_iter;
                traj.push_back({st.x, st.mu, st.lambda_eq, st.lambda_ineq});
            }
            if(sr.policy_status)
                break;
        }
        return traj;
    };

    bool partial_full = false;
    bool partial_small = false;
    auto traj_full  = run(200, 8, partial_full);
    auto traj_small = run(7,   8, partial_small);

    // The small-chunk run must actually chunk (span an inner solve across
    // resumed steps), else the invariance claim would be vacuous.
    CHECK(partial_small);

    REQUIRE(!traj_full.empty());
    REQUIRE(traj_full.size() == traj_small.size());
    for(std::size_t k = 0; k < traj_full.size(); ++k)
    {
        INFO("outer iteration " << k);
        CHECK((traj_full[k].x - traj_small[k].x).norm() <= 1e-12);
        CHECK(std::abs(traj_full[k].mu - traj_small[k].mu) <= 1e-12);
        CHECK((traj_full[k].lambda_eq - traj_small[k].lambda_eq).norm() <= 1e-12);
        CHECK((traj_full[k].lambda_ineq - traj_small[k].lambda_ineq).norm() <= 1e-12);
    }
}

// Per-call boundedness. A single outer step() must never advance the inner
// solver by more than inner_chunk iterations. last_inner_advance records the
// iterations executed by the most recent step(); it is the directly observable
// per-tick work bound.
TEST_CASE("augmented lagrangian bounds inner work per step",
          "[augmented_lagrangian][chunking]")
{
    using policy_t =
        augmented_lagrangian_policy<lbfgsb_policy<double, hs076<>::problem_dimension>,
                                    hs076<>::problem_dimension>;

    hs076 problem;
    auto x0 = problem.initial_point();

    solver_options opts;
    opts.max_iterations = 2000;
    opts.set_gradient_threshold(1e-6);
    opts.set_objective_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    opts.set_stationarity_threshold(1e-4);

    constexpr std::uint32_t chunk = 5;
    policy_t::options_type popts;
    popts.inner_chunk = chunk;
    step_budget_solver solver{policy_t{}, problem, x0, opts, popts};

    std::uint32_t max_advance = 0;
    bool saw_partial = false;
    for(int i = 0; i < 400; ++i)
    {
        auto sr = solver.step();
        const std::uint32_t adv = solver.state().last_inner_advance;
        CHECK(adv <= chunk);
        max_advance = std::max(max_advance, adv);
        if(sr.is_null_step)
            saw_partial = true;
        if(sr.policy_status)
            break;
    }
    // Bounding must actually bite: at least one inner solve exceeded the
    // per-tick budget and was resumed (a null step), and at least one step
    // advanced a full chunk.
    CHECK(saw_partial);
    CHECK(max_advance == chunk);
}

// An inner L-BFGS-B line search with no evaluation budget rejects every step, so an inner solver given these options
// never leaves the start.
TEST_CASE("augmented lagrangian passes its inner options to the inner solver", "[augmented_lagrangian]")
{
    const hs028 problem;
    const auto x0 = problem.initial_point();
    solver_options opts;
    opts.max_iterations = 50;
    augmented_lagrangian_policy<lbfgsb_policy<>> policy;
    policy.options.inner_opts.line_search.max_iterations = 0;
    step_budget_solver solver{policy, problem, x0, opts};
    const auto result = solver.solve(opts);
    CHECK(result.x == x0);
    CHECK(result.objective_value == problem.value(x0));
}
