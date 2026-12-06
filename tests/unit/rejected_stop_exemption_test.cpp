#include "creeping_policy.h"

#include "argmin/solver/options.h"
#include "argmin/solver/multistart_policy.h"
#include "argmin/solver/restarting_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <cstdint>
#include <optional>

using namespace argmin;
using namespace argmin::test;

TEMPLATE_TEST_CASE("a policy that ends on its own small-step test is never capped", "[solver][convergence][rejected-stop-cap]", double, float)
{
    using S = TestType;

    SECTION("the solve runs to its budget while the same policy without the declaration is capped")
    {
        const auto exempt = make_creeping<S>(creeping<S, true>(0), with_window<S>(4)).solve();
        CHECK(exempt.status == solver_status::max_iterations);
        CHECK(exempt.iterations == 200);
        CHECK(make_creeping<S>(creeping<S>(0), with_window<S>(4)).solve().status == solver_status::objective_stalled);
    }

    SECTION("an explicit solve")
    {
        CHECK(make_creeping<S>(creeping<S, true>(0), with_window<S>(std::nullopt)).solve(with_window<S>(4)).status == solver_status::max_iterations);
    }

    SECTION("the public step")
    {
        auto solver = make_creeping<S>(creeping<S, true>(0), with_window<S>(4));
        for(std::uint32_t steps = 0; steps < 20; ++steps)
            solver.step();
        CHECK(solver.status() == solver_status::running);
    }
}

// The decorator judges each member under the member policy's declaration, not its own.
TEST_CASE("a decorator member that ends on its own small-step test is never capped", "[multistart][rejected-stop-cap]")
{
    multistart_policy<creeping_policy<double, true>> policy;
    policy.options.max_restarts = 1;
    policy.options.stall_budget_per_restart = 1000u;
    const line<double> problem{};
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(1, 3.0);
    step_budget_solver<multistart_policy<creeping_policy<double, true>>, dynamic_dimension, line<double>> solver{policy, problem, x0, with_window<double>(4)};
    const auto result = solver.solve();
    CHECK(result.status == solver_status::max_iterations);
    CHECK(result.iterations == 200);
}

TEST_CASE("a restarting member that ends on its own small-step test is never capped", "[restarting_policy][rejected-stop-cap]")
{
    const line<double> problem{};
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(1, 3.0);
    auto solve = [&]<bool OwnStop>(restarting_policy<creeping_policy<double, OwnStop>> policy)
    {
        policy.options.max_restarts = 1u;
        policy.options.stagnation_limit = 1000u;
        return step_budget_solver<restarting_policy<creeping_policy<double, OwnStop>>, dynamic_dimension, line<double>>{policy, problem, x0, with_window<double>(4)}.solve();
    };
    const auto result = solve(restarting_policy<creeping_policy<double, true>>{});
    CHECK(result.status == solver_status::max_iterations);
    CHECK(result.iterations == 200);
    CHECK(solve(restarting_policy<creeping_policy<double>>{}).status == solver_status::objective_stalled);
}
