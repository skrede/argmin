#include "creeping_policy.h"

#include "argmin/solver/options.h"
#include "argmin/solver/multistart_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"

#include "argmin/options/convergence_defaults.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <optional>

using namespace argmin;
using namespace argmin::test;

// The step criterion first fires on the second step, so the Nth consecutive rejection comes at iteration N + 1.
TEMPLATE_TEST_CASE("consecutive rejected small-step stops end the solve objective_stalled at the stall window", "[solver][convergence][rejected-stop-cap]", double, float)
{
    using S = TestType;

    SECTION("the library default window")
    {
        const auto result = make_creeping<S>(creeping<S>(0), with_window<S>(std::nullopt)).solve();
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == convergence_defaults<S>::stall_window + 1u);
    }

    SECTION("the policy's hint")
    {
        const auto result = make_creeping<S>(creeping<S>(0, 6), with_window<S>(std::nullopt)).solve();
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 7);
    }

    SECTION("the caller's window over the policy's hint")
    {
        const auto result = make_creeping<S>(creeping<S>(0, 6), with_window<S>(4)).solve();
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 5);
    }
}

// Each of the two members creeps from its start until its own count reaches the window.
TEST_CASE("a decorator member ends objective_stalled at the stall window in force", "[multistart][rejected-stop-cap]")
{
    using solver_type = step_budget_solver<multistart_policy<creeping_policy<double>>, dynamic_dimension, line<double>>;
    multistart_policy<creeping_policy<double>> policy;
    policy.options.max_restarts = 1;
    policy.options.stall_budget_per_restart = 1000u;
    const line<double> problem{};
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(1, 3.0);

    SECTION("the caller's window")
    {
        const auto result = solver_type{policy, problem, x0, with_window<double>(4)}.solve();
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 10);
    }

    SECTION("the member policy's hint")
    {
        multistart_policy<creeping_policy<double>>::options_type policy_opts = policy.options;
        policy_opts.inner.stall_window = 6;
        const auto result = solver_type{policy, problem, x0, with_window<double>(std::nullopt), policy_opts}.solve();
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 14);
    }
}
