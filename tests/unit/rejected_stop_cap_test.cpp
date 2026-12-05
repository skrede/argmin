#include "scripted_claim_policy.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/multistart_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/options/convergence_defaults.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <cstdint>
#include <optional>

using namespace argmin;
using namespace argmin::test;

namespace
{

// Creeps by steps under the step threshold at a first-order residual of 1, outside the acceptable level, so every
// step-criterion stop is rejected; every period-th step moves a full unit instead, and a period of zero never does.
template <typename S>
struct creeping_policy
{
    using scalar_type = S;

    template <int>
    using rebind = creeping_policy;

    struct options_type
    {
        options_type()
            : stall_window{convergence_defaults<S>::stall_window}
        {}

        std::uint16_t stall_window;
    };

    struct state_type
    {
        Eigen::VectorX<S> x;
        S objective_value;
        std::uint32_t step_count;
    };

    options_type options;
    std::uint32_t period;

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorX<S>& x0, const solver_options<Convergence>&)
    {
        return {x0, problem.value(x0), 0};
    }

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorX<S>& x0, const solver_options<Convergence>& opts, const options_type&)
    {
        return init(problem, x0, opts);
    }

    step_result<S> step(state_type& s)
    {
        ++s.step_count;
        const bool moves = period != 0 && s.step_count % period == 0;
        return {.objective_value = s.objective_value, .gradient_norm = S(1), .step_size = moves ? S(1) : convergence_defaults<S>::step_threshold / S(2), .kkt_residual = S(1)};
    }

    solver_status reset(state_type& s, const Eigen::VectorX<S>& x0)
    {
        s.x = x0;
        s.step_count = 0;
        return solver_status::running;
    }

    solver_status reset_clear(state_type& s, const Eigen::VectorX<S>& x0) { return reset(s, x0); }
};

template <typename S>
creeping_policy<S> creeping(std::uint32_t period, std::optional<std::uint16_t> hint = std::nullopt)
{
    creeping_policy<S> policy{};
    policy.period = period;
    if(hint)
        policy.options.stall_window = *hint;
    return policy;
}

template <typename S>
solver_options<default_convergence<S>> with_window(std::optional<std::uint16_t> window)
{
    solver_options<default_convergence<S>> opts;
    opts.max_iterations = 200;
    if(window)
        opts.set_stall_window(*window);
    return opts;
}

template <typename S>
step_budget_solver<creeping_policy<S>, dynamic_dimension, line<S>> make_creeping(const creeping_policy<S>& policy, const solver_options<default_convergence<S>>& opts)
{
    static const line<S> problem{};
    return {policy, problem, Eigen::VectorX<S>::Constant(1, S(3)), opts};
}

}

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

TEMPLATE_TEST_CASE("a step without a rejected small-step stop restarts the count", "[solver][convergence][rejected-stop-cap]", double, float)
{
    using S = TestType;

    SECTION("a full step after every three rejections never reaches a window of four")
    {
        const auto result = make_creeping<S>(creeping<S>(4), with_window<S>(4)).solve();
        CHECK(result.status == solver_status::max_iterations);
        CHECK(result.iterations == 200);
    }

    SECTION("three rejections, a full step, then four rejections")
    {
        const auto result = make_creeping<S>(creeping<S>(5), with_window<S>(4)).solve();
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 9);
    }
}

TEMPLATE_TEST_CASE("every solve path counts rejected small-step stops", "[solver][convergence][rejected-stop-cap]", double, float)
{
    using S = TestType;

    SECTION("an explicit solve with the caller's window on a solver built without one")
    {
        const auto result = make_creeping<S>(creeping<S>(0), with_window<S>(std::nullopt)).solve(with_window<S>(4));
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 5);
    }

    SECTION("a resumed budget keeps the count")
    {
        auto solver = make_creeping<S>(creeping<S>(0), with_window<S>(4));
        CHECK(solver.step_n(3).status == solver_status::budget_exhausted);
        const auto result = solver.step_n(3);
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 5);
    }

    SECTION("the public step")
    {
        auto solver = make_creeping<S>(creeping<S>(0), with_window<S>(4));
        std::uint32_t steps = 0;
        for(; solver.status() == solver_status::running && steps < 200; ++steps)
            solver.step();
        CHECK(solver.status() == solver_status::objective_stalled);
        CHECK(steps == 5);
    }

    SECTION("a reset starts the count again")
    {
        auto solver = make_creeping<S>(creeping<S>(0), with_window<S>(4));
        CHECK(solver.solve().status == solver_status::objective_stalled);
        solver.reset(Eigen::VectorX<S>::Constant(1, S(3)));
        const auto result = solver.solve();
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
        const auto result = solver_type{policy, problem, x0, with_window<double>(std::nullopt)}.solve();
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 2 * (convergence_defaults<double>::stall_window + 1u));
    }
}
