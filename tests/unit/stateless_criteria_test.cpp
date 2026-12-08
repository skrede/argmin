#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/multistart_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/test_functions/rosenbrock.h"

#include <catch2/catch_test_macros.hpp>

#include <tuple>
#include <limits>
#include <cstdint>
#include <optional>
#include <type_traits>

using namespace argmin;

namespace
{

struct firing_criterion
{
    using scalar_type = double;

    std::uint32_t fire_at;
    mutable std::uint32_t calls;

    std::optional<solver_status> check(const step_result<double>&, std::uint32_t iteration) const
    {
        ++calls;
        return iteration >= fire_at ? std::optional{solver_status::converged} : std::nullopt;
    }

    void reset() const { calls = 0; }
};

using firing_policy = convergence_policy<firing_criterion, gradient_tolerance_criterion<>>;
using stall_policy = convergence_policy<stall_tolerance_criterion<>>;
using lbfgsb2 = lbfgsb_policy<double, 2>;

template <typename... Criteria>
constexpr bool configuration_only = ((std::is_aggregate_v<Criteria> && std::is_trivially_copyable_v<Criteria>) && ...);

solver_options<firing_policy> firing_at(std::uint32_t iteration)
{
    solver_options<firing_policy> opts;
    opts.max_iterations = 100;
    opts.convergence = firing_policy{{firing_criterion{.fire_at = iteration, .calls = 0}, gradient_tolerance_criterion<>{}}};
    return opts;
}

std::uint32_t calls_of(const firing_policy& policy)
{
    return std::get<firing_criterion>(policy.criteria).calls;
}

// Tracking the best feasible objective with a window of 3 stalls at the third move when a stale best from before the
// reset still stands, where a fresh history sees the objective fall.
step_budget_solver<lbfgsb2, 2, rosenbrock<double, 2>> stall_tracking(const rosenbrock<double, 2>& problem)
{
    solver_options<> opts;
    opts.max_iterations = 100;
    opts.set_stall_threshold(1e-9);
    opts.acceptable_stationarity = std::numeric_limits<double>::infinity();
    std::get<stall_tolerance_criterion<>>(opts.convergence.criteria).track_best_seen_feasible = true;
    return {lbfgsb2{}, problem, problem.initial_point(), opts, lbfgsb2::options_type{.stall_window = 3}};
}

}

TEST_CASE("a user criterion with a two-argument check keeps working in a convergence policy", "[convergence][stateless]")
{
    const firing_policy policy = firing_at(3).convergence;
    const step_result<double> far{.objective_value = 1.0, .gradient_norm = 1.0, .constraint_violation = 0.0};
    const step_result<double> stationary{.objective_value = 1.0, .gradient_norm = 0.0, .constraint_violation = 0.0};
    CHECK(policy.check(far, 2) == std::nullopt);
    CHECK(policy.check(far, 3) == solver_status::converged);
    CHECK(policy.last_check_results()[0] == solver_status::converged);
    CHECK(policy.last_check_results()[1] == std::nullopt);
    CHECK(policy.check(stationary, 1) == solver_status::converged);
    CHECK(policy.last_check_results()[0] == std::nullopt);
    CHECK(policy.last_check_results()[1] == solver_status::converged);
    CHECK(calls_of(policy) == 3);

    const rosenbrock<double, 2> problem{};
    solver_options<firing_policy> opts = firing_at(5);
    step_budget_solver<lbfgsb2, 2, rosenbrock<double, 2>, firing_policy> solver{lbfgsb2{}, problem, problem.initial_point(), opts, lbfgsb2::options_type{}};
    const auto stored = solver.solve();
    CHECK(stored.status == solver_status::converged);
    CHECK(stored.iterations == 5);
    CHECK(calls_of(solver.convergence()) == 5);
    solver.reset(problem.initial_point());
    CHECK(calls_of(solver.convergence()) == 0);
    std::get<firing_criterion>(opts.convergence.criteria).calls = 17;
    const auto explicit_solve = solver.solve(opts);
    CHECK(explicit_solve.status == solver_status::converged);
    CHECK(explicit_solve.iterations == 5);
    CHECK(calls_of(opts.convergence) == 5);
}

// A decorator's steps carry its members' verdicts, so the solve's criteria are not consulted on them; each member is
// judged by the library default criteria.
TEST_CASE("a user criterion with a two-argument check keeps working in a decorator's options", "[convergence][stateless]")
{
    const rosenbrock<double, 2> problem{};
    const solver_options<firing_policy> opts = firing_at(4);
    step_budget_solver solver{multistart_policy<lbfgsb_policy<>>{}, problem, problem.initial_point(), opts};
    const auto result = solver.solve();
    CHECK(result.status == solver_status::converged);
    CHECK(result.iterations == 30);
    CHECK(calls_of(solver.convergence()) == 0);
}

// reset(x0) keeps the policy's curvature pairs, so its solve is shorter than a fresh one; reset_clear(x0) is fresh.
TEST_CASE("the stall history starts over on reset and reset_clear as a fresh solver's does", "[convergence][stateless]")
{
    const rosenbrock<double, 2> problem{};
    const auto fresh = stall_tracking(problem).solve();
    CHECK(fresh.status == solver_status::converged);
    CHECK(fresh.iterations == 20);
    for(const bool clear : {false, true})
    {
        auto used = stall_tracking(problem);
        for(std::uint32_t k = 0; k < 4; ++k)
            (void)used.step();
        if(clear)
            used.reset_clear(problem.initial_point());
        else
            used.reset(problem.initial_point());
        const auto again = used.solve();
        CHECK(again.status == solver_status::converged);
        CHECK(again.iterations == (clear ? 20u : 14u));
        CHECK(std::get<stall_tolerance_criterion<>>(used.convergence().criteria).window_in_force(used.convergence().criteria_run_.hints()) == 3);
    }
}

TEST_CASE("library convergence criteria are aggregates that carry no run state", "[convergence][stateless]")
{
    static_assert(configuration_only<gradient_tolerance_criterion<>, objective_tolerance_criterion<>, step_tolerance_criterion<>,
                                     objective_tolerance_rel_criterion<>, step_tolerance_rel_criterion<>, stall_tolerance_criterion<>>);
    const gradient_tolerance_criterion<> gradient{.threshold = 1e-4};
    const objective_tolerance_criterion<> objective{.threshold = 1e-9, .stationarity_threshold = 1e-6};
    const stall_tolerance_criterion<> stall{.threshold = 1e-9, .window = 7};
    CHECK(gradient.threshold == 1e-4);
    CHECK(objective.threshold == 1e-9);
    CHECK(objective.stationarity_threshold == 1e-6);
    CHECK(stall.threshold == 1e-9);
    CHECK(stall.window == 7);

    const stall_policy used{{stall_tolerance_criterion<>{.threshold = 1e-10, .window = 5}}};
    const step_result<double> move{.objective_value = 1.0, .constraint_violation = 0.0};
    const step_result<double> null_step{.objective_value = 1.0, .is_null_step = true, .constraint_violation = 0.0};
    CHECK_FALSE(used.check(move, 1).has_value());
    for(std::uint32_t i = 2; i <= 4; ++i)
        CHECK_FALSE(used.check(null_step, i).has_value());
    const stall_policy copied{{std::get<stall_tolerance_criterion<>>(used.criteria)}};
    const stall_policy built{{stall_tolerance_criterion<>{.threshold = 1e-10, .window = 5}}};
    for(std::uint32_t i = 1; i <= 8; ++i)
        CHECK(copied.check(move, i) == built.check(move, i));
    CHECK(copied.last_check_results()[0] == solver_status::stalled);
}

TEST_CASE("the best-seen feasible objective a stall window tracks never increases", "[convergence][stateless]")
{
    const stall_policy policy{{stall_tolerance_criterion<>{.threshold = 1e-10, .window = 3, .track_best_seen_feasible = true}}};
    const auto feasible_at = [](double objective) { return step_result<double>{.objective_value = objective, .constraint_violation = 0.0}; };
    CHECK_FALSE(policy.check(feasible_at(5.0), 1).has_value());
    CHECK_FALSE(policy.check(feasible_at(4.0), 2).has_value());
    CHECK_FALSE(policy.check(feasible_at(6.0), 3).has_value());
    CHECK(policy.check(feasible_at(7.0), 4) == solver_status::stalled);
}
