#include "scripted_claim_policy.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/criteria_bindings.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/detail/status_claim.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/options/convergence_defaults.h"

#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <cstdint>
#include <optional>

using namespace argmin;

namespace
{

constexpr double bound = 1e-3;
constexpr double floor_tolerance = convergence_defaults<double>::feasibility_tolerance;

step_result<double> stationary_at(double violation, bool null_step)
{
    return {.objective_value = 1.0, .gradient_norm = 0.0, .step_size = 0.0, .objective_change = 0.0, .is_null_step = null_step, .constraint_violation = violation, .kkt_residual = 0.0};
}

template <typename Criterion>
std::optional<solver_status> checked_at(const Criterion& criterion, double violation, bool null_step)
{
    return criterion.check(stationary_at(violation, null_step), 2, {.feasibility_bound = bound});
}

// A mixed-precision criterion: it judges a float step in double.
struct double_precision_gate
{
    using scalar_type = double;

    std::optional<solver_status> check(const step_result<float>& r, std::uint32_t /*iteration*/, const criteria_bindings<double>& bindings = {}) const
    {
        if(static_cast<double>(r.constraint_violation) <= bindings.feasibility_bound)
            return solver_status::converged;
        return std::nullopt;
    }
};

template <typename Criterion>
void check_gate(const Criterion& criterion, bool null_step, solver_status claim)
{
    CHECK(checked_at(criterion, 2 * bound, null_step) == std::nullopt);
    CHECK(checked_at(criterion, std::numeric_limits<double>::quiet_NaN(), null_step) == std::nullopt);
    CHECK(checked_at(criterion, bound / 2, null_step) == claim);
}

}

TEST_CASE("the gradient criterion gates its claim on the bound feasibility tolerance", "[convergence][feasibility]")
{
    check_gate(gradient_tolerance_criterion<>{}, true, solver_status::converged);
}

TEST_CASE("the objective criterion gates its claim on the bound feasibility tolerance", "[convergence][feasibility]")
{
    check_gate(objective_tolerance_criterion<>{}, true, solver_status::ftol_reached);
}

TEST_CASE("the relative objective criterion gates its claim on the bound feasibility tolerance", "[convergence][feasibility]")
{
    check_gate(objective_tolerance_rel_criterion<>{.threshold = 1e-6}, true, solver_status::ftol_reached);
}

TEST_CASE("the step criterion gates its claim on the bound feasibility tolerance", "[convergence][feasibility]")
{
    check_gate(step_tolerance_criterion<>{}, false, solver_status::stalled);
}

TEST_CASE("the relative step criterion gates its claim on the bound feasibility tolerance", "[convergence][feasibility]")
{
    check_gate(step_tolerance_rel_criterion<>{.threshold = 1e-8}, false, solver_status::xtol_reached);
}

TEST_CASE("a criterion checked without a binding gates at the library feasibility floor", "[convergence][feasibility]")
{
    CHECK(gradient_tolerance_criterion<>{}.check(stationary_at(2 * floor_tolerance, true), 2) == std::nullopt);
    CHECK(gradient_tolerance_criterion<>{}.check(stationary_at(floor_tolerance / 2, true), 2) == solver_status::converged);
}

// The looser tolerance is the direction that discriminates: the claim gate already refuses a claim above a tighter one.
TEST_CASE("the criteria gate at the tolerance in force of the stored and of the caller's options", "[convergence][feasibility]")
{
    const test::scripted_step<double> between{bound / 2, test::passing_kkt<double>, std::nullopt};
    solver_options<> loose;
    loose.constraint_tolerance = bound;
    CHECK(test::make_solver<double>({between, between}, loose).solve().status == solver_status::converged);
    CHECK(test::make_solver<double>({between, between}).solve().status != solver_status::converged);
    loose.max_iterations = 3;
    CHECK(test::make_solver<double>({between, between}).solve(loose).status == solver_status::converged);
    CHECK(test::make_solver<double>({between, between}).step_n(3, loose).status == solver_status::converged);
    solver_options<> floor_only;
    floor_only.max_iterations = 3;
    CHECK(test::make_solver<double>({between, between}).solve(floor_only).status != solver_status::converged);
}

TEST_CASE("a criterion used as the whole convergence gates at the tolerance in force", "[convergence][feasibility]")
{
    const gradient_tolerance_criterion<> criterion{};
    const double acceptable = convergence_defaults<double>::acceptable_stationarity;
    CHECK(detail::resolve_step_status(stationary_at(bound / 2, true), criterion, 2, bound, acceptable) == solver_status::converged);
    CHECK(detail::resolve_step_status(stationary_at(floor_tolerance / 2, true), criterion, 2, floor_tolerance / 10, acceptable) == solver_status::running);
}

TEST_CASE("a caller checks a criterion at its own feasibility tolerance", "[convergence][feasibility]")
{
    const gradient_tolerance_criterion<> crit{};
    const step_result<double> r = stationary_at(bound / 2, true);
    const std::uint32_t it = 2;
    CHECK(crit.check(r, it, {.feasibility_bound = 1e-3}) == solver_status::converged);
    CHECK(crit.check(r, it, {.feasibility_bound = 1e-4}) == std::nullopt);
}

TEST_CASE("a criterion of another scalar type than the solve's is bound at the tolerance in force", "[convergence][feasibility]")
{
    const step_result<float> between{.gradient_norm = 0.0f, .constraint_violation = 5e-4f, .kkt_residual = 0.0f};
    const float acceptable = convergence_defaults<float>::acceptable_stationarity;
    CHECK(detail::resolve_step_status(between, double_precision_gate{}, 2, 1e-3f, acceptable) == solver_status::converged);
    CHECK(detail::resolve_step_status(between, double_precision_gate{}, 2, 1e-4f, acceptable) == solver_status::running);
}

TEST_CASE("a small step the feasibility gate blocks counts toward the refused small-step cap", "[convergence][feasibility]")
{
    using test::scripted_step;
    const scripted_step<double> infeasible_small{2 * floor_tolerance, 0.5, std::nullopt, 0.0};
    solver_options<> opts;
    opts.set_stall_window(3);
    auto solver = test::make_solver<double>({infeasible_small, infeasible_small}, opts);
    opts.max_iterations = 10;
    const auto result = solver.solve(opts);
    CHECK(result.status == solver_status::objective_stalled);
    CHECK(result.iterations == 4);
}
