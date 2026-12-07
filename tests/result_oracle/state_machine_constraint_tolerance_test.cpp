#include "oracle/state_machine.h"

#include "argmin/solver/options.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <optional>

using namespace argmin;

namespace
{

struct line
{
    static constexpr std::int32_t problem_dimension = dynamic_dimension;

    std::int32_t dimension() const { return 1; }
    double value(const Eigen::VectorXd& x) const { return x(0); }
};

// Stays at a stationary point with a fixed violation, reporting a KKT residual only when it has one to report.
struct holding_policy
{
    using scalar_type = double;

    struct state_type
    {
        Eigen::VectorXd x;
    };

    double violation;
    std::optional<double> kkt_residual;

    template <typename Problem, typename Convergence>
    state_type init(const Problem&, const Eigen::VectorXd& x0, const solver_options<Convergence>&)
    {
        return {x0};
    }

    step_result<double> step(state_type& s)
    {
        return {.objective_value = 1.0, .gradient_norm = 0.0, .step_size = 1.0, .constraint_violation = violation, .x_norm = s.x.norm(), .kkt_residual = kkt_residual};
    }

    solver_status reset(state_type& s, const Eigen::VectorXd& x0)
    {
        s.x = x0;
        return solver_status::running;
    }

    solver_status reset_clear(state_type& s, const Eigen::VectorXd& x0) { return reset(s, x0); }
};

using holding_solver = step_budget_solver<holding_policy, dynamic_dimension, line>;

solver_options<> with_tolerance(std::optional<double> constraint_tolerance)
{
    solver_options<> opts;
    opts.max_iterations = 3;
    opts.constraint_tolerance = constraint_tolerance;
    return opts;
}

holding_solver holding(holding_policy policy, std::optional<double> constraint_tolerance)
{
    static const line problem{};
    return {policy, problem, Eigen::VectorXd::Zero(1), with_tolerance(constraint_tolerance)};
}

constexpr double between_defaults = 1e-7;
constexpr double tight = 1e-8;
constexpr double loose = 1e-3;
constexpr double within_loose = 1e-4;

}

TEST_CASE("a constraint tolerance tighter than the default refuses a claim at a violation between the two", "[oracle][state-machine]")
{
    const holding_policy policy{between_defaults, 0.0};
    CHECK(holding(policy, std::nullopt).solve().status == solver_status::converged);
    CHECK(holding(policy, tight).solve().status == solver_status::max_iterations);
    CHECK(holding(policy, std::nullopt).solve(with_tolerance(tight)).status == solver_status::max_iterations);
    CHECK(holding(policy, tight).solve(with_tolerance(std::nullopt)).status == solver_status::converged);
}

TEST_CASE("a looser constraint tolerance admits a claim judged on a residual without primal legs", "[oracle][state-machine]")
{
    const holding_policy policy{within_loose, std::nullopt};
    CHECK_FALSE(oracle::is_claim(holding(policy, std::nullopt).solve().status));
    CHECK(holding(policy, loose).solve().status == solver_status::converged);
    CHECK(holding(policy, std::nullopt).solve(with_tolerance(loose)).status == solver_status::converged);
}

// The composite KKT residual carries the violation as its primal legs, which the stationarity tests compare with their
// own thresholds, so loosening the feasibility tolerance alone cannot admit the point.
TEST_CASE("a looser constraint tolerance does not loosen the primal legs of the composite residual", "[oracle][state-machine]")
{
    const holding_policy policy{within_loose, within_loose};
    CHECK(holding(policy, loose).solve().status == solver_status::max_iterations);
    CHECK(holding(policy, std::nullopt).solve(with_tolerance(loose)).status == solver_status::max_iterations);
}
