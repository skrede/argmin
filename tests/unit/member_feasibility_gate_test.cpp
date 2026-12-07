#include "scripted_claim_policy.h"

#include "argmin/solver/options.h"
#include "argmin/solver/multistart_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <optional>

using namespace argmin;
using namespace argmin::test;

namespace
{

// Stays at its start at a fixed violation with a zero first-order residual.
struct holding_member
{
    using scalar_type = double;

    template <int>
    using rebind = holding_member;

    struct options_type
    {
    };

    struct state_type
    {
        Eigen::VectorXd x;
        double objective_value;
    };

    options_type options;
    double violation;

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorXd& x0, const solver_options<Convergence>&)
    {
        return {x0, problem.value(x0)};
    }

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorXd& x0, const solver_options<Convergence>& opts, const options_type&)
    {
        return init(problem, x0, opts);
    }

    step_result<double> step(state_type& s)
    {
        return {.objective_value = s.objective_value, .gradient_norm = 0.0, .step_size = 1.0, .constraint_violation = violation, .kkt_residual = 0.0};
    }

    solver_status reset(state_type& s, const Eigen::VectorXd& x0)
    {
        s.x = x0;
        return solver_status::running;
    }

    solver_status reset_clear(state_type& s, const Eigen::VectorXd& x0) { return reset(s, x0); }
};

solver_status solve_status(std::optional<double> constraint_tolerance)
{
    multistart_policy<holding_member> policy{};
    policy.inner_policy_.violation = 1e-4;
    policy.options.max_restarts = 1;
    policy.options.stall_budget_per_restart = 5u;
    const line<double> problem{};
    solver_options<> opts;
    opts.max_iterations = 50;
    opts.constraint_tolerance = constraint_tolerance;
    step_budget_solver<multistart_policy<holding_member>, dynamic_dimension, line<double>> solver{policy, problem, Eigen::VectorXd::Constant(1, 3.0), opts};
    return solver.solve().status;
}

}

TEST_CASE("a decorator member's criteria gate at the tolerance the decorator is built with", "[multistart][feasibility]")
{
    CHECK(solve_status(1e-3) == solver_status::converged);
    CHECK(solve_status(std::nullopt) != solver_status::converged);
}
