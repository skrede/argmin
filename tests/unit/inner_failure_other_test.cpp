#include "argmin/solver/options.h"
#include "argmin/solver/cobyla_policy.h"
#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"

#include "argmin/test_functions/rosenbrock.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>

using namespace argmin;

namespace
{

// At a scale of 1e-200 the products in COBYLA's linear program underflow, and it fails from a radius of about 1e-6
// down to the final one.
struct scaled_two_row
{
    static constexpr std::int32_t problem_dimension = dynamic_dimension;

    std::int32_t dimension() const { return 2; }

    std::int32_t num_equality() const { return 0; }

    std::int32_t num_inequality() const { return 2; }

    double value(const Eigen::VectorXd& x) const { return scale * ((x[0] - 2.0) * (x[0] - 2.0) + (x[1] - 1.0) * (x[1] - 1.0)); }

    void constraints(const Eigen::VectorXd& x, Eigen::VectorXd& c) const
    {
        c.resize(2);
        c[0] = scale * (1.0 - x[0] - x[1]);
        c[1] = scale * (x[0] - x[1] * x[1]);
    }

    Eigen::VectorXd lower_bounds() const { return Eigen::VectorXd::Constant(2, -10.0); }

    Eigen::VectorXd upper_bounds() const { return Eigen::VectorXd::Constant(2, 10.0); }

    double scale;
};

struct cobyla_end
{
    solver_status status;
    double radius;
};

cobyla_end cobyla_on(double scale)
{
    solver_options<> options;
    options.max_iterations = 500;
    const scaled_two_row problem{scale};
    step_budget_solver solver{cobyla_policy<>{}, problem, Eigen::Vector2d(0.3, 0.2), options};
    const solver_status status = solver.solve().status;
    return {status, solver.state().engine->rho()};
}

solver_status lbfgsb_status(std::uint16_t line_search_budget)
{
    lbfgsb_policy<double, 2>::options_type policy_options;
    policy_options.line_search.max_iterations = line_search_budget;
    const rosenbrock<double, 2> problem;
    const solver_options<> options;
    step_budget_solver solver{lbfgsb_policy<double, 2>{}, problem, problem.initial_point(), options, policy_options};
    return solver.solve(options).status;
}

}

TEST_CASE("cobyla shrinks its radius past a failed linear program and ends inner_solve_failed at the final radius", "[derivative-free][inner-failure]")
{
    for(const double scale : {1e-200, 1e-300})
    {
        const cobyla_end end = cobyla_on(scale);
        CHECK(end.status == solver_status::inner_solve_failed);
        CHECK(end.radius == cobyla_policy<>::options_type{}.final_trust_radius);
    }
    // At scale 1 the radius reaches its floor at the constrained optimum, where the objective gradient COBYLA's proxy
    // reads is not small, so the stop is no claim.
    CHECK(cobyla_on(1.0).status == solver_status::objective_stalled);
}

TEST_CASE("lbfgsb reports line_search_failed, not a claim, when its line search runs out of budget", "[inner-failure]")
{
    CHECK(lbfgsb_status(0) == solver_status::line_search_failed);
    CHECK(lbfgsb_status(1) == solver_status::line_search_failed);
}
