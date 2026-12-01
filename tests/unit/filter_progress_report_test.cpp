#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_slsqp_policy.h"
#include "argmin/solver/filter_trsqp_policy.h"
#include "argmin/solver/filter_nw_sqp_policy.h"

#include "argmin/result/step_result.h"

#include "argmin/schedule/fallback_schedule.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <cstdint>

using namespace argmin;

namespace
{

// x0 + 10 x0^2 + x1^2 on x0 = 1 from the origin. The linearized objective predicts a rise of 1 along the first step,
// so the iteration is h-type, and the curvature makes the actual rise ten times larger, which also raises the l1 merit.
struct steep_rise_to_the_row
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 1; }
    std::int32_t num_inequality() const { return 0; }
    double value(const Eigen::Vector2d& x) const { return x[0] + 10.0 * x[0] * x[0] + x[1] * x[1]; }
    void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const { g = Eigen::Vector2d(1.0 + 20.0 * x[0], 2.0 * x[1]); }
    void constraints(const Eigen::Vector2d& x, Eigen::VectorXd& c) const { c = Eigen::VectorXd::Constant(1, x[0] - 1.0); }
    void constraint_jacobian(const Eigen::Vector2d&, Eigen::MatrixXd& J) const { J = Eigen::MatrixXd{{1.0, 0.0}}; }
};

template <typename Policy>
step_result<double> first_step()
{
    const steep_rise_to_the_row problem;
    solver_options<default_convergence<double>> opts;
    step_budget_solver<Policy, 2, steep_rise_to_the_row> solver{Policy{}, problem, Eigen::Vector2d::Zero(), opts};
    return solver.step();
}

}

TEMPLATE_TEST_CASE("a filter solver reports a step that lowers the violation and raises the objective as progress",
                   "[sqp][filter][solver_group]", (filter_slsqp_policy<double, 2>), (filter_nw_sqp_policy<double, 2>),
                   (filter_trsqp_policy<double, 2>))
{
    const step_result<double> step = first_step<TestType>();
    REQUIRE_FALSE(step.is_null_step);
    CHECK(step.objective_change > 0.0);
    CHECK(step.constraint_violation < 1.0);
    CHECK(step.improved);

    fallback_schedule schedule;
    schedule.stall_threshold = 1;
    schedule.set_num_solvers(2);
    schedule.notify(step);
    CHECK(schedule.select(0) == 0);
}
