#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_slsqp_policy.h"

#include "argmin/result/step_result.h"

#include "argmin/schedule/fallback_schedule.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cstdint>

using namespace argmin;
using Catch::Matchers::WithinAbs;

namespace
{

// sign * x0 + x1^2 on x0^2 = 1/4 and x0 = 1/2. The first row's gradient vanishes at the origin, so the least-squares
// QP relaxes both rows fully and returns a zero step there, and restoration moves to (1/2, 0).
struct flat_and_line_rows
{
    static constexpr std::int32_t problem_dimension = 2;
    double sign;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 2; }
    std::int32_t num_inequality() const { return 0; }
    double value(const Eigen::Vector2d& x) const { return sign * x[0] + x[1] * x[1]; }
    void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const { g = Eigen::Vector2d(sign, 2.0 * x[1]); }
    void constraints(const Eigen::Vector2d& x, Eigen::VectorXd& c) const { c = Eigen::Vector2d(x[0] * x[0] - 0.25, x[0] - 0.5); }
    void constraint_jacobian(const Eigen::Vector2d& x, Eigen::MatrixXd& J) const { J = (Eigen::Matrix2d() << 2.0 * x[0], 0.0, 1.0, 0.0).finished(); }
};

step_result<double> first_step(const flat_and_line_rows& problem)
{
    solver_options<default_convergence<double>> opts;
    step_budget_solver<filter_slsqp_policy<double, 2>, 2, flat_and_line_rows> solver{filter_slsqp_policy<double, 2>{}, problem, Eigen::Vector2d::Zero(), opts};
    return solver.step();
}

}

TEST_CASE("filter_slsqp reports the objective change of a restoration taken on a zero QP step", "[sqp][restoration]")
{
    const step_result<double> descent = first_step(flat_and_line_rows{-1.0});
    CHECK_THAT(descent.step_size, WithinAbs(0.5, 1e-12));
    CHECK_THAT(descent.objective_value, WithinAbs(-0.5, 1e-12));
    CHECK_THAT(descent.objective_change, WithinAbs(-0.5, 1e-12));
    CHECK(descent.improved);

    const step_result<double> ascent = first_step(flat_and_line_rows{1.0});
    CHECK_THAT(ascent.step_size, WithinAbs(0.5, 1e-12));
    CHECK_THAT(ascent.objective_change, WithinAbs(0.5, 1e-12));
    CHECK_THAT(ascent.constraint_violation, WithinAbs(0.0, 1e-12));
    CHECK(ascent.improved);
}

TEST_CASE("fallback_schedule keeps the solver whose zero-step restoration lowered the objective", "[sqp][restoration][solver_group]")
{
    fallback_schedule schedule;
    schedule.stall_threshold = 1;
    schedule.set_num_solvers(2);
    schedule.notify(first_step(flat_and_line_rows{-1.0}));
    CHECK(schedule.select(0) == 0);
}
