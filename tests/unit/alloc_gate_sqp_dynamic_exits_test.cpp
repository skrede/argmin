#include "alloc_gate_support.h"

#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_slsqp_policy.h"
#include "argmin/solver/filter_nw_sqp_policy.h"

#include "argmin/result/step_result.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <cstddef>
#include <cstdint>

namespace
{

using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::sqp_gate_opts;
using argmin::alloc_gate::window_counts;

constexpr std::size_t armed_ticks = 3;
constexpr std::int32_t variables = 62;

// min 0.5 ||x||^2 s.t. x_i = 0 for the first half: at the origin the QP direction is exactly zero.
struct regulated
{
    static constexpr std::int32_t problem_dimension = argmin::dynamic_dimension;

    std::int32_t dimension() const { return variables; }

    std::int32_t num_equality() const { return variables / 2; }

    std::int32_t num_inequality() const { return 0; }

    double value(const Eigen::VectorXd& x) const { return 0.5 * x.squaredNorm(); }

    void gradient(const Eigen::VectorXd& x, Eigen::VectorXd& g) const { g = x; }

    void constraints(const Eigen::VectorXd& x, Eigen::VectorXd& c) const { c = x.head(num_equality()); }

    void constraint_jacobian(const Eigen::VectorXd&, Eigen::MatrixXd& J) const { J.setIdentity(); }

    Eigen::VectorXd initial_point() const { return Eigen::VectorXd::Zero(variables); }
};

// min 0.5 ||x||^2 s.t. x_0^2 = 4 and x_i = 0 for the rest of the first half, with an objective that is undefined off the
// first row, apart from the start. The line search rejects every trial point, so the step has to come from the
// restoration.
struct undefined_off_the_row
{
    static constexpr std::int32_t problem_dimension = argmin::dynamic_dimension;
    static constexpr double start = 1.9;

    std::int32_t dimension() const { return variables; }

    std::int32_t num_equality() const { return variables / 2; }

    std::int32_t num_inequality() const { return 0; }

    double value(const Eigen::VectorXd& x) const
    {
        const bool defined = x[0] == start || std::abs(x[0] * x[0] - 4.0) < 1e-9;
        return defined ? 0.5 * x.squaredNorm() : std::numeric_limits<double>::quiet_NaN();
    }

    void gradient(const Eigen::VectorXd& x, Eigen::VectorXd& g) const { g = x; }

    void constraints(const Eigen::VectorXd& x, Eigen::VectorXd& c) const
    {
        c = x.head(num_equality());
        c[0] = x[0] * x[0] - 4.0;
    }

    void constraint_jacobian(const Eigen::VectorXd& x, Eigen::MatrixXd& J) const
    {
        J.setIdentity();
        J(0, 0) = 2.0 * x[0];
    }

    Eigen::VectorXd initial_point() const { return start * Eigen::VectorXd::Unit(variables, 0); }
};

// Each tick re-arms with reset, as a real-time loop does, and takes one armed step; the first tick warms up unarmed.
template <typename Policy, typename Problem, typename Check>
void check_ticks_zero(const Problem& problem, Check check)
{
    const Eigen::VectorXd x0 = problem.initial_point();
    argmin::step_budget_solver<Policy, Eigen::Dynamic, Problem> solver{Policy{}, problem, x0, sqp_gate_opts()};
    solver.step();
    for(std::size_t tick = 0; tick < armed_ticks; ++tick)
    {
        solver.reset(x0);
        argmin::step_result<double> r;
        const window_counts counts = run_armed([&] { r = solver.step(); });
        CHECK(counts.eigen == 0);
        CHECK(counts.c == 0);
        check(r, solver.state().x);
    }
}

template <typename Policy>
void check_null_step_zero()
{
    check_ticks_zero<Policy>(regulated{}, [](const argmin::step_result<double>& r, const Eigen::VectorXd& x) {
        CHECK(r.is_null_step);
        CHECK(r.gradient_norm == 0.0);
        CHECK(r.kkt_residual == 0.0);
        CHECK(x.isZero(0.0));
    });
}

template <typename Policy>
void check_restoration_step_zero()
{
    check_ticks_zero<Policy>(undefined_off_the_row{}, [](const argmin::step_result<double>& r, const Eigen::VectorXd& x) {
        CHECK_FALSE(r.is_null_step);
        CHECK(r.diagnostics.nan_eval_count > 0);
        CHECK(r.constraint_violation < 1e-12);
        CHECK(std::abs(x[0] - 2.0) < 1e-12);
    });
}

using nw_sqp = argmin::nw_sqp_policy<double, Eigen::Dynamic>;
using filter_nw_sqp = argmin::filter_nw_sqp_policy<double, Eigen::Dynamic>;
using kraft_slsqp = argmin::kraft_slsqp_policy<double, Eigen::Dynamic>;
using filter_slsqp = argmin::filter_slsqp_policy<double, Eigen::Dynamic>;

}

TEST_CASE("nw_sqp takes a null step at 62 dynamic variables without heap allocation", "[alloc-gate]")
{
    check_null_step_zero<nw_sqp>();
}

TEST_CASE("filter_nw_sqp takes a null step at 62 dynamic variables without heap allocation", "[alloc-gate]")
{
    check_null_step_zero<filter_nw_sqp>();
}

TEST_CASE("kraft_slsqp takes a null step at 62 dynamic variables without heap allocation", "[alloc-gate]")
{
    check_null_step_zero<kraft_slsqp>();
}

TEST_CASE("filter_slsqp takes a null step at 62 dynamic variables without heap allocation", "[alloc-gate]")
{
    check_null_step_zero<filter_slsqp>();
}

TEST_CASE("filter_nw_sqp restores feasibility at 62 dynamic variables without heap allocation", "[alloc-gate]")
{
    check_restoration_step_zero<filter_nw_sqp>();
}

TEST_CASE("filter_slsqp restores feasibility at 62 dynamic variables without heap allocation", "[alloc-gate]")
{
    check_restoration_step_zero<filter_slsqp>();
}
