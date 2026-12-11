// The counting eigen_assert must be defined before the first Eigen include.
#include "argmin/detail/diagnostics/alloc_counter.h"
#include "argmin/detail/diagnostics/steady_state_driver.h"

#include "qp_alloc_problems.h"

#include "argmin/solver/options.h"
#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/filter_slsqp_policy.h"
#include "argmin/solver/filter_nw_sqp_policy.h"
#include "argmin/solver/augmented_lagrangian_policy.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>

using namespace argmin;

namespace
{

namespace sensor = argmin::detail::bench;
using defects::mpc_layout;
using defects::pendulum_nmpc;

struct bounded_chain
{
    using vector_type = Eigen::VectorXd;

    static constexpr std::int32_t problem_dimension = Eigen::Dynamic;

    std::int32_t n;

    std::int32_t dimension() const { return n; }

    double value(const vector_type& x) const
    {
        double f = 0.0;
        for(std::int32_t i = 0; i < n; ++i)
            f += (x[i] - 0.1 * i) * (x[i] - 0.1 * i) + 0.2 * x[i] * x[(i + 1) % n];
        return f;
    }

    void gradient(const vector_type& x, vector_type& g) const
    {
        for(std::int32_t i = 0; i < n; ++i)
            g[i] = 2.0 * (x[i] - 0.1 * i) + 0.2 * x[(i + 1) % n] + 0.2 * x[(i + n - 1) % n];
    }

    vector_type lower_bounds() const { return vector_type::Constant(n, -0.5); }

    vector_type upper_bounds() const { return vector_type::Constant(n, 0.5); }

    vector_type initial_point() const { return vector_type::Constant(n, 0.4); }
};

using lbfgsb_dynamic = lbfgsb_policy<double, Eigen::Dynamic>;
using augmented_lagrangian_dynamic = augmented_lagrangian_policy<lbfgsb_dynamic, Eigen::Dynamic>;

solver_options<> nmpc_options()
{
    solver_options<> opts;
    opts.max_iterations = 200;
    opts.set_gradient_threshold(1e-8);
    opts.set_objective_threshold(1e-10);
    opts.set_step_threshold(1e-10);
    return opts;
}

// ctrlpp's pendulum benchmark shape at horizon 20: 62 variables and 42 equality rows. The three armed steps come before
// the solution, so each is a real iteration.
template <typename Policy, typename Problem = pendulum_nmpc>
sensor::steady_state_result pre_convergence(const Problem& problem = pendulum_nmpc{mpc_layout{20}})
{
    return sensor::measure_steady(Policy{}, problem, nmpc_options(), 3);
}

template <typename Policy, typename Problem = pendulum_nmpc>
bool stepping(const Problem& problem = pendulum_nmpc{mpc_layout{20}})
{
    const sensor::steady_state_result r = pre_convergence<Policy>(problem);
    return !r.terminated_early && r.armed_steps == 3;
}

}

TEST_CASE("nw_sqp is still stepping across the measured window on a 62-variable pendulum", "[nmpc-alloc]")
{
    CHECK(stepping<nw_sqp_policy<double, Eigen::Dynamic>>());
}

TEST_CASE("nw_sqp steps on a 62-variable pendulum without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(pre_convergence<nw_sqp_policy<double, Eigen::Dynamic>>().eigen_malloc == 0);
}

TEST_CASE("filter_nw_sqp is still stepping across the measured window on a 62-variable pendulum", "[nmpc-alloc]")
{
    CHECK(stepping<filter_nw_sqp_policy<double, Eigen::Dynamic>>());
}

TEST_CASE("filter_nw_sqp steps on a 62-variable pendulum without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(pre_convergence<filter_nw_sqp_policy<double, Eigen::Dynamic>>().eigen_malloc == 0);
}

TEST_CASE("kraft_slsqp is still stepping across the measured window on a 62-variable pendulum", "[nmpc-alloc]")
{
    CHECK(stepping<kraft_slsqp_policy<double, Eigen::Dynamic>>());
}

TEST_CASE("kraft_slsqp steps on a 62-variable pendulum without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(pre_convergence<kraft_slsqp_policy<double, Eigen::Dynamic>>().eigen_malloc == 0);
}

TEST_CASE("filter_slsqp is still stepping across the measured window on a 62-variable pendulum", "[nmpc-alloc]")
{
    CHECK(stepping<filter_slsqp_policy<double, Eigen::Dynamic>>());
}

TEST_CASE("filter_slsqp steps on a 62-variable pendulum without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(pre_convergence<filter_slsqp_policy<double, Eigen::Dynamic>>().eigen_malloc == 0);
}

TEST_CASE("the augmented Lagrangian over lbfgsb is still stepping across the measured window on a 62-variable pendulum", "[nmpc-alloc]")
{
    CHECK(stepping<augmented_lagrangian_dynamic>());
}

TEST_CASE("the augmented Lagrangian over lbfgsb steps on a 62-variable pendulum without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(pre_convergence<augmented_lagrangian_dynamic>().eigen_malloc == 0);
}

TEST_CASE("lbfgsb is still stepping across the measured window on a 62-variable box-constrained quadratic", "[nmpc-alloc]")
{
    CHECK(stepping<lbfgsb_dynamic>(bounded_chain{62}));
}

TEST_CASE("lbfgsb steps on a 62-variable box-constrained quadratic without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(pre_convergence<lbfgsb_dynamic>(bounded_chain{62}).eigen_malloc == 0);
}
