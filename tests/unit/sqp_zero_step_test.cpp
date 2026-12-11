#include "argmin/solver/options.h"
#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_nw_sqp_policy.h"

#include "argmin/result/status.h"
#include "argmin/result/solve_result.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <initializer_list>

using namespace argmin;

namespace
{

constexpr int dim = hs043<>::problem_dimension;

// Thresholds below round-off keep every first-order stop from firing, so only the policy can end a run whose QP
// step is zero. Which start this close to the optimum yields a zero step is decided by rounding, so every coordinate
// is perturbed in turn.
template <typename Policy>
solve_result<double, dim> solve_near_hs043_optimum(std::int32_t coordinate, double offset)
{
    const hs043<> problem;
    solver_options opts;
    opts.max_iterations = 10000;
    opts.set_gradient_threshold(1e-15);
    opts.set_step_threshold(1e-15);
    opts.set_objective_threshold(1e-15);
    opts.set_stall_threshold(1e-12);
    Eigen::Vector<double, dim> x0(0.0, 1.0, 2.0, -1.0);
    x0[coordinate] += offset;
    step_budget_solver solver{Policy{}, problem, x0, opts};
    return solver.solve(opts);
}

template <typename Policy>
void check_zero_step_ends_run()
{
    for(std::int32_t coordinate = 0; coordinate < dim; ++coordinate)
    {
        for(const double offset : {1e-14, -1e-14})
        {
            CAPTURE(coordinate, offset);
            const solve_result<double, dim> result = solve_near_hs043_optimum<Policy>(coordinate, offset);
            CHECK(result.status != solver_status::running);
            CHECK(result.status != solver_status::max_iterations);
            CHECK(result.iterations < 100);
        }
    }
}

}

TEST_CASE("kraft_slsqp ends a run whose QP step stays zero", "[sqp][zero-step]")
{
    check_zero_step_ends_run<kraft_slsqp_policy<double, dim>>();
}

TEST_CASE("nw_sqp ends a run whose QP step stays zero", "[sqp][zero-step]")
{
    check_zero_step_ends_run<nw_sqp_policy<double, dim>>();
}

TEST_CASE("filter_nw_sqp ends a run whose QP step stays zero", "[sqp][zero-step]")
{
    check_zero_step_ends_run<filter_nw_sqp_policy<double, dim>>();
}
