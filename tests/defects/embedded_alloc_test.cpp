// The counting eigen_assert must be defined before the first Eigen include.
#include "argmin/detail/diagnostics/alloc_counter.h"

#include "embedded_problems.h"

#include "argmin/solver/options.h"
#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstddef>

using namespace argmin;

namespace
{

namespace sensor = argmin::detail::bench;

template <typename Body>
std::size_t eigen_mallocs_in(Body&& body)
{
    sensor::reset_alloc_count();
    sensor::arm_alloc_trace();
    body();
    sensor::disarm_alloc_trace();
    return sensor::read_eigen_malloc_count();
}

}

TEST_CASE("constructing a fixed-dimension solver from a fixed start allocates no more than the policy's init", "[embedded]")
{
    const defects::coupled_quadratic<4, 0, 0> problem;
    const Eigen::Vector<double, 4> x0 = problem.initial_point();
    const solver_options<> opts;
    const std::size_t init = eigen_mallocs_in([&] { static_cast<void>(lbfgsb_policy<double, 4>{}.init(problem, x0, opts)); });
    const std::size_t construct = eigen_mallocs_in([&] { step_budget_solver solver{lbfgsb_policy<double, 4>{}, problem, x0, opts}; });
    CHECK(construct == init);
}
