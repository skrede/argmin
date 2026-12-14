#include "acceptable_level_problems.h"

#include "oracle/result_oracle.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_nw_sqp_policy.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <algorithm>

using namespace argmin;
using namespace argmin::acceptable_level;

namespace
{

// Float trajectories over 300 iterations differ across toolchains, so the case pins only that no claim is made more
// than the float SQP stall probes' far threshold, 1e-2 * max(1, |f*|), above the optimum.
template <typename Policy, typename Problem>
void check_no_far_claim(const Problem& problem, const Eigen::Vector<float, Problem::problem_dimension>& x0, float f_star)
{
    solver_options<default_convergence<float>> opts;
    opts.max_iterations = 300;
    step_budget_solver solver{Policy{}, problem, x0, opts};
    const auto result = solver.solve(opts);
    CAPTURE(static_cast<int>(result.status), result.iterations, result.objective_value);
    const bool far = result.objective_value > f_star + 1e-2f * std::max(1.0f, std::abs(f_star));
    CHECK_FALSE((oracle::claim_of(result.status) != oracle::claim::none && far));
}

}

TEST_CASE("nw_sqp in float claims no point far above the optimum of a badly scaled problem", "[sqp][acceptable-level]")
{
    check_no_far_claim<nw_sqp_policy<float, 2>>(badvar{}, Eigen::Vector2f(5.0003f, -5.2f), 2.0f);
}

// Under the start-gradient scale the float gradient threshold, 6e-3, is multiplied by up to 1000, so a float solve can
// claim converged after a few iterations far above the optimum.
TEST_CASE("nw_sqp in float claims no point far above the optimum of the Rosenbrock function on a disk", "[known-defect][!shouldfail]")
{
    check_no_far_claim<nw_sqp_policy<float, 2>>(rosen_disk{}, Eigen::Vector2f(10.3f, 9.8f), 0.0086157f);
}

TEST_CASE("filter_nw_sqp in float claims no point far above the optimum of hs050", "[known-defect][!shouldfail]")
{
    const Eigen::Vector<float, 5> x0(35.5f, -31.3f, 11.2f, 4.9f, -4.0f);
    check_no_far_claim<filter_nw_sqp_policy<float, 5>>(hs050<float>{}, x0, 0.0f);
}

TEST_CASE("nw_sqp in float claims no point far above the optimum of two nearly dependent equality rows", "[known-defect][!shouldfail]")
{
    check_no_far_claim<nw_sqp_policy<float, 2>>(neardep_eq{1e-5f}, Eigen::Vector2f(5.3f, -5.2f), 9.125f);
}
