#include "oracle_tolerances.h"

#include "cases/case_options.h"

#include "oracle/result_oracle.h"

#include "argmin/solver/options.h"
#include "argmin/solver/mma_policy.h"
#include "argmin/solver/gcmma_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/ccsa_quadratic_policy.h"
#include "argmin/solver/augmented_lagrangian_policy.h"

#include "argmin/solver/alternative/gcmma/raa_augmented_policy.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <cstdint>

using namespace argmin;

namespace
{

constexpr std::int32_t n = hs076<>::problem_dimension;

template <typename Policy>
oracle::verdict<double> judge_hs076()
{
    const solver_options<> opts = cases::moving_asymptote_options();
    const hs076<> problem{};
    step_budget_solver solver{Policy{}, problem, problem.initial_point(), opts};
    const auto result = solver.solve(opts);
    return oracle::judge(problem, result, oracle::judged_tolerances<Policy>(problem, problem.initial_point(), result, opts));
}

using mma = mma_policy<double, n>;
using ccsa_quadratic = ccsa_quadratic_policy<double, n>;
using gcmma = gcmma_policy<double, n>;
using raa_augmented = alternative::gcmma::raa_augmented_policy<double, n>;
using augmented_lagrangian_mma = augmented_lagrangian_policy<mma, n>;

}

// The hs076 optimum has x2 on its lower bound with a multiplier of about 1.73, which only a residual that projects the
// gradient onto the box reads as stationary.
TEMPLATE_TEST_CASE("a moving-asymptote solver claims the hs076 optimum with a bound active", "[moving_asymptote][box]", mma, ccsa_quadratic, gcmma, raa_augmented)
{
    const oracle::verdict<double> v = judge_hs076<TestType>();
    CAPTURE(v.legs.stationarity);
    CHECK(v.claimed == oracle::claim::optimality);
    CHECK(v.ok);
}

TEST_CASE("the equality-lifting augmented Lagrangian claims the hs076 optimum with a bound active", "[augmented_lagrangian][box]")
{
    const oracle::verdict<double> v = judge_hs076<augmented_lagrangian_mma>();
    CAPTURE(v.legs.stationarity);
    CHECK(v.claimed == oracle::claim::optimality);
    CHECK(v.ok);
}
