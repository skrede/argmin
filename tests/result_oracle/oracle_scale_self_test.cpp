#include "oracle_problems.h"

#include "oracle_tolerances.h"

#include "oracle/result_oracle.h"

#include "argmin/solver/options.h"
#include "argmin/solver/sqp_mode.h"
#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/tr_sqp_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/test_functions/rosenbrock.h"
#include "argmin/test_functions/hock_schittkowski.h"

#include "argmin/types.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <limits>
#include <string>

using namespace argmin;
using namespace argmin::oracle::fixtures;

namespace
{

oracle::kkt_legs<double> dual_legs_with(double equality_violation)
{
    oracle::kkt_legs<double> legs;
    legs.stationarity = 5e-4;
    legs.complementarity = 5e-4;
    legs.equality_violation = equality_violation;
    return legs;
}

std::string optimality_at(const oracle::kkt_legs<double>& legs, double scale)
{
    return oracle::claim_failure(oracle::claim::optimality, legs, oracle::tolerances<double>(1e-5, 1e-6, 1e-8, 1e-3, scale));
}

solver_options<> start_gradient_options()
{
    solver_options<> opts;
    opts.stationarity_scaling = stationarity_scaling_mode::initial_gradient;
    return opts;
}

template <typename Policy, typename Problem>
void check_reported_scale_is_judged(const Problem& problem)
{
    const solver_options<> opts = start_gradient_options();
    step_budget_solver solver{Policy{}, problem, problem.initial_point(), opts};
    const auto result = solver.solve(opts);
    const double expected = oracle::start_scale<double>(problem, problem.initial_point());
    const oracle::tolerances<double> tol = oracle::judged_tolerances<Policy>(problem, problem.initial_point(), result, opts);
    const oracle::verdict<double> v = oracle::judge(problem, result, tol);
    CAPTURE(static_cast<int>(result.status), result.stationarity_scale, expected, v.failing, v.legs.stationarity);
    CHECK(expected > 1.0);
    CHECK(result.stationarity_scale == expected);
    CHECK(tol.scale == expected);
    CHECK(v.ok);
}

}

TEST_CASE("the scale loosens the dual-unit legs of a claim and never its feasibility", "[oracle]")
{
    CHECK(optimality_at(dual_legs_with(5e-7), 100.0).empty());
    CHECK(optimality_at(dual_legs_with(5e-5), 100.0) == "equality_violation");
    CHECK(optimality_at(dual_legs_with(5e-7), 1.0) == "stationarity");
}

TEST_CASE("the oracle's start scale is the start gradient's largest magnitude, floored at 1 and capped", "[oracle]")
{
    const rosenbrock<double, 2> problem;
    CHECK_THAT(oracle::start_scale<double>(problem, problem.initial_point()), Catch::Matchers::WithinRel(14.96, 1e-12));
    CHECK(oracle::start_scale<double>(linear_free{-50.0}, vec1(0.0)) == 50.0);
    CHECK(oracle::start_scale<double>(linear_free{0.5}, vec1(0.0)) == 1.0);
    CHECK(oracle::start_scale<double>(linear_free{1e11}, vec1(0.0)) == 1000.0);
}

TEST_CASE("a non-finite start gradient gives the oracle a start scale of 1", "[oracle]")
{
    CHECK(oracle::start_scale<double>(linear_free{std::numeric_limits<double>::quiet_NaN()}, vec1(0.0)) == 1.0);
    CHECK(oracle::start_scale<double>(linear_free{std::numeric_limits<double>::infinity()}, vec1(0.0)) == 1.0);
}

TEST_CASE("a reported scale other than the oracle's own recomputation is refused", "[oracle]")
{
    const linear_free problem{-50.0};
    solve_result<double, 1> result = planted(solver_status::converged, vec1(0.0));
    result.stationarity_scale = 40.0;
    const oracle::tolerances<double> tol = oracle::judged_tolerances<lbfgsb_policy<double, 1>>(problem, vec1(0.0), result, start_gradient_options());
    CHECK(oracle::judge(problem, result, tol).failing == "scale");
}

TEST_CASE("an absolute solve is judged unscaled and a reported scale under it is refused", "[oracle]")
{
    const rosenbrock<double, 2> problem;
    const solver_options<> opts;
    step_budget_solver solver{lbfgsb_policy<double, 2>{}, problem, problem.initial_point(), opts};
    solve_result<double, 2> result = solver.solve(opts);
    CHECK(result.stationarity_scale == 1.0);
    CHECK(oracle::judged_tolerances<lbfgsb_policy<double, 2>>(problem, problem.initial_point(), result, opts).scale == 1.0);
    result.stationarity_scale = oracle::start_scale<double>(problem, problem.initial_point());
    const oracle::tolerances<double> tol = oracle::judged_tolerances<lbfgsb_policy<double, 2>>(problem, problem.initial_point(), result, opts);
    CHECK(oracle::judge(problem, result, tol).failing == "scale");
}

TEST_CASE("single-start start-gradient solves report the oracle's start scale and the oracle accepts their claims", "[oracle]")
{
    SECTION("lbfgsb on rosenbrock") { check_reported_scale_is_judged<lbfgsb_policy<double, 2>>(rosenbrock<double, 2>{}); }
    SECTION("nw_sqp on hs071") { check_reported_scale_is_judged<nw_sqp_policy<double, 4>>(hs071<>{}); }
    SECTION("tr_sqp on hs071") { check_reported_scale_is_judged<tr_sqp_policy<double, 4, sqp_mode::accurate>>(hs071<>{}); }
    SECTION("nw_sqp on hs028") { check_reported_scale_is_judged<nw_sqp_policy<double, 3>>(hs028<>{}); }
    SECTION("tr_sqp on hs028") { check_reported_scale_is_judged<tr_sqp_policy<double, 3, sqp_mode::accurate>>(hs028<>{}); }
}
