#include "inner_failure_problems.h"

#include "argmin/detail/status_claim.h"

#include "argmin/solver/options.h"
#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/tr_sqp_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_slsqp_policy.h"
#include "argmin/solver/filter_trsqp_policy.h"
#include "argmin/solver/filter_nw_sqp_policy.h"

#include "argmin/result/status.h"
#include "argmin/result/solve_result.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>

using namespace argmin;
using namespace argmin::inner_failure;

namespace
{

template <typename Policy, typename Problem>
solve_result<double, Problem::problem_dimension> solve(const Problem& problem, typename Policy::options_type policy_options = {})
{
    constexpr std::int32_t n = Problem::problem_dimension;
    solver_options<> opts;
    opts.max_iterations = 200;
    step_budget_solver<Policy, n, Problem> solver{Policy{}, problem, Eigen::Vector<double, n>::Zero().eval(), opts, policy_options};
    return solver.solve(opts);
}

template <typename Result>
bool failed_at_start(const Result& r)
{
    return r.status == solver_status::inner_solve_failed && r.iterations == 1 && r.x.isZero();
}

template <typename Result>
bool solved_flat_row(const Result& r)
{
    return r.status == solver_status::converged && (r.x - Eigen::Vector2d(1.0, 1.0)).cwiseAbs().maxCoeff() <= 1e-6;
}

template <typename Result>
bool solved_blocking_rows(const Result& r)
{
    return r.status == solver_status::converged && (r.x - Eigen::Vector3d::Ones()).cwiseAbs().maxCoeff() <= 1e-6;
}

template <typename Options>
Options one_qp_iteration()
{
    Options opts;
    opts.qp.max_iterations = 1;
    return opts;
}

template <typename Options>
Options no_restoration_steps()
{
    Options opts;
    opts.max_restoration_steps = 0;
    return opts;
}

}

TEST_CASE("nw_sqp ends a solve whose main QP fails at the identity Hessian", "[sqp][inner-failure]")
{
    CHECK(failed_at_start(solve<nw_sqp_policy<double, 2>>(flat_row{})));
    CHECK(failed_at_start(solve<nw_sqp_policy<double, 2>>(inconsistent_rows{})));
    CHECK(failed_at_start(solve<nw_sqp_policy<double, 2>>(box_conflict{})));
}

TEST_CASE("nw_sqp and filter_nw_sqp end a solve whose main QP stops unverified at the identity Hessian", "[sqp][inner-failure]")
{
    CHECK(failed_at_start(solve<nw_sqp_policy<double, 2>>(sharp_wedge{})));
    CHECK(failed_at_start(solve<filter_nw_sqp_policy<double, 2>>(sharp_wedge{})));
}

TEST_CASE("nw_sqp and filter_nw_sqp step along a QP point stopped at its iteration cap inside its rows", "[sqp][inner-failure]")
{
    CHECK(solved_blocking_rows(solve<nw_sqp_policy<double, 3>>(blocking_rows{}, one_qp_iteration<nw_sqp_policy<double, 3>::options_type>())));
    CHECK(solved_blocking_rows(solve<filter_nw_sqp_policy<double, 3>>(blocking_rows{}, one_qp_iteration<filter_nw_sqp_policy<double, 3>::options_type>())));
}

TEST_CASE("filter_nw_sqp restores an inconsistent linearization and reports a failed restoration", "[sqp][inner-failure]")
{
    const solve_result<double, 2> restored = solve<filter_nw_sqp_policy<double, 2>>(box_conflict{});
    CHECK((restored.status == solver_status::converged && (restored.x - Eigen::Vector2d(1.5, 1.0)).cwiseAbs().maxCoeff() <= 1e-6));
    CHECK(failed_at_start(solve<filter_nw_sqp_policy<double, 2>>(flat_row{})));
    CHECK(failed_at_start(solve<filter_nw_sqp_policy<double, 2>>(inconsistent_rows{}, no_restoration_steps<filter_nw_sqp_policy<double, 2>::options_type>())));
}

TEST_CASE("kraft_slsqp recovers an inconsistent linearization and reports a QP its recovery leaves unsolved", "[sqp][inner-failure]")
{
    CHECK(failed_at_start(solve<kraft_slsqp_policy<double, 2>>(repeated_row{})));
    CHECK(solved_flat_row(solve<kraft_slsqp_policy<double, 2>>(flat_row{})));
}

TEST_CASE("filter_slsqp reports a failed restoration instead of a stall", "[sqp][inner-failure]")
{
    const solve_result<double, 2> repeated = solve<filter_slsqp_policy<double, 2>>(repeated_row{});
    CHECK(repeated.status == solver_status::inner_solve_failed);
    CHECK(repeated.constraint_violation <= 1e-12);
    CHECK(solve<filter_slsqp_policy<double, 2>>(inconsistent_rows{}, no_restoration_steps<filter_slsqp_policy<double, 2>::options_type>()).status == solver_status::inner_solve_failed);
    CHECK(solve<filter_slsqp_policy<double, 2>>(inconsistent_rows{}).status == solver_status::inner_solve_failed);
    CHECK(solved_flat_row(solve<filter_slsqp_policy<double, 2>>(flat_row{})));
}

TEST_CASE("filter_trsqp reports a restoration that failed at a collapsed radius as an inner failure", "[sqp][inner-failure]")
{
    CHECK(solve<filter_trsqp_policy<double, 2>>(inconsistent_rows{}).status == solver_status::inner_solve_failed);
    filter_trsqp_policy<double, 2>::options_type without_restoration;
    without_restoration.restoration_max_iter = 0;
    CHECK(solve<filter_trsqp_policy<double, 2>>(inconsistent_rows{}, without_restoration).status == solver_status::trust_region_step_rejected);
    CHECK(solved_flat_row(solve<filter_trsqp_policy<double, 2>>(flat_row{})));
}

TEST_CASE("tr_sqp makes no claim when its composite step cannot reduce the violation", "[sqp][inner-failure]")
{
    CHECK_FALSE(detail::certifies_iterate(solve<tr_sqp_policy<double, 2>>(inconsistent_rows{}).status));
    tr_sqp_policy<double, 3>::options_type no_cg;
    no_cg.max_cg_iterations_multiplier = 0;
    CHECK_FALSE(detail::certifies_iterate(solve<tr_sqp_policy<double, 3>>(blocking_rows{}, no_cg).status));
    CHECK(solved_flat_row(solve<tr_sqp_policy<double, 2>>(flat_row{})));
}
