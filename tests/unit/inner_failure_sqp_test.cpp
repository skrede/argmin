#include "inner_failure_problems.h"

#include "argmin/detail/status_claim.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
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

#include <cmath>

using namespace argmin;
using namespace argmin::inner_failure;

namespace
{

template <typename Policy, typename Problem>
solve_result<typename Policy::scalar_type, Problem::problem_dimension>
solve_from(const Problem& problem, const Eigen::Vector<typename Policy::scalar_type, Problem::problem_dimension>& x0, typename Policy::options_type policy_options = {})
{
    using scalar = typename Policy::scalar_type;
    solver_options<default_convergence<scalar>> opts;
    opts.max_iterations = 200;
    // The cases pin the points the inner-failure paths reach; scaled_halfplane's start gradient of 2e4 would loosen the
    // float stop past its 1e-5 relative objective bound.
    opts.stationarity_scaling = stationarity_scaling_mode::absolute;
    step_budget_solver<Policy, Problem::problem_dimension, Problem> solver{Policy{}, problem, x0, opts, policy_options};
    return solver.solve(opts);
}

template <typename Policy, typename Problem>
solve_result<double, Problem::problem_dimension> solve(const Problem& problem, typename Policy::options_type policy_options = {})
{
    return solve_from<Policy>(problem, Eigen::Vector<double, Problem::problem_dimension>::Zero().eval(), policy_options);
}

template <typename Problem>
double violation_at(const Problem& problem, const Eigen::Vector2d& x)
{
    Eigen::VectorXd c(problem.num_equality() + problem.num_inequality());
    problem.constraints(x, c);
    c.tail(problem.num_inequality()) = c.tail(problem.num_inequality()).cwiseMin(0.0);
    return c.lpNorm<Eigen::Infinity>();
}

template <typename Result, typename Problem>
bool failed_at(const Result& r, const Problem& problem, const Eigen::Vector2d& x0)
{
    return r.status == solver_status::inner_solve_failed && r.iterations == 1 && r.x == x0 && r.objective_value == problem.value(x0) && r.constraint_violation == violation_at(problem, x0);
}

template <typename Policy, typename Problem>
bool failed_at_start(const Problem& problem, typename Policy::options_type policy_options = {})
{
    return failed_at(solve<Policy>(problem, policy_options), problem, Eigen::Vector2d::Zero());
}

template <typename Result>
bool converged_at(const Result& r, const Eigen::Vector2d& x)
{
    return r.status == solver_status::converged && (r.x - x).cwiseAbs().maxCoeff() <= 1e-6;
}

template <typename Result>
bool solved_flat_row(const Result& r)
{
    return converged_at(r, Eigen::Vector2d(1.0, 1.0));
}

template <typename Result>
bool solved_scaled_halfplane(const Result& r)
{
    const float f_star = 1e4f / 10001.0f;
    return r.status == solver_status::converged && std::abs(r.objective_value - f_star) <= 1e-5f * f_star;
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
    CHECK(failed_at_start<nw_sqp_policy<double, 2>>(flat_row{}));
    CHECK(failed_at_start<nw_sqp_policy<double, 2>>(inconsistent_rows{}));
    CHECK(failed_at_start<nw_sqp_policy<double, 2>>(box_conflict{}));
}

TEST_CASE("nw_sqp and filter_nw_sqp end a solve whose main QP stops unverified outside its rows at the identity Hessian", "[sqp][inner-failure]")
{
    CHECK(failed_at_start<nw_sqp_policy<double, 2>>(sharp_wedge{}));
    CHECK(failed_at_start<filter_nw_sqp_policy<double, 2>>(sharp_wedge{}));
}

TEST_CASE("nw_sqp and filter_nw_sqp step along a QP point stopped at its iteration cap inside its rows", "[sqp][inner-failure]")
{
    CHECK(solved_blocking_rows(solve<nw_sqp_policy<double, 3>>(blocking_rows{}, one_qp_iteration<nw_sqp_policy<double, 3>::options_type>())));
    CHECK(solved_blocking_rows(solve<filter_nw_sqp_policy<double, 3>>(blocking_rows{}, one_qp_iteration<filter_nw_sqp_policy<double, 3>::options_type>())));
}

TEST_CASE("nw_sqp and filter_nw_sqp step along an unverified float QP point inside its rows", "[sqp][inner-failure]")
{
    const Eigen::Vector2f x0(2.3f, 1.8f);
    CHECK(solved_scaled_halfplane(solve_from<nw_sqp_policy<float, 2>>(scaled_halfplane{}, x0)));
    CHECK(solved_scaled_halfplane(solve_from<filter_nw_sqp_policy<float, 2>>(scaled_halfplane{}, x0)));
}

TEST_CASE("filter_nw_sqp restores an inconsistent linearization and reports a failed restoration", "[sqp][inner-failure]")
{
    CHECK(converged_at(solve<filter_nw_sqp_policy<double, 2>>(box_conflict{}), Eigen::Vector2d(1.5, 1.0)));
    CHECK(converged_at(solve_from<filter_nw_sqp_policy<double, 2>>(interior_root{}, Eigen::Vector2d(0.1, 0.0)), Eigen::Vector2d(2.0, 1.0)));
    CHECK(failed_at_start<filter_nw_sqp_policy<double, 2>>(flat_row{}));
    CHECK(failed_at_start<filter_nw_sqp_policy<double, 2>>(inconsistent_rows{}, no_restoration_steps<filter_nw_sqp_policy<double, 2>::options_type>()));
}

TEST_CASE("filter_nw_sqp ends a solve whose restoration cannot leave an infeasible QP", "[sqp][inner-failure]")
{
    const Eigen::Vector2d x0(2.0, 0.3);
    CHECK(failed_at(solve_from<filter_nw_sqp_policy<double, 2>>(row_outside_box{}, x0), row_outside_box{}, x0));
}

TEST_CASE("kraft_slsqp recovers an inconsistent linearization and reports a QP its recovery leaves unsolved", "[sqp][inner-failure]")
{
    CHECK(failed_at_start<kraft_slsqp_policy<double, 2>>(repeated_row{}));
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
