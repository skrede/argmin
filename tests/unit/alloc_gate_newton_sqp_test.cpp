#include "alloc_gate_support.h"

#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_nw_sqp_policy.h"

#include "argmin/test_functions/small_dense.h"
#include "argmin/test_functions/hock_schittkowski.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>

namespace
{

namespace sensor = argmin::detail::bench;

using argmin::alloc_gate::check_at_solution_zero;
using argmin::alloc_gate::check_steady_zero;
using argmin::alloc_gate::sqp_gate_opts;
using argmin::alloc_gate::undercap_rosenbrock;

}

// nw_sqp across the fixed-N fixture family, spanning unconstrained (sd006)
// through mixed-constrained near-ceiling (sd024).
TEST_CASE("sqp_alloc_gate_nw", "[alloc-gate]")
{
    const auto opts = sqp_gate_opts();

    // HS071 converges in six iterations, so its armed window holds the three steps after the two warm-up steps.
    check_steady_zero(sensor::measure_steady(
        argmin::nw_sqp_policy<double, argmin::hs071<>::problem_dimension>{},
        argmin::hs071<>{}, opts, 3));
    check_steady_zero(sensor::measure_steady(
        argmin::nw_sqp_policy<double, argmin::sd006<>::problem_dimension>{},
        argmin::sd006<>{}, opts, 10));
    check_steady_zero(sensor::measure_steady(
        argmin::nw_sqp_policy<double, argmin::sd012<>::problem_dimension>{},
        argmin::sd012<>{}, opts, 10));
    check_steady_zero(sensor::measure_steady(
        argmin::nw_sqp_policy<double, argmin::sd024<>::problem_dimension>{},
        argmin::sd024<>{}, opts, 10));

    check_at_solution_zero<argmin::nw_sqp_policy, double>();
    check_at_solution_zero<argmin::nw_sqp_policy, float>();
}

// Runtime-m-below-cap nw_sqp gate: the declared constraint cap (12) exceeds the
// runtime constraint count (6), exercising the inline max-bounded multiplier
// storage carrying fewer active rows than capacity. The un-armed witness solve
// proves the under-cap fixture reaches its known optimum, so the zero-alloc
// pass is numerically non-vacuous.
TEST_CASE("sqp_alloc_gate_nw_bounded_m", "[alloc-gate]")
{
    const auto opts = sqp_gate_opts();

    check_steady_zero(sensor::measure_steady(
        argmin::nw_sqp_policy<double, undercap_rosenbrock::problem_dimension>{},
        undercap_rosenbrock{}, opts, 10));

    undercap_rosenbrock problem;
    auto x0 = problem.initial_point();
    argmin::step_budget_solver solver{
        argmin::nw_sqp_policy<double, undercap_rosenbrock::problem_dimension>{},
        problem, x0, opts};
    const auto result = solver.solve();
    const double f_gap = std::abs(result.objective_value - problem.optimal_value());
    CHECK(f_gap <= 1e-6);
    CHECK(result.constraint_violation <= 1e-6);
}

// filter_nw_sqp across the fixed-N fixture family.
TEST_CASE("sqp_alloc_gate_filter_nw", "[alloc-gate]")
{
    const auto opts = sqp_gate_opts();

    // HS071 converges in six iterations, so its armed window holds the three steps after the two warm-up steps.
    check_steady_zero(sensor::measure_steady(
        argmin::filter_nw_sqp_policy<double, argmin::hs071<>::problem_dimension>{},
        argmin::hs071<>{}, opts, 3));
    check_steady_zero(sensor::measure_steady(
        argmin::filter_nw_sqp_policy<double, argmin::sd012<>::problem_dimension>{},
        argmin::sd012<>{}, opts, 10));
    check_steady_zero(sensor::measure_steady(
        argmin::filter_nw_sqp_policy<double, argmin::sd024<>::problem_dimension>{},
        argmin::sd024<>{}, opts, 10));

    check_at_solution_zero<argmin::filter_nw_sqp_policy, double>();
    check_at_solution_zero<argmin::filter_nw_sqp_policy, float>();
}
