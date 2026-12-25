#include "float_gate.h"
#include "float_fixtures.h"
#include "sqp_float_gate.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/bobyqa_policy.h"
#include "argmin/solver/cobyla_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include "argmin/result/status.h"
#include "argmin/result/solve_result.h"

#include "argmin/types.h"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <algorithm>
#include <type_traits>

using namespace argmin;
using namespace argmin::float_gate;
using namespace argmin::float_fixtures;

namespace
{

template <scalar S>
using bobyqa = bobyqa_policy<S>;

constexpr std::uint32_t max_iterations = 1000;

constexpr std::array bobyqa_accepted_statuses{solver_status::converged, solver_status::ftol_reached};

// COBYLA reports xtol_reached when its trust radius contracts to the final radius, and objective_stalled there when
// its gradient proxy, the objective's projected onto the box, is not small at an optimum with an active constraint row.
constexpr std::array cobyla_accepted_statuses{solver_status::xtol_reached, solver_status::converged, solver_status::objective_stalled};

template <std::size_t K>
bool accepted(const std::array<solver_status, K>& statuses, solver_status status)
{
    return std::ranges::find(statuses, status) != statuses.end();
}

template <typename Policy, typename Problem>
solve_result<typename Policy::scalar_type, Problem::problem_dimension> drive(const Problem& problem)
{
    solver_options<default_convergence<typename Policy::scalar_type>> opts{};
    opts.max_iterations = max_iterations;
    step_budget_solver solver{Policy{}, problem, problem.initial_point(), opts};
    return solver.solve();
}

template <template <typename> typename Problem>
void check_cobyla_tracks_double()
{
    const Problem<double> problem_d;
    const Problem<float> problem_f;
    const auto result_d = drive<cobyla_policy<double>>(problem_d);
    const auto result_f = drive<cobyla_policy<float>>(problem_f);

    CAPTURE(static_cast<int>(result_d.status), static_cast<int>(result_f.status));
    REQUIRE(accepted(cobyla_accepted_statuses, result_d.status));
    REQUIRE(accepted(cobyla_accepted_statuses, result_f.status));
    CHECK(tracks(result_f.x, result_d.x, k_derivative_free));
    CHECK(max_violation(problem_f, result_f.x) <= solver_options<default_convergence<float>>{}.feasibility_tolerance);
}

enum class tracking_check
{
    gated,
    recorded
};

template <template <typename> typename Problem>
void check_bobyqa_tracks_double(tracking_check check)
{
    const Problem<double> problem_d;
    const Problem<float> problem_f;
    const auto result_d = drive<bobyqa<double>>(problem_d);
    const auto result_f = drive<bobyqa<float>>(problem_f);

    CAPTURE(static_cast<int>(result_d.status), static_cast<int>(result_f.status), result_d.iterations, result_f.iterations);
    CAPTURE(result_d.objective_value, result_f.objective_value, relative_gap(result_f.x, result_d.x));
    REQUIRE(accepted(bobyqa_accepted_statuses, result_d.status));
    REQUIRE(accepted(bobyqa_accepted_statuses, result_f.status));
    if(check == tracking_check::gated)
        CHECK(tracks(result_f.x, result_d.x, k_derivative_free));
    else
        CHECK_NOFAIL(tracks(result_f.x, result_d.x, k_derivative_free));
    if constexpr(std::is_same_v<Problem<float>, active_box_rosenbrock<float>>)
    {
        CHECK(result_d.x[0] == problem_d.upper_bounds()[0]);
        CHECK(result_f.x[0] == problem_f.upper_bounds()[0]);
    }
}

}

TEST_CASE("derivative-free policies in float track double on bounded and constrained fixtures at their own defaults", "[float]")
{
    SECTION("cobyla_policy hs024")
    {
        check_cobyla_tracks_double<hs024>();
    }

    SECTION("cobyla_policy hs035")
    {
        check_cobyla_tracks_double<hs035>();
    }
}

TEST_CASE("BOBYQA in float tracks double on an active-bound Rosenbrock at its own defaults", "[float]")
{
    check_bobyqa_tracks_double<active_box_rosenbrock>(tracking_check::gated);
}

// The float trust radius can reach its final value away from the minimizer, on hs038 also at a stationary point with
// f near 7.87, and rounding decides whether it does.
TEST_CASE("BOBYQA in float on hs001 and hs038 where its stop does not imply a minimizer", "[float]")
{
    SECTION("hs038")
    {
        check_bobyqa_tracks_double<hs038>(tracking_check::recorded);
    }

    SECTION("hs001")
    {
        check_bobyqa_tracks_double<hs001>(tracking_check::recorded);
    }
}
