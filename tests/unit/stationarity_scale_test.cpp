#include "argmin/detail/kkt_residual.h"
#include "argmin/detail/status_claim.h"
#include "argmin/detail/stationarity_scale.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/solver/convergence.h"

#include "argmin/options/convergence_defaults.h"
#include "argmin/options/stationarity_scaling.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <functional>

using namespace argmin;

namespace
{

template <typename S>
constexpr S cap = convergence_defaults<S>::stationarity_scale_cap;

template <typename S>
constexpr S not_a_number = std::numeric_limits<S>::quiet_NaN();

template <typename S>
step_result<S> synthetic(std::optional<S> composite, std::optional<S> primal, std::optional<S> scale)
{
    step_result<S> r{};
    r.objective_value = S(1);
    r.kkt_residual = composite;
    r.kkt_primal_residual = primal;
    r.stationarity_scale = scale;
    return r;
}

// A first-order test and the tolerance it compares against.
struct verdict
{
    double tol;
    std::function<bool(const step_result<double>&)> claims;
};

std::array<verdict, 4> verdicts()
{
    objective_tolerance_rel_criterion<double> relative;
    relative.threshold = 1e-3;
    const double acceptable = convergence_defaults<double>::acceptable_stationarity;
    return {verdict{convergence_defaults<double>::gradient_threshold, [](const step_result<double>& r) { return gradient_tolerance_criterion<double>{}.check(r, 2).has_value(); }},
            verdict{convergence_defaults<double>::stationarity_threshold, [](const step_result<double>& r) { return objective_tolerance_criterion<double>{}.check(r, 2).has_value(); }},
            verdict{convergence_defaults<double>::stationarity_threshold, [relative](const step_result<double>& r) { return relative.check(r, 2).has_value(); }},
            verdict{acceptable, [acceptable](const step_result<double>& r) { return detail::admit_claim(std::optional{solver_status::stalled}, r, 1e-6, acceptable).has_value(); }}};
}

struct sized_state
{
    Eigen::Vector3d g;
};

struct least_squares_state
{
    Eigen::VectorXd r;
    Eigen::MatrixXd J;
};

struct gradient_free_state
{
    Eigen::Vector2d x;
};

}

TEMPLATE_TEST_CASE("the scale is the start gradient floored at 1 and capped", "[stationarity_scale]", double, float)
{
    using S = TestType;
    CHECK(detail::stationarity_scale_from(S(0.5)) == S(1));
    CHECK(detail::stationarity_scale_from(S(1)) == S(1));
    CHECK(detail::stationarity_scale_from(S(215.6)) == S(215.6));
    CHECK(detail::stationarity_scale_from(not_a_number<S>) == S(1));
    CHECK(detail::stationarity_scale_from(std::numeric_limits<S>::infinity()) == S(1));
    CHECK(detail::stationarity_scale_from(-std::numeric_limits<S>::infinity()) == S(1));
    CHECK(detail::stationarity_scale_from(cap<S> * S(4)) == cap<S>);
}

TEMPLATE_TEST_CASE("the cap is one over the square root of the scalar's epsilon", "[stationarity_scale]", double, float)
{
    using S = TestType;
    const S expected = S(1) / std::sqrt(std::numeric_limits<S>::epsilon());
    CHECK(std::abs(cap<S> - expected) <= std::nextafter(expected, std::numeric_limits<S>::infinity()) - expected);
}

TEST_CASE("every first-order verdict is invariant under a common scaling of the measure and the scale", "[stationarity_scale]")
{
    const double base_scale = 50.0;
    for(const verdict& v : verdicts())
        for(const double margin : {0.5, 0.99, 1.01, 2.0})
        {
            const double primal = v.tol / 2.0;
            const bool at_unit = v.claims(synthetic<double>(margin * v.tol * base_scale, primal, base_scale));
            CHECK(at_unit == (margin < 1.0));
            for(const double k : {1e-3, 1.0, 1e2, 1e6})
            {
                if(base_scale * k < 1.0)
                    continue;
                REQUIRE(base_scale * k <= cap<double>);
                CHECK(v.claims(synthetic<double>(margin * v.tol * base_scale * k, primal, base_scale * k)) == at_unit);
                CHECK_FALSE(v.claims(synthetic<double>(v.tol * base_scale * k / 2.0, 2.0 * v.tol, base_scale * k)));
            }
        }
}

TEST_CASE("at scale 1 or unstamped the comparators are the raw first-order comparison", "[stationarity_scale]")
{
    const double tol = 1e-5;
    for(const double composite : {0.0, tol / 2.0, tol, 2.0 * tol, not_a_number<double>, std::numeric_limits<double>::infinity()})
        for(const std::optional<double> primal : {std::optional<double>{}, std::optional{not_a_number<double>}, std::optional{0.0}, std::optional{composite / 2.0}, std::optional{composite}})
            for(const std::optional<double> scale : {std::optional<double>{}, std::optional{1.0}})
            {
                const step_result<double> r = synthetic<double>(composite, primal, scale);
                CHECK(detail::first_order_below(r, tol) == (composite < tol));
                CHECK(detail::first_order_within(r, tol) == (composite <= tol));
            }
}

TEST_CASE("a NaN equality row leaves the composite finite and the absolute test unchanged", "[stationarity_scale]")
{
    const Eigen::Vector2d grad_f{{1e-7, 0.0}};
    const Eigen::Matrix<double, 1, 2> J_eq{{1.0, 0.0}};
    const Eigen::Matrix<double, 0, 2> J_ineq;
    const Eigen::Vector<double, 1> lambda_eq{{0.0}};
    const Eigen::Vector<double, 1> c_eq{{not_a_number<double>}};
    const Eigen::Vector<double, 0> none;
    const detail::kkt_parts<double> k = detail::kkt_residual<double, 2, 1, 0>(grad_f, J_eq, J_ineq, lambda_eq, none, c_eq, none);
    REQUIRE(k.residual == 1e-7);
    REQUIRE(std::isnan(k.primal));
    step_result<double> r{};
    detail::report_kkt(r, k);
    CHECK(gradient_tolerance_criterion<double>{}.check(r, 2) == solver_status::converged);
    r.stationarity_scale = 1.0;
    CHECK(detail::first_order_below(r, 1e-5));
}

TEST_CASE("the start gradient is read from the gradient or from J^T r a column at a time", "[stationarity_scale]")
{
    CHECK(detail::start_gradient_inf<double>(sized_state{Eigen::Vector3d{{2.0, -7.5, 3.0}}}) == 7.5);
    const least_squares_state ls{Eigen::VectorXd{{1.0, -2.0, 0.5}}, Eigen::MatrixXd{{1.0, 4.0}, {3.0, -1.0}, {-2.0, 6.0}}};
    CHECK(detail::start_gradient_inf<double>(ls) == (ls.J.transpose() * ls.r).lpNorm<Eigen::Infinity>());
    CHECK_FALSE(detail::start_gradient_inf<double>(gradient_free_state{}).has_value());
    CHECK(std::isnan(*detail::start_gradient_inf<double>(sized_state{Eigen::Vector3d{{2.0, not_a_number<double>, 30.0}}})));
}

TEST_CASE("only a running start is read, and a non-finite or absent gradient gives 1", "[stationarity_scale]")
{
    const sized_state s{Eigen::Vector3d{{2.0, -7.5, 3.0}}};
    CHECK(detail::start_scale<double>(s, solver_status::running) == 7.5);
    CHECK(detail::start_scale<double>(s, solver_status::invalid_problem) == 1.0);
    CHECK(detail::start_scale<double>(s, solver_status::non_finite_evaluation) == 1.0);
    CHECK(detail::start_scale<double>(sized_state{Eigen::Vector3d{{2.0, not_a_number<double>, 30.0}}}, solver_status::running) == 1.0);
    CHECK(detail::start_scale<double>(gradient_free_state{}, solver_status::running) == 1.0);
}

TEST_CASE("the scale in force follows the bound mode and never overwrites a stamped step", "[stationarity_scale]")
{
    detail::stationarity_scale<double> scale{7.5, stationarity_scaling_mode::absolute};
    CHECK(scale.in_force() == 1.0);
    scale.bind(stationarity_scaling_mode::initial_gradient);
    CHECK(scale.in_force() == 7.5);
    step_result<double> unstamped{};
    scale.stamp(unstamped, gradient_free_state{});
    CHECK(unstamped.stationarity_scale == 7.5);
    step_result<double> stamped{};
    stamped.stationarity_scale = 3.0;
    scale.stamp(stamped, gradient_free_state{});
    CHECK(stamped.stationarity_scale == 3.0);
    scale.refresh(2.0);
    CHECK(scale.start() == 2.0);
    CHECK(scale.in_force() == 2.0);
}
