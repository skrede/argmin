#include "scripted_claim_policy.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/multistart_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/options/convergence_defaults.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <array>
#include <limits>
#include <optional>

using namespace argmin;
using namespace argmin::test;

namespace
{

template <typename S>
constexpr S level = convergence_defaults<S>::acceptable_stationarity;

template <typename S>
constexpr scripted_step<S> small_step(std::optional<S> kkt, std::optional<solver_status> status = std::nullopt)
{
    return {feas_tol<S> / S(2), kkt, status, convergence_defaults<S>::step_threshold / S(2)};
}

template <typename S>
constexpr std::array<scripted_step<S>, 2> residual_two{small_step<S>(S(2)), small_step<S>(S(2))};

template <typename S>
solver_options<default_convergence<S>> with_level(S acceptable)
{
    solver_options<default_convergence<S>> opts;
    opts.max_iterations = 3;
    opts.acceptable_stationarity = acceptable;
    return opts;
}

// A member whose objective never improves on its first value, at a first-order residual of 2.
struct flat_member
{
    using scalar_type = double;

    template <int>
    using rebind = flat_member;

    struct options_type
    {
    };

    struct state_type
    {
        Eigen::VectorXd x;
        double objective_value;
    };

    options_type options{};

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorXd& x0, const solver_options<Convergence>&)
    {
        return {x0, problem.value(x0)};
    }

    step_result<double> step(state_type& s) { return {.objective_value = s.objective_value, .gradient_norm = 1.0, .step_size = 1.0, .kkt_residual = 2.0}; }

    solver_status reset(state_type& s, const Eigen::VectorXd& x0)
    {
        s.x = x0;
        return solver_status::running;
    }

    solver_status reset_clear(state_type& s, const Eigen::VectorXd& x0) { return reset(s, x0); }
};

}

TEMPLATE_TEST_CASE("a small step claims the point only within the acceptable first-order level", "[solver][convergence][acceptable-level]", double, float)
{
    using S = TestType;

    SECTION("a residual read from the gradient norm of 1 is no claim and the solve goes on")
    {
        const auto result = make_solver<S>({small_step<S>(std::nullopt), small_step<S>(std::nullopt)}).solve();
        CHECK(result.status == solver_status::max_iterations);
        CHECK(result.iterations == 3);
    }

    SECTION("a KKT residual within the level is a stalled claim though the gradient norm is 1")
    {
        CHECK(make_solver<S>({small_step<S>(acceptable_kkt<S>), small_step<S>(acceptable_kkt<S>)}).solve().status == solver_status::stalled);
    }

    SECTION("a NaN KKT residual is never a claim")
    {
        const S nan = std::numeric_limits<S>::quiet_NaN();
        CHECK(make_solver<S>({small_step<S>(nan), small_step<S>(nan)}).solve().status == solver_status::max_iterations);
        CHECK(make_solver<S>({small_step<S>(nan, solver_status::stalled), small_step<S>(nan)}).solve().status == solver_status::objective_stalled);
    }

    SECTION("a policy-reported small-step stop outside the level ends the solve without the claim")
    {
        for(const solver_status claimed : {solver_status::stalled, solver_status::xtol_reached})
        {
            const auto result = make_solver<S>({small_step<S>(S(1), claimed), small_step<S>(S(1))}).solve();
            CHECK(result.status == solver_status::objective_stalled);
            CHECK(result.iterations == 1);
        }
    }

    SECTION("a policy-reported small-step stop within the level stands")
    {
        for(const solver_status claimed : {solver_status::stalled, solver_status::xtol_reached})
            CHECK(make_solver<S>({small_step<S>(acceptable_kkt<S>, claimed), small_step<S>(acceptable_kkt<S>)}).solve().status == claimed);
    }

    SECTION("the relative step criterion's xtol_reached outside the level lets the solve go on")
    {
        solver_options<convergence_policy<step_tolerance_rel_criterion<S>>> opts;
        std::get<0>(opts.convergence.criteria).threshold = convergence_defaults<S>::step_threshold;
        CHECK(make_solver<S>({small_step<S>(S(1)), small_step<S>(S(1))}, opts).solve().status == solver_status::max_iterations);
        CHECK(make_solver<S>({small_step<S>(acceptable_kkt<S>), small_step<S>(acceptable_kkt<S>)}, opts).solve().status == solver_status::xtol_reached);
    }
}

TEMPLATE_TEST_CASE("the caller's acceptable level is the one a small-step claim is judged on", "[solver][convergence][acceptable-level]", double, float)
{
    using S = TestType;
    const solver_options<default_convergence<S>> loose = with_level(S(4));
    const solver_options<default_convergence<S>> standard = with_level(level<S>);

    SECTION("the stored options")
    {
        CHECK(make_solver<S>(residual_two<S>, loose).solve().status == solver_status::stalled);
        CHECK(make_solver<S>(residual_two<S>, standard).solve().status == solver_status::max_iterations);
    }

    SECTION("an explicit solve on a solver built with the other level")
    {
        CHECK(make_solver<S>(residual_two<S>, standard).solve(loose).status == solver_status::stalled);
        CHECK(make_solver<S>(residual_two<S>, loose).solve(standard).status == solver_status::max_iterations);
    }

    SECTION("an explicit step_n on a solver built with the other level")
    {
        CHECK(make_solver<S>(residual_two<S>, standard).step_n(3, loose).status == solver_status::stalled);
        CHECK(make_solver<S>(residual_two<S>, loose).step_n(3, standard).status == solver_status::max_iterations);
    }

    SECTION("the public step")
    {
        auto claimed = make_solver<S>(residual_two<S>, loose);
        auto rejected = make_solver<S>(residual_two<S>, standard);
        for(int i = 0; i < 2; ++i)
        {
            claimed.step();
            rejected.step();
        }
        CHECK(claimed.status() == solver_status::stalled);
        CHECK(rejected.status() == solver_status::running);
    }
}

TEST_CASE("a decorator member that stops improving claims stalled only within the caller's acceptable level", "[multistart][acceptable-level]")
{
    multistart_policy<flat_member> policy;
    policy.options.max_restarts = 1;
    policy.options.stall_budget_per_restart = 3u;
    const line<double> problem{};
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(1, 3.0);
    solver_options<> loose;
    loose.acceptable_stationarity = 4.0;
    step_budget_solver<multistart_policy<flat_member>, dynamic_dimension, line<double>> claimed{policy, problem, x0, loose};
    step_budget_solver<multistart_policy<flat_member>, dynamic_dimension, line<double>> rejected{policy, problem, x0};
    CHECK(claimed.solve().status == solver_status::stalled);
    CHECK(rejected.solve().status == solver_status::objective_stalled);
}
