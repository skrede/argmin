#include "scripted_claim_policy.h"

#include "cases/case_problems.h"

#include "argmin/solver/options.h"
#include "argmin/solver/lm_policy.h"
#include "argmin/solver/sqp_mode.h"
#include "argmin/solver/mma_policy.h"
#include "argmin/solver/cmaes_policy.h"
#include "argmin/solver/gcmma_policy.h"
#include "argmin/solver/isres_policy.h"
#include "argmin/solver/bobyqa_policy.h"
#include "argmin/solver/cobyla_policy.h"
#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/tr_sqp_policy.h"
#include "argmin/solver/multistart_policy.h"
#include "argmin/solver/restarting_policy.h"
#include "argmin/solver/byrd_lbfgsb_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/time_budget_solver.h"
#include "argmin/solver/filter_slsqp_policy.h"
#include "argmin/solver/time_budget_options.h"
#include "argmin/solver/filter_nw_sqp_policy.h"
#include "argmin/solver/filter_trsqp_policy.h"
#include "argmin/solver/projected_gn_policy.h"
#include "argmin/solver/ccsa_quadratic_policy.h"
#include "argmin/solver/augmented_lagrangian_policy.h"
#include "argmin/solver/step_and_time_budget_solver.h"

#include "argmin/detail/halton.h"
#include "argmin/detail/stationarity_scale.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"
#include "argmin/result/solve_result.h"

#include "argmin/schedule/basic_solver_group.h"
#include "argmin/schedule/round_robin_schedule.h"

#include "argmin/test_functions/rosenbrock.h"
#include "argmin/test_functions/hock_schittkowski.h"

#include "argmin/options/convergence_defaults.h"
#include "argmin/options/stationarity_scaling.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <tuple>
#include <chrono>
#include <limits>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <functional>

using namespace argmin;

namespace
{

using lbfgsb2 = lbfgsb_policy<double, 2>;
using nw_sqp4 = nw_sqp_policy<double, hs071<>::problem_dimension>;

solver_options<> with_mode(stationarity_scaling_mode mode)
{
    solver_options<> opts;
    opts.stationarity_scaling = mode;
    return opts;
}

const solver_options<> scaled = with_mode(stationarity_scaling_mode::initial_gradient);
const solver_options<> absolute = with_mode(stationarity_scaling_mode::absolute);

time_budget_options<> timed_scaled()
{
    time_budget_options<> opts;
    opts.core = scaled;
    opts.max_time = std::chrono::hours(1);
    return opts;
}

double expected_scale(double start_gradient_inf)
{
    return std::max(1.0, std::min(convergence_defaults<double>::stationarity_scale_cap, start_gradient_inf));
}

template <typename Problem, typename Vector>
double gradient_scale(const Problem& problem, const Vector& x0)
{
    Vector g = x0;
    problem.gradient(x0, g);
    return expected_scale(g.template lpNorm<Eigen::Infinity>());
}

template <int N>
void check_same_solve(const solve_result<double, N>& a, const solve_result<double, N>& b)
{
    CHECK(a.stationarity_scale == b.stationarity_scale);
    CHECK(a.status == b.status);
    CHECK(a.iterations == b.iterations);
    CHECK(a.x == b.x);
}

struct boxed_rosenbrock : rosenbrock<double, 2>
{
    Eigen::Vector2d lower_bounds() const { return Eigen::Vector2d::Constant(-5.0); }

    Eigen::Vector2d upper_bounds() const { return Eigen::Vector2d::Constant(5.0); }
};

// A warm reset keeps the policy's curvature, so only the scale and the verdict match a fresh start.
template <int N>
void check_same_judgement(const solve_result<double, N>& a, const solve_result<double, N>& b)
{
    CHECK(a.stationarity_scale == b.stationarity_scale);
    CHECK(a.status == b.status);
}

bool first_order_claim(solver_status status)
{
    return status == solver_status::converged || status == solver_status::ftol_reached;
}

bool within_ulps(double value, double expected)
{
    return std::abs(value - expected) <= 4.0 * std::numeric_limits<double>::epsilon() * std::abs(expected);
}

template <typename Problem>
double least_squares_scale(const Problem& problem)
{
    Eigen::VectorXd r(problem.num_residuals());
    Eigen::MatrixXd J(problem.num_residuals(), problem.dimension());
    problem.residuals(problem.initial_point(), r);
    problem.jacobian(problem.initial_point(), J);
    return expected_scale((J.transpose() * r).lpNorm<Eigen::Infinity>());
}

template <typename Policy, typename Problem>
double reported_scale(const Policy& policy, const Problem& problem)
{
    solver_options<> opts = scaled;
    opts.max_iterations = 40;
    step_budget_solver solver{policy, problem, problem.initial_point(), opts};
    return solver.solve().stationarity_scale;
}

template <typename Policy>
Policy seeded(Policy policy)
{
    policy.options.seed = 7;
    return policy;
}

template <typename Problem>
double start_scale_of(const Problem& problem)
{
    return gradient_scale(problem, problem.initial_point());
}

// hs071 with its objective and its constraint rows each multiplied by a factor.
struct scaled_hs071 : hs071<>
{
    scaled_hs071(double objective, double rows)
        : objective_factor{objective}
        , row_factor{rows}
    {}

    double objective_factor;
    double row_factor;

    double value(const Eigen::Vector4d& x) const { return objective_factor * hs071<>::value(x); }

    void gradient(const Eigen::Vector4d& x, Eigen::Vector4d& g) const
    {
        hs071<>::gradient(x, g);
        g *= objective_factor;
    }

    void constraints(const Eigen::Vector4d& x, auto& c) const
    {
        hs071<>::constraints(x, c);
        c *= row_factor;
    }

    void constraint_jacobian(const Eigen::Vector4d& x, auto& J) const
    {
        hs071<>::constraint_jacobian(x, J);
        J *= row_factor;
    }
};

// Two basins per coordinate in the box [-2, 2]^2, the lower one near -1, so a start near +1 ends in the worse basin.
struct two_basins
{
    static constexpr std::int32_t problem_dimension = dynamic_dimension;

    std::int32_t dimension() const { return 2; }

    double value(const Eigen::VectorXd& x) const { return (10.0 * (x.array().square() - 1.0).square() + 3.0 * x.array()).sum(); }

    void gradient(const Eigen::VectorXd& x, Eigen::VectorXd& g) const { g = (40.0 * x.array() * (x.array().square() - 1.0) + 3.0).matrix(); }

    Eigen::VectorXd lower_bounds() const { return Eigen::VectorXd::Constant(2, -2.0); }

    Eigen::VectorXd upper_bounds() const { return Eigen::VectorXd::Constant(2, 2.0); }
};

// A member whose objective never improves, at a first-order residual of 0.2, from a start gradient of 500: the residual
// is within the acceptable level only on that start's scale.
struct steep_flat_member
{
    using scalar_type = double;

    template <int>
    using rebind = steep_flat_member;

    struct options_type
    {
    };

    struct state_type
    {
        Eigen::VectorXd x;
        Eigen::VectorXd g;
        double objective_value;
    };

    options_type options{};

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorXd& x0, const solver_options<Convergence>&)
    {
        return {x0, Eigen::VectorXd::Constant(x0.size(), 500.0), problem.value(x0)};
    }

    step_result<double> step(state_type& s) { return {.objective_value = s.objective_value, .gradient_norm = 0.2, .step_size = 1.0, .kkt_residual = 0.2}; }

    solver_status reset(state_type& s, const Eigen::VectorXd& x0)
    {
        s.x = x0;
        return solver_status::running;
    }

    solver_status reset_clear(state_type& s, const Eigen::VectorXd& x0) { return reset(s, x0); }
};

// |x|^2 on x0 + x1 = 1.
struct sum_row
{
    static constexpr std::int32_t problem_dimension = dynamic_dimension;

    std::int32_t dimension() const { return 2; }

    std::int32_t num_equality() const { return 1; }

    std::int32_t num_inequality() const { return 0; }

    double value(const Eigen::VectorXd& x) const { return x.squaredNorm(); }

    void gradient(const Eigen::VectorXd& x, Eigen::VectorXd& g) const { g = 2.0 * x; }

    void constraints(const Eigen::VectorXd& x, Eigen::VectorXd& c) const { c = Eigen::VectorXd::Constant(1, x.sum() - 1.0); }

    void constraint_jacobian(const Eigen::VectorXd&, Eigen::MatrixXd& J) const { J = Eigen::MatrixXd::Ones(1, 2); }
};

// An inner solver that evaluates no gradient at its start and its first gradient at twice its iterate, so a capture
// that is not disarmed after the start would take a gradient from another point.
struct displaced_gradient_policy
{
    using scalar_type = double;

    template <int>
    using rebind = displaced_gradient_policy;

    struct options_type
    {
    };

    struct state_type
    {
        Eigen::VectorXd x;
        std::function<void(const Eigen::VectorXd&, Eigen::VectorXd&)> gradient;
    };

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorXd& x0, const solver_options<Convergence>&)
    {
        return {x0, [&problem](const Eigen::VectorXd& x, Eigen::VectorXd& g) { problem.gradient(x, g); }};
    }

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorXd& x0, const solver_options<Convergence>& opts, const options_type&)
    {
        return init(problem, x0, opts);
    }

    step_result<double> step(state_type& s)
    {
        Eigen::VectorXd g(s.x.size());
        s.gradient(2.0 * s.x, g);
        return {.objective_value = 0.0, .gradient_norm = 1.0, .step_size = 0.0, .kkt_residual = 1.0};
    }

    solver_status reset(state_type& s, const Eigen::VectorXd& x0)
    {
        s.x = x0;
        return solver_status::running;
    }

    solver_status reset_clear(state_type& s, const Eigen::VectorXd& x0) { return reset(s, x0); }
};

template <typename Problem>
struct counting : Problem
{
    counting()
        : gradient_calls{0}
        , first_gradient_infinite{false}
    {}

    mutable std::uint32_t gradient_calls;
    bool first_gradient_infinite;

    void gradient(const typename Problem::vector& x, typename Problem::vector& g) const
    {
        Problem::gradient(x, g);
        if(gradient_calls++ == 0 && first_gradient_infinite)
            g[0] = std::numeric_limits<double>::infinity();
    }
};

struct hs071_vectors : hs071<>
{
    using vector = Eigen::Vector4d;
};

using al_lbfgsb = augmented_lagrangian_policy<lbfgsb_policy<>>;

}

TEST_CASE("an opted-in gradient solve is judged on the start gradient's scale", "[scaled_stationarity]")
{
    const rosenbrock<double, 2> problem;
    const Eigen::Vector2d x0 = problem.initial_point();
    step_budget_solver opted_in{lbfgsb2{}, problem, x0, scaled};
    step_budget_solver raw{lbfgsb2{}, problem, x0, absolute};
    const solve_result<double, 2> s = opted_in.solve();
    const solve_result<double, 2> a = raw.solve();
    CHECK(s.stationarity_scale == gradient_scale(problem, x0));
    CHECK(s.stationarity_scale > 1.0);
    CHECK(first_order_claim(s.status));
    CHECK(s.iterations <= a.iterations);
}

TEST_CASE("the default options solve exactly as the explicit initial-gradient mode", "[scaled_stationarity]")
{
    const rosenbrock<double, 2> problem;
    step_budget_solver defaulted{lbfgsb2{}, problem, problem.initial_point(), solver_options<>{}};
    step_budget_solver opted_in{lbfgsb2{}, problem, problem.initial_point(), scaled};
    const solve_result<double, 2> d = defaulted.solve();
    const solve_result<double, 2> s = opted_in.solve();
    check_same_solve(d, s);
    CHECK(d.function_evaluations == s.function_evaluations);
    CHECK(d.stationarity_scale == gradient_scale(problem, problem.initial_point()));
}

TEST_CASE("the time-budget driver reports the start gradient's scale", "[scaled_stationarity]")
{
    const rosenbrock<double, 2> problem;
    const Eigen::Vector2d x0 = problem.initial_point();
    time_budget_solver solver{lbfgsb2{}, problem, x0, timed_scaled()};
    CHECK(solver.stationarity_scale() == gradient_scale(problem, x0));
    CHECK(solver.solve().stationarity_scale == solver.stationarity_scale());
}

TEST_CASE("the step-and-time-budget driver reports the start gradient's scale", "[scaled_stationarity]")
{
    const rosenbrock<double, 2> problem;
    const Eigen::Vector2d x0 = problem.initial_point();
    step_and_time_budget_solver solver{lbfgsb2{}, problem, x0, timed_scaled()};
    CHECK(solver.stationarity_scale() == gradient_scale(problem, x0));
    CHECK(solver.solve().stationarity_scale == solver.stationarity_scale());
}

TEST_CASE("a least-squares solve is judged on the scale of J^T r at the start", "[scaled_stationarity]")
{
    const cases::rosenbrock_ls2 problem;
    const Eigen::Vector2d x0 = problem.initial_point();
    Eigen::VectorXd r(2);
    Eigen::MatrixXd J(2, 2);
    problem.residuals(x0, r);
    problem.jacobian(x0, J);
    step_budget_solver solver{lm_policy<double, 2>{}, problem, x0, scaled};
    CHECK(solver.solve().stationarity_scale == expected_scale((J.transpose() * r).lpNorm<Eigen::Infinity>()));
}

TEST_CASE("a derivative-free solve is judged on scale 1", "[scaled_stationarity]")
{
    const boxed_rosenbrock problem;
    step_budget_solver solver{bobyqa_policy<double, 2>{}, problem, problem.initial_point(), scaled};
    CHECK(solver.solve().stationarity_scale == 1.0);
}

TEST_CASE("a non-finite start gradient and a rejected start are judged on scale 1", "[scaled_stationarity]")
{
    struct non_finite_gradient : rosenbrock<double, 2>
    {
        void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const
        {
            rosenbrock<double, 2>::gradient(x, g);
            g[1] = std::numeric_limits<double>::infinity();
        }
    };
    const non_finite_gradient problem;
    step_budget_solver solver{lbfgsb2{}, problem, problem.initial_point(), scaled};
    CHECK(solver.solve().stationarity_scale == 1.0);

    const rosenbrock<double, 2> sound;
    step_budget_solver rejected{lbfgsb2{}, sound, Eigen::VectorXd{{-1.2, 1.0, 0.5}}, scaled};
    const solve_result<double, 2> result = rejected.solve();
    CHECK(result.status == solver_status::invalid_problem);
    CHECK(result.stationarity_scale == 1.0);
}

TEST_CASE("a solve in one-step chunks matches one solve", "[scaled_stationarity]")
{
    const rosenbrock<double, 2> problem;
    step_budget_solver whole{lbfgsb2{}, problem, problem.initial_point(), scaled};
    step_budget_solver chunked{lbfgsb2{}, problem, problem.initial_point(), scaled};
    solve_result<double, 2> last = chunked.step_n(1);
    for(std::uint32_t chunk = 1; last.status == solver_status::budget_exhausted && chunk < scaled.max_iterations; ++chunk)
        last = chunked.step_n(1);
    check_same_solve(last, whole.solve());
}

TEST_CASE("reset and reset_clear rescale as fresh construction does, and reset_clear solves as it does", "[scaled_stationarity]")
{
    const rosenbrock<double, 2> problem;
    const Eigen::Vector2d x1{{2.0, -1.5}};
    step_budget_solver fresh{lbfgsb2{}, problem, x1, scaled};
    const solve_result<double, 2> expected = fresh.solve();
    REQUIRE(expected.stationarity_scale == gradient_scale(problem, x1));
    step_budget_solver warm{lbfgsb2{}, problem, problem.initial_point(), scaled};
    warm.solve();
    warm.reset(x1);
    check_same_judgement(warm.solve(), expected);
    warm.reset_clear(x1);
    check_same_solve(warm.solve(), expected);
}

TEST_CASE("a constrained solve rescales on reset and reset_clear as fresh construction does, and solves as it does after reset_clear", "[scaled_stationarity]")
{
    const hs071<> problem;
    const Eigen::Vector4d x1{{1.5, 4.5, 4.0, 1.5}};
    step_budget_solver fresh{nw_sqp4{}, problem, x1, scaled};
    const solve_result<double, 4> expected = fresh.solve();
    REQUIRE(expected.stationarity_scale == gradient_scale(problem, x1));
    step_budget_solver warm{nw_sqp4{}, problem, problem.initial_point(), scaled};
    warm.solve();
    warm.reset(x1);
    check_same_judgement(warm.solve(), expected);
    warm.reset_clear(x1);
    check_same_solve(warm.solve(), expected);
}

TEST_CASE("the caller's mode wins on step, step_n and an explicit solve", "[scaled_stationarity]")
{
    const rosenbrock<double, 2> problem;
    const double start = gradient_scale(problem, problem.initial_point());
    step_budget_solver stored_scaled{lbfgsb2{}, problem, problem.initial_point(), scaled};
    CHECK(stored_scaled.step().stationarity_scale == start);
    step_budget_solver stored_absolute{lbfgsb2{}, problem, problem.initial_point(), absolute};
    CHECK(stored_absolute.step().stationarity_scale == 1.0);
    step_budget_solver chunk_scaled{lbfgsb2{}, problem, problem.initial_point(), absolute};
    CHECK(chunk_scaled.step_n(1, scaled).stationarity_scale == start);

    step_budget_solver overridden{lbfgsb2{}, problem, problem.initial_point(), scaled};
    step_budget_solver raw{lbfgsb2{}, problem, problem.initial_point(), absolute};
    const solve_result<double, 2> o = overridden.solve(absolute);
    CHECK(o.stationarity_scale == 1.0);
    check_same_solve(o, raw.solve(absolute));

    step_budget_solver lifted{lbfgsb2{}, problem, problem.initial_point(), absolute};
    CHECK(lifted.solve(scaled).stationarity_scale == start);
}

TEST_CASE("byrd_lbfgsb is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs038<> problem;
    CHECK(reported_scale(byrd_lbfgsb_policy<>{}, problem) == start_scale_of(problem));
}

TEST_CASE("nw_sqp is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs071<> problem;
    CHECK(reported_scale(nw_sqp_policy<>{}, problem) == start_scale_of(problem));
}

TEST_CASE("filter_nw_sqp is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs071<> problem;
    CHECK(reported_scale(filter_nw_sqp_policy<>{}, problem) == start_scale_of(problem));
}

TEST_CASE("kraft_slsqp is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs071<> problem;
    CHECK(reported_scale(kraft_slsqp_policy<>{}, problem) == start_scale_of(problem));
}

TEST_CASE("filter_slsqp is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs071<> problem;
    CHECK(reported_scale(filter_slsqp_policy<>{}, problem) == start_scale_of(problem));
}

TEST_CASE("tr_sqp is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs071<> problem;
    CHECK(reported_scale(tr_sqp_policy<double, dynamic_dimension, sqp_mode::fast>{}, problem) == start_scale_of(problem));
}

TEST_CASE("filter_trsqp is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs071<> problem;
    CHECK(reported_scale(filter_trsqp_policy<double, dynamic_dimension, sqp_mode::fast>{}, problem) == start_scale_of(problem));
}

TEST_CASE("mma is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs076<> problem;
    CHECK(reported_scale(mma_policy<double, 4>{}, problem) == start_scale_of(problem));
}

TEST_CASE("ccsa_quadratic is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs076<> problem;
    CHECK(reported_scale(ccsa_quadratic_policy<double, 4>{}, problem) == start_scale_of(problem));
}

TEST_CASE("gcmma is judged on its start gradient's scale", "[scaled_stationarity][families]")
{
    const hs076<> problem;
    CHECK(reported_scale(gcmma_policy<double, 4>{}, problem) == start_scale_of(problem));
}

TEST_CASE("projected_gn is judged on the scale of J^T r at its start", "[scaled_stationarity][families]")
{
    const cases::bounded_rosenbrock_ls2 problem;
    CHECK(reported_scale(projected_gn_policy<>{}, problem) == least_squares_scale(problem));
}

TEST_CASE("cobyla is judged on scale 1", "[scaled_stationarity][families]")
{
    const hs076<> problem;
    REQUIRE(start_scale_of(problem) > 1.0);
    CHECK(reported_scale(cobyla_policy<>{}, problem) == 1.0);
}

TEST_CASE("cmaes is judged on scale 1", "[scaled_stationarity][families]")
{
    const rosenbrock<double, 2> problem;
    REQUIRE(start_scale_of(problem) > 1.0);
    CHECK(reported_scale(seeded(cmaes_policy<>{}), problem) == 1.0);
    restarting_policy<cmaes_policy<>> restarting;
    restarting.options.inner.seed = 7;
    CHECK(reported_scale(restarting, problem) == 1.0);
}

TEST_CASE("isres is judged on scale 1", "[scaled_stationarity][families]")
{
    const hs076<> problem;
    REQUIRE(start_scale_of(problem) > 1.0);
    CHECK(reported_scale(seeded(isres_policy<>{}), problem) == 1.0);
}

// The reference objective is ten times hs071's, so that k * s0 stays within [1, cap] for both factors.
TEST_CASE("an objective scaled by k scales the start scale by k and keeps the verdict", "[scaled_stationarity][invariance]")
{
    const scaled_hs071 reference_problem{10.0, 1.0};
    const Eigen::Vector4d x0 = reference_problem.initial_point();
    const double s0 = gradient_scale(reference_problem, x0);
    step_budget_solver reference{nw_sqp_policy<>{}, reference_problem, x0, scaled};
    const solve_result<double, 4> expected = reference.solve();
    REQUIRE(expected.stationarity_scale == s0);
    REQUIRE(first_order_claim(expected.status));
    for(const double k : {1e-2, 8.0})
    {
        INFO("k = " << k);
        REQUIRE(k * s0 >= 1.0);
        REQUIRE(k * s0 <= convergence_defaults<double>::stationarity_scale_cap);
        const scaled_hs071 problem{10.0 * k, 1.0};
        step_budget_solver solver{nw_sqp_policy<>{}, problem, x0, scaled};
        const solve_result<double, 4> result = solver.solve();
        CHECK(within_ulps(result.stationarity_scale, k * s0));
        CHECK(first_order_claim(result.status) == first_order_claim(expected.status));
    }
}

TEST_CASE("an objective and rows scaled by k keep the verdict while k times the violation stays feasible", "[scaled_stationarity][invariance]")
{
    const scaled_hs071 reference_problem{10.0, 1.0};
    const Eigen::Vector4d x0 = reference_problem.initial_point();
    step_budget_solver reference{nw_sqp_policy<>{}, reference_problem, x0, scaled};
    const solve_result<double, 4> expected = reference.solve();
    REQUIRE(first_order_claim(expected.status));
    for(const double k : {1e-2, 1e2})
    {
        INFO("k = " << k);
        REQUIRE(k * expected.constraint_violation <= scaled.feasibility_tolerance_in_force());
        const scaled_hs071 problem{10.0 * k, k};
        step_budget_solver solver{nw_sqp_policy<>{}, problem, x0, scaled};
        CHECK(first_order_claim(solver.solve().status) == first_order_claim(expected.status));
    }
}

TEST_CASE("a single-run multistart is judged on its start's scale, and an explicit absolute solve on 1", "[scaled_stationarity][multistart]")
{
    const rosenbrock<double, 2> problem;
    multistart_policy<lbfgsb2> policy;
    policy.options.max_restarts = 0;
    step_budget_solver solver{policy, problem, problem.initial_point(), scaled};
    CHECK(solver.solve().stationarity_scale == start_scale_of(problem));
    step_budget_solver overridden{policy, problem, problem.initial_point(), scaled};
    CHECK(overridden.solve(absolute).stationarity_scale == 1.0);
}

TEST_CASE("a multistart reports the scale of the start of the run it returns", "[scaled_stationarity][multistart]")
{
    const two_basins problem;
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(2, 1.5);
    multistart_policy<lbfgsb_policy<>> policy;
    policy.options.max_restarts = 3;
    std::vector<double> member_scales{gradient_scale(problem, x0)};
    for(std::uint32_t k = 0; k < policy.options.max_restarts; ++k)
        member_scales.push_back(gradient_scale(problem, detail::halton_to_bounds<double>(k, 2, problem.lower_bounds(), problem.upper_bounds())));
    REQUIRE(std::ranges::find(member_scales, 1.0) == member_scales.end());
    step_budget_solver solver{policy, problem, x0, scaled};
    const solve_result<double, dynamic_dimension> result = solver.solve();
    REQUIRE(result.x.maxCoeff() < 0.0);
    CHECK(std::ranges::find(member_scales, result.stationarity_scale) != member_scales.end());
    CHECK(result.stationarity_scale != member_scales.front());
}

TEST_CASE("a member stall admitted on the member's scale is not refused by the solve", "[scaled_stationarity][multistart]")
{
    multistart_policy<steep_flat_member> policy;
    policy.options.max_restarts = 0;
    policy.options.stall_budget_per_restart = 3u;
    const test::line<double> problem{};
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(1, 3.0);
    step_budget_solver<multistart_policy<steep_flat_member>, dynamic_dimension, test::line<double>> opted_in{policy, problem, x0, scaled};
    step_budget_solver<multistart_policy<steep_flat_member>, dynamic_dimension, test::line<double>> raw{policy, problem, x0, absolute};
    const solve_result<double, dynamic_dimension> result = opted_in.solve();
    CHECK(result.status == solver_status::stalled);
    CHECK(result.stationarity_scale == 500.0);
    CHECK(raw.solve().status == solver_status::objective_stalled);
}

TEST_CASE("a solver group reports its best member's scale", "[scaled_stationarity][group]")
{
    const rosenbrock<> problem{.n = 2};
    const Eigen::VectorXd x0{{-1.2, 1.0}};
    basic_solver_group<round_robin_schedule, dynamic_dimension, rosenbrock<>, lbfgsb_policy<>, byrd_lbfgsb_policy<>> group{problem, x0, scaled};
    const solve_result<double, dynamic_dimension> result = group.solve();
    CHECK(result.stationarity_scale == gradient_scale(problem, x0));
    CHECK(group.results()[0].stationarity_scale == gradient_scale(problem, x0));
    CHECK(group.results()[1].stationarity_scale == gradient_scale(problem, x0));
}

TEST_CASE("a multistart driver reports the scale of the run its state holds", "[scaled_stationarity][multistart]")
{
    const rosenbrock<double, 2> problem;
    multistart_policy<lbfgsb2> single;
    single.options.max_restarts = 0;
    step_budget_solver solver{single, problem, problem.initial_point(), scaled};
    CHECK(solver.stationarity_scale() == start_scale_of(problem));
    const double reported = solver.solve().stationarity_scale;
    CHECK(solver.stationarity_scale() == reported);
    time_budget_solver timed{single, problem, problem.initial_point(), timed_scaled()};
    CHECK(timed.stationarity_scale() == start_scale_of(problem));

    const two_basins basins;
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(2, 1.5);
    multistart_policy<lbfgsb_policy<>> several;
    several.options.max_restarts = 3;
    step_budget_solver restarted{several, basins, x0, scaled};
    CHECK(restarted.stationarity_scale() == gradient_scale(basins, x0));
    const double returned = restarted.solve().stationarity_scale;
    REQUIRE(returned != gradient_scale(basins, x0));
    CHECK(restarted.stationarity_scale() == returned);
}

TEST_CASE("a restarting driver reports the scale of the run its state holds", "[scaled_stationarity][restarting]")
{
    const rosenbrock<double, 2> problem;
    step_budget_solver solver{restarting_policy<lbfgsb2>{}, problem, problem.initial_point(), scaled};
    CHECK(solver.stationarity_scale() == start_scale_of(problem));
    const double reported = solver.solve().stationarity_scale;
    CHECK(solver.stationarity_scale() == reported);
}

TEST_CASE("a solver group reports a multistart member's returned run on that run's own scale", "[scaled_stationarity][group][multistart]")
{
    using multistart = multistart_policy<lbfgsb_policy<>>;
    const two_basins problem;
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(2, 1.5);
    multistart::options_type multistart_opts;
    multistart_opts.max_restarts = 3;
    multistart alone_policy;
    alone_policy.options = multistart_opts;
    step_budget_solver alone{alone_policy, problem, x0, scaled};
    const double returned = alone.solve().stationarity_scale;
    REQUIRE(returned != gradient_scale(problem, x0));
    basic_solver_group<round_robin_schedule, dynamic_dimension, two_basins, multistart, lbfgsb_policy<>> group{problem, x0, scaled, std::tuple{multistart_opts, lbfgsb_policy<>::options_type{}}};
    const solve_result<double, dynamic_dimension> result = group.solve();
    REQUIRE(result.x.maxCoeff() < 0.0);
    CHECK(group.results()[0].stationarity_scale == returned);
    CHECK(group.results()[1].stationarity_scale == gradient_scale(problem, x0));
    CHECK(result.stationarity_scale == returned);
}

TEST_CASE("an augmented-Lagrangian driver reports its captured scale after a solve", "[scaled_stationarity][augmented_lagrangian]")
{
    const hs071<> problem;
    step_budget_solver solver{al_lbfgsb{}, problem, problem.initial_point(), scaled};
    const double reported = solver.solve().stationarity_scale;
    CHECK(reported == start_scale_of(problem));
    CHECK(solver.stationarity_scale() == reported);
}

TEST_CASE("an augmented-Lagrangian solve is judged on its start gradient's scale, as are its inner solves", "[scaled_stationarity][augmented_lagrangian]")
{
    const hs071<> mixed;
    step_budget_solver on_mixed{al_lbfgsb{}, mixed, mixed.initial_point(), scaled};
    CHECK(on_mixed.solve().stationarity_scale == start_scale_of(mixed));
    CHECK(on_mixed.state().ctx->inner_solver->stationarity_scale() == start_scale_of(mixed));
    const Eigen::Vector4d x1{{1.5, 4.5, 4.0, 1.5}};
    on_mixed.reset(x1);
    CHECK(on_mixed.solve().stationarity_scale == gradient_scale(mixed, x1));
    on_mixed.reset_clear(x1);
    CHECK(on_mixed.solve().stationarity_scale == gradient_scale(mixed, x1));

    const hs076<> inequality;
    step_budget_solver on_inequality{al_lbfgsb{}, inequality, inequality.initial_point(), scaled};
    CHECK(on_inequality.solve().stationarity_scale == start_scale_of(inequality));
}

TEST_CASE("an augmented-Lagrangian solve evaluates no added gradient for its scale", "[scaled_stationarity][augmented_lagrangian]")
{
    const counting<hs071_vectors> problem;
    const Eigen::Vector4d x1{{1.5, 4.5, 4.0, 1.5}};
    step_budget_solver solver{al_lbfgsb{}, problem, problem.initial_point(), scaled};
    solver.reset(x1);
    solver.reset_clear(problem.initial_point());
    CHECK(problem.gradient_calls == 0u);

    const counting<hs071_vectors> raw_problem;
    step_budget_solver raw{al_lbfgsb{}, raw_problem, raw_problem.initial_point(), absolute};
    const solve_result<double, 4> overridden = solver.solve(absolute);
    const solve_result<double, 4> unscaled = raw.solve();
    check_same_solve(overridden, unscaled);
    CHECK(overridden.function_evaluations == unscaled.function_evaluations);
    CHECK(problem.gradient_calls == raw_problem.gradient_calls);
}

TEST_CASE("an augmented-Lagrangian solve in one-step chunks matches one solve", "[scaled_stationarity][augmented_lagrangian]")
{
    const hs071<> problem;
    step_budget_solver whole{al_lbfgsb{}, problem, problem.initial_point(), scaled};
    step_budget_solver chunked{al_lbfgsb{}, problem, problem.initial_point(), scaled};
    solve_result<double, 4> last = chunked.step_n(1);
    for(std::uint32_t chunk = 1; last.status == solver_status::budget_exhausted && chunk < scaled.max_iterations; ++chunk)
        last = chunked.step_n(1);
    check_same_solve(last, whole.solve());
}

TEST_CASE("an augmented-Lagrangian solve under an explicit absolute mode judges itself and its inner solves on 1", "[scaled_stationarity][augmented_lagrangian]")
{
    const hs071<> problem;
    step_budget_solver solver{al_lbfgsb{}, problem, problem.initial_point(), scaled};
    CHECK(solver.solve(absolute).stationarity_scale == 1.0);
    CHECK(solver.state().ctx->inner_solver->stationarity_scale() == 1.0);
}

TEST_CASE("an augmented-Lagrangian start gradient that is not finite gives scale 1 and is never replaced", "[scaled_stationarity][augmented_lagrangian]")
{
    counting<hs071_vectors> problem;
    problem.first_gradient_infinite = true;
    step_budget_solver solver{al_lbfgsb{}, problem, problem.initial_point(), scaled};
    CHECK(solver.solve().stationarity_scale == 1.0);

    counting<hs071_vectors> direct;
    direct.first_gradient_infinite = true;
    al_lbfgsb policy;
    auto s = policy.init(direct, Eigen::VectorXd(direct.initial_point()), scaled);
    policy.step(s);
    policy.step(s);
    REQUIRE(direct.gradient_calls > 1u);
    CHECK(std::isinf(*s.start_gradient_inf));
    CHECK(detail::start_scale<double>(s, solver_status::running) == 1.0);
}

TEST_CASE("an augmented-Lagrangian inner solve that evaluates no start gradient leaves scale 1", "[scaled_stationarity][augmented_lagrangian]")
{
    const sum_row problem;
    step_budget_solver solver{augmented_lagrangian_policy<displaced_gradient_policy>{}, problem, Eigen::VectorXd{{3.0, -4.0}}, scaled};
    CHECK(solver.step().stationarity_scale == 1.0);
    CHECK(solver.step().stationarity_scale == 1.0);
}
