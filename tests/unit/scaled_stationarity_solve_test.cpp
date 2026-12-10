#include "cases/case_problems.h"

#include "argmin/solver/options.h"
#include "argmin/solver/lm_policy.h"
#include "argmin/solver/bobyqa_policy.h"
#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"
#include "argmin/result/solve_result.h"

#include "argmin/test_functions/rosenbrock.h"
#include "argmin/test_functions/hock_schittkowski.h"

#include "argmin/options/convergence_defaults.h"
#include "argmin/options/stationarity_scaling.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <cstdint>
#include <algorithm>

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

TEST_CASE("the default options solve exactly as the explicit absolute mode", "[scaled_stationarity]")
{
    const rosenbrock<double, 2> problem;
    step_budget_solver defaulted{lbfgsb2{}, problem, problem.initial_point(), solver_options<>{}};
    step_budget_solver raw{lbfgsb2{}, problem, problem.initial_point(), absolute};
    const solve_result<double, 2> d = defaulted.solve();
    const solve_result<double, 2> a = raw.solve();
    check_same_solve(d, a);
    CHECK(d.function_evaluations == a.function_evaluations);
    CHECK(d.stationarity_scale == 1.0);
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
