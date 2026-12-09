#include "argmin/detail/lagrangian.h"
#include "argmin/detail/kkt_residual.h"

#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <algorithm>

using namespace argmin;

namespace
{

constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();

bool same(double a, double b)
{
    return (std::isnan(a) && std::isnan(b)) || a == b;
}

struct mixed_rows
{
    Eigen::Vector<double, 2> grad_f;
    Eigen::Matrix<double, 1, 2> J_eq;
    Eigen::Matrix<double, 2, 2> J_ineq;
    Eigen::Vector<double, 1> lambda_eq;
    Eigen::Vector<double, 2> mu_ineq;
    Eigen::Vector<double, 1> c_eq;
    Eigen::Vector<double, 2> c_ineq;
};

mixed_rows mixed(const Eigen::Vector<double, 2>& mu_ineq)
{
    return {Eigen::Vector<double, 2>{{1.0, 3.0}}, Eigen::Matrix<double, 1, 2>{{1.0, 0.0}}, Eigen::Matrix<double, 2, 2>{{0.0, 1.0}, {1.0, 1.0}},
            Eigen::Vector<double, 1>{{0.5}},      mu_ineq,                               Eigen::Vector<double, 1>{{-0.375}},
            Eigen::Vector<double, 2>{{-0.5, 2.0}}};
}

// The composite exactly as written in kkt_residual.h, leg by leg, so a NaN survives or drops as it does there.
double replicated_composite(const mixed_rows& p)
{
    Eigen::Vector<double, 2> grad_L = p.grad_f;
    grad_L.noalias() -= p.J_eq.transpose() * p.lambda_eq;
    grad_L.noalias() -= p.J_ineq.transpose() * p.mu_ineq;
    const double stationarity = grad_L.lpNorm<Eigen::Infinity>();
    const double primal_eq = p.c_eq.lpNorm<Eigen::Infinity>();
    double primal_ineq = 0.0;
    double dual_feas = 0.0;
    double complementarity = 0.0;
    for(Eigen::Index i = 0; i < 2; ++i)
    {
        primal_ineq = std::max(primal_ineq, std::max(-p.c_ineq[i], 0.0));
        dual_feas = std::max(dual_feas, std::max(-p.mu_ineq[i], 0.0));
        complementarity = std::max(complementarity, std::abs(p.mu_ineq[i] * p.c_ineq[i]));
    }
    return std::max(stationarity, std::max({primal_eq, primal_ineq, dual_feas, complementarity}));
}

detail::kkt_parts<double> raw(const mixed_rows& p)
{
    return detail::kkt_residual<double, 2, 1, 2>(p.grad_f, p.J_eq, p.J_ineq, p.lambda_eq, p.mu_ineq, p.c_eq, p.c_ineq);
}

}

TEST_CASE("the primal group is the composite's primal-feasibility legs", "[kkt_parts]")
{
    const mixed_rows p = mixed(Eigen::Vector<double, 2>{{1.5, -0.25}});
    const detail::kkt_parts<double> k = raw(p);
    CHECK(k.primal == detail::primal_feasibility_inf(p.c_eq, p.c_ineq));
    CHECK(k.primal == 0.5);
    CHECK(k.residual == 1.75);

    const Eigen::Vector2d x(0.0, 0.0);
    const Eigen::Vector2d lower(-10.0, -10.0);
    const Eigen::Vector2d upper(10.0, 10.0);
    const detail::kkt_parts<double> box = detail::kkt_residual<double, 2, 1, 2>(p.grad_f, p.J_eq, p.J_ineq, p.lambda_eq, p.mu_ineq, p.c_eq, p.c_ineq, x, lower, upper);
    CHECK(box.primal == k.primal);
    CHECK(box.residual == k.residual);
}

TEST_CASE("a NaN multiplier leaves the composite as its unchanged expression gives it", "[kkt_parts]")
{
    const mixed_rows dual_first = mixed(Eigen::Vector<double, 2>{{not_a_number, -0.25}});
    CHECK(same(raw(dual_first).residual, replicated_composite(dual_first)));
    CHECK(raw(dual_first).primal == 0.5);

    const mixed_rows dual_last = mixed(Eigen::Vector<double, 2>{{1.5, not_a_number}});
    CHECK(same(raw(dual_last).residual, replicated_composite(dual_last)));
    CHECK(raw(dual_last).primal == 0.5);

    const Eigen::Vector<double, 1> c_eq{{0.0}};
    const Eigen::Vector<double, 2> mu{{not_a_number, -0.5}};
    const Eigen::Vector<double, 2> c_ineq{{1.0, 0.25}};
    const detail::kkt_parts<double> legs = detail::kkt_feasibility_legs<double, 1, 2>(mu, c_eq, c_ineq);
    CHECK(legs.residual == 0.5);
    CHECK(legs.primal == 0.0);
}

TEST_CASE("the box stays out of the primal group", "[kkt_parts]")
{
    const Eigen::Vector2d grad_f(1.0, 0.0);
    const Eigen::Matrix<double, 0, 2> J_eq;
    const Eigen::Matrix<double, 1, 2> J_ineq{{0.0, 1.0}};
    const Eigen::Vector<double, 0> none;
    const Eigen::Vector<double, 1> mu{{0.0}};
    const Eigen::Vector<double, 1> c_ineq{{1.0}};
    const Eigen::Vector2d x(2.0, 0.0);
    const Eigen::Vector2d lower(-1.0, -1.0);
    const Eigen::Vector2d upper(1.0, 1.0);
    const detail::kkt_parts<double> k = detail::kkt_residual<double, 2, 0, 1>(grad_f, J_eq, J_ineq, none, mu, none, c_ineq, x, lower, upper);
    CHECK(k.primal == 0.0);
    CHECK(k.residual > 0.0);
}

TEST_CASE("a problem without rows has no primal group", "[kkt_parts]")
{
    const Eigen::Vector2d grad_f(0.5, -2.0);
    const Eigen::Matrix<double, 0, 2> J;
    const Eigen::Vector<double, 0> none;
    const detail::kkt_parts<double> k = detail::kkt_residual<double, 2, 0, 0>(grad_f, J, J, none, none, none, none);
    CHECK(k.primal == 0.0);
    CHECK(k.residual == 2.0);
}

TEST_CASE("an SQP step reports the primal group beside the composite", "[kkt_parts]")
{
    hs071<> problem;
    const auto x0 = problem.initial_point();
    step_budget_solver solver{nw_sqp_policy<double, dynamic_dimension>{}, problem, x0, solver_options{}};
    for(int i = 0; i < 5 && solver.status() == solver_status::running; ++i)
    {
        const step_result<double> r = solver.step();
        REQUIRE(r.kkt_residual.has_value());
        REQUIRE(r.kkt_primal_residual.has_value());
        CHECK(*r.kkt_primal_residual == r.constraint_violation);
        CHECK(*r.kkt_residual >= *r.kkt_primal_residual);
    }
}
