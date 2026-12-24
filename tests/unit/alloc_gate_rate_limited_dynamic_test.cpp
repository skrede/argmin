#include "alloc_gate_support.h"
#include "alloc_gate_nmpc_fixture.h"

#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_slsqp_policy.h"
#include "argmin/solver/filter_nw_sqp_policy.h"
#include "argmin/solver/augmented_lagrangian_policy.h"

#include "argmin/result/step_result.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <set>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace
{

using argmin::alloc_gate::nmpc_layout;
using argmin::alloc_gate::nmpc_pendulum;
using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::sqp_gate_opts;
using argmin::alloc_gate::window_counts;

struct plant
{
    double angle;
    double velocity;
    double input;

    void advance(double u)
    {
        const double p = angle;
        angle += nmpc_pendulum::dt * velocity;
        velocity += nmpc_pendulum::dt * (u - std::sin(p));
        input = u;
    }
};

// ctrlpp's du_max rows on the pendulum: limit -/+ (u_k - u_{k-1}) >= 0, u_{-1} the input the plant last received.
struct rate_limited_pendulum : nmpc_pendulum
{
    static constexpr double limit = 0.15;

    std::reference_wrapper<const plant> now;

    std::int32_t num_inequality() const { return 2 * layout.horizon; }

    template <typename Values>
    void constraints(const Eigen::VectorXd& z, Values& c) const
    {
        nmpc_pendulum::constraints(z, c);
        c[0] = z[0] - now.get().angle;
        c[1] = z[1] - now.get().velocity;
        for(std::int32_t k = 0; k < layout.horizon; ++k)
        {
            const double change = z[layout.input(k)] - (k > 0 ? z[layout.input(k - 1)] : now.get().input);
            c[num_equality() + 2 * k] = limit - change;
            c[num_equality() + 2 * k + 1] = limit + change;
        }
    }

    template <typename Jacobian>
    void constraint_jacobian(const Eigen::VectorXd& z, Jacobian& J) const
    {
        nmpc_pendulum::constraint_jacobian(z, J);
        for(std::int32_t k = 0; k < layout.horizon; ++k)
        {
            for(std::int32_t side = 0; side < 2; ++side)
            {
                const double sign = side == 0 ? -1.0 : 1.0;
                J(num_equality() + 2 * k + side, layout.input(k)) = sign;
                if(k > 0)
                    J(num_equality() + 2 * k + side, layout.input(k - 1)) = -sign;
            }
        }
    }
};

struct loop_witness
{
    window_counts counts{0, 0};
    std::set<Eigen::Index> active_rows;
};

// A closed loop whose first unarmed ticks are not counted. The number of active rate rows, which sizes the multiplier
// estimate's factorization, changes along it.
template <typename Policy>
loop_witness closed_loop(std::int32_t ticks, std::int32_t budget, std::int32_t unarmed)
{
    plant state{1.0, 0.0, 0.0};
    const rate_limited_pendulum problem{{nmpc_layout{20}}, std::cref(state)};
    argmin::step_budget_solver<Policy, Eigen::Dynamic, rate_limited_pendulum> solver{Policy{}, problem, problem.initial_point(), sqp_gate_opts()};
    loop_witness w;
    for(std::int32_t tick = 0; tick < ticks; ++tick)
    {
        for(std::int32_t i = 0; i < budget; ++i)
        {
            argmin::step_result<double> r;
            const window_counts counts = run_armed([&] { r = solver.step(); });
            w.counts.eigen += tick < unarmed ? 0 : counts.eigen;
            w.counts.c += tick < unarmed ? 0 : counts.c;
            w.active_rows.insert((solver.state().c_ineq.array().abs() < 1e-8).count());
            if(r.policy_status.has_value())
                break;
        }
        const Eigen::VectorXd plan = solver.state().x;
        state.advance(plan[problem.layout.input(0)]);
        solver.reset(plan);
    }
    return w;
}

template <typename Policy>
void check_closed_loop_zero(std::int32_t ticks, std::int32_t budget, std::int32_t unarmed = 0)
{
    const loop_witness w = closed_loop<Policy>(ticks, budget, unarmed);
    CHECK(w.counts.eigen == 0);
    CHECK(w.counts.c == 0);
    CHECK(w.active_rows.size() > 1);
}

}

TEST_CASE("nw_sqp runs a rate-limited 62-variable loop without heap allocation", "[alloc-gate]")
{
    check_closed_loop_zero<argmin::nw_sqp_policy<double, Eigen::Dynamic>>(12, 8);
}

TEST_CASE("filter_nw_sqp runs a rate-limited 62-variable loop without heap allocation", "[alloc-gate]")
{
    check_closed_loop_zero<argmin::filter_nw_sqp_policy<double, Eigen::Dynamic>>(12, 8);
}

TEST_CASE("kraft_slsqp runs a rate-limited 62-variable loop without heap allocation", "[alloc-gate]")
{
    check_closed_loop_zero<argmin::kraft_slsqp_policy<double, Eigen::Dynamic>>(12, 8);
}

TEST_CASE("filter_slsqp runs a rate-limited 62-variable loop without heap allocation", "[alloc-gate]")
{
    check_closed_loop_zero<argmin::filter_slsqp_policy<double, Eigen::Dynamic>>(12, 8);
}

TEST_CASE("the augmented Lagrangian over lbfgsb runs a rate-limited 62-variable loop without heap allocation", "[alloc-gate]")
{
    // Its inner solver is built during the first solve.
    using lbfgsb = argmin::lbfgsb_policy<double, Eigen::Dynamic>;
    check_closed_loop_zero<argmin::augmented_lagrangian_policy<lbfgsb, Eigen::Dynamic>>(6, 60, 1);
}
