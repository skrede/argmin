#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/qp_terminal_verification.h"

#include "argmin/qp/dense_admm_qp.h"

#include "argmin/options/qp_options.h"
#include "argmin/options/dense_qp_options.h"

#include <Eigen/Core>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <cstddef>
#include <cstdint>

using Catch::Approx;
using argmin::detail::qp_status;
using solver_type = argmin::detail::active_set_qp_solver<double>;

namespace
{

// A double integrator (nx 2, nu 1, dt 0.1) over horizon 5 in the dense MPC layout z = [x_0 .. x_5, u_0 .. u_4]: the
// initial state and the dynamics are 12 equality rows and |u| <= 0.5. Step k moves the initial state and the position
// reference, so the previous solution violates the initial-state rows of the next step.
struct mpc_step
{
    explicit mpc_step(std::int32_t k)
        : G(Eigen::MatrixXd::Zero(17, 17)), d(Eigen::VectorXd::Zero(17)), A_eq(Eigen::MatrixXd::Zero(12, 17)), b_eq(Eigen::VectorXd::Zero(12)),
          lo(Eigen::VectorXd::Constant(17, -1e3)), hi(Eigen::VectorXd::Constant(17, 1e3))
    {
        const double ref = 0.05 * static_cast<double>(k);
        A_eq(0, 0) = 1.0;
        A_eq(1, 1) = 1.0;
        b_eq[0] = 1.0 + 0.25 * static_cast<double>((k % 3) - 1);
        b_eq[1] = (k % 2) != 0 ? 0.1 : -0.1;
        for(std::int32_t t = 0; t < 5; ++t)
            add_stage(t);
        for(std::int32_t i = 0; i < 12; ++i)
            G(i, i) = i >= 10 ? 10.0 : 1.0;
        for(std::int32_t t = 0; t <= 5; ++t)
            d[2 * t] = -(t == 5 ? 10.0 : 1.0) * ref;
    }

    void add_stage(std::int32_t t)
    {
        const double dt = 0.1;
        const std::int32_t r = 2 + 2 * t, x = 2 * t, u = 12 + t;
        A_eq(r, x + 2) = 1.0;
        A_eq(r, x) = -1.0;
        A_eq(r, x + 1) = -dt;
        A_eq(r, u) = -0.5 * dt * dt;
        A_eq(r + 1, x + 3) = 1.0;
        A_eq(r + 1, x + 1) = -1.0;
        A_eq(r + 1, u) = -dt;
        G(u, u) = 0.1;
        lo[u] = -0.5;
        hi[u] = 0.5;
    }

    double objective(const Eigen::VectorXd& z) const { return 0.5 * z.dot(G * z) + d.dot(z); }

    Eigen::MatrixXd G;
    Eigen::VectorXd d;
    Eigen::MatrixXd A_eq;
    Eigen::VectorXd b_eq;
    Eigen::VectorXd lo;
    Eigen::VectorXd hi;
};

// The same step through the operator-splitting solver at a tight tolerance, an independent reference for the optimum.
Eigen::VectorXd admm_reference(const mpc_step& s)
{
    Eigen::MatrixXd A(29, 17);
    A << s.A_eq, Eigen::MatrixXd::Identity(17, 17);
    Eigen::VectorXd l(29), u(29);
    l << s.b_eq, s.lo;
    u << s.b_eq, s.hi;
    argmin::dense_qp_options<double> opts;
    opts.eps_abs = 1e-12;
    opts.eps_rel = 1e-12;
    opts.max_iterations = 200000;
    argmin::dense_admm_qp_solver<double> admm(17, 29);
    const auto r = admm.solve(s.G, s.d, A, l, u, opts);
    REQUIRE(r);
    REQUIRE(r->status == argmin::qp_solve_status::solved);
    return r->x;
}

}

TEST_CASE("active_set_qp_solver reaches the optimum from a warm start that violates the moved initial-state rows", "[qp]")
{
    // Optimal objectives of steps 2 and 4: a working set kept from the unrestored start stops short of both.
    const std::array<double, 2> expected{8.88993987751737, 3.92678562057194};
    solver_type solver(17, 12 + 2 * 17);
    solver_type::result_type out;
    Eigen::VectorXd start = Eigen::VectorXd::Zero(17);
    for(std::int32_t k = 0; k < 6; ++k)
    {
        const mpc_step s(k);
        solver.solve_into(s.G, s.d, s.A_eq, s.b_eq, Eigen::MatrixXd(0, 17), Eigen::VectorXd(0), s.lo, s.hi, start, argmin::qp_options<double>{}, out);
        start = out.x;
        CAPTURE(k);
        REQUIRE(out.status == qp_status::optimal);
        CHECK((out.x - admm_reference(s)).cwiseAbs().maxCoeff() <= 1e-8);
        if(k == 2 || k == 4)
            CHECK(s.objective(out.x) == Approx(expected[static_cast<std::size_t>(k / 2 - 1)]).epsilon(1e-12));
    }
}

TEST_CASE("active_set_qp_solver drops the rows active only at a start that violates its equality row", "[qp]")
{
    // min 0.5 x^T [[4, 1], [1, 2]] x + x0 + x1 on x0 + x1 = 1 and 0 <= x <= 0.7 is solved by (0.3, 0.7). From a start
    // on a lower bound, the restored point (0.5, 0.5) leaves that bound slack.
    const Eigen::MatrixXd G{{4.0, 1.0}, {1.0, 2.0}};
    for(const Eigen::VectorXd& x0 : {Eigen::VectorXd{{0.0, 0.0}}, Eigen::VectorXd{{0.0, 0.3}}})
    {
        solver_type solver(2, 1 + 2 * 2);
        const auto r = solver.solve(G, Eigen::VectorXd{{1.0, 1.0}}, Eigen::MatrixXd{{1.0, 1.0}}, Eigen::VectorXd{{1.0}}, Eigen::MatrixXd(0, 2), Eigen::VectorXd(0),
                                    Eigen::VectorXd::Zero(2).eval(), Eigen::VectorXd::Constant(2, 0.7).eval(), x0);
        CAPTURE(x0[0], x0[1]);
        REQUIRE(r.status == qp_status::optimal);
        CHECK((r.x - Eigen::Vector2d(0.3, 0.7)).cwiseAbs().maxCoeff() <= 1e-12);
    }
}

TEST_CASE("terminal verification rejects a positive multiplier on a slack inequality row", "[qp][qp_kkt]")
{
    // The equality x1 = 1, then the inequality x2 >= 1, at x = (1, 1.5): g = (-1, 1) equals A^T lambda for
    // lambda = (-1, 1), but the inequality row carrying the multiplier is slack.
    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(2, 2);
    const Eigen::VectorXd b{{1.0, 1.0}};
    const Eigen::VectorXd x{{1.0, 1.5}};
    Eigen::VectorXd scratch(2);
    const auto holds = [&](const Eigen::VectorXd& g, const Eigen::VectorXd& lambda) {
        return argmin::detail::terminal_kkt_holds(A, b, Eigen::MatrixXd::Zero(2, 2), g, x, x, g, lambda, 1, 2, tol, scratch);
    };
    CHECK_FALSE(holds(Eigen::VectorXd{{-1.0, 1.0}}, Eigen::VectorXd{{-1.0, 1.0}}));
    CHECK(holds(Eigen::VectorXd{{-1.0, 0.0}}, Eigen::VectorXd{{-1.0, 0.0}}));
}
