#include "argmin/detail/active_set_qp.h"

#include "argmin/qp/dense_active_set_qp.h"

#include "argmin/options/qp_options.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>

using argmin::detail::qp_status;
using solver_type = argmin::detail::active_set_qp_solver<double>;

namespace
{

// min (x0 - 1)^2 + (x1 - 2.5)^2 over the five rows of the textbook active-set example, from the feasible vertex (2, 0);
// solved by (1.4, 1.7) after several working-set changes.
solver_type::result_type solve_textbook_example(std::uint32_t max_iterations)
{
    Eigen::MatrixXd A_in(5, 2);
    A_in << 1.0, -2.0, -1.0, -2.0, -1.0, 2.0, 1.0, 0.0, 0.0, 1.0;
    solver_type solver(2, 5);
    argmin::qp_options<> opts;
    opts.max_iterations = max_iterations;
    return solver.solve(2.0 * Eigen::MatrixXd::Identity(2, 2), Eigen::VectorXd{{-2.0, -5.0}}, Eigen::MatrixXd(0, 2), Eigen::VectorXd(0),
                        A_in, Eigen::VectorXd{{-2.0, -6.0, -2.0, 0.0, 0.0}}, Eigen::VectorXd{{2.0, 0.0}}, opts);
}

// A start of magnitude 1e9 on the row 0.3 x0 + 0.7 x1 + 1.1 x2 = 0: the step to the minimizer near zero cancels, so the
// landed point misses the row by rounding of order 1e9 epsilon, far above the sqrt(epsilon) floor relative to |x| ~ 0.
Eigen::VectorXd start_on_row()
{
    const Eigen::Vector3d a(0.3, 0.7, 1.1);
    const Eigen::Vector3d direction(1.37, -0.91, 0.53);
    return 1e9 * (direction - a * (a.dot(direction) / a.squaredNorm()));
}

// Five equality rows, then three narrow two-sided rows, whose only common points have |x| ~ 1e9 while |A x| stays near
// 3e4; P = F F^T is shifted as the fuzz target builds it. A least-distance move that long misses a row by far more than
// tol, within the componentwise terminal band, and the loop holds a working row at the residual it entered with.
struct far_feasible_rows
{
    far_feasible_rows()
        : G(8, 8), q{{-64.0, -256.0, 464.0, 464.0, 0.00390625, 0.0, 0.0, 0.0}}, A(8, 8),
          l{{-53.578125, -53.125, -53.125, 1802.875, -29685.1875, -29726.125, -0.2421875, -14586.56640625}},
          u{{-53.578125, -53.125, -53.125, 1802.875, -29685.1875, -29621.125, 0.24609375, -14586.53125}}, A_in(6, 8), b_in(6)
    {
        const double c = -0.0849609375;
        Eigen::MatrixXd F(8, 8);
        F << -64, 0, 0, c, c, 0, -64, -64,
            -464, 0, 0, c, c, 0, -64, 0,
            464, 0, 0, c, c, 0, -64, 0,
            1, 0, 0, c, 0, 0, -64, 0,
            0, 0, -0.00390625, c, 1, 0, -64, 0,
            0.01171875, 0, c, c, 0, 0, -64, 0,
            0, 0, c, c, 0, 0, -64, 0,
            0, 0, c, c, 0.0048828125, 1, -64, 0;
        A << 0, 0, 0, 0, c, 0.00390625, 0.0068359375, -64,
            0, -5.125, 0.015625, c, c, 0, 0, -64,
            0, -64, 0, c, c, 0, 0, -64,
            0.0009765625, -256, 0, c, c, 0, 4, -64,
            0, 0.001953125, 0, c, c, 0, -64, -0.0625,
            1, -0.244140625, 0, c, c, 0, -64, 0,
            8, 0.078125, 0, c, c, 0, -64, 0,
            0.00390625, 0, 0, c, -236, 0, -64, 0;
        const Eigen::MatrixXd gram = F * F.transpose();
        G = 0.5 * (gram + gram.transpose());
        G.diagonal().array() += 1e-2 * (1.0 + G.diagonal().maxCoeff());
        A_in << A.bottomRows(3), -A.bottomRows(3);
        b_in << l.tail(3), -u.tail(3);
    }

    Eigen::MatrixXd G;
    Eigen::VectorXd q;
    Eigen::MatrixXd A;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
    Eigen::MatrixXd A_in;
    Eigen::VectorXd b_in;
};

}

TEST_CASE("active_set_qp_solver reports max_iterations only when it reaches its iteration cap", "[qp]")
{
    const auto capped = solve_textbook_example(1);
    CHECK(capped.status == qp_status::max_iterations);
    CHECK(capped.iterations == 1);
    CHECK(capped.primal_feasible);

    const auto solved = solve_textbook_example(200);
    REQUIRE(solved.status == qp_status::optimal);
    CHECK((solved.x - Eigen::Vector2d(1.4, 1.7)).cwiseAbs().maxCoeff() <= 1e-12);
    CHECK(solved.primal_feasible);
}

TEST_CASE("active_set_qp_solver reports unverified for an early stop its terminal check rejects", "[qp]")
{
    solver_type solver(3, 1);
    const auto r = solver.solve(Eigen::MatrixXd::Identity(3, 3).eval(), Eigen::VectorXd::Zero(3).eval(), Eigen::MatrixXd{{0.3, 0.7, 1.1}},
                                Eigen::VectorXd{{0.0}}, Eigen::MatrixXd(0, 3), Eigen::VectorXd(0), start_on_row());
    CHECK(r.status == qp_status::unverified);
    CHECK(r.iterations < 200);
    CHECK_FALSE(r.primal_feasible);
}

TEST_CASE("active_set_qp_solver reports a start it cannot restore as not primal feasible", "[qp]")
{
    solver_type solver(1, 2);
    const auto r = solver.solve(Eigen::MatrixXd::Identity(1, 1).eval(), Eigen::VectorXd::Zero(1).eval(), Eigen::MatrixXd(0, 1),
                                Eigen::VectorXd(0), Eigen::MatrixXd{{1.0}, {-1.0}}, Eigen::VectorXd{{1.0, 0.0}}, Eigen::VectorXd{{0.5}});
    CHECK(r.status == qp_status::infeasible);
    CHECK_FALSE(r.primal_feasible);
}

TEST_CASE("dense_active_set_qp_solver reports solved_inaccurate when its inner solve stops unverified", "[qp]")
{
    argmin::dense_active_set_qp_solver<double> solver(3, 1);
    REQUIRE_FALSE(solver.warm_start(start_on_row(), Eigen::VectorXd(0)).has_value());
    argmin::dense_active_set_qp_options<double> opts;
    opts.tolerance = 1e-12;
    const Eigen::VectorXd zero{{0.0}};
    const auto r = solver.solve(Eigen::MatrixXd::Identity(3, 3), Eigen::VectorXd::Zero(3), Eigen::MatrixXd{{0.3, 0.7, 1.1}}, zero, zero, opts);
    REQUIRE(r.has_value());
    CHECK(r->status == argmin::qp_solve_status::solved_inaccurate);
    CHECK(r->iterations < static_cast<int>(opts.max_iterations));
}

TEST_CASE("active_set_qp_solver refines a restored start the least-distance move leaves outside a row", "[qp]")
{
    const far_feasible_rows p;
    for(const Eigen::VectorXd& x0 : {Eigen::VectorXd{{0.0, 0.0, 0.0, -64.0, -64.0, 464.0, 464.0, 1.0}}, Eigen::VectorXd::Zero(8).eval()})
    {
        solver_type solver(8, 11);
        const auto r = solver.solve(p.G, p.q, p.A.topRows(5), p.l.head(5), p.A_in, p.b_in, x0, argmin::qp_options<double>{});
        const Eigen::VectorXd ax = p.A * r.x;
        CAPTURE(x0[3]);
        CHECK(r.status == qp_status::optimal);
        CHECK((p.l - ax).cwiseMax(ax - p.u).cwiseMax(0.0).maxCoeff() <= 1e-6 * (1.0 + ax.cwiseAbs().maxCoeff()));
    }
}
