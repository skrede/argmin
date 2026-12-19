#include "cases/active_set_split_problem.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <algorithm>

using argmin::cases::active_set_solver;
using argmin::cases::fuzz_options;
using argmin::cases::split_problem;
using argmin::detail::qp_status;

namespace
{

// Rows whose only common points have |x| ~ 1e9 while |A x| stays near 3e4. A least-distance move that long misses a
// row by far more than tol, within the componentwise terminal band, and the loop holds a working row at that residual.
split_problem far_feasible_rows()
{
    const double c = -0.0849609375;
    const Eigen::MatrixXd F{{-64, 0, 0, c, c, 0, -64, -64}, {-464, 0, 0, c, c, 0, -64, 0}, {464, 0, 0, c, c, 0, -64, 0},
                            {1, 0, 0, c, 0, 0, -64, 0}, {0, 0, -0.00390625, c, 1, 0, -64, 0}, {0.01171875, 0, c, c, 0, 0, -64, 0},
                            {0, 0, c, c, 0, 0, -64, 0}, {0, 0, c, c, 0.0048828125, 1, -64, 0}};
    const Eigen::MatrixXd A{{0, 0, 0, 0, c, 0.00390625, 0.0068359375, -64}, {0, -5.125, 0.015625, c, c, 0, 0, -64},
                            {0, -64, 0, c, c, 0, 0, -64}, {0.0009765625, -256, 0, c, c, 0, 4, -64},
                            {0, 0.001953125, 0, c, c, 0, -64, -0.0625}, {1, -0.244140625, 0, c, c, 0, -64, 0},
                            {8, 0.078125, 0, c, c, 0, -64, 0}, {0.00390625, 0, 0, c, -236, 0, -64, 0}};
    return {F, Eigen::VectorXd{{-64.0, -256.0, 464.0, 464.0, 0.00390625, 0.0, 0.0, 0.0}}, A,
            Eigen::VectorXd{{-53.578125, -53.125, -53.125, 1802.875, -29685.1875, -29726.125, -0.2421875, -14586.56640625}},
            Eigen::VectorXd{{-53.578125, -53.125, -53.125, 1802.875, -29685.1875, -29621.125, 0.24609375, -14586.53125}}};
}

// Three equality rows nearly dependent on x2 and x7 carry multipliers near 1e13, and from the origin the restored start
// admits the lower bound of row 2, of norm 464, by its distance while it is slack by 4e-4.
split_problem degenerate_multiplier_rows()
{
    const double inf = std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd F{{-64, 0, -0.25, 464, 0.0009765625, 0.04296875, 0, 0.01171875}, {464, 0, 0, 0.00390625, 0, 0.0380859375, 0, 0},
                            {464, -0.25, 0, 0, 1, -64, -64, 0.0009765625}, {1, -0.25, 0, 0, 8, -0.0625, -64, 0},
                            {0, -0.25, 0, 0, 0.00390625, 0, 464, 0}, {0.01171875, -0.25, 0, 0, 0, 0, 464, 0},
                            {0, -0.25, -64, 0, 0, 0, 1, 0}, {0.0009765625, -0.25, -256, 0, 0, 0, 0, 0}};
    const Eigen::MatrixXd A{{0.03125, 0, 0, 0.01171875, 0.015625, -64, -64, 0}, {0.00390625, 0, 0, 0, 1, 0, -256, 0},
                            {0.03125, 0, 0, 0.0009765625, 0, 0, 464, 0}, {0, 0, 0, 0, 0.01171875, 0, 464, 0.0009765625},
                            {0, 0, -64, 0, 0, 0, 0.00390625, 0}, {0.0029296875, 0, 464, 0, 0, 0, 0, 1},
                            {0, 0, 1, 0, 0, 0, 0, 8}, {0, 0, 0, 0, 0, 0, 0, 0.00390625}};
    return {F, Eigen::VectorXd{{0.015625, 1.0, 0.0, 0.01171875, 0.0, 0.0, 0.0, 0.0}}, A,
            Eigen::VectorXd{{10.6260986328125, -inf, 36.250041961669922, 36.250446319580078, -inf, -0.0625, 0.0, 0.0}},
            Eigen::VectorXd{{10.6260986328125, inf, inf, 36.250446319580078, 3.25030517578125, 0.0, 0.0, 0.0}}};
}

// Eight equality rows, exactly nonsingular but singular to working precision (condition near 4e15): the rows as given
// factor at rank 7 and miss by far more than tol, while their equilibrated factor reaches full rank. P plays no part.
split_problem near_singular_equalities()
{
    const Eigen::MatrixXd A{{0, -0.0849609375, 0, -64, 0, -256, 0, 1.5}, {0, -0.0849609375, 0, -64, 0, 464, 0, -41},
                            {0, 0, 0, -0.0625, 0, 464, 0, -64}, {0.0009765625, 1, 0, 0, 0, 0.00390625, 0, 0.453125},
                            {0, 0, 0, 0, 0, 0, 0, 0.0078125}, {1, 0, 0, 0, 0, 0, 0.015625, 0.03125},
                            {8, 0.0048828125, 1, 8, 0, 0, 1, 0.00390625}, {-0.0849609375, 0, -64, -64, -64, 0, 0, 0.03125}};
    const Eigen::VectorXd b{{0.0, 215296.0, 215296.0, 1.8125, 0.0, 0.015625, 1.0029296875, -0.1875}};
    return {Eigen::MatrixXd::Identity(8, 8), Eigen::VectorXd::Zero(8), A, b, b};
}

// Two nearly parallel rows, 6 and 7, differ by 0.0039 x_1, so every feasible point has |x| ~ 1e10 while |A x| stays near
// 6e4: the restoration cannot converge there, and a row it leaves violated by 11 sits inside its componentwise band.
split_problem cancelling_rows()
{
    const double c = -0.0849609375;
    const Eigen::MatrixXd F{{-64, 0, 0, 0, c, 0, -64, -64}, {-464, 0, c, 1, c, 0, -64, 0}, {464, -0.0732421875, c, 0, c, 0, -64, 0},
                            {1, 0, c, 0, -0.33984375, 0, -64, 0}, {0, 0, c, 0.0048828125, 1, 0, -64, 0}, {0.01171875, 0, c, c, 0, 0, -64, 0},
                            {0, 0, c, c, 0, 0, -64, 0}, {0, 0, c, c, 0.0048828125, 1, -64, 0}};
    const Eigen::MatrixXd A{{0, c, 0, -236, 0, -64, 0, -64}, {0, c, c, 0.00390625, 0.0068359375, -64, 0, -64}, {0, c, c, 0, 0, -64, 0, -64},
                            {0, c, c, 0, 0, -64, 0, -64}, {0, c, 0, 0, 4, -64, -64, -0.0625}, {0, -236, c, 0, -64, -0.0625, -64, 0},
                            {c, 0.00390625, c, 0, -64, 0, -64, 0}, {c, 0, c, 0, -64, 0, -64, 0}};
    return {F, Eigen::VectorXd{{-64.0, -256.0, 464.0, 464.0, 0.00390625, 0.0, 0.0, 0.0}}, A,
            Eigen::VectorXd{{-14657.0, -29761.6875, -29761.1103515625, -29761.0, -59648.0634765625, -25670.0, -0.2421875, -25600.00390625}},
            Eigen::VectorXd{{-14657.0, -29761.6875, -29760.9990234375, -29761.0, -59648.0634765625, -25565.0, 0.24609375, -25599.96875}}};
}

}

TEST_CASE("active_set_qp_solver refines a restored start the least-distance move leaves outside a row", "[qp]")
{
    const split_problem p = far_feasible_rows();
    for(const Eigen::VectorXd& x0 : {Eigen::VectorXd{{0.0, 0.0, 0.0, -64.0, -64.0, 464.0, 464.0, 1.0}}, Eigen::VectorXd::Zero(8).eval()})
    {
        const auto r = p.solve(x0);
        const Eigen::VectorXd ax = p.A * r.x;
        CAPTURE(x0[3]);
        CHECK(r.status == qp_status::optimal);
        CHECK((p.l - ax).cwiseMax(ax - p.u).cwiseMax(0.0).maxCoeff() <= fuzz_options().tolerance * (1.0 + ax.cwiseAbs().maxCoeff()));
    }
}

TEST_CASE("active_set_qp_solver claims optimal only with every significant multiplier on an active row", "[qp][qp_kkt]")
{
    const split_problem p = degenerate_multiplier_rows();
    const auto r = p.solve(Eigen::VectorXd::Zero(8));
    CHECK(r.status != qp_status::infeasible);
    CHECK((r.status != qp_status::optimal || argmin::cases::complementary(p, r, fuzz_options().tolerance)));
}

TEST_CASE("active_set_qp_solver reports rows infeasible only with a Farkas certificate", "[qp][qp_certificate]")
{
    const split_problem p = near_singular_equalities();
    const auto r = p.solve(Eigen::VectorXd::Zero(8));
    CHECK((r.status != qp_status::infeasible || argmin::cases::farkas_certified(p, r, fuzz_options().tolerance)));
}

TEST_CASE("active_set_qp_solver claims optimal only within a band its rounding explains", "[qp][qp_kkt]")
{
    const split_problem p = cancelling_rows();
    const auto r = p.solve(Eigen::VectorXd{{0.0, 0.0, 0.0, -64.0, -64.0, 464.0, 464.0, 1.015625}});
    CHECK(r.status != qp_status::infeasible);
    CHECK((r.status != qp_status::optimal || argmin::cases::within_oracle_band(p, r, fuzz_options().tolerance)));
}

TEST_CASE("active-set projection judges a large start by its backward error", "[qp][qp_rank]")
{
    // One consistent row through the origin, so the minimizer of 0.5 ||x||^2 is x = 0. From a start of magnitude s the
    // step that cancels it leaves a residual of order epsilon s, which the landed x ~ 0 alone cannot account for. Past
    // about 1e9 that residual exceeds ten times tol (1 + |A x|), so the point is not claimed.
    const Eigen::MatrixXd G = Eigen::MatrixXd::Identity(3, 3);
    const Eigen::MatrixXd A_eq{{0.3, 0.7, 1.1}};
    const Eigen::VectorXd direction{{1.37, -0.91, 0.53}};
    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    const auto solve = [&](double scale) {
        active_set_solver solver(3, 1);
        return solver.solve(G, Eigen::VectorXd::Zero(3), A_eq, Eigen::VectorXd::Zero(1), Eigen::MatrixXd(0, 3), Eigen::VectorXd(0), scale * direction);
    };
    for(const double scale : {1e5, 1e6, 1e8})
    {
        CAPTURE(scale);
        const auto result = solve(scale);
        CHECK(result.status == qp_status::optimal);
        CHECK(result.primal_feasible);
        CHECK(result.x.lpNorm<Eigen::Infinity>() < 1e-12 * scale);
        CHECK(std::abs(A_eq.row(0).dot(result.x)) <= 10.0 * tol);
    }
    for(const double scale : {1e9, 1e10, 1e12})
        CHECK(solve(scale).status == qp_status::unverified);
}

TEST_CASE("active_set_qp_solver claims a large minimizer whose gradient cancels within its rounding", "[qp][qp_kkt]")
{
    // The unconstrained minimizer c = 1e8 (1.3, -0.7) lies on the row, so x = c, where g = G c + d vanishes up to
    // rounding of order epsilon |G| |c|, above a band on the norms of g and A^T lambda.
    const Eigen::MatrixXd G{{2.0, 0.6}, {0.6, 1.0}};
    const Eigen::VectorXd c = 1e8 * Eigen::VectorXd{{1.3, -0.7}};
    const Eigen::VectorXd d = -G * c;
    const Eigen::MatrixXd A_eq{{1.0, 1.0}};
    const Eigen::VectorXd b_eq{{A_eq.row(0).dot(c)}};
    active_set_solver solver(2, 1);
    const auto r = solver.solve(G, d, A_eq, b_eq, Eigen::MatrixXd(0, 2), Eigen::VectorXd(0), Eigen::VectorXd{{0.5e8, 0.1e8}});
    REQUIRE(r.status == qp_status::optimal);
    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    const double ax = A_eq.row(0).dot(r.x);
    const Eigen::VectorXd gx = G * r.x;
    const Eigen::VectorXd aty = A_eq.transpose() * r.lambda.head(1);
    CHECK(std::abs(ax - b_eq[0]) <= 10.0 * tol * (1.0 + std::abs(ax)));
    CHECK((gx + d - aty).cwiseAbs().maxCoeff() <= 10.0 * tol * (1.0 + std::max({gx.cwiseAbs().maxCoeff(), d.cwiseAbs().maxCoeff(), aty.cwiseAbs().maxCoeff()})));
    CHECK((r.x - c).cwiseAbs().maxCoeff() <= 1e-12 * c.cwiseAbs().maxCoeff());
}
