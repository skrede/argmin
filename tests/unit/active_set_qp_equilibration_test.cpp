#include "equality_qp_fixtures.h"

#include "argmin/detail/active_set_qp.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>

using argmin::detail::qp_status;
using argmin::detail::active_set_qp_solver;
using argmin::equality_qp::landing_only;
using argmin::equality_qp::solve_scaled;

TEST_CASE("active_set_qp_solver does not report infeasible nonsingular equality rows with a row of small norm", "[qp]")
{
    const Eigen::MatrixXd A{{1.0, 0.0}, {0.0, 1.0}};
    for(const Eigen::VectorXd& x0 : {Eigen::VectorXd{{0.0, 0.0}}, Eigen::VectorXd{{1e10, 0.5}}})
    {
        const auto r = solve_scaled<double>(A, Eigen::VectorXd{{1e10, 1.0}}, Eigen::VectorXd{{1e-17, 1.0}}, x0);
        CHECK(r.status != qp_status::infeasible);
    }
}

TEST_CASE("active_set_qp_solver does not report infeasible nonsingular equality rows with a row of small norm in single precision", "[qp]")
{
    const Eigen::MatrixXf A{{1.0f, 0.0f}, {0.0f, 1.0f}};
    for(const Eigen::VectorXf& x0 : {Eigen::VectorXf{{0.0f, 0.0f}}, Eigen::VectorXf{{1e5f, 0.5f}}})
    {
        const auto r = solve_scaled<float>(A, Eigen::VectorXf{{1e5f, 1.0f}}, Eigen::VectorXf{{1e-8f, 1.0f}}, x0);
        CHECK(r.status != qp_status::infeasible);
    }
}

TEST_CASE("active_set_qp_solver lands on nonsingular equality rows with a row of small norm", "[qp]")
{
    const Eigen::MatrixXd A{{1.0, 0.0}, {0.0, 1.0}};
    for(const Eigen::VectorXd& x0 : {Eigen::VectorXd{{0.0, 0.0}}, Eigen::VectorXd{{1e10, 0.5}}})
    {
        const auto r = solve_scaled<double>(A, Eigen::VectorXd{{1e10, 1.0}}, Eigen::VectorXd{{1e-17, 1.0}}, x0, landing_only<double>());
        CHECK(r.primal_feasible);
        CHECK(std::abs(r.x[0] - 1e10) <= 1e-2);
        CHECK(std::abs(r.x[1] - 1.0) <= 1e-12);
    }
    const auto f = solve_scaled<float>(Eigen::MatrixXf{{1.0f, 0.0f}, {0.0f, 1.0f}}, Eigen::VectorXf{{1e5f, 1.0f}}, Eigen::VectorXf{{1e-8f, 1.0f}},
                                       Eigen::VectorXf{{0.0f, 0.0f}}, landing_only<float>());
    CHECK(f.primal_feasible);
    CHECK(std::abs(f.x[0] - 1e5f) <= 0.1f);
    CHECK(std::abs(f.x[1] - 1.0f) <= 1e-6f);
}

TEST_CASE("active_set_qp_solver judges nonsingular equality rows alike whatever their norms", "[qp]")
{
    const Eigen::MatrixXd A{{1.0, 2.0, 0.0}, {0.0, 1.0, -1.0}, {1.0, 0.0, 1.0}};
    const Eigen::VectorXd b{{1.0, 2.0, 3.0}};
    for(const double s : {1e-18, 1e-9, 1.0, 1e9, 1e18})
    {
        CAPTURE(s);
        for(const Eigen::VectorXd& x0 : {Eigen::VectorXd{{0.1, 0.2, 0.3}}, Eigen::VectorXd{{1e6, -1e6, 1e6}}})
        {
            CHECK(solve_scaled<double>(A, b, Eigen::VectorXd{{s, 1.0, 1.0}}, x0).status != qp_status::infeasible);
            CHECK(solve_scaled<double>(A, b, Eigen::VectorXd{{1.0, s, 1.0 / s}}, x0).status != qp_status::infeasible);
            CHECK(solve_scaled<double>(A, b, Eigen::VectorXd{{s, 1.0, 1.0}}, x0, landing_only<double>()).primal_feasible);
        }
    }
}

TEST_CASE("active_set_qp_solver reports infeasible at once, at the as-given minimum-norm point, rows whose scaled right-hand side overflows", "[qp]")
{
    const auto r = solve_scaled<double>(Eigen::MatrixXd{{1e-300, 0.0}, {0.0, 1.0}}, Eigen::VectorXd{{1e10, 1.0}}, Eigen::VectorXd::Ones(2),
                                        Eigen::VectorXd::Zero(2));
    CHECK(r.status == qp_status::infeasible);
    CHECK(r.iterations == 0);
    CHECK_FALSE(r.primal_feasible);
    CHECK(r.x[0] == 0.0);
    CHECK(std::abs(r.x[1] - 1.0) <= 1e-12);
    const auto f = solve_scaled<float>(Eigen::MatrixXf{{1e-30f, 0.0f}, {0.0f, 1.0f}}, Eigen::VectorXf{{1e10f, 1.0f}}, Eigen::VectorXf::Ones(2),
                                       Eigen::VectorXf::Zero(2));
    CHECK(f.status == qp_status::infeasible);
    CHECK(f.iterations == 0);
    CHECK(f.x.allFinite());
}

TEST_CASE("active_set_qp_solver does not iterate from an equality landing that overflows", "[qp]")
{
    const auto r = solve_scaled<double>(Eigen::MatrixXd{{1e308, 1.0}, {0.0, 1.0}}, Eigen::VectorXd{{1e308, 1.0}}, Eigen::VectorXd::Ones(2),
                                        Eigen::VectorXd::Zero(2));
    CHECK(r.status == qp_status::unverified);
    CHECK(r.iterations == 0);
    CHECK_FALSE(r.primal_feasible);
}

TEST_CASE("active_set_qp_solver holds a zero or subnormal equality row to its right-hand side beside a row of small norm", "[qp]")
{
    const Eigen::MatrixXd A{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    const Eigen::VectorXd scale{{1.0, 1e-17, 1.0}};
    const Eigen::VectorXd x0{{0.0, 0.0, 0.0}};
    CHECK(solve_scaled<double>(A, Eigen::VectorXd{{0.0, 1e10, 1.0}}, scale, x0).status != qp_status::infeasible);
    const auto r = solve_scaled<double>(A, Eigen::VectorXd{{1e-3, 1e10, 1.0}}, scale, x0);
    CHECK(r.status == qp_status::infeasible);
    CHECK_FALSE(r.primal_feasible);
    const Eigen::VectorXd subnormal{{1e-310, 1e-17, 1.0}};
    CHECK(solve_scaled<double>(Eigen::MatrixXd::Identity(3, 3), Eigen::VectorXd{{0.0, 1e10, 1.0}}, subnormal, x0).status != qp_status::infeasible);
}

TEST_CASE("active_set_qp_solver judges equality rows as given and equilibrated", "[qp]")
{
    const Eigen::MatrixXd small_row{{1e-17, 0.0}, {0.0, 1.0}};
    const Eigen::VectorXd b{{1e-7, 1.0}};
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(2);
    const Eigen::VectorXd x0{{0.0, 0.0}};
    CHECK(solve_scaled<double>(small_row, b, ones, x0).status != qp_status::infeasible);
    const auto landed = solve_scaled<double>(small_row, b, ones, x0, landing_only<double>());
    CHECK(std::abs(landed.x[0] - 1e10) <= 1e-2);
    CHECK(std::abs(landed.x[1] - 1.0) <= 1e-12);
    const auto within = solve_scaled<double>(Eigen::MatrixXd{{1.0, 0.0}, {1e-17, 0.0}}, Eigen::VectorXd{{1.0, 2e-17}}, ones, x0);
    REQUIRE(within.status == qp_status::optimal);
    CHECK(std::abs(within.x[0] - 1.0) <= 1e-12);
}

// Ranked as given, the working-set scan drops the unit row beside the row of norm 1e-17, and the vertex multiplier solve
// drops the small row; both decisions are retried on equilibrated rows.
TEST_CASE("active_set_qp_solver solves nonsingular equality rows with a row of small norm", "[qp]")
{
    active_set_qp_solver<double> solver(2, 2);
    const auto r = solver.solve(Eigen::MatrixXd::Identity(2, 2).eval(), Eigen::VectorXd::Zero(2), Eigen::MatrixXd{{1e-17, 0.0}, {0.0, 1.0}}, Eigen::VectorXd{{1e-7, 1.0}},
                                Eigen::MatrixXd(0, 2), Eigen::VectorXd(0), Eigen::VectorXd::Zero(2));
    CHECK(solver.retried_on_equilibrated_rows());
    CHECK(r.status == qp_status::optimal);
    CHECK(r.primal_feasible);
    CHECK(std::abs(r.x[0] - 1e10) <= 1e-2);
    CHECK(std::abs(r.x[1] - 1.0) <= 1e-12);
    CHECK(std::abs(1e-17 * r.lambda[0] - 1e10) <= 1e-2);
    CHECK(std::abs(r.lambda[1] - 1.0) <= 1e-12);
}

TEST_CASE("active_set_qp_solver solves nonsingular equality rows with a row of small norm in single precision", "[qp]")
{
    active_set_qp_solver<float> solver(2, 2);
    const auto r = solver.solve(Eigen::MatrixXf::Identity(2, 2).eval(), Eigen::VectorXf::Zero(2), Eigen::MatrixXf{{1e-8f, 0.0f}, {0.0f, 1.0f}}, Eigen::VectorXf{{1e-3f, 1.0f}},
                                Eigen::MatrixXf(0, 2), Eigen::VectorXf(0), Eigen::VectorXf::Zero(2));
    CHECK(solver.retried_on_equilibrated_rows());
    CHECK(r.status == qp_status::optimal);
    CHECK(r.primal_feasible);
    CHECK(std::abs(r.x[0] - 1e5f) <= 0.1f);
    CHECK(std::abs(r.x[1] - 1.0f) <= 1e-6f);
    CHECK(std::abs(1e-8f * r.lambda[0] - 1e5f) <= 0.1f);
    CHECK(std::abs(r.lambda[1] - 1.0f) <= 1e-6f);
}

TEST_CASE("active_set_qp_solver does not retry a solve verified on the rows as given", "[qp]")
{
    active_set_qp_solver<double> solver(2, 2);
    const auto r = solver.solve(Eigen::MatrixXd::Identity(2, 2).eval(), Eigen::VectorXd{{-1.0, -1.0}}, Eigen::MatrixXd{{1.0, 1.0}}, Eigen::VectorXd{{1.5}},
                                Eigen::MatrixXd{{-1.0, 0.0}}, Eigen::VectorXd{{-0.5}}, Eigen::VectorXd{{0.0, 1.5}});
    CHECK(r.status == qp_status::optimal);
    CHECK(r.iterations > 0);
    CHECK_FALSE(solver.retried_on_equilibrated_rows());
    CHECK(std::abs(r.x[0] - 0.5) <= 1e-12);
    CHECK(std::abs(r.x[1] - 1.0) <= 1e-12);
}
