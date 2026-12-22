#include "argmin/detail/active_set_qp.h"

#include "argmin/options/qp_options.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>

using argmin::detail::qp_status;
using solver_type = argmin::detail::active_set_qp_solver<double>;

namespace
{

// min 0.5 x^T G x + d^T x over the m_eq leading rows of A x = b and the others of A x >= b.
struct qp
{
    Eigen::MatrixXd G;
    Eigen::VectorXd d;
    Eigen::MatrixXd A;
    Eigen::VectorXd b;
    Eigen::Index m_eq;
};

solver_type::result_type solve_from(const qp& p, const Eigen::VectorXd& x0, const argmin::qp_options<double>& opts = {})
{
    const Eigen::Index m_in = p.A.rows() - p.m_eq;
    solver_type solver(static_cast<std::int32_t>(x0.size()), static_cast<std::int32_t>(p.A.rows()));
    return solver.solve(p.G, p.d, p.A.topRows(p.m_eq), p.b.head(p.m_eq), p.A.bottomRows(m_in), p.b.tail(m_in), x0, opts);
}

bool violates_a_row(const qp& p, const Eigen::VectorXd& x)
{
    const Eigen::VectorXd slack = p.A * x - p.b;
    return slack.minCoeff() < -0.5 || slack.head(p.m_eq).cwiseAbs().sum() > 0.5;
}

// The KKT conditions of a convex QP (N&W 2e eq. 16.37), sufficient for x to be the minimizer.
void check_kkt(const qp& p, const solver_type::result_type& r, double tol)
{
    REQUIRE(r.lambda.size() == p.A.rows());
    const Eigen::Index m_in = p.A.rows() - p.m_eq;
    const Eigen::VectorXd slack = p.A * r.x - p.b;
    const Eigen::VectorXd stationarity = p.G * r.x + p.d - p.A.transpose() * r.lambda;
    CHECK(stationarity.cwiseAbs().maxCoeff() <= tol);
    CHECK(slack.head(p.m_eq).cwiseAbs().sum() <= tol);
    CHECK(slack.tail(m_in).minCoeff() >= -tol);
    CHECK(r.lambda.tail(m_in).minCoeff() >= -tol);
    CHECK(slack.tail(m_in).cwiseProduct(r.lambda.tail(m_in)).cwiseAbs().maxCoeff() <= tol);
}

// The apex (0, 0, 0) of a pyramid of eight rows a^T x >= 0, five more than its dimension.
Eigen::MatrixXd pyramid_rows()
{
    return Eigen::MatrixXd{{1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}, {-1.0, 0.0, 1.0}, {0.0, -1.0, 1.0}, {1.0, 1.0, 2.0}, {-1.0, 1.0, 2.0}, {-1.0, -1.0, 2.0}, {1.0, -1.0, 2.0}};
}

}

TEST_CASE("active_set_qp_solver returns the KKT multipliers of every row kind from starts that violate them", "[qp][dual]")
{
    // min 0.5 ||x||^2 over x1 + x2 + x3 = 4, x1 >= 2.5 and 0 <= x <= (3, 0.5, 3) is solved by (2.5, 0.5, 1): x = A^T lambda
    // gives 1 on the equality row, 1.5 on the inequality row, 0.5 on the upper bound of x2 and 0 on the other bounds.
    const Eigen::VectorXd expected{{1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0}};
    const std::array<Eigen::VectorXd, 4> starts{Eigen::VectorXd{{0.0, 0.0, 0.0}}, Eigen::VectorXd{{5.0, 5.0, 5.0}}, Eigen::VectorXd{{-3.0, 2.0, 5.0}},
                                                Eigen::VectorXd{{2.0, 1.0, 1.0}}};
    for(const Eigen::VectorXd& x0 : starts)
    {
        CAPTURE(x0[0], x0[1], x0[2]);
        solver_type solver(3, 2 + 2 * 3);
        const auto r = solver.solve(Eigen::MatrixXd::Identity(3, 3).eval(), Eigen::VectorXd::Zero(3).eval(), Eigen::MatrixXd{{1.0, 1.0, 1.0}}, Eigen::VectorXd{{4.0}},
                                    Eigen::MatrixXd{{1.0, 0.0, 0.0}}, Eigen::VectorXd{{2.5}}, Eigen::VectorXd::Zero(3).eval(), Eigen::VectorXd{{3.0, 0.5, 3.0}}, x0);
        REQUIRE(r.status == qp_status::optimal);
        CHECK((r.x - Eigen::Vector3d(2.5, 0.5, 1.0)).cwiseAbs().maxCoeff() <= 1e-12);
        REQUIRE(r.lambda.size() == expected.size());
        CHECK((r.lambda - expected).cwiseAbs().maxCoeff() <= 1e-12);
    }
}

TEST_CASE("active_set_qp_solver terminates at a degenerate vertex it restores its start to", "[qp][working-set][dual]")
{
    // The gradient at the apex is d, a nonnegative combination of the rows, so the apex is the minimizer.
    const qp p{Eigen::MatrixXd::Identity(3, 3), Eigen::VectorXd{{1.0, 0.5, 4.0}}, pyramid_rows(), Eigen::VectorXd::Zero(8), 0};
    const std::array<Eigen::VectorXd, 4> starts{Eigen::VectorXd{{0.0, 0.0, -2.0}}, Eigen::VectorXd{{3.0, -1.0, 0.0}}, Eigen::VectorXd{{-2.0, -2.0, -1.0}},
                                                Eigen::VectorXd{{1.0, 4.0, 1.0}}};
    for(const Eigen::VectorXd& x0 : starts)
    {
        CAPTURE(x0[0], x0[1], x0[2]);
        REQUIRE(violates_a_row(p, x0));
        const auto r = solve_from(p, x0, argmin::qp_options<double>{.max_iterations = 50});
        REQUIRE(r.status == qp_status::optimal);
        CHECK(r.x.cwiseAbs().maxCoeff() <= 1e-12);
        check_kkt(p, r, 1e-12);
    }
}

TEST_CASE("active_set_qp_solver leaves the degenerate vertex it restores its start to for the optimum", "[qp][working-set][dual]")
{
    // Projecting (0, 0, -2) lands on the apex, where every row is active. The minimizer lies on the face -x1 + x3 = 0,
    // (1, 0, 1) for G = I and d = (-2, 0, 0): x + d = (-1, 0, 1) is that row with multiplier 1.
    const qp p{Eigen::MatrixXd::Identity(3, 3), Eigen::VectorXd{{-2.0, 0.0, 0.0}}, pyramid_rows(), Eigen::VectorXd::Zero(8), 0};
    const Eigen::VectorXd x0{{0.0, 0.0, -2.0}};
    REQUIRE(violates_a_row(p, x0));
    const auto r = solve_from(p, x0, argmin::qp_options<double>{.max_iterations = 50});
    REQUIRE(r.status == qp_status::optimal);
    CHECK((r.x - Eigen::Vector3d(1.0, 0.0, 1.0)).cwiseAbs().maxCoeff() <= 1e-12);
    check_kkt(p, r, 1e-12);
}

TEST_CASE("active_set_qp_solver restores a start onto redundant parallel rows and an equality row", "[qp][working-set][dual]")
{
    // x1 + x2 + x3 = 1 with x1 >= 0 stated three times at different norms and x2 >= 0 twice; the minimizer is (0, 0, 1).
    const Eigen::MatrixXd A{{1.0, 1.0, 1.0}, {1.0, 0.0, 0.0}, {3.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 5.0, 0.0}};
    const qp p{2.0 * Eigen::MatrixXd::Identity(3, 3), Eigen::VectorXd{{4.0, 3.0, -1.0}}, A, Eigen::VectorXd{{1.0, 0.0, 0.0, 0.0, 0.0, 0.0}}, 1};
    const std::array<Eigen::VectorXd, 3> starts{Eigen::VectorXd{{-2.0, -1.0, 0.0}}, Eigen::VectorXd{{4.0, -3.0, 0.0}}, Eigen::VectorXd{{-1.0, 1.0, 5.0}}};
    for(const Eigen::VectorXd& x0 : starts)
    {
        CAPTURE(x0[0], x0[1], x0[2]);
        REQUIRE(violates_a_row(p, x0));
        const auto r = solve_from(p, x0, argmin::qp_options<double>{.max_iterations = 50});
        REQUIRE(r.status == qp_status::optimal);
        CHECK((r.x - Eigen::Vector3d(0.0, 0.0, 1.0)).cwiseAbs().maxCoeff() <= 1e-12);
        check_kkt(p, r, 1e-12);
    }
}
