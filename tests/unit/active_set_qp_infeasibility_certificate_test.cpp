#include "argmin/detail/active_set_qp.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>

using argmin::detail::qp_status;
using solver_type = argmin::detail::active_set_qp_solver<double>;

namespace
{

struct rows
{
    Eigen::MatrixXd A_eq;
    Eigen::VectorXd b_eq;
    Eigen::MatrixXd A_in;
    Eigen::VectorXd b_in;
};

// Farkas certificate of A_eq x = b_eq, A_in x >= b_in in the substrate's multiplier convention: a nonzero lambda
// with lambda_in >= 0, A^T lambda = 0 and b^T lambda > 0.
bool certifies(const rows& r, const Eigen::VectorXd& lambda)
{
    const auto m_eq = r.A_eq.rows();
    const auto m_in = r.A_in.rows();
    if(lambda.size() != m_eq + m_in || !lambda.allFinite())
        return false;
    const Eigen::VectorXd l_eq = lambda.head(m_eq);
    const Eigen::VectorXd l_in = lambda.tail(m_in);
    const double norm = lambda.cwiseAbs().maxCoeff();
    const Eigen::VectorXd aty = r.A_eq.transpose() * l_eq + r.A_in.transpose() * l_in;
    const double support = r.b_eq.dot(l_eq) + r.b_in.dot(l_in);
    return norm > 0.0 && (m_in == 0 || l_in.minCoeff() >= -1e-12 * norm) && aty.cwiseAbs().maxCoeff() <= 1e-12 * norm && support > 0.0;
}

void check_certificate(const rows& r, const Eigen::VectorXd& x0)
{
    const auto n = x0.size();
    const Eigen::MatrixXd G = 1.02 * Eigen::MatrixXd::Identity(n, n);
    const Eigen::VectorXd d = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
    solver_type solver(static_cast<std::int32_t>(n), static_cast<std::int32_t>(r.A_eq.rows() + r.A_in.rows()));
    const auto res = solver.solve(G, d, r.A_eq, r.b_eq, r.A_in, r.b_in, x0);
    REQUIRE(res.status == qp_status::infeasible);
    CHECK(certifies(r, res.lambda));
}

}

TEST_CASE("active_set_qp_solver certifies two inconsistent interval rows on one variable", "[qp][qp_certificate]")
{
    // 1.5 <= x <= 2.5 and -2.5 <= x <= -1.5 as four inequality rows, from the start 0 that violates two of them.
    const rows r{Eigen::MatrixXd(0, 1), Eigen::VectorXd(0), Eigen::MatrixXd{{1.0}, {-1.0}, {1.0}, {-1.0}},
                 Eigen::VectorXd{{1.5, -2.5, -2.5, 1.5}}};
    check_certificate(r, Eigen::VectorXd::Zero(1));
}

TEST_CASE("active_set_qp_solver certifies an inequality row the equality row fixes out of reach", "[qp][qp_certificate]")
{
    // 12 x1 = 0.046875 fixes x1 = 2^-8, and 2^-8 x1 in [4, 36] then needs x1 >= 1024.
    const rows r{Eigen::MatrixXd{{12.0, 0.0}}, Eigen::VectorXd{{0.046875}}, Eigen::MatrixXd{{0.00390625, 0.0}, {-0.00390625, 0.0}},
                 Eigen::VectorXd{{4.0, -36.0}}};
    check_certificate(r, Eigen::VectorXd::Zero(2));
}

TEST_CASE("active_set_qp_solver certifies inequality rows inconsistent on the equality manifold", "[qp][qp_certificate]")
{
    // On x1 = 0 the rows x1 + x2 >= 1 and x1 - x2 >= 0 need x2 >= 1 and x2 <= 0; the certificate needs an equality
    // multiplier to cancel the rows' x1 component.
    const rows r{Eigen::MatrixXd{{1.0, 0.0}}, Eigen::VectorXd{{0.0}}, Eigen::MatrixXd{{1.0, 1.0}, {1.0, -1.0}}, Eigen::VectorXd{{1.0, 0.0}}};
    check_certificate(r, Eigen::VectorXd::Zero(2));
}

TEST_CASE("active_set_qp_solver certifies inconsistent equality rows", "[qp][qp_certificate]")
{
    const rows r{Eigen::MatrixXd{{1.0, 1.0}, {2.0, 2.0}}, Eigen::VectorXd{{1.0, 3.0}}, Eigen::MatrixXd(0, 2), Eigen::VectorXd(0)};
    check_certificate(r, Eigen::VectorXd::Zero(2));
}
