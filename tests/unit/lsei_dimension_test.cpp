#include "argmin/detail/lsei.h"

#include <Eigen/Core>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>

using Catch::Approx;
using namespace argmin::detail;

namespace
{

struct lsei_case
{
    lsei_case(std::int32_t variables, std::int32_t equalities, std::int32_t inequalities)
        : C(Eigen::MatrixXd::Zero(equalities, variables))
        , d(Eigen::VectorXd::Zero(equalities))
        , E(Eigen::MatrixXd::Identity(variables, variables))
        , f(Eigen::VectorXd::Zero(variables))
        , G(Eigen::MatrixXd::Zero(inequalities, variables))
        , h(Eigen::VectorXd::Zero(inequalities))
        , x(Eigen::VectorXd::Constant(variables, 7.0))
        , lambda_eq(Eigen::VectorXd::Constant(equalities, 7.0))
        , lambda_ineq(Eigen::VectorXd::Constant(inequalities, 7.0))
        , nnls_A(variables + 1, inequalities)
        , nnls_b(variables + 1)
        , nnls_x(inequalities)
        , nnls_w(inequalities)
        , n(variables)
        , m_eq(equalities)
        , m_ineq(inequalities)
    {
        ws.resize(n, m_eq, m_ineq);
    }

    std::int32_t solve() { return lsei<double, Eigen::Dynamic>(C, d, E, f, G, h, x, lambda_eq, lambda_ineq, ws, nnls_A, nnls_b, nnls_x, nnls_w, nnls_ws, n, m_eq, m_ineq); }

    Eigen::MatrixXd C;
    Eigen::VectorXd d;
    Eigen::MatrixXd E;
    Eigen::VectorXd f;
    Eigen::MatrixXd G;
    Eigen::VectorXd h;
    Eigen::VectorXd x;
    Eigen::VectorXd lambda_eq;
    Eigen::VectorXd lambda_ineq;
    Eigen::MatrixXd nnls_A;
    Eigen::VectorXd nnls_b;
    Eigen::VectorXd nnls_x;
    Eigen::VectorXd nnls_w;
    std::int32_t n;
    std::int32_t m_eq;
    std::int32_t m_ineq;
    lsei_workspace<double> ws;
    nnls_workspace<double> nnls_ws;
};

void set_overdetermined_rows(lsei_case& c)
{
    c.C << 1.0, 0.0, 0.0, 1.0, 1.0, 1.0;
    c.d << 1.0, 2.0, 3.0;
}

}

TEST_CASE("lsei reports more equality rows than variables as wrong dimensions", "[lsei]")
{
    lsei_case c(2, 3, 0);
    set_overdetermined_rows(c);
    CHECK(c.solve() == 2);
    CHECK(c.x == Eigen::VectorXd::Constant(2, 7.0));
    CHECK(c.lambda_eq == Eigen::VectorXd::Constant(3, 7.0));
}

TEST_CASE("lsei reports wrong dimensions before it reads the inequality block", "[lsei]")
{
    lsei_case c(2, 3, 1);
    set_overdetermined_rows(c);
    c.G << 1.0, 0.0;
    CHECK(c.solve() == 2);
    CHECK(c.x == Eigen::VectorXd::Constant(2, 7.0));
    CHECK(c.lambda_ineq == Eigen::VectorXd::Constant(1, 7.0));
}

TEST_CASE("lsei still solves a square equality block", "[lsei]")
{
    lsei_case c(2, 2, 0);
    c.C << 2.0, 0.0, 1.0, 1.0;
    c.d << 4.0, 5.0;
    CHECK(c.solve() == 1);
    CHECK(c.x[0] == Approx(2.0).margin(1e-12));
    CHECK(c.x[1] == Approx(3.0).margin(1e-12));
}
