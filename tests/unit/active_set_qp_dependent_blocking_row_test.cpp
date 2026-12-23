#include "argmin/detail/active_set_qp.h"

#include "argmin/options/qp_options.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>

using argmin::detail::qp_status;

namespace
{

// min 0.5 x^T G x + d^T x over A_eq x = b_eq and A_in x >= b_in, started at a feasible vertex where more rows are active
// than there are variables. One of them depends on the rows the solver keeps, by coefficients that magnify rounding.
struct degenerate_vertex_qp
{
    Eigen::MatrixXd G;
    Eigen::VectorXd d;
    Eigen::MatrixXd A_eq;
    Eigen::VectorXd b_eq;
    Eigen::MatrixXd A_in;
    Eigen::VectorXd b_in;
    Eigen::VectorXd vertex;
};

// The KKT conditions of a convex QP (N&W 2e eq. 16.37), sufficient for x to be the minimizer.
void check_solved(const degenerate_vertex_qp& p)
{
    argmin::detail::active_set_qp_solver<double> solver(static_cast<std::int32_t>(p.d.size()), static_cast<std::int32_t>(p.A_eq.rows() + p.A_in.rows()));
    const auto r = solver.solve(p.G, p.d, p.A_eq, p.b_eq, p.A_in, p.b_in, p.vertex);
    CAPTURE(r.iterations);
    REQUIRE(r.status == qp_status::optimal);
    const Eigen::VectorXd y = r.lambda.head(p.A_eq.rows());
    const Eigen::VectorXd z = r.lambda.tail(p.A_in.rows());
    const Eigen::VectorXd slack = p.A_in * r.x - p.b_in;
    CHECK((p.G * r.x + p.d - p.A_eq.transpose() * y - p.A_in.transpose() * z).cwiseAbs().maxCoeff() <= 1e-10);
    CHECK((p.A_eq * r.x - p.b_eq).cwiseAbs().maxCoeff() <= 1e-10);
    CHECK(slack.minCoeff() >= -1e-10);
    CHECK(z.minCoeff() >= -1e-10);
    CHECK(slack.cwiseProduct(z).cwiseAbs().maxCoeff() <= 1e-10);
}

}

TEST_CASE("active_set_qp_solver does not cycle on a blocking row that depends on its working set", "[qp][working-set]")
{
    check_solved({Eigen::MatrixXd{{1, -1, 1, -1, 1, -1}, {-1, 2, -1, 1, -2, 0}, {1, -1, 2, -2, 2, 0}, {-1, 1, -2, 6, -2, -2}, {1, -2, 2, -2, 7, 1}, {-1, 0, 0, -2, 1, 8}},
                  Eigen::VectorXd{{-5, 5, -2, -5, 2, 3}}, Eigen::MatrixXd{{2, -2, 1, -2, -2, -1}}, Eigen::VectorXd{{0}},
                  Eigen::MatrixXd{{-1, -2, 2, -2, 2, 0}, {0, 0, -1, -2, 0, 1}, {-2, -2, 0, -1, 2, 2}, {0, -1, 0, -2, -2, 2}, {0, 2, 0, 0, 2, -1}, {-2, 0, 1, 0, 0, 2},
                                  {-1, -2, 0, 0, 1, -2}, {0, -1, 2, 0, 2, -1}, {2, -2, -2, 0, -1, 2}, {-2, -1, -1, -2, -1, 1}, {1, -2, 0, 1, 1, -1}, {-2, 1, 0, -1, -2, -2},
                                  {-1, 0, -1, -2, 2, -1}, {1, -2, -2, -2, 1, 2}, {1, -1, 2, 1, 0, -2}, {-2, 2, 0, -1, -2, -2}},
                  Eigen::VectorXd{{6, 2, 5, -3, 3, -3, 6, 4, 0, 1, 1, -4, 6, 4, -1, -5}}, Eigen::VectorXd{{0, -1, -1, -1, 2, -1}}});
}

TEST_CASE("active_set_qp_solver does not stop short of the optimum on a blocking row that depends on its working set", "[qp][working-set]")
{
    SECTION("two equality rows")
    {
        check_solved({Eigen::MatrixXd{{9, 3, -3, 0}, {3, 10, -4, 0}, {-3, -4, 11, 3}, {0, 0, 3, 10}}, Eigen::VectorXd{{4, 3, -2, -2}},
                      Eigen::MatrixXd{{1, -2, 2, -1}, {-2, -1, 2, 2}}, Eigen::VectorXd{{-6, -5}},
                      Eigen::MatrixXd{{-1, 1, -1, 1}, {1, 2, -1, -1}, {1, 2, -1, -1}, {0, 0, -1, 0}, {-1, -2, 0, 0}, {1, -2, 1, -1}, {-1, 0, 0, 1}, {-2, 2, 2, 2}},
                      Eigen::VectorXd{{3, 4, 4, 2, -2, -4, -2, -3}}, Eigen::VectorXd{{0, 1, -2, 0}}});
    }
    SECTION("three equality rows")
    {
        check_solved({Eigen::MatrixXd{{4, 0, 2, -2}, {0, 9, -3, -3}, {2, -3, 6, 2}, {-2, -3, 2, 4}}, Eigen::VectorXd{{-3, 0, -1, -1}},
                      Eigen::MatrixXd{{1, -2, 2, 1}, {-2, 0, 0, -1}, {2, 1, -1, 1}}, Eigen::VectorXd{{0, 0, 0}},
                      Eigen::MatrixXd{{1, -1, 2, -2}, {0, 0, 0, -1}, {2, 2, -1, -1}, {-2, 0, 0, 1}, {1, -1, 2, -2}, {2, 1, -1, 2}, {0, 1, 0, 2}, {-1, -1, 0, 2}, {-2, 0, -2, 2}},
                      Eigen::VectorXd{{-1, 0, -1, 0, -1, -2, -4, 0, -1}}, Eigen::VectorXd{{0, -1, -1, 0}}});
    }
}
