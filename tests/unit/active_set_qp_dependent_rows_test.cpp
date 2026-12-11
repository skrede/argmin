#include "equality_qp_fixtures.h"

#include "argmin/detail/active_set_qp.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>

using argmin::detail::qp_status;
using argmin::equality_qp::solve_free;
using argmin::equality_qp::solve_scaled;

TEST_CASE("active_set_qp_solver reports infeasible dependent equality rows that miss each other at every norm", "[qp]")
{
    const Eigen::MatrixXd A{{1.0, 1.0}, {1.0, 1.0}};
    const Eigen::VectorXd b{{0.0, 1.0}};
    for(const double s : {1e-4, 1.0, 1e4, 1e8})
    {
        CAPTURE(s);
        for(const Eigen::VectorXd& scale : {Eigen::VectorXd{{s, s}}, Eigen::VectorXd{{1.0, s}}, Eigen::VectorXd{{s, 1.0}}})
        {
            const auto r = solve_scaled<double>(A, b, scale, Eigen::VectorXd{{0.5, 0.0}});
            CHECK(r.status == qp_status::infeasible);
            CHECK_FALSE(r.primal_feasible);
        }
    }
}

TEST_CASE("active_set_qp_solver reports infeasible equality rows parallel to rounding that miss each other", "[qp]")
{
    const Eigen::MatrixXd A{{-150.00079590797355, 384.01035640096256, 340.1964604198414},
                            {-0.19808317738468709, 0.50710391957650502, 0.44924558837893502}};
    const Eigen::VectorXd b{{-262.70120451507427, -0.34642565787074669}};
    const auto r = solve_scaled<double>(A, b, Eigen::VectorXd::Ones(2), Eigen::VectorXd::Zero(3));
    CHECK(r.status == qp_status::infeasible);
    CHECK(r.iterations == 0);
    CHECK_FALSE(r.primal_feasible);
    CHECK(solve_free<double>(A, b).status == qp_status::infeasible);
}

// An unpivoted QR screens rank against its largest diagonal, which is the small first row's norm here, so the rounding
// residue of the larger dependent row passes as independent.
TEST_CASE("active_set_qp_solver reports infeasible equality rows parallel to rounding that miss each other with the smaller row first", "[qp]")
{
    const Eigen::MatrixXd A{{-0.19808317738468709, 0.50710391957650502, 0.44924558837893502},
                            {-150.00079590797355, 384.01035640096256, 340.1964604198414}};
    const Eigen::VectorXd b{{-0.34642565787074669, -262.70120451507427}};
    const auto r = solve_scaled<double>(A, b, Eigen::VectorXd::Ones(2), Eigen::VectorXd::Zero(3));
    CHECK(r.status == qp_status::infeasible);
    CHECK_FALSE(r.primal_feasible);
    CHECK(solve_free<double>(A, b).status == qp_status::infeasible);
}

TEST_CASE("active_set_qp_solver keeps consistent dependent equality rows of different norms", "[qp]")
{
    const Eigen::MatrixXd A{{1.0, 1.0}, {2.0, 2.0}};
    const Eigen::VectorXd b{{1.0, 2.0}};
    for(const double s : {1e-12, 1.0, 1e12})
    {
        CAPTURE(s);
        const auto r = solve_scaled<double>(A, b, Eigen::VectorXd{{1.0, s}}, Eigen::VectorXd{{3.0, -1.0}});
        CHECK(r.status == qp_status::optimal);
        CHECK(r.primal_feasible);
    }
}

TEST_CASE("active_set_qp_solver does not report infeasible a dependent row of small norm that a point meets within tolerance", "[qp]")
{
    // Equilibrated, the rows x0 = 1 and x0 = 2 miss each other; as given, the second row's residual at x0 = 1 is 1e-17.
    const auto r = solve_scaled<double>(Eigen::MatrixXd{{1.0, 0.0}, {1.0, 0.0}}, Eigen::VectorXd{{1.0, 2.0}},
                                        Eigen::VectorXd{{1.0, 1e-17}}, Eigen::VectorXd{{0.0, 0.0}});
    REQUIRE(r.status == qp_status::optimal);
    CHECK(r.primal_feasible);
    CHECK(std::abs(r.x[0] - 1.0) <= 1e-12);
}
