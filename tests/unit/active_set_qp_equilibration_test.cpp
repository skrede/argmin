#include "argmin/detail/active_set_qp.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>

using argmin::detail::qp_status;

namespace
{

// min 0.5 ||x||^2 + d^T x over A_eq x = b_eq, each row and its right-hand side scaled by scale.
template <typename Scalar>
typename argmin::detail::active_set_qp_solver<Scalar>::result_type solve_scaled(
    const Eigen::Matrix<Scalar, -1, -1>& A, const Eigen::Vector<Scalar, -1>& b, const Eigen::Vector<Scalar, -1>& scale,
    const Eigen::Vector<Scalar, -1>& x0, const argmin::qp_options<Scalar>& opts = {})
{
    const auto n = static_cast<int>(x0.size());
    const Eigen::Matrix<Scalar, -1, -1> A_eq = scale.asDiagonal() * A;
    const Eigen::Vector<Scalar, -1> b_eq = scale.cwiseProduct(b);
    argmin::detail::active_set_qp_solver<Scalar> solver(n, static_cast<int>(A.rows()));
    return solver.solve(Eigen::Matrix<Scalar, -1, -1>::Identity(n, n).eval(), Eigen::Vector<Scalar, -1>::Zero(n).eval(), A_eq,
                        b_eq, Eigen::Matrix<Scalar, -1, -1>(0, n), Eigen::Vector<Scalar, -1>(0), x0, opts);
}

template <typename Scalar>
argmin::qp_options<Scalar> landing_only()
{
    argmin::qp_options<Scalar> opts;
    opts.max_iterations = 0;
    return opts;
}

template <typename Scalar>
argmin::detail::qp_result<Scalar> solve_free(const Eigen::Matrix<Scalar, -1, -1>& A, const Eigen::Vector<Scalar, -1>& b,
                                             const argmin::qp_options<Scalar>& opts = {})
{
    const auto n = static_cast<int>(A.cols());
    return argmin::detail::solve_qp<Scalar>(Eigen::Matrix<Scalar, -1, -1>::Identity(n, n).eval(), Eigen::Vector<Scalar, -1>::Zero(n).eval(), A, b,
                                            Eigen::Matrix<Scalar, -1, -1>(0, n), Eigen::Vector<Scalar, -1>(0), Eigen::Vector<Scalar, -1>::Zero(n).eval(), opts);
}

}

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

TEST_CASE("solve_qp reports infeasible at the as-given landing rows whose scaled right-hand side overflows", "[qp]")
{
    const auto r = solve_free<double>(Eigen::MatrixXd{{1e-300, 0.0}, {0.0, 1.0}}, Eigen::VectorXd{{1e10, 1.0}});
    CHECK(r.status == qp_status::infeasible);
    CHECK(r.x.allFinite());
    const auto f = solve_free<float>(Eigen::MatrixXf{{1e-30f, 0.0f}, {0.0f, 1.0f}}, Eigen::VectorXf{{1e10f, 1.0f}});
    CHECK(f.status == qp_status::infeasible);
    CHECK(f.x.allFinite());
}

TEST_CASE("active_set_qp_solver does not iterate from an equality landing that overflows", "[qp]")
{
    const auto r = solve_scaled<double>(Eigen::MatrixXd{{1e308, 1.0}, {0.0, 1.0}}, Eigen::VectorXd{{1e308, 1.0}}, Eigen::VectorXd::Ones(2),
                                        Eigen::VectorXd::Zero(2));
    CHECK(r.status == qp_status::infeasible);
    CHECK(r.iterations == 0);
    CHECK_FALSE(r.primal_feasible);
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

TEST_CASE("solve_qp judges equality rows as given and equilibrated", "[qp]")
{
    const Eigen::MatrixXd G = Eigen::MatrixXd::Identity(2, 2);
    const Eigen::VectorXd d = Eigen::VectorXd::Zero(2);
    const Eigen::MatrixXd A_in(0, 2);
    const Eigen::VectorXd b_in(0);
    const Eigen::VectorXd x0{{0.0, 0.0}};
    const auto small = argmin::detail::solve_qp<double>(G, d, Eigen::MatrixXd{{1e-17, 0.0}, {0.0, 1.0}}, Eigen::VectorXd{{1e-7, 1.0}}, A_in, b_in, x0);
    CHECK(small.status != qp_status::infeasible);
    const auto landed = solve_free<double>(Eigen::MatrixXd{{1e-17, 0.0}, {0.0, 1.0}}, Eigen::VectorXd{{1e-7, 1.0}}, landing_only<double>());
    CHECK(std::abs(landed.x[0] - 1e10) <= 1e-2);
    CHECK(std::abs(landed.x[1] - 1.0) <= 1e-12);
    const auto within = argmin::detail::solve_qp<double>(G, d, Eigen::MatrixXd{{1.0, 0.0}, {1e-17, 0.0}}, Eigen::VectorXd{{1.0, 2e-17}}, A_in, b_in, x0);
    REQUIRE(within.status == qp_status::optimal);
    CHECK(std::abs(within.x[0] - 1.0) <= 1e-12);
}
