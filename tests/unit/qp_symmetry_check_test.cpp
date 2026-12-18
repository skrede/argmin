#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_admm_qp.h"
#include "argmin/qp/sparse_admm_qp.h"

#include "argmin/options/dense_qp_options.h"
#include "argmin/options/sparse_qp_options.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <catch2/catch_test_macros.hpp>

#include <cmath>

using namespace argmin;

namespace
{

// Every variable is boxed and the penalty is held fixed and large, so the condensed matrix factors even for an
// indefinite objective and only pose validation decides whether the solve is refused.
expected<qp_result<double>, qp_error> dense_boxed_solve(const Eigen::MatrixXd& P, bool validate)
{
    dense_qp_options<> opts;
    opts.rho = 10.0;
    opts.adaptive_rho = false;
    opts.validate_convexity = validate;
    dense_admm_qp_solver<double> solver(2, 2);
    return solver.solve(P, Eigen::Vector2d(1.0, -1.0), Eigen::MatrixXd::Identity(2, 2), -Eigen::VectorXd::Ones(2), Eigen::VectorXd::Ones(2), opts);
}

expected<qp_result<double>, qp_error> sparse_boxed_solve(const Eigen::MatrixXd& P, bool validate)
{
    sparse_qp_options<> opts;
    opts.validate_convexity = validate;
    const Eigen::SparseMatrix<double> A = Eigen::MatrixXd::Identity(2, 2).sparseView();
    sparse_admm_qp_solver<double> solver;
    return solver.solve(P.sparseView(0.0, 0.0), Eigen::Vector2d(1.0, -1.0), A, -Eigen::VectorXd::Ones(2), Eigen::VectorXd::Ones(2), opts);
}

bool refused_as_invalid_problem(const expected<qp_result<double>, qp_error>& outcome)
{
    return !outcome && outcome.error() == qp_error::invalid_problem;
}

bool solved(const expected<qp_result<double>, qp_error>& outcome)
{
    return outcome && outcome->status == qp_solve_status::solved;
}

Eigen::MatrixXd unequal()
{
    return Eigen::MatrixXd{{2.0, 0.5}, {0.7, 1.0}};
}

Eigen::MatrixXd one_sided()
{
    return Eigen::MatrixXd{{2.0, 0.5}, {0.0, 1.0}};
}

Eigen::MatrixXd rounded()
{
    Eigen::MatrixXd P{{2.0, 0.5}, {0.5, 1.0}};
    P(1, 0) = std::nextafter(0.5, 1.0);
    return P;
}

}

TEST_CASE("dense ADMM refuses an asymmetric objective with the convexity check on or off", "[qp-symmetry]")
{
    for(const bool validate : {true, false})
    {
        CAPTURE(validate);
        CHECK(refused_as_invalid_problem(dense_boxed_solve(unequal(), validate)));
        CHECK(refused_as_invalid_problem(dense_boxed_solve(one_sided(), validate)));
        CHECK(solved(dense_boxed_solve(rounded(), validate)));
    }
}

TEST_CASE("sparse ADMM refuses an asymmetric objective with the convexity check on or off", "[qp-symmetry]")
{
    for(const bool validate : {true, false})
    {
        CAPTURE(validate);
        CHECK(refused_as_invalid_problem(sparse_boxed_solve(unequal(), validate)));
        CHECK(refused_as_invalid_problem(sparse_boxed_solve(one_sided(), validate)));
        CHECK(solved(sparse_boxed_solve(rounded(), validate)));
    }
}

TEST_CASE("dense ADMM leaves a symmetric indefinite objective to the convexity check alone", "[qp-symmetry]")
{
    const Eigen::MatrixXd indefinite{{1.0, 0.0}, {0.0, -0.5}};
    CHECK(refused_as_invalid_problem(dense_boxed_solve(indefinite, true)));
    CHECK(solved(dense_boxed_solve(indefinite, false)));
}

TEST_CASE("sparse ADMM solves a symmetric objective identically with the convexity check on or off", "[qp-symmetry]")
{
    const Eigen::MatrixXd symmetric{{2.0, 0.5}, {0.5, 1.0}};
    const auto checked = sparse_boxed_solve(symmetric, true);
    const auto unchecked = sparse_boxed_solve(symmetric, false);
    REQUIRE(solved(checked));
    REQUIRE(solved(unchecked));
    CHECK(checked->x == unchecked->x);
    CHECK(checked->y == unchecked->y);
    CHECK(checked->iterations == unchecked->iterations);
}

TEST_CASE("a refused asymmetric pose leaves the posed problem in place with the convexity check off", "[qp-symmetry]")
{
    const Eigen::MatrixXd symmetric{{2.0, 0.5}, {0.5, 1.0}};
    const Eigen::Vector2d q(1.0, -1.0);
    const Eigen::VectorXd bound = Eigen::VectorXd::Ones(2);
    const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(2, 2);
    dense_qp_options<> dense_opts;
    dense_opts.validate_convexity = false;
    sparse_qp_options<> sparse_opts;
    sparse_opts.validate_convexity = false;
    dense_admm_qp_solver<double> dense(2, 2);
    sparse_admm_qp_solver<double> sparse;
    REQUIRE(dense.solve(symmetric, q, A, -bound, bound, dense_opts));
    REQUIRE(sparse.solve(symmetric.sparseView(), q, A.sparseView(), -bound, bound, sparse_opts));
    CHECK(refused_as_invalid_problem(dense.solve(unequal(), q, A, -bound, bound, dense_opts)));
    CHECK(refused_as_invalid_problem(sparse.solve(unequal().sparseView(), q, A.sparseView(), -bound, bound, sparse_opts)));
    CHECK(solved(dense.resolve(q, -bound, bound, dense_opts)));
    CHECK(solved(sparse.resolve(q, -bound, bound, sparse_opts)));
}
