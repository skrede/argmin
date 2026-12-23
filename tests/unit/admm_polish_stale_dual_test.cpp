// A dual along the null space of A^T shows in no residual, so an earlier solve or a warm start can leave one of any size
// in the ADMM iterate. The polish must judge its multipliers' signs independently of it.

#include "oracle_tolerances.h"

#include "oracle/qp_oracle.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_admm_qp.h"
#include "argmin/qp/sparse_admm_qp.h"

#include "argmin/options/dense_qp_options.h"
#include "argmin/options/sparse_qp_options.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>

using namespace argmin;

namespace
{

// min 32 x^2 + q x s.t. l <= (-32 x, x / 256) <= u: the rows are dependent, with A^T (1, 8192) = 0.
const Eigen::MatrixXd P = Eigen::MatrixXd::Constant(1, 1, 64.0);
const Eigen::MatrixXd A = Eigen::Vector2d(-32.0, 1.0 / 256.0);

struct vectors
{
    Eigen::VectorXd q;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
};

// The rows of this one have no common point; the solve ends at its iteration limit with a dual near 4e12.
vectors infeasible()
{
    const double x = std::ldexp(1.0, -16);
    return {Eigen::VectorXd::Constant(1, 63.5), Eigen::Vector2d(-1.5, x), Eigen::Vector2d(-0.5, x)};
}

// x <= 0 and x = 0. The first row has no upper bound, so its multiplier cannot be positive.
vectors pinned_at_zero()
{
    return {Eigen::VectorXd::Constant(1, 1.0), Eigen::Vector2d::Zero(), Eigen::Vector2d(std::numeric_limits<double>::infinity(), 0.0)};
}

template <typename Options>
void check_kkt_point(const vectors& v, const qp_result<double>& out)
{
    REQUIRE(out.status == qp_solve_status::solved);
    const oracle::qp_verdict verdict = oracle::judge_qp(P, v.q, A, v.l, v.u, out, oracle::qp_tolerances_of(Options{}));
    CAPTURE(out.x[0], out.y[0], out.y[1], out.polished, verdict.failing);
    CHECK(verdict.ok);
}

}

TEST_CASE("sparse ADMM resolves to a KKT point after an infeasible solve left a huge dual", "[qp][polish_correction]")
{
    const vectors first = infeasible(), v = pinned_at_zero();
    sparse_admm_qp_solver<double> solver;
    const auto left = solver.solve(P.sparseView(), first.q, A.sparseView(), first.l, first.u);
    REQUIRE(left.has_value());
    REQUIRE(left->y.lpNorm<Eigen::Infinity>() > 1e10);
    const auto out = solver.resolve(v.q, v.l, v.u);
    REQUIRE(out.has_value());
    check_kkt_point<sparse_qp_options<double>>(v, *out);
}

TEST_CASE("dense ADMM resolves to a KKT point after an infeasible solve left a huge dual", "[qp][polish_correction]")
{
    const vectors first = infeasible(), v = pinned_at_zero();
    dense_admm_qp_solver<double> solver(1, 2);
    const auto left = solver.solve(P, first.q, A, first.l, first.u);
    REQUIRE(left.has_value());
    REQUIRE(left->y.lpNorm<Eigen::Infinity>() > 1e10);
    const auto out = solver.resolve(v.q, v.l, v.u);
    REQUIRE(out.has_value());
    check_kkt_point<dense_qp_options<double>>(v, *out);
}

TEST_CASE("sparse ADMM resolves to a KKT point from a warm start with a huge null-space dual", "[qp][polish_correction]")
{
    const vectors v = pinned_at_zero();
    sparse_admm_qp_solver<double> solver;
    REQUIRE(solver.solve(P.sparseView(), v.q, A.sparseView(), v.l, v.u).has_value());
    REQUIRE_FALSE(solver.warm_start(Eigen::VectorXd::Zero(1), -2.9e8 * Eigen::Vector2d(1.0, 8192.0)).has_value());
    const auto out = solver.resolve(v.q, v.l, v.u);
    REQUIRE(out.has_value());
    check_kkt_point<sparse_qp_options<double>>(v, *out);
}

TEST_CASE("dense ADMM solves to a KKT point from a warm start with a huge null-space dual", "[qp][polish_correction]")
{
    const vectors v = pinned_at_zero();
    dense_admm_qp_solver<double> solver(1, 2);
    REQUIRE_FALSE(solver.warm_start(Eigen::VectorXd::Zero(1), -2.9e8 * Eigen::Vector2d(1.0, 8192.0)).has_value());
    const auto out = solver.solve(P, v.q, A, v.l, v.u);
    REQUIRE(out.has_value());
    check_kkt_point<dense_qp_options<double>>(v, *out);
}
