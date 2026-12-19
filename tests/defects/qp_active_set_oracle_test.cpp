#include "oracle_tolerances.h"

#include "oracle/qp_oracle.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_active_set_qp.h"

#include "argmin/detail/active_set_qp.h"

#include "argmin/options/dense_active_set_qp_options.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>

using namespace argmin;

namespace
{

// Gram matrix of a 4 x 4 factor with an eigenvalue of 8.6e-15, written exactly.
Eigen::Matrix4d round_off_singular_hessian()
{
    Eigen::Matrix4d P;
    P << 0x1.914p-8, -0x1.ep-8, -0x1.6p-14, -0x1.3d8p-6, -0x1.ep-8, 0x1.9019p+6, 0x1.9014p-1, 0x1.7cp-1, -0x1.6p-14, 0x1.9014p-1, 0x1.905p-8, 0x1.76p-8, -0x1.3d8p-6, 0x1.7cp-1, 0x1.76p-8, 0x1.32p-4;
    return P;
}

}

// A refused solve poses nothing, so the free-row solve is what lets the resolves reach the resolve path's bound check.
TEST_CASE("dense active-set QP refuses a row bounded below by +inf or reports it infeasible", "[qp]")
{
    const double inf = std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd P = Eigen::MatrixXd::Identity(2, 2);
    const Eigen::VectorXd q = Eigen::VectorXd::Zero(2);
    const Eigen::MatrixXd A = Eigen::RowVector2d(1.0, 0.0);
    const Eigen::VectorXd below = Eigen::VectorXd::Constant(1, -inf);
    const Eigen::VectorXd above = Eigen::VectorXd::Constant(1, inf);
    dense_active_set_qp_solver<double> solver(2, 1);
    const auto outcome = solver.solve(P, q, A, above, above);
    CHECK((!outcome || outcome->status == qp_solve_status::primal_infeasible));
    CHECK((!outcome && outcome.error() == qp_error::invalid_bounds));
    const auto lowered = solver.solve(P, q, A, below, below);
    CHECK((!lowered && lowered.error() == qp_error::invalid_bounds));
    REQUIRE(solver.solve(P, q, A, below, above).has_value());
    const auto raised = solver.resolve(q, above, above);
    CHECK((!raised && raised.error() == qp_error::invalid_bounds));
    const auto dropped = solver.resolve(q, below, below);
    CHECK((!dropped && dropped.error() == qp_error::invalid_bounds));
    const auto free_row = solver.resolve(q, below, above);
    REQUIRE(free_row.has_value());
    CHECK(free_row->status == qp_solve_status::solved);
}

TEST_CASE("dense active-set QP refuses a Hessian singular to round-off or returns a finite x", "[qp]")
{
    const Eigen::VectorXd none(0);
    dense_active_set_qp_solver<double> solver(4, 0);
    const auto outcome = solver.solve(round_off_singular_hessian(), Eigen::Vector4d(0.0, -0.25, -0.0009765625, 0.0), Eigen::MatrixXd(0, 4), none, none);
    CHECK((!outcome || outcome->x.allFinite()));
}

// P = b b^T for b = (2, 0, 84, 268) is singular on the subspace the equality rows leave free, and q has a component
// along it, so the problem is unbounded below.
TEST_CASE("dense active-set QP claims solved on a singular reduced Hessian only at a point that meets its rows", "[qp]")
{
    const Eigen::Vector4d b(2.0, 0.0, 84.0, 268.0);
    Eigen::Matrix4d A = Eigen::Matrix4d::Zero();
    A(0, 0) = 0.001953125;
    A(0, 2) = 0.0419921875;
    A(2, 1) = 0.03125;
    A(3, 1) = 0.0625;
    const Eigen::Vector4d q(0.0, 0.078125, 352.0, 0.0);
    const Eigen::Vector4d bounds = Eigen::Vector4d::Zero();
    dense_active_set_qp_solver<double> solver(4, 4);
    const auto outcome = solver.solve(b * b.transpose(), q, A, bounds, bounds);
    const bool claims_solved = outcome && outcome->status == qp_solve_status::solved;
    CHECK((!claims_solved || oracle::judge_qp(Eigen::MatrixXd(b * b.transpose()), q, A, bounds, bounds, *outcome, oracle::qp_tolerances_of(dense_active_set_qp_options<double>{})).ok));
}

// The feasibility projection lands on (1e10, 1), but the working-set scan ranks the pair by unscaled rank, drops the
// unit row and the loop leaves it at x2 = 0.
TEST_CASE("active-set QP solves nonsingular equality rows with a row of small norm", "[known-defect][!shouldfail]")
{
    detail::active_set_qp_solver<double> solver(2, 2);
    const auto r = solver.solve(Eigen::MatrixXd::Identity(2, 2).eval(), Eigen::VectorXd::Zero(2), Eigen::MatrixXd{{1e-17, 0.0}, {0.0, 1.0}}, Eigen::VectorXd{{1e-7, 1.0}},
                                Eigen::MatrixXd(0, 2), Eigen::VectorXd(0), Eigen::VectorXd::Zero(2));
    CHECK(r.status == detail::qp_status::optimal);
    CHECK(r.primal_feasible);
    CHECK(std::abs(r.x[0] - 1e10) <= 1e-2);
    CHECK(std::abs(r.x[1] - 1.0) <= 1e-12);
}

TEST_CASE("active-set QP solves nonsingular equality rows with a row of small norm in single precision", "[known-defect][!shouldfail]")
{
    detail::active_set_qp_solver<float> solver(2, 2);
    const auto r = solver.solve(Eigen::MatrixXf::Identity(2, 2).eval(), Eigen::VectorXf::Zero(2), Eigen::MatrixXf{{1e-8f, 0.0f}, {0.0f, 1.0f}}, Eigen::VectorXf{{1e-3f, 1.0f}},
                                Eigen::MatrixXf(0, 2), Eigen::VectorXf(0), Eigen::VectorXf::Zero(2));
    CHECK(r.status == detail::qp_status::optimal);
    CHECK(r.primal_feasible);
    CHECK(std::abs(r.x[0] - 1e5f) <= 0.1f);
    CHECK(std::abs(r.x[1] - 1.0f) <= 1e-6f);
}
