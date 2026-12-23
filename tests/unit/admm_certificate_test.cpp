#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_admm_qp.h"
#include "argmin/qp/sparse_admm_qp.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <catch2/catch_template_test_macros.hpp>

#include <limits>

namespace
{

constexpr double inf = std::numeric_limits<double>::infinity();

struct dense_run
{
    argmin::dense_admm_qp_solver<double> solver{1, 2};

    argmin::qp_solve_status solve(const Eigen::MatrixXd& P, const Eigen::VectorXd& q, const Eigen::MatrixXd& A, const Eigen::VectorXd& l, const Eigen::VectorXd& u)
    {
        return solver.solve(P, q, A, l, u).value().status;
    }
};

struct sparse_run
{
    argmin::sparse_admm_qp_solver<double> solver;

    argmin::qp_solve_status solve(const Eigen::MatrixXd& P, const Eigen::VectorXd& q, const Eigen::MatrixXd& A, const Eigen::VectorXd& l, const Eigen::VectorXd& u)
    {
        const Eigen::SparseMatrix<double> Ps = P.sparseView();
        const Eigen::SparseMatrix<double> As = A.sparseView();
        return solver.solve(Ps, q, As, l, u).value().status;
    }
};

}

TEMPLATE_TEST_CASE("ADMM: a vanishing step does not certify dual infeasibility", "[qp][certificate]", dense_run, sparse_run)
{
    TestType run;
    const Eigen::VectorXd q = Eigen::VectorXd::Zero(1);
    const Eigen::Vector2d A(0.0, -0.03125);
    REQUIRE(run.solve(Eigen::MatrixXd::Zero(1, 1), q, A, Eigen::Vector2d(1.9921875, -2.5), Eigen::Vector2d(2.0078125, -1.5)) == argmin::qp_solve_status::primal_infeasible);
    // x = 0 is the only feasible point, and x reaches it through the subnormals while the zero row's multiplier is still draining.
    const auto second = run.solver.resolve(q, Eigen::Vector2d(-0.017578125, 0.0), Eigen::Vector2d(0.0, 0.0));
    CHECK(second.value().status == argmin::qp_solve_status::solved);
}

TEMPLATE_TEST_CASE("ADMM: a constraint with a coefficient below the certificate tolerance still bounds the problem", "[qp][certificate]", dense_run, sparse_run)
{
    TestType run;
    const Eigen::VectorXd q = Eigen::VectorXd::Constant(1, -1.0);
    const Eigen::Vector2d A(1e-5, 0.0);
    CHECK(run.solve(Eigen::MatrixXd::Zero(1, 1), q, A, Eigen::Vector2d(-inf, -1.0), Eigen::Vector2d(1.0, 1.0)) == argmin::qp_solve_status::solved);
}

TEMPLATE_TEST_CASE("ADMM: genuine rays are still certified", "[qp][certificate]", dense_run, sparse_run)
{
    TestType run;
    const Eigen::VectorXd q = Eigen::VectorXd::Constant(1, -1.0);
    CHECK(run.solve(Eigen::MatrixXd::Zero(1, 1), q, Eigen::Vector2d(1e-6, 0.0), Eigen::Vector2d(0.0, -1.0), Eigen::Vector2d(inf, 1.0)) == argmin::qp_solve_status::dual_infeasible);
    CHECK(run.solve(Eigen::MatrixXd::Identity(1, 1), q, Eigen::Vector2d(1e-4, 1.0), Eigen::Vector2d(-inf, 1.0), Eigen::Vector2d(0.0, inf)) == argmin::qp_solve_status::primal_infeasible);
}
