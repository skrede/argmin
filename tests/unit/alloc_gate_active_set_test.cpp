#include "alloc_gate_support.h"

#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/blocked_householder.h"
#include "argmin/detail/blocked_householder_sequence.h"

#include "argmin/options/qp_options.h"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>

namespace
{

using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::window_counts;
using argmin::detail::qp_status;
using solver_type = argmin::detail::active_set_qp_solver<double>;

// ctrlpp's NMPC layout at horizon 20, z = [x_0 .. x_20, u_0 .. u_19] with two states and one input: n 62 and 42
// equality rows. A linearized double integrator with the input boxed to 0.5 and the states to 1e3.
constexpr std::int32_t horizon = 20, n = 3 * horizon + 2, m_eq = 2 * (horizon + 1);

struct mpc_subproblem
{
    Eigen::MatrixXd G;
    Eigen::VectorXd d;
    Eigen::MatrixXd A_eq;
    Eigen::VectorXd b_eq;
    Eigen::MatrixXd A_ineq;
    Eigen::VectorXd b_ineq;
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    Eigen::VectorXd x0;
};

void set_stage(mpc_subproblem& qp, std::int32_t k)
{
    const std::int32_t r = 2 + 2 * k, x = 2 * k, u = m_eq + k;
    qp.A_eq.row(r).segment(x, 3) << -1.0, -0.1, 1.0;
    qp.A_eq(r, u) = -0.005;
    qp.A_eq(r + 1, x + 1) = -1.0;
    qp.A_eq(r + 1, x + 3) = 1.0;
    qp.A_eq(r + 1, u) = -0.1;
    qp.G(u, u) = 0.1;
    qp.lower[u] = -0.5;
    qp.upper[u] = 0.5;
}

// The start is the unforced trajectory of the initial state, feasible for every row.
mpc_subproblem make_subproblem()
{
    mpc_subproblem qp{Eigen::MatrixXd::Zero(n, n), Eigen::VectorXd::Zero(n), Eigen::MatrixXd::Zero(m_eq, n), Eigen::VectorXd::Zero(m_eq),
                      Eigen::MatrixXd(0, n), Eigen::VectorXd(0), Eigen::VectorXd::Constant(n, -1e3), Eigen::VectorXd::Constant(n, 1e3),
                      Eigen::VectorXd::Zero(n)};
    qp.A_eq(0, 0) = 1.0;
    qp.A_eq(1, 1) = 1.0;
    qp.b_eq << 1.5, 0.5, Eigen::VectorXd::Zero(m_eq - 2);
    for(std::int32_t k = 0; k < horizon; ++k)
        set_stage(qp, k);
    qp.G.diagonal().head(m_eq).setOnes();
    qp.G.diagonal().segment(m_eq - 2, 2).setConstant(10.0);
    qp.x0.head(2) = qp.b_eq.head(2);
    for(std::int32_t k = 0; k < horizon; ++k)
    {
        qp.x0[2 * k + 2] = qp.x0[2 * k] + 0.1 * qp.x0[2 * k + 1];
        qp.x0[2 * k + 3] = qp.x0[2 * k + 1];
    }
    return qp;
}

// A position reference that moves with the solve index.
void track(mpc_subproblem& qp, std::int32_t solve)
{
    for(std::int32_t t = 0; t <= horizon; ++t)
        qp.d[2 * t] = -qp.G(2 * t, 2 * t) * 0.1 * (solve % 4);
}

void solve(solver_type& solver, const mpc_subproblem& qp, solver_type::result_type& out)
{
    solver.solve_into(qp.G, qp.d, qp.A_eq, qp.b_eq, qp.A_ineq, qp.b_ineq, qp.lower, qp.upper, qp.x0, argmin::qp_options<>{}, out);
}

// Stationarity G x + d = A_eq^T lambda_eq + lambda_lower - lambda_upper with nonnegative bound multipliers.
void check_optimal(const mpc_subproblem& qp, const solver_type::result_type& out)
{
    const Eigen::VectorXd lambda_lower = out.lambda.segment(m_eq, n);
    const Eigen::VectorXd lambda_upper = out.lambda.segment(m_eq + n, n);
    const Eigen::VectorXd residual = qp.G * out.x + qp.d - qp.A_eq.transpose() * out.lambda.head(m_eq) - lambda_lower + lambda_upper;
    CHECK(out.primal_feasible);
    CHECK(residual.lpNorm<Eigen::Infinity>() < 1e-8);
    CHECK(lambda_lower.minCoeff() > -1e-10);
    CHECK(lambda_upper.minCoeff() > -1e-10);
}

template <typename Body>
std::size_t armed_eigen_mallocs(Body&& body)
{
    const window_counts counts = run_armed(body);
    CHECK(counts.c == 0);
    return counts.eigen;
}

}

TEST_CASE("the active-set QP solves its equality subproblem at 62 variables without heap allocation", "[alloc-gate]")
{
    mpc_subproblem qp = make_subproblem();
    REQUIRE(qp.G.rows() >= 48);
    solver_type solver(n, m_eq + 2 * n);
    solver_type::result_type out;
    track(qp, 0);
    solve(solver, qp, out);
    REQUIRE(out.status == qp_status::optimal);
    for(std::int32_t k = 1; k <= 6; ++k)
    {
        track(qp, k);
        const std::size_t mallocs = armed_eigen_mallocs([&] { solve(solver, qp, out); });
        INFO("warm solve " << k);
        REQUIRE(out.status == qp_status::optimal);
        CHECK(out.iterations > 4);
        CHECK(mallocs == 0);
    }
    check_optimal(qp, out);
}

TEST_CASE("the blocked Householder path factors and forms Q in preallocated storage without heap allocation", "[blocked-householder-alloc]")
{
    using argmin::detail::block_reflector_workspace;
    Eigen::MatrixXd A = Eigen::MatrixXd::Identity(101, 101) + Eigen::MatrixXd::Constant(101, 101, 0.25);
    Eigen::MatrixXd factor(101, 101), product(101, 101), update(101, 101), Q(62, 62);
    Eigen::VectorXd workspace(62);
    block_reflector_workspace<Eigen::MatrixXd> ws{factor, product, update};
    argmin::detail::blocked_householder_qr<Eigen::MatrixXd> square(62, 62), tall(101, 68);
    Q.setIdentity();
    const std::size_t mallocs = armed_eigen_mallocs([&] {
        square.compute(A.topLeftCorner(62, 62), ws);
        argmin::detail::apply_householder_sequence_on_the_left(square, Q, workspace, ws);
        tall.compute(A.leftCols(68), ws);
    });
    CHECK(mallocs == 0);
    CHECK((Q.transpose() * Q - Eigen::MatrixXd::Identity(62, 62)).lpNorm<Eigen::Infinity>() < 1e-12);
    CHECK(tall.matrixQR().rows() == 101);
}
