#include "alloc_gate_support.h"

#include "argmin/detail/qp_result.h"
#include "argmin/detail/kraft_lsq_qp.h"

#include <Eigen/Core>

#include <cmath>
#include <cstdint>

namespace
{

using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::window_counts;
using argmin::detail::qp_status;

struct lsq_subproblem
{
    Eigen::MatrixXd B;
    Eigen::VectorXd g;
    Eigen::MatrixXd A_eq;
    Eigen::VectorXd b_eq;
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
};

// ctrlpp's NMPC layout with two states and one input, z = [x_0 .. x_h, u_0 .. u_{h-1}]: a linearized double
// integrator with 2 (h + 1) equality rows, the inputs boxed to 0.5 and the states to 1e3.
lsq_subproblem make_lsq_subproblem(std::int32_t horizon)
{
    const std::int32_t m_eq = 2 * (horizon + 1), n = m_eq + horizon;
    lsq_subproblem qp{Eigen::MatrixXd::Identity(n, n), Eigen::VectorXd::Zero(n), Eigen::MatrixXd::Zero(m_eq, n),
                      Eigen::VectorXd::Zero(m_eq), Eigen::VectorXd::Constant(n, -1e3), Eigen::VectorXd::Constant(n, 1e3)};
    qp.A_eq(0, 0) = 1.0;
    qp.A_eq(1, 1) = 1.0;
    qp.b_eq.head(2) << 1.5, 0.5;
    for(std::int32_t k = 0; k < horizon; ++k)
    {
        const std::int32_t r = 2 + 2 * k, x = 2 * k, u = m_eq + k;
        qp.A_eq.row(r).segment(x, 3) << -1.0, -0.1, 1.0;
        qp.A_eq(r, u) = -0.005;
        qp.A_eq(r + 1, x + 1) = -1.0;
        qp.A_eq(r + 1, x + 3) = 1.0;
        qp.A_eq(r + 1, u) = -0.1;
        qp.B(u, u) = 0.1;
        qp.lower[u] = -0.5;
        qp.upper[u] = 0.5;
    }
    return qp;
}

// B x + g - A_eq^T lambda_eq is the bound rows' multiplier term: zero on a free entry, signed by the active bound.
void check_lsq_answer(const lsq_subproblem& qp, const argmin::detail::qp_result<double>& out)
{
    const Eigen::Index m_eq = qp.A_eq.rows();
    const Eigen::VectorXd r = qp.B * out.x + qp.g - qp.A_eq.transpose() * out.lambda.head(m_eq);
    CHECK((qp.A_eq * out.x - qp.b_eq).lpNorm<Eigen::Infinity>() < 1e-9);
    for(Eigen::Index i = 0; i < out.x.size(); ++i)
    {
        const bool at_lower = out.x[i] <= qp.lower[i] + 1e-9, at_upper = out.x[i] >= qp.upper[i] - 1e-9;
        CHECK(out.x[i] >= qp.lower[i] - 1e-9);
        CHECK(out.x[i] <= qp.upper[i] + 1e-9);
        CHECK((at_lower ? r[i] > -1e-8 : at_upper ? r[i] < 1e-8 : std::abs(r[i]) < 1e-8));
    }
}

}

// 52 rows add the blocked QR's trailing update to the blocked formation of Q_c that 48 rows already take.
TEST_CASE("the least-squares QP solves its subproblem without heap allocation at 16, 48 and 52 equality rows", "[alloc-gate]")
{
    for(const std::int32_t horizon : {7, 23, 25})
    {
        lsq_subproblem qp = make_lsq_subproblem(horizon);
        const Eigen::MatrixXd A_in(0, qp.B.rows());
        const Eigen::VectorXd b_in(0);
        argmin::detail::kraft_lsq_qp_solver<double> solver;
        solver.resize(static_cast<std::int32_t>(qp.B.rows()), static_cast<std::int32_t>(qp.A_eq.rows()), 0, qp.lower, qp.upper);
        argmin::detail::qp_result<double> out;
        solver.template solve_into<Eigen::Dynamic>(out, qp.B, qp.g, qp.A_eq, qp.b_eq, A_in, b_in, qp.lower, qp.upper);
        REQUIRE(out.status == qp_status::optimal);
        for(std::int32_t k = 1; k <= 6; ++k)
        {
            for(std::int32_t t = 0; t <= horizon; ++t)
                qp.g[2 * t] = -0.1 * (k % 4);
            const window_counts counts = run_armed([&] { solver.template solve_into<Eigen::Dynamic>(out, qp.B, qp.g, qp.A_eq, qp.b_eq, A_in, b_in, qp.lower, qp.upper); });
            INFO("equality rows " << qp.A_eq.rows() << ", solve " << k);
            CHECK(qp.A_eq.rows() == 2 * (horizon + 1));
            CHECK(out.status == qp_status::optimal);
            CHECK(out.iterations == 1);
            CHECK(counts.eigen == 0);
            CHECK(counts.c == 0);
        }
        check_lsq_answer(qp, out);
    }
}
