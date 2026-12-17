#include "alloc_gate_support.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_admm_qp.h"

#include <Eigen/Core>

#include <cmath>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace
{

using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::window_counts;

constexpr std::int32_t nx = 8;
constexpr std::int32_t nu = 3;

struct qp_step
{
    Eigen::VectorXd q;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
};

struct qp_sequence
{
    Eigen::MatrixXd P;
    Eigen::MatrixXd A;
    std::vector<qp_step> steps;
};

// The tracking plant x+ = T x + B u: T = 0.9 I with 0.1 on the superdiagonal, the inputs driving the leading states.
Eigen::MatrixXd transition()
{
    Eigen::MatrixXd T = 0.9 * Eigen::MatrixXd::Identity(nx, nx);
    for(std::int32_t i = 0; i + 1 < nx; ++i)
        T(i, i + 1) = 0.1;
    return T;
}

// The stacked states X = [x_1 .. x_h] = Phi x0 + Gamma U, with block (k, j) of Gamma equal to T^(k - j) B for j <= k.
void lift(std::int32_t h, Eigen::MatrixXd& phi, Eigen::MatrixXd& gamma)
{
    const Eigen::MatrixXd T = transition();
    phi.resize(h * nx, nx);
    gamma = Eigen::MatrixXd::Zero(h * nx, h * nu);
    Eigen::MatrixXd power = T;
    Eigen::MatrixXd block = Eigen::MatrixXd::Identity(nx, nu);
    for(std::int32_t k = 0; k < h; ++k)
    {
        phi.middleRows(k * nx, nx) = power;
        power = T * power;
        for(std::int32_t j = 0; j + k < h; ++j)
            gamma.block((j + k) * nx, j * nu, nx, nu) = block;
        block = T * block;
    }
}

// ctrlpp's condensed tracking problem in its tight variant: U = [u_0 .. u_{h-1}] alone with the states substituted, an
// input box of 0.2 on top of a dense block of the actuated states' box rows (half-width 1), and a target of 2 on those
// states outside their box. Steps follow the initial state x0_i = cos(0.8 k + 0.7 i); odd steps scale the gradient by
// 100, which unbalances the residuals enough to trip the adaptive-rho refactorization.
qp_sequence condensed_tracking(std::int32_t h)
{
    Eigen::MatrixXd phi, gamma;
    lift(h, phi, gamma);
    const std::int32_t n = h * nu;
    Eigen::MatrixXd weight = Eigen::MatrixXd::Identity(h * nx, h * nx);
    weight.bottomRightCorner(nx, nx) *= 10.0;
    const Eigen::MatrixXd gradient_map = gamma.transpose() * weight;
    qp_sequence seq{gradient_map * gamma + 0.1 * Eigen::MatrixXd::Identity(n, n), Eigen::MatrixXd::Zero(2 * n, n), {}};
    seq.A.topRows(n).setIdentity();
    Eigen::MatrixXd actuated_phi(n, nx);
    for(std::int32_t k = 0; k < h; ++k)
    {
        seq.A.middleRows(n + k * nu, nu) = gamma.middleRows(k * nx, nu);
        actuated_phi.middleRows(k * nu, nu) = phi.middleRows(k * nx, nu);
    }
    Eigen::VectorXd target = Eigen::VectorXd::Zero(nx);
    target.head(nu).setConstant(2.0);
    for(std::int32_t k = 0; k < 9; ++k)
    {
        Eigen::VectorXd x0(nx);
        for(std::int32_t i = 0; i < nx; ++i)
            x0[i] = std::cos(0.8 * k + 0.7 * i);
        const Eigen::VectorXd shift = actuated_phi * x0;
        qp_step st{gradient_map * (phi * x0 - target.replicate(h, 1)) * (k % 2 != 0 ? 100.0 : 1.0), Eigen::VectorXd::Constant(2 * n, -0.2), Eigen::VectorXd::Constant(2 * n, 0.2)};
        st.l.tail(n) = Eigen::VectorXd::Constant(n, -1.0) - shift;
        st.u.tail(n) = Eigen::VectorXd::Constant(n, 1.0) - shift;
        seq.steps.push_back(st);
    }
    return seq;
}

// OSQP's conditions: P x + q + A^T y = 0, l <= A x <= u, y_i < 0 only on a row at its lower bound, y_i > 0 only at its upper.
void check_kkt(const qp_sequence& seq, const qp_step& st, const argmin::qp_result<double>& out, double tol)
{
    const Eigen::VectorXd ax = seq.A * out.x;
    const Eigen::VectorXd stationarity = seq.P * out.x + st.q + seq.A.transpose() * out.y;
    double violation = 0.0, slack = 0.0;
    for(Eigen::Index i = 0; i < ax.size(); ++i)
    {
        violation = std::max({violation, st.l[i] - ax[i], ax[i] - st.u[i]});
        if(out.y[i] < -tol)
            slack = std::max(slack, ax[i] - st.l[i]);
        if(out.y[i] > tol)
            slack = std::max(slack, st.u[i] - ax[i]);
    }
    CHECK(stationarity.lpNorm<Eigen::Infinity>() < tol * std::max(1.0, st.q.lpNorm<Eigen::Infinity>()));
    CHECK(violation < tol);
    CHECK(slack < tol);
}

}

// ctrlpp's largest dense ADMM benchmark cell (nx 8, nu 3, horizon 100), condensed: 300 inputs, 600 rows. Step 0 poses
// the problem and steps 1-2 warm the solver; steps 3-8 are the measured window, each one armed resolve at the defaults.
TEST_CASE("the dense ADMM QP resolves at dynamic size without heap allocation", "[alloc-gate]")
{
    const argmin::dense_qp_options<> opts;
    REQUIRE(opts.polish);
    REQUIRE(opts.adaptive_rho);
    const qp_sequence seq = condensed_tracking(100);
    REQUIRE(seq.P.rows() == 300);
    REQUIRE(seq.A.rows() == 600);
    argmin::dense_admm_qp_solver<double> solver(300, 600);
    argmin::qp_result<double> out;
    REQUIRE_FALSE(solver.solve_into(seq.P, seq.steps[0].q, seq.A, seq.steps[0].l, seq.steps[0].u, out, opts).has_value());
    std::int32_t polished = 0, rho_moves = 0;
    for(std::size_t k = 1; k < seq.steps.size(); ++k)
    {
        const qp_step& st = seq.steps[k];
        const double rho = solver.rho();
        bool ok = false;
        const window_counts counts = run_armed([&] { ok = !solver.resolve_into(st.q, st.l, st.u, out, opts).has_value(); });
        INFO("resolve " << k);
        REQUIRE(ok);
        REQUIRE(out.status == argmin::qp_solve_status::solved);
        check_kkt(seq, st, out, 1e-6);
        if(k < 3)
            continue;
        CHECK(out.iterations > 0);
        CHECK(counts.eigen == 0);
        CHECK(counts.c == 0);
        polished += out.polished ? 1 : 0;
        rho_moves += solver.rho() != rho ? 1 : 0;
    }
    CHECK(polished == 6);
    CHECK(rho_moves > 0);
}
