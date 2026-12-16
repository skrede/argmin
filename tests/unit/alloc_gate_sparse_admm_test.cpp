#include "alloc_gate_support.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/sparse_admm_qp.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace
{

using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::window_counts;

struct qp_step
{
    Eigen::VectorXd q;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
};

struct qp_sequence
{
    Eigen::SparseMatrix<double> P;
    Eigen::SparseMatrix<double> A;
    std::vector<qp_step> steps;
};

Eigen::SparseMatrix<double> from_triplets(std::int32_t rows, std::int32_t cols, const std::vector<Eigen::Triplet<double>>& t)
{
    Eigen::SparseMatrix<double> m(rows, cols);
    m.setFromTriplets(t.begin(), t.end());
    m.makeCompressed();
    return m;
}

// ctrlpp's MPC layout z = [x_0 .. x_h, u_0 .. u_{h-1}] with two states and one input, posed as l <= A z <= u: the
// initial state and the double-integrator dynamics are 2(h + 1) equality rows, each input a box row of half-width 0.5.
// The bounds stay fixed while the reference moves with k, and odd steps scale the gradient by 100, which unbalances the
// residuals enough to trip the adaptive-rho refactorization.
qp_sequence rho_swing_sequence(std::int32_t h)
{
    const std::int32_t n = 3 * h + 2, m_eq = 2 * (h + 1), m = m_eq + h;
    const auto weight = [h](std::int32_t i) { return i >= 2 * h ? 10.0 : 1.0; };
    std::vector<Eigen::Triplet<double>> p{}, a{{0, 0, 1.0}, {1, 1, 1.0}};
    for(std::int32_t i = 0; i < m_eq; ++i)
        p.emplace_back(i, i, weight(i));
    for(std::int32_t k = 0; k < h; ++k)
    {
        const std::int32_t r = 2 + 2 * k, x = 2 * k, u = m_eq + k;
        a.insert(a.end(), {{r, x, -1.0}, {r, x + 1, -0.1}, {r, x + 2, 1.0}, {r, u, -0.005}, {r + 1, x + 1, -1.0}, {r + 1, x + 3, 1.0}, {r + 1, u, -0.1}, {u, u, 1.0}});
        p.emplace_back(u, u, 0.1);
    }
    qp_sequence seq{from_triplets(n, n, p), from_triplets(m, n, a), {}};
    Eigen::VectorXd l = Eigen::VectorXd::Constant(m, -0.5), u = Eigen::VectorXd::Constant(m, 0.5);
    l.head(m_eq).setZero();
    u.head(m_eq).setZero();
    l[0] = u[0] = 1.25;
    l[1] = u[1] = -0.1;
    for(std::int32_t k = 0; k < 9; ++k)
    {
        Eigen::VectorXd q = Eigen::VectorXd::Zero(n);
        for(std::int32_t t = 0; t <= h; ++t)
            q[2 * t] = -weight(2 * t) * 0.05 * k * (k % 2 != 0 ? 100.0 : 1.0);
        seq.steps.push_back({q, l, u});
    }
    return seq;
}

// Every lower bound of a box QP with a tridiagonal objective is active on every step, so the polish set never changes,
// while the bound level and the gradient swing by 1000 between steps, which trips the adaptive-rho refactorization.
qp_sequence held_set_sequence(std::int32_t n)
{
    std::vector<Eigen::Triplet<double>> p{}, a{};
    for(std::int32_t i = 0; i < n; ++i)
    {
        p.emplace_back(i, i, 1.0);
        a.emplace_back(i, i, 1.0);
        if(i + 1 < n)
            p.insert(p.end(), {{i, i + 1, -0.4}, {i + 1, i, -0.4}});
    }
    qp_sequence seq{from_triplets(n, n, p), from_triplets(n, n, a), {}};
    for(std::int32_t k = 0; k < 9; ++k)
    {
        const bool odd = k % 2 != 0;
        seq.steps.push_back({Eigen::VectorXd::LinSpaced(n, 1.0, 2.0) * (odd ? 1.0 : 1e3), Eigen::VectorXd::Constant(n, odd ? 1e3 : 1.0),
                             Eigen::VectorXd::Constant(n, 1e4)});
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
    const double scale = std::max(1.0, st.q.lpNorm<Eigen::Infinity>());
    CHECK(stationarity.lpNorm<Eigen::Infinity>() < tol * scale);
    CHECK(violation < tol * std::max(1.0, st.l.lpNorm<Eigen::Infinity>()));
    CHECK(slack < tol * std::max(1.0, st.l.lpNorm<Eigen::Infinity>()));
}

struct window_witness
{
    std::size_t refactorizations;
    std::size_t polish_analyses;
    std::int32_t polished;
};

// Step 0 poses the problem and steps 1-2 warm the solver; steps 3-8 are the measured window, each one armed resolve.
// Every resolve must solve and meet the KKT conditions, checked unarmed.
window_witness armed_resolves(const qp_sequence& seq, const argmin::sparse_qp_options<>& opts, double tol)
{
    argmin::sparse_admm_qp_solver<double> solver;
    argmin::qp_result<double> out;
    REQUIRE_FALSE(solver.solve_into(seq.P, seq.steps[0].q, seq.A, seq.steps[0].l, seq.steps[0].u, out, opts).has_value());
    window_witness w{0, 0, 0};
    for(std::size_t k = 1; k < seq.steps.size(); ++k)
    {
        const qp_step& st = seq.steps[k];
        const std::size_t refactorizations = solver.iteration_factorizations();
        const std::size_t analyses = solver.polish_analyses();
        bool ok = false;
        const window_counts counts = run_armed([&] { ok = !solver.resolve_into(st.q, st.l, st.u, out, opts).has_value(); });
        INFO("resolve " << k);
        REQUIRE(ok);
        REQUIRE(out.status == argmin::qp_solve_status::solved);
        check_kkt(seq, st, out, tol);
        if(k < 3)
            continue;
        CHECK(out.iterations > 0);
        CHECK(counts.eigen == 0);
        CHECK(counts.c == 0);
        w.refactorizations += solver.iteration_factorizations() - refactorizations;
        w.polish_analyses += solver.polish_analyses() - analyses;
        w.polished += out.polished ? 1 : 0;
    }
    return w;
}

}

TEST_CASE("the sparse ADMM QP resolves with adaptive rho without heap allocation", "[alloc-gate]")
{
    argmin::sparse_qp_options<> opts;
    opts.polish = false;
    opts.eps_abs = 1e-8;
    opts.eps_rel = 1e-8;
    REQUIRE(opts.adaptive_rho);
    const window_witness w = armed_resolves(rho_swing_sequence(20), opts, 1e-6);
    CHECK(w.refactorizations > 0);
    CHECK(w.polished == 0);
}

TEST_CASE("the sparse ADMM QP resolves at its defaults without heap allocation while the polish set is unchanged", "[alloc-gate]")
{
    const argmin::sparse_qp_options<> opts;
    REQUIRE(opts.polish);
    REQUIRE(opts.adaptive_rho);
    const window_witness w = armed_resolves(held_set_sequence(20), opts, 1e-6);
    CHECK(w.polished == 6);
    CHECK(w.polish_analyses == 0);
    CHECK(w.refactorizations > 0);
}
