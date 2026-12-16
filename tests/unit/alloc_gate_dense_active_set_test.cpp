#include "alloc_gate_support.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_active_set_qp.h"

#include <Eigen/Core>

#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace
{

using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::window_counts;

// ctrlpp's NMPC layout z = [x_0 .. x_h, u_0 .. u_{h-1}] with two states and one input, posed as l <= A z <= u: the
// initial state and the double-integrator dynamics are 2(h + 1) equality rows, each input a box row of half-width 0.5.
struct mpc_layout
{
    std::int32_t horizon;

    std::int32_t n() const { return 3 * horizon + 2; }

    std::int32_t m_eq() const { return 2 * (horizon + 1); }

    std::int32_t m() const { return m_eq() + horizon; }

    double weight(std::int32_t i) const { return i >= 2 * horizon ? 10.0 : 1.0; }
};

template <int N>
struct resolve_step
{
    Eigen::Vector<double, N> q;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
    Eigen::Vector<double, N> seed;
    std::int32_t equality_rows;
};

template <int N>
struct mpc_sequence
{
    Eigen::Matrix<double, N, N> P;
    Eigen::Matrix<double, Eigen::Dynamic, N> A;
    std::vector<resolve_step<N>> steps;
};

template <int N>
void pose(const mpc_layout& s, mpc_sequence<N>& seq)
{
    seq.P.setZero(s.n(), s.n());
    seq.A.setZero(s.m(), s.n());
    seq.A(0, 0) = seq.A(1, 1) = 1.0;
    for(std::int32_t k = 0; k < s.horizon; ++k)
    {
        const std::int32_t r = 2 + 2 * k, x = 2 * k, u = s.m_eq() + k;
        seq.A.row(r).segment(x, 3) << -1.0, -0.1, 1.0;
        seq.A(r, u) = -0.005;
        seq.A(r + 1, x + 1) = -1.0;
        seq.A(r + 1, x + 3) = 1.0;
        seq.A(r + 1, u) = -0.1;
        seq.A(u, u) = 1.0;
        seq.P(u, u) = 0.1;
    }
    for(std::int32_t i = 0; i < s.m_eq(); ++i)
        seq.P(i, i) = s.weight(i);
}

// The reference moves with k and the initial state with b; a pinned step fixes the first input at 0.2, turning its box
// row into an equality. The seed rolls the initial state out under that input, so it is feasible for every row.
template <int N>
resolve_step<N> make_step(const mpc_layout& s, std::int32_t k, std::int32_t b, bool pinned)
{
    const std::int32_t m_eq = s.m_eq();
    resolve_step<N> st{Eigen::Vector<double, N>::Zero(s.n()), Eigen::VectorXd::Constant(s.m(), -0.5), Eigen::VectorXd::Constant(s.m(), 0.5),
                       Eigen::Vector<double, N>::Zero(s.n()), m_eq + (pinned ? 1 : 0)};
    for(std::int32_t t = 0; t <= s.horizon; ++t)
        st.q[2 * t] = -s.weight(2 * t) * 0.05 * k;
    st.l.head(m_eq).setZero();
    st.u.head(m_eq).setZero();
    st.l[0] = st.u[0] = st.seed[0] = 1.0 + 0.25 * ((b % 3) - 1);
    st.l[1] = st.u[1] = st.seed[1] = b % 2 != 0 ? 0.1 : -0.1;
    if(pinned)
        st.l[m_eq] = st.u[m_eq] = st.seed[m_eq] = 0.2;
    for(std::int32_t t = 0; t < s.horizon; ++t)
    {
        st.seed[2 * t + 2] = st.seed[2 * t] + 0.1 * st.seed[2 * t + 1] + 0.005 * st.seed[m_eq + t];
        st.seed[2 * t + 3] = st.seed[2 * t + 1] + 0.1 * st.seed[m_eq + t];
    }
    return st;
}

// A held sequence keeps the bounds of step 2 and moves only the reference.
template <int N>
mpc_sequence<N> make_sequence(const mpc_layout& s, bool partition_change)
{
    mpc_sequence<N> seq;
    pose(s, seq);
    for(std::int32_t k = 0; k < 9; ++k)
        seq.steps.push_back(make_step<N>(s, k, partition_change ? k : 2, partition_change && k % 2 != 0));
    return seq;
}

// OSQP's conditions: P x + q + A^T y = 0, l <= A x <= u, y_i < 0 only on a row at its lower bound, y_i > 0 only at its upper.
template <int N>
void check_kkt(const mpc_sequence<N>& seq, const resolve_step<N>& st, const argmin::qp_result<double, N>& out)
{
    const Eigen::VectorXd ax = seq.A * out.x;
    const Eigen::VectorXd stationarity = seq.P * out.x + st.q + seq.A.transpose() * out.y;
    double violation = 0.0, slack = 0.0;
    for(std::int32_t i = 0; i < static_cast<std::int32_t>(ax.size()); ++i)
    {
        violation = std::max({violation, st.l[i] - ax[i], ax[i] - st.u[i]});
        if(out.y[i] < -1e-9)
            slack = std::max(slack, ax[i] - st.l[i]);
        if(out.y[i] > 1e-9)
            slack = std::max(slack, st.u[i] - ax[i]);
    }
    CHECK(stationarity.lpNorm<Eigen::Infinity>() < 1e-8);
    CHECK(violation < 1e-9);
    CHECK(slack < 1e-9);
}

struct window_witness
{
    std::int32_t dimension;
    std::int32_t fewest_equality_rows;
    std::int32_t most_equality_rows;
};

// With partition changes every step is seeded, as a caller would when its start moves; a held sequence resolves from
// the last solution. Every resolve must solve and meet the KKT conditions, checked unarmed.
template <int N>
window_counts armed_resolve(argmin::dense_active_set_qp_solver<double, N>& solver, const mpc_sequence<N>& seq, std::size_t k, bool seeded, argmin::qp_result<double, N>& out)
{
    const resolve_step<N>& st = seq.steps[k];
    const Eigen::VectorXd no_dual(0);
    bool ok = true;
    const window_counts counts = run_armed([&] {
        if(seeded)
            ok = !solver.warm_start(st.seed, no_dual).has_value();
        ok = ok && !solver.resolve_into(st.q, st.l, st.u, out).has_value();
    });
    INFO("resolve " << k);
    REQUIRE(ok);
    REQUIRE(out.status == argmin::qp_solve_status::solved);
    check_kkt(seq, st, out);
    return counts;
}

// Step 0 poses the problem and steps 1-2 warm the solver; steps 3-8 are the measured window.
template <int N>
window_witness armed_resolves(const mpc_layout& s, bool partition_change)
{
    const mpc_sequence<N> seq = make_sequence<N>(s, partition_change);
    argmin::dense_active_set_qp_solver<double, N> solver(s.n(), s.m());
    argmin::qp_result<double, N> out;
    REQUIRE_FALSE(solver.warm_start(seq.steps[0].seed, Eigen::VectorXd(0)).has_value());
    REQUIRE_FALSE(solver.solve_into(seq.P, seq.steps[0].q, seq.A, seq.steps[0].l, seq.steps[0].u, out).has_value());
    window_witness w{0, s.m(), 0};
    for(std::size_t k = 1; k < seq.steps.size(); ++k)
    {
        const window_counts counts = armed_resolve(solver, seq, k, partition_change, out);
        if(k < 3)
            continue;
        INFO("resolve " << k);
        CHECK(out.iterations > 0);
        CHECK(counts.eigen == 0);
        CHECK(counts.c == 0);
        w.fewest_equality_rows = std::min(w.fewest_equality_rows, seq.steps[k].equality_rows);
        w.most_equality_rows = std::max(w.most_equality_rows, seq.steps[k].equality_rows);
    }
    w.dimension = static_cast<std::int32_t>(out.x.size());
    return w;
}
}

TEST_CASE("the dense active-set QP resolves across partition changes without heap allocation", "[alloc-gate]")
{
    const window_witness w = armed_resolves<17>(mpc_layout{5}, true);
    CHECK(w.fewest_equality_rows < w.most_equality_rows);
}

TEST_CASE("the dense active-set QP resolves at 62 variables without heap allocation", "[alloc-gate]")
{
    const window_witness w = armed_resolves<Eigen::Dynamic>(mpc_layout{20}, true);
    CHECK(w.dimension == 62);
    CHECK(w.fewest_equality_rows < w.most_equality_rows);
}

TEST_CASE("the dense active-set QP resolves with the partition held at 32 variables without heap allocation", "[alloc-gate]")
{
    const window_witness w = armed_resolves<Eigen::Dynamic>(mpc_layout{10}, false);
    CHECK(w.dimension == 32);
    CHECK(w.fewest_equality_rows == w.most_equality_rows);
}
