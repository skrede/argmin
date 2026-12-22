#ifndef HPP_GUARD_ARGMIN_TESTS_UNIT_SPARSE_LDL_SUPPORT_H
#define HPP_GUARD_ARGMIN_TESTS_UNIT_SPARSE_LDL_SUPPORT_H

#include "sparse_control_qp_family.h"

#include "argmin/qp/detail/sparse_kkt.h"
#include "argmin/qp/detail/sparse_ldl_symbolic.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <cmath>
#include <random>
#include <vector>
#include <cstdint>

namespace argmin::sparse_ldl_test
{

template <class S>
using sparse = Eigen::SparseMatrix<S, Eigen::ColMajor>;

template <class S>
using triplets = std::vector<Eigen::Triplet<S, typename sparse<S>::StorageIndex>>;

template <class S>
sparse<S> from_triplets(std::int32_t rows, std::int32_t cols, const triplets<S>& t)
{
    sparse<S> m(rows, cols);
    m.setFromTriplets(t.begin(), t.end());
    m.makeCompressed();
    return m;
}

// [H, B^T; B, -G] with H and G strictly diagonally dominant with a positive diagonal, both triangles stored.
template <class S>
sparse<S> random_quasi_definite(std::int32_t positive, std::int32_t negative, std::uint32_t seed)
{
    const std::int32_t n = positive + negative;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    std::uniform_int_distribution<std::int32_t> pick(0, n - 1);
    std::vector<double> dominance(static_cast<std::size_t>(n), 0.5);
    triplets<S> t;
    for(std::int32_t e = 0; e < 3 * n; ++e)
    {
        const std::int32_t i = pick(rng), j = pick(rng);
        const double a = value(rng);
        if(i == j)
            continue;
        if((i < positive) == (j < positive))
        {
            dominance[static_cast<std::size_t>(i)] += std::abs(a);
            dominance[static_cast<std::size_t>(j)] += std::abs(a);
        }
        t.emplace_back(i, j, static_cast<S>(a));
        t.emplace_back(j, i, static_cast<S>(a));
    }
    for(std::int32_t i = 0; i < n; ++i)
        t.emplace_back(i, i, static_cast<S>((i < positive ? 1.0 : -1.0) * (dominance[static_cast<std::size_t>(i)] + std::abs(value(rng)))));
    return from_triplets(n, n, t);
}

struct polish_system
{
    sparse<double> P;
    sparse<double> A;
    Eigen::VectorXd q;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
};

// ctrlpp's linear MPC cell: x_{k+1} = Ad x_k + B u_k with a bidiagonal Ad, box rows on every input.
inline polish_system lmpc_system(std::int32_t nx, std::int32_t nu, std::int32_t h)
{
    const std::int32_t n_x = (h + 1) * nx, n = n_x + h * nu, m = n_x + h * nu;
    triplets<double> p, a;
    for(std::int32_t i = 0; i < n; ++i)
        p.emplace_back(i, i, i >= n_x ? 0.1 : (i >= h * nx ? 10.0 : 1.0));
    for(std::int32_t i = 0; i < nx; ++i)
        a.emplace_back(i, i, 1.0);
    for(std::int32_t k = 0; k < h; ++k)
        for(std::int32_t i = 0; i < nx; ++i)
        {
            const std::int32_t r = nx + k * nx + i;
            a.emplace_back(r, (k + 1) * nx + i, 1.0);
            a.emplace_back(r, k * nx + i, -0.9);
            if(i + 1 < nx)
                a.emplace_back(r, k * nx + i + 1, -0.1);
            if(i < nu)
                a.emplace_back(r, n_x + k * nu + i, -1.0);
        }
    for(std::int32_t r = n_x; r < m; ++r)
        a.emplace_back(r, r, 1.0);
    polish_system s{from_triplets(n, n, p), from_triplets(m, n, a), Eigen::VectorXd::LinSpaced(n, -1.0, 1.0), Eigen::VectorXd::Zero(m), Eigen::VectorXd::Zero(m)};
    s.l.tail(m - n_x).setConstant(-0.3);
    s.u.tail(m - n_x).setConstant(0.3);
    return s;
}

inline polish_system control_system()
{
    const control_qp_data::control_qp c = control_qp_data::make_control_qp(10, 6, 3, true, 1000003u);
    return {c.P, c.A, c.q, c.l.cwiseMax(-1e3), c.u.cwiseMin(1e3)};
}

// P = B^T B + I over a sparse B, and a sparse A with one unit entry per row so that no row is empty.
inline polish_system random_system(std::int32_t n, std::int32_t m, std::uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    std::uniform_int_distribution<std::int32_t> column(0, n - 1);
    triplets<double> b, a;
    for(std::int32_t r = 0; r < n; ++r)
        for(std::int32_t e = 0; e < 2; ++e)
            b.emplace_back(r, column(rng), value(rng));
    for(std::int32_t r = 0; r < m; ++r)
    {
        a.emplace_back(r, column(rng), 1.0);
        a.emplace_back(r, column(rng), value(rng));
    }
    const sparse<double> B = from_triplets(n, n, b);
    const sparse<double> gram = B.transpose() * B;
    sparse<double> eye(n, n);
    eye.setIdentity();
    sparse<double> P = 0.5 * (gram + sparse<double>(gram.transpose())) + eye;
    P.makeCompressed();
    return {P, from_triplets(m, n, a), Eigen::VectorXd::Constant(n, 0.5), Eigen::VectorXd::Constant(m, -1.0), Eigen::VectorXd::Constant(m, 1.0)};
}

// Analyzes the iteration KKT the solver poses, whose ordering and factor size the polish inherits.
inline void analyze_full(detail::sparse_kkt<double>& kkt, const polish_system& s)
{
    const std::vector<double> rho_inv(static_cast<std::size_t>(s.A.rows()), 10.0);
    kkt.analyze(s.P, s.A, 1e-6, rho_inv);
}

// The polish's reduced system for the rows with a nonzero sign, both triangles stored and unregularized, with the
// order the iteration KKT's order induces on it.
struct reduced_system
{
    sparse<double> K;
    detail::ldl_index_vector<sparse<double>::StorageIndex> order;
};

inline reduced_system reduce(const polish_system& s, const detail::sparse_kkt<double>& full, const Eigen::VectorXd& signs)
{
    const std::int32_t n = static_cast<std::int32_t>(s.P.cols());
    std::vector<std::int32_t> slot(static_cast<std::size_t>(signs.size()), -1);
    std::int32_t k = 0;
    for(std::int32_t i = 0; i < signs.size(); ++i)
        slot[static_cast<std::size_t>(i)] = signs[i] != 0.0 ? k++ : -1;
    triplets<double> t;
    for(std::int32_t j = 0; j < n; ++j)
    {
        for(sparse<double>::InnerIterator it(s.P, j); it; ++it)
            t.emplace_back(static_cast<std::int32_t>(it.row()), j, it.value());
        for(sparse<double>::InnerIterator it(s.A, j); it; ++it)
            if(const std::int32_t r = slot[static_cast<std::size_t>(it.row())]; r >= 0)
            {
                t.emplace_back(n + r, j, it.value());
                t.emplace_back(j, n + r, it.value());
            }
    }
    reduced_system out{from_triplets(n + k, n + k, t), detail::ldl_index_vector<sparse<double>::StorageIndex>(n + k)};
    std::int32_t next = 0;
    for(const std::int32_t column : full.pivot_order())
        if(column < n || slot[static_cast<std::size_t>(column - n)] >= 0)
            out.order[next++] = column < n ? column : n + slot[static_cast<std::size_t>(column - n)];
    return out;
}

// Signs of a random active set: about a third of the rows at each bound, the rest inactive.
inline Eigen::VectorXd random_signs(std::int32_t m, std::mt19937& rng)
{
    std::uniform_int_distribution<std::int32_t> side(-1, 1);
    Eigen::VectorXd y(m);
    for(std::int32_t i = 0; i < m; ++i)
        y[i] = side(rng);
    return y;
}

}

#endif
