#include "sparse_ldl_support.h"

#include "argmin/qp/detail/sparse_ldl_numeric.h"
#include "argmin/qp/detail/sparse_ldl_symbolic.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>

#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <random>
#include <vector>
#include <cstdint>
#include <numeric>
#include <algorithm>

using namespace argmin;
using namespace argmin::sparse_ldl_test;

namespace
{

using index_type = sparse<double>::StorageIndex;
using order_type = detail::ldl_index_vector<index_type>;

order_type random_order(std::int32_t n, std::uint32_t seed)
{
    std::vector<index_type> v(static_cast<std::size_t>(n));
    std::iota(v.begin(), v.end(), index_type(0));
    std::mt19937 rng(seed);
    std::shuffle(v.begin(), v.end(), rng);
    return Eigen::Map<const order_type>(v.data(), n);
}

template <class S>
sparse<S> permuted(const sparse<S>& K, const order_type& order)
{
    std::vector<index_type> position(static_cast<std::size_t>(order.size()));
    for(index_type k = 0; k < order.size(); ++k)
        position[static_cast<std::size_t>(order[k])] = k;
    triplets<S> t;
    for(index_type j = 0; j < K.cols(); ++j)
        for(typename sparse<S>::InnerIterator it(K, j); it; ++it)
            t.emplace_back(position[static_cast<std::size_t>(it.row())], position[static_cast<std::size_t>(j)], it.value());
    return from_triplets(static_cast<std::int32_t>(K.rows()), static_cast<std::int32_t>(K.cols()), t);
}

template <class S>
struct factored
{
    detail::sparse_ldl_symbolic<index_type> symbolic;
    detail::sparse_ldl_numeric<S, index_type> numeric;
    detail::ldl_outcome outcome;
};

template <class S>
factored<S> factor(const sparse<S>& K, const order_type& order, index_type positive, S delta, index_type capacity)
{
    factored<S> f{{}, {}, detail::ldl_outcome::over_capacity};
    f.symbolic.reserve(capacity);
    f.numeric.reserve(capacity, capacity * capacity);
    if(f.symbolic.analyze(K, order))
        f.outcome = f.numeric.factor(f.symbolic, K, positive, delta);
    return f;
}

template <class S>
Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> dense_factor(const factored<S>& f)
{
    const index_type n = f.symbolic.dimension();
    Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> L = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Zero(n, n);
    for(index_type j = 0; j < n; ++j)
        for(index_type p = f.symbolic.columns()[j]; p < f.symbolic.columns()[j + 1]; ++p)
            L(f.numeric.rows()[p], j) = f.numeric.values()[p];
    return L;
}

// The shifted matrix K + delta S under the order, factored by Eigen's simplicial LDL^T with no reordering of its own.
template <class S>
void check_against_simplicial(const sparse<S>& K, const order_type& order, index_type positive, S delta)
{
    const factored<S> f = factor(K, order, positive, delta, static_cast<index_type>(K.rows()));
    REQUIRE(f.outcome == detail::ldl_outcome::factored);
    sparse<S> shifted = K;
    for(index_type i = 0; i < K.rows(); ++i)
        shifted.coeffRef(i, i) += i < positive ? delta : -delta;
    Eigen::SimplicialLDLT<sparse<S>, Eigen::Lower, Eigen::NaturalOrdering<index_type>> reference(permuted(shifted, order));
    REQUIRE(reference.info() == Eigen::Success);
    const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> L_ref(reference.matrixL().nestedExpression());
    const S scale = std::max(S(1), L_ref.cwiseAbs().maxCoeff());
    CHECK((dense_factor(f) - L_ref).cwiseAbs().maxCoeff() <= S(1e-12) * scale);
    const S d_scale = reference.vectorD().cwiseAbs().maxCoeff();
    CHECK((f.numeric.diagonal().head(K.rows()) - reference.vectorD()).cwiseAbs().maxCoeff() <= S(1e-12) * d_scale);
}

template <class S>
S backward_error(const sparse<S>& K, const order_type& order, index_type positive, std::uint32_t seed)
{
    factored<S> f = factor(K, order, positive, S(0), static_cast<index_type>(K.rows()));
    REQUIRE(f.outcome == detail::ldl_outcome::factored);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    vector<S> b(K.rows()), x;
    for(index_type i = 0; i < b.size(); ++i)
        b[i] = static_cast<S>(value(rng));
    f.numeric.solve(f.symbolic, b, x);
    const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> dense(K);
    const S k_norm = dense.cwiseAbs().rowwise().sum().maxCoeff();
    return (K * x - b).cwiseAbs().maxCoeff() / (k_norm * x.cwiseAbs().maxCoeff() + b.cwiseAbs().maxCoeff());
}

sparse<double> arrow(bool dense_first)
{
    triplets<double> t;
    const std::int32_t hub = dense_first ? 0 : 4;
    for(std::int32_t i = 0; i < 5; ++i)
    {
        t.emplace_back(i, i, 4.0);
        if(i != hub)
        {
            t.emplace_back(i, hub, 1.0);
            t.emplace_back(hub, i, 1.0);
        }
    }
    return from_triplets(5, 5, t);
}

}

TEST_CASE("the sparse LDL^T elimination tree and column counts of a 5x5 arrow match the hand-derived values", "[sparse-ldl]")
{
    detail::sparse_ldl_symbolic<index_type> s;
    s.reserve(5);
    REQUIRE(s.analyze(arrow(false), order_type::LinSpaced(5, 0, 4)));
    CHECK(s.parent() == (order_type(5) << 4, 4, 4, 4, -1).finished());
    CHECK(s.counts() == (order_type(5) << 1, 1, 1, 1, 0).finished());
    REQUIRE(s.analyze(arrow(true), order_type::LinSpaced(5, 0, 4)));
    CHECK(s.parent() == (order_type(5) << 1, 2, 3, 4, -1).finished());
    CHECK(s.counts() == (order_type(5) << 4, 3, 2, 1, 0).finished());
    CHECK(s.nonzeros() == 10);
    REQUIRE(s.analyze(arrow(true), (order_type(5) << 4, 3, 2, 1, 0).finished()));
    CHECK(s.parent() == (order_type(5) << 4, 4, 4, 4, -1).finished());
    CHECK(s.nonzeros() == 4);
}

TEST_CASE("the sparse LDL^T matches Eigen's simplicial factor on random quasi-definite matrices", "[sparse-ldl]")
{
    for(const std::int32_t n : {10, 37, 90, 200})
        for(std::uint32_t seed = 1; seed <= 3; ++seed)
        {
            const std::int32_t positive = n * static_cast<std::int32_t>(seed) / 4;
            const sparse<double> K = random_quasi_definite<double>(positive, n - positive, seed * 7919u + static_cast<std::uint32_t>(n));
            check_against_simplicial(K, random_order(n, seed), positive, 0.0);
            check_against_simplicial(K, random_order(n, seed + 11u), positive, 1e-6);
            CHECK(backward_error(K, random_order(n, seed + 23u), positive, seed) <= 4500.0 * std::numeric_limits<double>::epsilon());
            const sparse<float> Kf = K.cast<float>();
            CHECK(backward_error(Kf, random_order(n, seed + 31u), positive, seed) <= 4500.0f * std::numeric_limits<float>::epsilon());
        }
}

TEST_CASE("the sparse LDL^T refuses a zero, non-finite or wrongly signed pivot", "[sparse-ldl]")
{
    const order_type natural = order_type::LinSpaced(2, 0, 1);
    const sparse<double> saddle = from_triplets(2, 2, triplets<double>{{0, 1, 1.0}, {1, 0, 1.0}});
    CHECK(factor(saddle, natural, 1, 0.0, 2).outcome == detail::ldl_outcome::zero_pivot);
    const sparse<double> indefinite = from_triplets(2, 2, triplets<double>{{0, 0, 1.0}, {0, 1, 2.0}, {1, 0, 2.0}, {1, 1, 1.0}});
    CHECK(factor(indefinite, natural, 2, 0.0, 2).outcome == detail::ldl_outcome::wrong_sign);
    CHECK(factor(indefinite, natural, 1, 0.0, 2).outcome == detail::ldl_outcome::factored);
    const sparse<double> poisoned = from_triplets(2, 2, triplets<double>{{0, 0, std::numeric_limits<double>::quiet_NaN()}, {1, 1, -1.0}});
    CHECK(factor(poisoned, natural, 1, 0.0, 2).outcome == detail::ldl_outcome::zero_pivot);
}

TEST_CASE("the sparse LDL^T refuses input beyond its reserved storage or an order that is not a permutation", "[sparse-ldl]")
{
    detail::sparse_ldl_symbolic<index_type> s;
    s.reserve(4);
    CHECK_FALSE(s.analyze(arrow(true), order_type::LinSpaced(5, 0, 4)));
    s.reserve(5);
    CHECK_FALSE(s.analyze(arrow(true), (order_type(5) << 0, 1, 1, 2, 3).finished()));
    REQUIRE(s.analyze(arrow(true), order_type::LinSpaced(5, 0, 4)));
    detail::sparse_ldl_numeric<double, index_type> f;
    f.reserve(5, 9);
    CHECK(f.factor(s, arrow(true), 5, 0.0) == detail::ldl_outcome::over_capacity);
}
