#include "sparse_ldl_support.h"

#include "argmin/qp/detail/sparse_kkt.h"
#include "argmin/qp/detail/polish_active_set.h"
#include "argmin/qp/detail/sparse_polish_kkt.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <random>
#include <cstdint>
#include <algorithm>

using namespace argmin;
using namespace argmin::sparse_ldl_test;

namespace
{

constexpr double delta = 1e-6;

// [P + delta I, A_act^T; A_act, -delta I] with the rows of A_act in the set's order: lower rows, then upper rows.
Eigen::MatrixXd dense_reduced(const polish_system& s, const detail::polish_active_set<double>& set)
{
    const Eigen::MatrixXd A(s.A);
    const Eigen::Index n = s.P.cols(), k = set.size();
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n + k, n + k);
    K.topLeftCorner(n, n) = Eigen::MatrixXd(s.P) + delta * Eigen::MatrixXd::Identity(n, n);
    Eigen::Index r = n;
    for(const std::int32_t row : set.lower())
        K.row(r++).head(n) = A.row(row);
    for(const std::int32_t row : set.upper())
        K.row(r++).head(n) = A.row(row);
    K.topRightCorner(n, k) = K.bottomLeftCorner(k, n).transpose();
    K.bottomRightCorner(k, k).diagonal().setConstant(-delta);
    return K;
}

double polish_backward_error(detail::sparse_polish_kkt<double>& polish, const polish_system& s, const detail::polish_active_set<double>& set)
{
    REQUIRE(polish.solve(s.q, s.l, s.u, set, 0, 0));
    const Eigen::Index n = s.P.cols();
    Eigen::VectorXd rhs(n + set.size());
    rhs.head(n) = -s.q;
    set.fill_bounds(rhs.tail(set.size()), s.l, s.u);
    const Eigen::MatrixXd K = dense_reduced(s, set);
    const Eigen::VectorXd& x = polish.solution();
    return (K * x - rhs).cwiseAbs().maxCoeff() / (K.cwiseAbs().rowwise().sum().maxCoeff() * x.cwiseAbs().maxCoeff() + rhs.cwiseAbs().maxCoeff());
}

struct posed_polish
{
    explicit posed_polish(const polish_system& s)
        : full()
        , polish()
        , set(static_cast<std::int32_t>(s.A.rows()))
    {
        analyze_full(full, s);
        polish.resize(static_cast<std::int32_t>(s.A.rows()));
        polish.reserve(s.P, s.A, full);
    }

    detail::sparse_kkt<double> full;
    detail::sparse_polish_kkt<double> polish;
    detail::polish_active_set<double> set;
};

// Every reduced system is a principal submatrix of the iteration KKT eliminated in the induced order, so its factor
// never needs more than the full factor's nonzeros, the size the polish reserved.
void check_random_sets(const polish_system& s, std::uint32_t seed)
{
    posed_polish p(s);
    REQUIRE(p.full.analyzed());
    const std::int32_t m = static_cast<std::int32_t>(s.A.rows());
    std::mt19937 rng(seed);
    std::int32_t largest = 0;
    for(std::int32_t trial = 0; trial < 200; ++trial)
    {
        p.set.select(random_signs(m, rng), m, 0.5);
        REQUIRE(p.polish.prepare(s.P, s.A, p.full, p.set, delta));
        CHECK(p.polish.factor_nonzeros() <= p.full.factor_nonzeros());
        largest = std::max(largest, static_cast<std::int32_t>(p.polish.factor_nonzeros()));
        // Unpivoted elimination of a delta-regularized system lets entries grow by up to |A|^2 / delta, so before
        // refinement its backward error reaches some 1e4 round-offs, as Eigen's simplicial factor's does.
        if(trial % 25 == 0)
            CHECK(polish_backward_error(p.polish, s, p.set) <= 1e-10);
    }
    CHECK(largest > 0);
    CHECK(p.polish.analyses() == 200);
}

}

TEST_CASE("the polish factor of a random active set fits the iteration KKT's factor on ctrlpp's linear MPC cell", "[sparse-ldl]")
{
    check_random_sets(lmpc_system(8, 3, 20), 1u);
}

TEST_CASE("the polish factor of a random active set fits the iteration KKT's factor on a control QP with slacks", "[sparse-ldl]")
{
    check_random_sets(control_system(), 2u);
}

TEST_CASE("the polish factor of a random active set fits the iteration KKT's factor on a random sparse QP", "[sparse-ldl]")
{
    check_random_sets(random_system(60, 90, 3u), 3u);
}

TEST_CASE("the polish refuses a reduced system that is not quasi-definite or carries a NaN", "[sparse-ldl]")
{
    polish_system s = random_system(20, 30, 4u);
    {
        posed_polish p(s);
        // Without active rows: A^T A / delta can outweigh a negative P and leave the system quasi-definite.
        p.set.select(Eigen::VectorXd::Zero(30), 30, 0.5);
        REQUIRE(p.polish.prepare(s.P, s.A, p.full, p.set, delta));
        s.P = -s.P;
        p.polish.invalidate();
        CHECK_FALSE(p.polish.prepare(s.P, s.A, p.full, p.set, delta));
        s.P = -s.P;
    }
    s.A.valuePtr()[0] = std::numeric_limits<double>::quiet_NaN();
    posed_polish p(s);
    p.set.select(Eigen::VectorXd::Ones(30), 30, 0.5);
    CHECK_FALSE(p.polish.prepare(s.P, s.A, p.full, p.set, delta));
}
