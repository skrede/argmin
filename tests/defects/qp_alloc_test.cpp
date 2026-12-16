// The counting eigen_assert must be defined before the first Eigen include.
#include "argmin/detail/diagnostics/alloc_counter.h"

#include "qp_alloc_problems.h"
#include "qp_alloc_sequence.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_active_set_qp.h"

#include "argmin/options/qp_options.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <vector>
#include <cstddef>
#include <cstdint>

using namespace argmin;

namespace
{

using defects::canonical_qp;
using defects::mpc_layout;
using defects::qp_window;

template <int N>
struct adapter_sequence
{
    std::vector<canonical_qp> data;
    std::vector<Eigen::Vector<double, N>> q;
    std::vector<Eigen::Vector<double, N>> seeds;
};

// The partition change pins the first input row to 0.2 on odd steps, an inequality turning into an equality. The
// adapter needs a start feasible for every row, so such a step is seeded inside its tick, as a caller would.
template <int N>
adapter_sequence<N> adapter_steps(const mpc_layout& s, bool partition_change)
{
    adapter_sequence<N> a{defects::qp_sequence(s, !partition_change, 1.0), {}, {}};
    for(std::size_t k = 0; k < a.data.size(); ++k)
    {
        const bool pinned = partition_change && k % 2 != 0;
        if(pinned)
            a.data[k].l[s.equality_rows()] = a.data[k].u[s.equality_rows()] = 0.2;
        a.q.push_back(a.data[k].q);
        a.seeds.push_back(defects::mpc_rollout(s, partition_change ? static_cast<std::int32_t>(k) : 2, pinned ? 0.2 : 0.0));
    }
    return a;
}

template <int N>
qp_window adapter_resolves(const mpc_layout& s, bool partition_change)
{
    const adapter_sequence<N> a = adapter_steps<N>(s, partition_change);
    const Eigen::Matrix<double, N, N> P = a.data[0].P;
    const Eigen::Matrix<double, Eigen::Dynamic, N> A = a.data[0].A;
    const Eigen::VectorXd no_dual(0);
    dense_active_set_qp_solver<double, N> solver(s.dimension(), static_cast<std::int32_t>(A.rows()));
    qp_result<double, N> out;
    std::int32_t solved = 0;
    const std::size_t mallocs = defects::armed_sequence([&](std::size_t k) {
        const bool seeded = (k > 0 && !partition_change) || !solver.warm_start(a.seeds[k], no_dual).has_value();
        const auto err = k == 0 ? solver.solve_into(P, a.q[0], A, a.data[0].l, a.data[0].u, out)
                                : solver.resolve_into(a.q[k], a.data[k].l, a.data[k].u, out);
        const bool ok = seeded && !err.has_value() && out.iterations > 0 && out.status == qp_solve_status::solved;
        solved += k >= 3 && ok ? 1 : 0;
    });
    return {solved, mallocs};
}

}

TEST_CASE("the dense active-set resolve at a fixed dimension solves across partition changes", "[qp-alloc]")
{
    CHECK(adapter_resolves<17>(mpc_layout{5}, true).witnessed == 6);
}

TEST_CASE("the dense active-set QP resolves across a partition change at a fixed dimension without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(adapter_resolves<17>(mpc_layout{5}, true).eigen_malloc == 0);
}

TEST_CASE("the dense active-set resolve at 32 variables solves across partition changes", "[qp-alloc]")
{
    CHECK(adapter_resolves<Eigen::Dynamic>(mpc_layout{10}, true).witnessed == 6);
}

TEST_CASE("the dense active-set QP resolves across a partition change at 32 variables without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(adapter_resolves<Eigen::Dynamic>(mpc_layout{10}, true).eigen_malloc == 0);
}

TEST_CASE("the dense active-set resolve at 32 variables solves with the partition held", "[qp-alloc]")
{
    CHECK(adapter_resolves<Eigen::Dynamic>(mpc_layout{10}, false).witnessed == 6);
}

TEST_CASE("the dense active-set QP resolves with the partition held at 32 variables without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(adapter_resolves<Eigen::Dynamic>(mpc_layout{10}, false).eigen_malloc == 0);
}
