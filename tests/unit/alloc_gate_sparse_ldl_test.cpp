#include "alloc_gate_support.h"

#include "sparse_ldl_support.h"

#include "argmin/qp/detail/sparse_kkt.h"
#include "argmin/qp/detail/sparse_ldl_numeric.h"
#include "argmin/qp/detail/sparse_ldl_symbolic.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <random>
#include <vector>
#include <cstdint>

namespace
{

using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::window_counts;
using index_type = argmin::sparse_ldl_test::sparse<double>::StorageIndex;

}

// Six polish systems of ctrlpp's linear MPC cell, each on a different random active set, are factored and solved in
// storage reserved once from the iteration KKT; the reduced systems are assembled outside the armed windows.
TEST_CASE("the sparse LDL^T factors and solves a changing polish system in reserved storage without heap allocation", "[sparse-ldl-alloc]")
{
    const argmin::sparse_ldl_test::polish_system s = argmin::sparse_ldl_test::lmpc_system(8, 3, 20);
    argmin::detail::sparse_kkt<double> full;
    argmin::sparse_ldl_test::analyze_full(full, s);
    REQUIRE(full.analyzed());
    argmin::detail::sparse_ldl_symbolic<index_type> symbolic;
    argmin::detail::sparse_ldl_numeric<double, index_type> numeric;
    symbolic.reserve(full.rows());
    numeric.reserve(full.rows(), full.factor_nonzeros());
    std::mt19937 rng(29u);
    std::vector<index_type> sizes;
    const index_type n = static_cast<index_type>(s.P.cols());
    for(std::int32_t step = 0; step < 6; ++step)
    {
        const Eigen::VectorXd signs = argmin::sparse_ldl_test::random_signs(static_cast<std::int32_t>(s.A.rows()), rng);
        const argmin::sparse_ldl_test::reduced_system r = argmin::sparse_ldl_test::reduce(s, full, signs);
        const Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(r.K.rows(), -1.0, 1.0);
        Eigen::VectorXd x(r.K.rows());
        bool analyzed = false;
        argmin::detail::ldl_outcome outcome = argmin::detail::ldl_outcome::over_capacity;
        const window_counts factor_window = run_armed([&] {
            analyzed = symbolic.analyze(r.K, r.order);
            outcome = numeric.factor(symbolic, r.K, n, 1e-6);
        });
        const window_counts solve_window = run_armed([&] { numeric.solve(symbolic, rhs, x); });
        REQUIRE(analyzed);
        REQUIRE(outcome == argmin::detail::ldl_outcome::factored);
        CHECK(factor_window.eigen == 0);
        CHECK(factor_window.c == 0);
        CHECK(solve_window.eigen == 0);
        CHECK(solve_window.c == 0);
        Eigen::VectorXd shifted = r.K * x;
        shifted.head(n) += 1e-6 * x.head(n);
        shifted.tail(r.K.rows() - n) -= 1e-6 * x.tail(r.K.rows() - n);
        const double k_norm = (r.K.cwiseAbs() * Eigen::VectorXd::Ones(r.K.cols())).maxCoeff() + 1e-6;
        CHECK((shifted - rhs).cwiseAbs().maxCoeff() <= 1e-10 * (k_norm * x.cwiseAbs().maxCoeff() + 1.0));
        sizes.push_back(symbolic.dimension());
    }
    CHECK(sizes.front() != sizes.back());
}
