// The counting eigen_assert must be defined before the first Eigen include.
#include "argmin/detail/diagnostics/alloc_counter.h"

#include "qp_alloc_problems.h"
#include "qp_alloc_sequence.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/sparse_admm_qp.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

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

// ctrlpp's LMPC settings are tolerances 1e-3 with polish, warm start and adaptive rho on. witnessed counts the armed
// polish re-analyses.
qp_window sparse_resolves(const mpc_layout& s)
{
    const std::vector<canonical_qp> seq = defects::qp_sequence(s, false, 1.0);
    sparse_qp_options<> opts;
    opts.eps_abs = 1e-3;
    opts.eps_rel = 1e-3;
    const Eigen::SparseMatrix<double> P = seq[0].P.sparseView();
    const Eigen::SparseMatrix<double> A = seq[0].A.sparseView();
    sparse_admm_qp_solver<double> solver;
    qp_result<double> out;
    const auto count = [&] { return solver.polish_analyses(); };
    std::size_t before = 0;
    const std::size_t mallocs = defects::armed_sequence([&](std::size_t k) {
        if(k == 0)
            solver.solve_into(P, seq[0].q, A, seq[0].l, seq[0].u, out, opts);
        else
            solver.resolve_into(seq[k].q, seq[k].l, seq[k].u, out, opts);
        before = k == 2 ? count() : before;
    });
    return {static_cast<std::int32_t>(count() - before), mallocs};
}

}

TEST_CASE("the sparse ADMM resolve at ctrlpp's settings re-analyzes the polish system as the active set changes", "[qp-alloc]")
{
    CHECK(sparse_resolves(mpc_layout{10}).witnessed > 0);
}

TEST_CASE("the sparse ADMM QP polishes a changed active set without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(sparse_resolves(mpc_layout{10}).eigen_malloc == 0);
}
