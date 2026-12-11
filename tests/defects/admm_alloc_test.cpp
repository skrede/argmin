// The counting eigen_assert must be defined before the first Eigen include.
#include "argmin/detail/diagnostics/alloc_counter.h"

#include "qp_alloc_problems.h"
#include "qp_alloc_sequence.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_admm_qp.h"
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

// ctrlpp's LMPC settings are tolerances 1e-3 with polish, warm start and adaptive rho on. The rho swing turns polish
// off and tightens the tolerances so a resolve runs past the rho interval, and scales the gradient by 100 on odd
// steps, which unbalances the residuals enough to trip the adaptive-rho refactorization.
sparse_qp_options<> sparse_options(bool rho_swing)
{
    sparse_qp_options<> opts;
    opts.polish = !rho_swing;
    opts.eps_abs = rho_swing ? 1e-8 : 1e-3;
    opts.eps_rel = opts.eps_abs;
    return opts;
}

// witnessed counts the armed polish re-analyses, or with the rho swing the armed rho refactorizations.
qp_window sparse_resolves(const mpc_layout& s, bool rho_swing)
{
    const std::vector<canonical_qp> seq = defects::qp_sequence(s, rho_swing, rho_swing ? 100.0 : 1.0);
    const sparse_qp_options<> opts = sparse_options(rho_swing);
    const Eigen::SparseMatrix<double> P = seq[0].P.sparseView();
    const Eigen::SparseMatrix<double> A = seq[0].A.sparseView();
    sparse_admm_qp_solver<double> solver;
    qp_result<double> out;
    const auto count = [&] { return rho_swing ? solver.iteration_factorizations() : solver.polish_analyses(); };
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

qp_window dense_admm_resolves(const mpc_layout& s)
{
    const std::vector<canonical_qp> seq = defects::qp_sequence(s, false, 1.0);
    dense_admm_qp_solver<double> solver(s.dimension(), static_cast<std::int32_t>(seq[0].A.rows()));
    qp_result<double> out;
    std::int32_t polished = 0;
    const std::size_t mallocs = defects::armed_sequence([&](std::size_t k) {
        if(k == 0)
            solver.solve_into(seq[0].P, seq[0].q, seq[0].A, seq[0].l, seq[0].u, out);
        else
            solver.resolve_into(seq[k].q, seq[k].l, seq[k].u, out);
        polished += k >= 3 && out.polished ? 1 : 0;
    });
    return {polished, mallocs};
}

}

TEST_CASE("the sparse ADMM resolve at ctrlpp's settings re-analyzes the polish system as the active set changes", "[qp-alloc]")
{
    CHECK(sparse_resolves(mpc_layout{10}, false).witnessed > 0);
}

TEST_CASE("the sparse ADMM QP polishes a changed active set without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(sparse_resolves(mpc_layout{10}, false).eigen_malloc == 0);
}

TEST_CASE("the sparse ADMM resolve refactors for an adaptive rho update inside the measured steps", "[qp-alloc]")
{
    CHECK(sparse_resolves(mpc_layout{20}, true).witnessed > 0);
}

TEST_CASE("the sparse ADMM QP refactors for an adaptive rho update without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(sparse_resolves(mpc_layout{20}, true).eigen_malloc == 0);
}

TEST_CASE("the dense ADMM resolve at 212 variables polishes on every step", "[qp-alloc]")
{
    CHECK(dense_admm_resolves(mpc_layout{70}).witnessed == 6);
}

TEST_CASE("the dense ADMM QP polishes at 212 variables without heap allocation", "[known-defect][!shouldfail]")
{
    CHECK(dense_admm_resolves(mpc_layout{70}).eigen_malloc == 0);
}
