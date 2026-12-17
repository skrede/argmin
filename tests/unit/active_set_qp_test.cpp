#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/givens_qr_update.h"

#include <Eigen/Core>
#include <Eigen/QR>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

using Catch::Approx;
using namespace argmin;
using namespace argmin::detail;

namespace
{

using stateful_result = active_set_qp_solver<double>::result_type;

stateful_result solve_stateful(const Eigen::MatrixXd& G, const Eigen::VectorXd& d, const Eigen::MatrixXd& A_eq, const Eigen::VectorXd& b_eq,
                               const Eigen::MatrixXd& A_in, const Eigen::VectorXd& b_in, const Eigen::VectorXd& x0, const qp_options<>& opts = {})
{
    active_set_qp_solver<double> solver(static_cast<std::int32_t>(G.rows()), static_cast<std::int32_t>(A_eq.rows() + A_in.rows()));
    return solver.solve(G, d, A_eq, b_eq, A_in, b_in, x0, opts);
}

stateful_result solve_stateful_box(const Eigen::MatrixXd& G, const Eigen::VectorXd& d, const Eigen::MatrixXd& A_eq, const Eigen::VectorXd& b_eq,
                                   const Eigen::MatrixXd& A_in, const Eigen::VectorXd& b_in, const Eigen::VectorXd& lower,
                                   const Eigen::VectorXd& upper, const Eigen::VectorXd& x0)
{
    const auto n = static_cast<std::int32_t>(G.rows());
    active_set_qp_solver<double> solver(n, static_cast<std::int32_t>(A_eq.rows() + A_in.rows()) + 2 * n);
    return solver.solve(G, d, A_eq, b_eq, A_in, b_in, lower, upper, x0);
}

// N&W Example 16.1, p. 443: min 0.5 x^T G x + d^T x s.t. x1 + x3 = 3, x2 + x3 = 0, started on the rows at (1, -2, 2).
// x* = (2, -1, 1), where G x* + d = (3, -2, 1) = A_eq^T lambda gives lambda = (3, -2).
struct nw_example_16_1
{
    Eigen::MatrixXd G{{6.0, 2.0, 1.0}, {2.0, 5.0, 2.0}, {1.0, 2.0, 4.0}};
    Eigen::VectorXd d{{-8.0, -3.0, -3.0}};
    Eigen::MatrixXd A_eq{{1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}};
    Eigen::VectorXd b_eq{{3.0, 0.0}};

    stateful_result solve() const { return solve_stateful(G, d, A_eq, b_eq, Eigen::MatrixXd(0, 3), Eigen::VectorXd(0), Eigen::VectorXd{{1.0, -2.0, 2.0}}); }
};

// N&W 2e Example 16.3 with its rows as a_i^T x >= b_i: min (x1 - 1)^2 + (x2 - 2.5)^2 over x1 - 2 x2 + 2 >= 0,
// -x1 - 2 x2 + 6 >= 0, -x1 + 2 x2 + 2 >= 0, x1 >= 0 and x2 >= 0, started at the vertex (2, 0). At x* = (1.4, 1.7) only
// the first row is active: G x* + d = (0.8, -1.6) = mu (1, -2) gives mu = 0.8, and every other multiplier is zero.
struct nw_example_16_3
{
    Eigen::MatrixXd G{{2.0, 0.0}, {0.0, 2.0}};
    Eigen::VectorXd d{{-2.0, -5.0}};
    Eigen::MatrixXd A_in{{1.0, -2.0}, {-1.0, -2.0}, {-1.0, 2.0}, {1.0, 0.0}, {0.0, 1.0}};
    Eigen::VectorXd b_in{{-2.0, -6.0, -2.0, 0.0, 0.0}};

    stateful_result solve(const qp_options<>& opts = {}) const
    {
        return solve_stateful(G, d, Eigen::MatrixXd(0, 2), Eigen::VectorXd(0), A_in, b_in, Eigen::VectorXd{{2.0, 0.0}}, opts);
    }
};

}

TEST_CASE("active_set_qp_solver solves an unconstrained QP", "[qp]")
{
    // min 0.5 x^T (2I) x + [-2, -4]^T x = x1^2 + x2^2 - 2*x1 - 4*x2; the gradient vanishes at x* = [1, 2].
    Eigen::MatrixXd G = 2.0 * Eigen::MatrixXd::Identity(2, 2);
    Eigen::VectorXd d{{-2.0, -4.0}};
    Eigen::MatrixXd A_eq(0, 2);
    Eigen::VectorXd b_eq(0);
    Eigen::MatrixXd A_ineq(0, 2);
    Eigen::VectorXd b_ineq(0);
    Eigen::VectorXd x0{{0.0, 0.0}};

    auto result = solve_stateful(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(1.0).margin(1e-10));
    CHECK(result.x[1] == Approx(2.0).margin(1e-10));
}

TEST_CASE("active_set_qp_solver solves an equality-constrained QP", "[qp]")
{
    // min 0.5 x^T (2I) x   s.t.  x1 + x2 = 1
    // Solution: x* = [0.5, 0.5]
    Eigen::MatrixXd G = 2.0 * Eigen::MatrixXd::Identity(2, 2);
    Eigen::VectorXd d = Eigen::VectorXd::Zero(2);
    Eigen::MatrixXd A_eq(1, 2);
    A_eq << 1.0, 1.0;
    Eigen::VectorXd b_eq{{1.0}};
    Eigen::MatrixXd A_ineq(0, 2);
    Eigen::VectorXd b_ineq(0);
    Eigen::VectorXd x0{{0.5, 0.5}};

    auto result = solve_stateful(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(0.5).margin(1e-10));
    CHECK(result.x[1] == Approx(0.5).margin(1e-10));
}

TEST_CASE("active_set_qp_solver solves an inequality-constrained QP", "[qp]")
{
    const auto result = nw_example_16_3{}.solve();

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(1.4).margin(1e-8));
    CHECK(result.x[1] == Approx(1.7).margin(1e-8));
}

TEST_CASE("active_set_qp_solver solves a box-constrained QP", "[qp]")
{
    // min 0.5 x^T I x + [-2, -3]^T x
    // Unconstrained min: [2, 3]. With bounds [0,1]^2: x* = [1, 1].
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(2, 2);
    Eigen::VectorXd d{{-2.0, -3.0}};
    Eigen::MatrixXd A_eq(0, 2);
    Eigen::VectorXd b_eq(0);
    Eigen::MatrixXd A_ineq(0, 2);
    Eigen::VectorXd b_ineq(0);
    Eigen::VectorXd lower{{0.0, 0.0}};
    Eigen::VectorXd upper{{1.0, 1.0}};
    Eigen::VectorXd x0{{0.5, 0.5}};

    auto result = solve_stateful_box(G, d, A_eq, b_eq, A_ineq, b_ineq, lower, upper, x0);

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(1.0).margin(1e-8));
    CHECK(result.x[1] == Approx(1.0).margin(1e-8));
}

TEST_CASE("active_set_qp_solver solves a QP with equality, inequality and box rows", "[qp]")
{
    // min 0.5 x^T x s.t. x1 + x2 + x3 = 1, x1 - x2 >= 0, 0 <= xi <= 2. The minimizer on the equality plane,
    // x = (1/3, 1/3, 1/3), meets x1 >= x2 weakly and lies inside the box.
    const Eigen::MatrixXd A_eq{{1.0, 1.0, 1.0}};
    const Eigen::VectorXd lower = Eigen::VectorXd::Zero(3);
    const Eigen::VectorXd upper = Eigen::VectorXd::Constant(3, 2.0);

    const auto result = solve_stateful_box(Eigen::MatrixXd::Identity(3, 3), Eigen::VectorXd::Zero(3), A_eq, Eigen::VectorXd{{1.0}},
                                           Eigen::MatrixXd{{1.0, -1.0, 0.0}}, Eigen::VectorXd{{0.0}}, lower, upper,
                                           Eigen::VectorXd{{0.5, 0.3, 0.2}});

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x.sum() == Approx(1.0).margin(1e-8));
    CHECK(result.x[0] >= result.x[1] - 1e-8);
    CHECK(result.x.minCoeff() >= -1e-8);
    CHECK(result.x.maxCoeff() <= 2.0 + 1e-8);
    CHECK(result.x[0] == Approx(1.0 / 3.0).margin(1e-6));
    CHECK(result.x[1] == Approx(1.0 / 3.0).margin(1e-6));
    CHECK(result.x[2] == Approx(1.0 / 3.0).margin(1e-6));
}

TEST_CASE("active_set_qp_solver solves a QP with a weakly active inequality", "[qp]")
{
    // min x1^2 + (x2+1)^2   s.t. x1 >= 0, x2 >= 0
    // = 0.5 x^T (2I) x + [0, 2]^T x + const
    // Unconstrained min: (0, -1). With x2 >= 0: x* = (0, 0).
    // Constraint x1 >= 0 is weakly active (lambda_1 = 0 at solution).
    Eigen::MatrixXd G = 2.0 * Eigen::MatrixXd::Identity(2, 2);
    Eigen::VectorXd d{{0.0, 2.0}};
    Eigen::MatrixXd A_eq(0, 2);
    Eigen::VectorXd b_eq(0);
    Eigen::MatrixXd A_ineq(2, 2);
    A_ineq << 1.0, 0.0,
              0.0, 1.0;
    Eigen::VectorXd b_ineq{{0.0, 0.0}};
    Eigen::VectorXd x0{{1.0, 1.0}};

    auto result = solve_stateful(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(0.0).margin(1e-8));
    CHECK(result.x[1] == Approx(0.0).margin(1e-8));
}

TEST_CASE("active_set_qp_solver solves N&W Example 16.1", "[qp]")
{
    const auto result = nw_example_16_1{}.solve();

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(2.0).margin(1e-8));
    CHECK(result.x[1] == Approx(-1.0).margin(1e-8));
    CHECK(result.x[2] == Approx(1.0).margin(1e-8));
}

// The multipliers satisfy A_W^T lambda = G x + d at the solution (N&W 2e eq. 16.30); each case below derives them in
// closed form from the KKT conditions and pins their values and, for inequalities, their signs.
TEST_CASE("active_set_qp_solver equality multipliers match hand-derived KKT duals", "[qp][dual]")
{
    // Equality multipliers are free in sign.
    const auto result = nw_example_16_1{}.solve();

    CHECK(result.status == qp_status::optimal);
    REQUIRE(result.lambda.size() == 2);
    CHECK(result.lambda[0] == Approx(3.0).margin(1e-8));
    CHECK(result.lambda[1] == Approx(-2.0).margin(1e-8));
}

TEST_CASE("active_set_qp_solver single-active-inequality multiplier is a nonnegative KKT dual", "[qp][dual]")
{
    // min 0.5 (x1^2 + x2^2)  s.t.  x1 + x2 >= 1. With G = I, d = 0, a = [1, 1] and mu >= 0, stationarity
    // x = mu * [1, 1] and the active row x1 + x2 = 1 give mu = 1/2 and x* = (0.5, 0.5).
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(2, 2);
    Eigen::VectorXd d = Eigen::VectorXd::Zero(2);
    Eigen::MatrixXd A_eq(0, 2);
    Eigen::VectorXd b_eq(0);
    Eigen::MatrixXd A_ineq(1, 2);
    A_ineq << 1.0, 1.0;
    Eigen::VectorXd b_ineq{{1.0}};
    Eigen::VectorXd x0{{1.0, 0.0}};

    auto result = solve_stateful(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(0.5).margin(1e-10));
    CHECK(result.x[1] == Approx(0.5).margin(1e-10));
    REQUIRE(result.lambda.size() == 1);
    CHECK(result.lambda[0] == Approx(0.5).margin(1e-8));
    CHECK(result.lambda[0] >= 0.0);
}

TEST_CASE("active_set_qp_solver N&W 16.3 active-inequality multiplier matches KKT dual", "[qp][dual]")
{
    const auto result = nw_example_16_3{}.solve();

    CHECK(result.status == qp_status::optimal);
    REQUIRE(result.lambda.size() == 5);
    CHECK(result.lambda[0] == Approx(0.8).margin(1e-7));
    CHECK(result.lambda[0] >= 0.0);
    for(std::int32_t i = 1; i < 5; ++i)
        CHECK(result.lambda[i] == Approx(0.0).margin(1e-7));
}

TEST_CASE("active_set_qp_solver returns computed multipliers on max-iteration exit", "[qp][dual]")
{
    // The truncated solve keeps an inequality of the start vertex in its working set, so the multipliers it last
    // computed are nonzero.
    const auto result = nw_example_16_3{}.solve(qp_options<>{.max_iterations = 1});

    REQUIRE(result.status == qp_status::max_iterations);
    CHECK(result.lambda.cwiseAbs().maxCoeff() > 0.0);
}

// The null-space method (N&W 2e Algorithm 16.3) needs a working set of full row rank, so parallel active rows at a
// degenerate vertex admit only their lowest-index member; Bland's rule (Bland 1977; N&W 2e Section 13.5) guarantees
// termination once the iteration budget is exceeded.
TEST_CASE("active_set_qp_solver returns finite multipliers at a vertex with linearly dependent active rows", "[qp][working-set]")
{
    // min 0.5 ||x||^2 + x1 - x2 s.t. x1 >= 0 and 2 x1 >= 0, both active at the start (0, 0.5). The minimizer (-1, 1) is
    // cut off, so x* = (0, 1) with G x* + d = (1, 0) = lambda1 (1, 0) + lambda2 (2, 0). A dependent row admitted to the
    // working set would make the multiplier solve singular.
    const Eigen::MatrixXd A_in{{1.0, 0.0}, {2.0, 0.0}};
    const auto result = solve_stateful(Eigen::MatrixXd::Identity(2, 2), Eigen::VectorXd{{1.0, -1.0}}, Eigen::MatrixXd(0, 2), Eigen::VectorXd(0), A_in,
                                       Eigen::VectorXd::Zero(2), Eigen::VectorXd{{0.0, 0.5}});

    REQUIRE(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(0.0).margin(1e-10));
    CHECK(result.x[1] == Approx(1.0).margin(1e-10));
    REQUIRE(result.lambda.size() == 2);
    CHECK(result.lambda.allFinite());
    CHECK(result.lambda.minCoeff() >= 0.0);
    CHECK(result.lambda[0] + 2.0 * result.lambda[1] == Approx(1.0).margin(1e-10));
}

TEST_CASE("active_set_qp_solver leaves a degenerate active vertex for the interior optimum", "[qp][working-set][dual]")
{
    // min 0.5 ||x||^2 - (x1 + x2) s.t. x1 >= 0, 2 x1 >= 0 (parallel) and x2 >= 0, all active at the origin. The
    // unconstrained minimizer (1, 1) is feasible, and the gradient vanishes there, so every multiplier is zero.
    Eigen::MatrixXd A_ineq(3, 2);
    A_ineq << 1.0, 0.0,
              2.0, 0.0,
              0.0, 1.0;
    const auto result = solve_stateful(Eigen::MatrixXd::Identity(2, 2), Eigen::VectorXd{{-1.0, -1.0}}, Eigen::MatrixXd(0, 2), Eigen::VectorXd(0),
                                       A_ineq, Eigen::VectorXd::Zero(3), Eigen::VectorXd::Zero(2));

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(1.0).margin(1e-8));
    CHECK(result.x[1] == Approx(1.0).margin(1e-8));
    REQUIRE(result.lambda.size() == 3);
    for(std::int32_t i = 0; i < 3; ++i)
        CHECK(result.lambda[i] == Approx(0.0).margin(1e-8));
}

TEST_CASE("active_set_qp_solver terminates on a redundant-constraint degenerate vertex", "[qp][working-set]")
{
    // The optimum (0, 0) of min x^T x + 2 (x1 + x2) over x >= 0 sits at a vertex with the redundant parallel rows
    // x1 >= 0, 3 x1 >= 0, x2 >= 0 and 5 x2 >= 0, a degeneracy that can cycle under an arbitrary-tie leaving rule.
    Eigen::MatrixXd A_ineq(4, 2);
    A_ineq << 1.0, 0.0,
              3.0, 0.0,
              0.0, 1.0,
              0.0, 5.0;
    const auto result = solve_stateful(2.0 * Eigen::MatrixXd::Identity(2, 2), Eigen::VectorXd{{2.0, 2.0}}, Eigen::MatrixXd(0, 2), Eigen::VectorXd(0),
                                       A_ineq, Eigen::VectorXd::Zero(4), Eigen::VectorXd::Zero(2), qp_options<>{.max_iterations = 50});

    CHECK(result.status == qp_status::optimal);
    CHECK(result.x[0] == Approx(0.0).margin(1e-8));
    CHECK(result.x[1] == Approx(0.0).margin(1e-8));
}

TEST_CASE("active_set_qp_solver admits an inequality active only at the projected start", "[qp][qp_rank]")
{
    // min 0.5 ||x||^2 + x2 s.t. x1 = 1 and x1 + x2 >= 1, from x0 = (0, 0), where the inequality is violated by 1. The
    // projection lands on (1, 0), where it is active. With x1 = 1 the row reads x2 >= 0 against a free minimizer
    // x2 = -1, so x* = (1, 0), and stationarity (1, 1) = lambda_eq (1, 0) + lambda_in (1, 1) gives lambda = (0, 1).
    // The working set is classified at x0, so the inequality enters after one zero-length blocked step.
    const auto result = solve_stateful(Eigen::MatrixXd::Identity(2, 2), Eigen::VectorXd{{0.0, 1.0}}, Eigen::MatrixXd{{1.0, 0.0}}, Eigen::VectorXd{{1.0}},
                                       Eigen::MatrixXd{{1.0, 1.0}}, Eigen::VectorXd{{1.0}}, Eigen::VectorXd::Zero(2));

    REQUIRE(result.status == qp_status::optimal);
    CHECK(result.iterations <= 1);
    CHECK(result.x[0] == Approx(1.0).margin(1e-12));
    CHECK(result.x[1] == Approx(0.0).margin(1e-12));
    CHECK(result.lambda[0] == Approx(0.0).margin(1e-12));
    CHECK(result.lambda[1] == Approx(1.0).margin(1e-12));
}

TEST_CASE("terminal verification leaves an equality multiplier's sign free", "[qp][qp_kkt]")
{
    // The equality x1 = 1 first, then the inequality x2 >= 1, verified at the pinned floor sqrt(epsilon). The state
    // x = (1, 1), g = (-1, 1), lambda = (-1, 1) is feasible and stationary, and its negative multiplier sits on the
    // equality row, whose sign is free.
    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(2, 2);
    const Eigen::VectorXd b{{1.0, 1.0}};
    const Eigen::VectorXd x{{1.0, 1.0}};
    Eigen::VectorXd scratch(2);
    const auto holds = [&](const Eigen::VectorXd& g, const Eigen::VectorXd& lambda) {
        return terminal_kkt_holds(A, b, x, g, lambda, 1, 2, tol, scratch);
    };
    REQUIRE(holds(Eigen::VectorXd{{-1.0, 1.0}}, Eigen::VectorXd{{-1.0, 1.0}}));
    // A multiplier of -1 on the inequality row against a floor of -tol (1 + 1).
    CHECK_FALSE(holds(Eigen::VectorXd{{-1.0, -1.0}}, Eigen::VectorXd{{-1.0, -1.0}}));
    // g - A^T lambda = (0, 1e-3), far above tol (1 + 1.001); 1e-10 stays inside the bound.
    CHECK_FALSE(holds(Eigen::VectorXd{{-1.0, 1.001}}, Eigen::VectorXd{{-1.0, 1.0}}));
    CHECK(holds(Eigen::VectorXd{{-1.0, 1.0 + 1e-10}}, Eigen::VectorXd{{-1.0, 1.0}}));
}

// Givens QR update tests.
// Reference: Golub & Van Loan, "Matrix Computations" 4th ed., Algorithm 5.1.3.
//            N&W Algorithm 16.3 (QR update in active-set context).

TEST_CASE("givens_rotation zeroes target element", "[qp][givens]")
{
    auto g = givens_rotation<double>::compute(3.0, 4.0);
    double r = g.c * 3.0 + g.s * 4.0;
    double z = -g.s * 3.0 + g.c * 4.0;
    CHECK(z == Approx(0.0).margin(1e-14));
    CHECK(r == Approx(5.0).margin(1e-14));
    CHECK(g.c * g.c + g.s * g.s == Approx(1.0).margin(1e-14));
}

TEST_CASE("givens_rotation edge cases", "[qp][givens]")
{
    SECTION("b = 0")
    {
        auto g = givens_rotation<double>::compute(5.0, 0.0);
        CHECK(g.c == 1.0);
        CHECK(g.s == 0.0);
    }
    SECTION("|b| > |a|")
    {
        auto g = givens_rotation<double>::compute(1.0, 10.0);
        double z = -g.s * 1.0 + g.c * 10.0;
        CHECK(z == Approx(0.0).margin(1e-14));
    }
    SECTION("negative values")
    {
        auto g = givens_rotation<double>::compute(-3.0, -4.0);
        double z = -g.s * (-3.0) + g.c * (-4.0);
        CHECK(z == Approx(0.0).margin(1e-14));
    }
}

TEST_CASE("add_constraint_qr preserves Q*R = A_W^T", "[qp][givens]")
{
    // Start with 2 constraints on a 4D problem, add a 3rd.
    Eigen::MatrixXd A(2, 4);
    A << 1.0, 0.0, 1.0, 0.0,
         0.0, 1.0, 0.0, 1.0;

    Eigen::HouseholderQR<Eigen::MatrixXd> qr(A.transpose());
    Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(4, 4);
    Eigen::MatrixXd R = Eigen::MatrixXd::Zero(4, 4);
    auto Rqr = qr.matrixQR();
    for(int j = 0; j < 2; ++j)
        for(int i = 0; i <= j; ++i)
            R(i, j) = Rqr(i, j);

    // Verify initial factorization
    CHECK((Q * R.leftCols(2) - A.transpose()).norm() < 1e-12);

    // Add a rank-increasing constraint
    Eigen::VectorXd a_new(4);
    a_new << 1.0, 1.0, 0.0, 0.0;

    add_constraint_qr<double>(Q, R, a_new, 3);

    // Verify Q*R = [A^T | a_new]
    Eigen::MatrixXd AT_aug(4, 3);
    AT_aug.leftCols(2) = A.transpose();
    AT_aug.col(2) = a_new;
    CHECK((Q * R.leftCols(3) - AT_aug).norm() < 1e-12);

    // Verify Q orthogonality
    CHECK((Q.transpose() * Q - Eigen::MatrixXd::Identity(4, 4)).norm() < 1e-12);

    // Verify R is upper triangular
    for(int j = 0; j < 3; ++j)
        for(int i = j + 1; i < 4; ++i)
            CHECK(std::abs(R(i, j)) < 1e-12);

    // Verify null-space: A_aug * Z = 0
    auto Z = Q.rightCols(1);
    Eigen::MatrixXd A_aug(3, 4);
    A_aug.topRows(2) = A;
    A_aug.row(2) = a_new.transpose();
    CHECK((A_aug * Z).norm() < 1e-12);
}

TEST_CASE("remove_constraint_qr preserves Q*R = A_W^T", "[qp][givens]")
{
    // Start with 3 constraints on a 4D problem, remove the middle one.
    Eigen::MatrixXd A(3, 4);
    A << 1.0, 0.0, 1.0, 0.0,
         0.0, 1.0, 0.0, 1.0,
         1.0, 1.0, 0.0, 0.0;

    Eigen::HouseholderQR<Eigen::MatrixXd> qr(A.transpose());
    Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(4, 4);
    Eigen::MatrixXd R = Eigen::MatrixXd::Zero(4, 4);
    auto Rqr = qr.matrixQR();
    for(int j = 0; j < 3; ++j)
        for(int i = 0; i <= j; ++i)
            R(i, j) = Rqr(i, j);

    CHECK((Q * R.leftCols(3) - A.transpose()).norm() < 1e-12);

    // Remove constraint 1 (the middle one)
    remove_constraint_qr<double>(Q, R, 1, 3);

    // After removal, A_W has rows 0 and 2 of original A
    Eigen::MatrixXd A_reduced(2, 4);
    A_reduced.row(0) = A.row(0);
    A_reduced.row(1) = A.row(2);
    CHECK((Q * R.leftCols(2) - A_reduced.transpose()).norm() < 1e-10);

    // Verify Q orthogonality
    CHECK((Q.transpose() * Q - Eigen::MatrixXd::Identity(4, 4)).norm() < 1e-10);

    // Verify null-space: A_reduced * Z = 0
    auto Z = Q.rightCols(2);
    CHECK((A_reduced * Z).norm() < 1e-10);
}

TEST_CASE("active_set_qp_solver projects infeasible iter-0 onto equality manifold",
          "[qp][regression]")
{
    // Two equality rows in two unknowns fill the working set, so the equality subproblem takes no step: from x0 = (0, 0),
    // off b_eq = (1, 1), only the projection onto the rows before the loop (the feasibility invariant of N&W 2e
    // Section 16.1, Algorithm 16.1) reaches x* = (1, 1), which the rows fix with no degree of freedom left.
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(2, 2);
    Eigen::VectorXd d = Eigen::VectorXd::Zero(2);
    Eigen::MatrixXd A_eq = Eigen::MatrixXd::Identity(2, 2);
    Eigen::VectorXd b_eq{{1.0, 1.0}};
    Eigen::MatrixXd A_ineq(0, 2);
    Eigen::VectorXd b_ineq(0);
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(2);

    active_set_qp_solver<double> solver(2, 2);
    auto result = solver.solve(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);

    CHECK(result.status == qp_status::optimal);
    CHECK((A_eq * result.x - b_eq).cwiseAbs().maxCoeff() < 1e-8);
    CHECK(result.x[0] == Approx(1.0).margin(1e-10));
    CHECK(result.x[1] == Approx(1.0).margin(1e-10));
}

TEST_CASE("active_set_qp_solver escalates to a pivoted projection on duplicated equality rows",
          "[qp][qp_rank]")
{
    // min 0.5 ||x||^2 + d^T x with d = (-1, 0, 1), subject to x1 + x2 + x3 = 3
    // stated twice. The equality block has rank 1 but is consistent, so the
    // duplicate row changes nothing: stationarity x + d = t (1, 1, 1) gives
    // x = (1 + t, t, t - 1), and the constraint gives 3t = 3, so t = 1 and
    // x* = (2, 1, 0). From x0 = 0 the residual (3, 3) forces the phase-1
    // projection, whose unpivoted factor has an (exactly or nearly) zero
    // second diagonal entry.
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(3, 3);
    Eigen::VectorXd d{{-1.0, 0.0, 1.0}};
    Eigen::MatrixXd A_eq(2, 3);
    A_eq << 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0;
    Eigen::VectorXd b_eq{{3.0, 3.0}};
    Eigen::MatrixXd A_ineq(0, 3);
    Eigen::VectorXd b_ineq(0);
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(3);

    active_set_qp_solver<double> solver(3, 2);
    auto result = solver.solve(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);

    REQUIRE(result.status == qp_status::optimal);
    CHECK((A_eq * result.x - b_eq).cwiseAbs().maxCoeff() < 1e-12);
    CHECK(result.x[0] == Approx(2.0).margin(1e-10));
    CHECK(result.x[1] == Approx(1.0).margin(1e-10));
    CHECK(result.x[2] == Approx(0.0).margin(1e-10));
}

TEST_CASE("active_set_qp_solver reports infeasible on contradictory equality rows",
          "[qp][qp_rank]")
{
    // x1 + x2 + x3 = 3 and x1 + x2 + x3 = 4 have identical rows and different
    // right-hand sides: (3, 4) is not in the range of A_eq = (1, 1)^T (1, 1, 1),
    // so no x satisfies both. Any minimum-norm correction satisfies at most one
    // row, leaving a residual of 1 against a bound of tol (1 + 4) = 5e-12. The
    // solver must report infeasible from the projection, before any active-set
    // iteration, instead of optimizing over one of the two rows.
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(3, 3);
    Eigen::VectorXd d{{-1.0, 0.0, 1.0}};
    Eigen::MatrixXd A_eq(2, 3);
    A_eq << 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0;
    Eigen::VectorXd b_eq{{3.0, 4.0}};
    Eigen::MatrixXd A_ineq(0, 3);
    Eigen::VectorXd b_ineq(0);
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(3);

    active_set_qp_solver<double> solver(3, 2);
    auto result = solver.solve(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);

    CHECK(result.status == qp_status::infeasible);
    CHECK(result.iterations == 0);
    REQUIRE(result.lambda.size() == 2);
    // The multipliers are a Farkas certificate of the contradiction: A_eq^T lambda = 0 with b_eq^T lambda > 0.
    CHECK((A_eq.transpose() * result.lambda).cwiseAbs().maxCoeff() <= 1e-12 * result.lambda.cwiseAbs().maxCoeff());
    CHECK(b_eq.dot(result.lambda) > 0.0);
}

TEST_CASE("active_set_qp_solver handles an empty and a rank-zero equality block",
          "[qp][qp_rank]")
{
    // Shared objective: min 0.5 ||x||^2 + d^T x with d = (-1, 0, 1), whose
    // unconstrained minimizer is -d = (1, 0, -1).
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(3, 3);
    Eigen::VectorXd d{{-1.0, 0.0, 1.0}};
    Eigen::MatrixXd A_ineq(0, 3);
    Eigen::VectorXd b_ineq(0);
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(3);

    SECTION("no equality rows")
    {
        // Only x1 >= 2, started feasible at (3, 0, 0). It cuts off the
        // unconstrained minimizer, so x* = (2, 0, -1) with multiplier
        // g1 = x1* - 1 = 1 on the active row.
        Eigen::MatrixXd A_eq(0, 3);
        Eigen::VectorXd b_eq(0);
        Eigen::MatrixXd A_in(1, 3);
        A_in << 1.0, 0.0, 0.0;
        Eigen::VectorXd b_in{{2.0}};
        active_set_qp_solver<double> solver(3, 1);
        auto result = solver.solve(G, d, A_eq, b_eq, A_in, b_in, Eigen::VectorXd{{3.0, 0.0, 0.0}});
        REQUIRE(result.status == qp_status::optimal);
        CHECK(result.x[0] == Approx(2.0).margin(1e-10));
        CHECK(result.x[1] == Approx(0.0).margin(1e-10));
        CHECK(result.x[2] == Approx(-1.0).margin(1e-10));
        CHECK(result.lambda[0] == Approx(1.0).margin(1e-10));
    }

    SECTION("a rank-zero equality row with a zero right-hand side")
    {
        // 0^T x = 0 holds for every x, so the row constrains nothing and the
        // solution is the unconstrained minimizer (1, 0, -1).
        Eigen::MatrixXd A_eq = Eigen::MatrixXd::Zero(1, 3);
        Eigen::VectorXd b_eq{{0.0}};
        active_set_qp_solver<double> solver(3, 1);
        auto result = solver.solve(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);
        REQUIRE(result.status == qp_status::optimal);
        CHECK(result.x[0] == Approx(1.0).margin(1e-10));
        CHECK(result.x[1] == Approx(0.0).margin(1e-10));
        CHECK(result.x[2] == Approx(-1.0).margin(1e-10));
    }

    SECTION("a rank-zero equality row with a nonzero right-hand side")
    {
        // 0^T x = 1 holds for no x: the residual 1 lies outside the (empty)
        // range of A_eq, which is a demonstration of infeasibility.
        Eigen::MatrixXd A_eq = Eigen::MatrixXd::Zero(1, 3);
        Eigen::VectorXd b_eq{{1.0}};
        active_set_qp_solver<double> solver(3, 1);
        auto result = solver.solve(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);
        CHECK(result.status == qp_status::infeasible);
        CHECK(result.iterations == 0);
    }

    SECTION("a single equality row")
    {
        // x1 + x2 + x3 = 3 alone: the same stationarity argument as the
        // duplicated-row case gives x* = (2, 1, 0) with multiplier 1.
        Eigen::MatrixXd A_eq(1, 3);
        A_eq << 1.0, 1.0, 1.0;
        Eigen::VectorXd b_eq{{3.0}};
        active_set_qp_solver<double> solver(3, 1);
        auto result = solver.solve(G, d, A_eq, b_eq, A_ineq, b_ineq, x0);
        REQUIRE(result.status == qp_status::optimal);
        CHECK(result.x[0] == Approx(2.0).margin(1e-10));
        CHECK(result.x[1] == Approx(1.0).margin(1e-10));
        CHECK(result.x[2] == Approx(0.0).margin(1e-10));
        CHECK(result.lambda[0] == Approx(1.0).margin(1e-10));
    }

    SECTION("a zero-length decision vector")
    {
        // With no variables and no rows the empty point is trivially optimal.
        Eigen::MatrixXd G0(0, 0);
        Eigen::VectorXd e(0);
        Eigen::MatrixXd A0(0, 0);
        active_set_qp_solver<double> solver(0, 0);
        auto result = solver.solve(G0, e, A0, e, A0, e, e);
        CHECK(result.status == qp_status::optimal);
        CHECK(result.x.size() == 0);
        CHECK(result.lambda.size() == 0);
    }
}

TEST_CASE("active_set_qp_solver does not return optimal for an infeasible terminal iterate",
          "[qp][qp_kkt]")
{
    // Hand-built terminal states for min 0.5 ||x||^2 + d^T x s.t. x1 + x2 >= 1, verified at the
    // pinned floor sqrt(epsilon). The reference state x = (0.5, 0.5), lambda = 0.5, g = (0.5, 0.5)
    // satisfies all three conditions exactly; each section breaks one of them.
    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    Eigen::MatrixXd A(1, 2);
    A << 1.0, 1.0;
    const Eigen::VectorXd b{{1.0}};
    Eigen::VectorXd x{{0.5, 0.5}};
    Eigen::VectorXd g{{0.5, 0.5}};
    Eigen::VectorXd lambda{{0.5}};
    Eigen::VectorXd scratch(2);
    const auto holds = [&] { return terminal_kkt_holds(A, b, x, g, lambda, 0, 1, tol, scratch); };
    REQUIRE(holds());

    SECTION("primal feasibility")
    {
        // x = (0.4, 0.4) violates the row by 0.2 against a bound of tol (1 + 0.8 + 1).
        x << 0.4, 0.4;
        g << 0.4, 0.4;
        lambda << 0.0;
        CHECK_FALSE(holds());

        // Through the solver: x >= 1 and -x >= 0 have no common point and x0 = 0.5 violates
        // both, so the start is never handed to the loop: the projection onto the inequality
        // rows finds them inconsistent and the solve ends infeasible at the start.
        Eigen::MatrixXd G = Eigen::MatrixXd::Identity(1, 1);
        Eigen::VectorXd d{{0.0}};
        Eigen::MatrixXd A_eq(0, 1);
        Eigen::VectorXd b_eq(0);
        Eigen::MatrixXd A_in(2, 1);
        A_in << 1.0, -1.0;
        Eigen::VectorXd b_in{{1.0, 0.0}};
        active_set_qp_solver<double> solver(1, 2);
        auto result = solver.solve(G, d, A_eq, b_eq, A_in, b_in, Eigen::VectorXd{{0.5}});
        CHECK(result.status == qp_status::infeasible);
        CHECK(result.iterations == 0);
        CHECK(result.x[0] == 0.5);
    }

    SECTION("dual sign")
    {
        // Stationary and feasible, but the inequality multiplier is -0.5 against a floor of
        // -tol (1 + 0.5): the point is a constrained maximizer of the linearization, not a
        // minimizer. The solver's own leaving rule already rejects any multiplier below
        // -opts.tolerance, and the floor is never tighter than that, so this state is only
        // reachable by hand.
        g << -0.5, -0.5;
        lambda << -0.5;
        CHECK_FALSE(holds());
    }

    SECTION("stationarity")
    {
        // g - A^T lambda = (0, 1e-3), far above tol (1 + 0.5001); a perturbation of 1e-10
        // stays inside that relative bound.
        g << 0.5, 0.501;
        CHECK_FALSE(holds());
        g << 0.5, 0.5 + 1e-10;
        CHECK(holds());
    }

    SECTION("a correct terminal on an ill-conditioned working set")
    {
        // Equalities x1 = 1 and x1 + delta x2 = 1 + delta with delta = 2e-6 (condition number
        // about 1e6), objective 0.5 ||x||^2 - x1. The equalities fix x1 = x2 = 1, x3 = 0
        // minimizes the free coordinate, and g = x + d = (0, 1, 0). Stationarity
        // A^T lambda = g gives delta lambda2 = 1 and lambda1 = -lambda2, so lambda = (-5e5, 5e5):
        // multipliers of order 1 / delta cancel to an order-one gradient, and the computed
        // stationarity residual carries rounding of order epsilon / delta, above the 1e-12
        // inner tolerance but far below the sqrt(epsilon) floor. Started at the solution, so no
        // projection runs and the terminal is reached on the first iteration.
        const double delta = 2e-6;
        Eigen::MatrixXd G = Eigen::MatrixXd::Identity(3, 3);
        Eigen::VectorXd d{{-1.0, 0.0, 0.0}};
        Eigen::MatrixXd A_eq(2, 3);
        A_eq << 1.0, 0.0, 0.0,
                1.0, delta, 0.0;
        Eigen::VectorXd b_eq{{1.0, 1.0 + delta}};
        Eigen::MatrixXd A_in(0, 3);
        Eigen::VectorXd b_in(0);
        active_set_qp_solver<double> solver(3, 2);
        auto result = solver.solve(G, d, A_eq, b_eq, A_in, b_in, Eigen::VectorXd{{1.0, 1.0, 0.0}});
        REQUIRE(result.status == qp_status::optimal);
        CHECK(result.x[0] == Approx(1.0).margin(1e-10));
        CHECK(result.x[1] == Approx(1.0).margin(1e-10));
        CHECK(result.x[2] == Approx(0.0).margin(1e-10));
        CHECK(result.lambda[1] == Approx(1.0 / delta).epsilon(1e-6));
        CHECK(result.lambda[0] == Approx(-1.0 / delta).epsilon(1e-6));
    }
}

TEST_CASE("active-set projection judges a large start by its backward error", "[qp][qp_rank]")
{
    // One consistent row through the origin, so the minimizer of 0.5 ||x||^2 is x = 0. From a
    // start of magnitude s the projected residual is rounding of order epsilon * s, which an
    // absolute tolerance would read as an inconsistent system.
    const Eigen::MatrixXd A_eq{{0.3, 0.7, 1.1}};
    const Eigen::VectorXd direction{{1.37, -0.91, 0.53}};
    const auto solve = [&](double scale) {
        const Eigen::VectorXd x0 = scale * direction;
        return solve_stateful(Eigen::MatrixXd::Identity(3, 3), Eigen::VectorXd::Zero(3), A_eq, Eigen::VectorXd::Zero(1), Eigen::MatrixXd(0, 3),
                              Eigen::VectorXd(0), x0);
    };

    for(const double scale : {1e5, 1e6})
    {
        const auto result = solve(scale);
        CHECK(result.status == qp_status::optimal);
        CHECK(result.x.lpNorm<Eigen::Infinity>() < 1e-12 * scale);
    }

    // At 1e8 the terminal check still bounds the residual by the landed x ~ 0 rather than the
    // cancelled start, so the correct point is reported unverified, never infeasible.
    CHECK(solve(1e8).status == qp_status::unverified);
}

TEST_CASE("a far bound on another row neither excuses active-set terminal verification nor hides an inconsistency proof",
          "[qp][qp_kkt]")
{
    // The contradictory pair x1 >= 1, -x1 >= 0 from x1 = 0.5: adding the slack row x2 >= -1e30 must not lend its
    // magnitude to the violated rows. The terminal state an unprojected loop reaches there, x = g = (0.5, 0) with the
    // first row in its working set at multiplier 0.5, fails verification; the solver's projection onto the rows proves
    // them inconsistent.
    Eigen::MatrixXd A_in(3, 2);
    A_in << 1.0, 0.0,
            -1.0, 0.0,
            0.0, 1.0;
    const Eigen::VectorXd b_in{{1.0, 0.0, -1e30}};
    const Eigen::VectorXd x0{{0.5, 0.0}};
    const Eigen::VectorXd lambda{{0.5, 0.0, 0.0}};
    Eigen::VectorXd scratch(2);
    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    CHECK_FALSE(terminal_kkt_holds(A_in, b_in, x0, x0, lambda, 0, 3, tol, scratch));
    const auto result = solve_stateful(Eigen::MatrixXd::Identity(2, 2), Eigen::VectorXd::Zero(2), Eigen::MatrixXd(0, 2), Eigen::VectorXd(0), A_in, b_in, x0);
    CHECK(result.status == qp_status::infeasible);
}

TEST_CASE("active-set step test scales with the iterate", "[qp][qp_kkt]")
{
    // The unconstrained minimizer c is cut off by x1 >= 0.5 s, so the solution sits on that row and
    // the equality. At magnitude s a null step is rounding of order epsilon * s, which an absolute
    // step test never accepts, so the solver cycled to its iteration cap.
    const Eigen::MatrixXd G{{2.0, 0.6, 0.1}, {0.6, 1.0, 0.2}, {0.1, 0.2, 1.5}};
    const Eigen::MatrixXd A_eq{{0.3, 1.1, -0.5}};
    const Eigen::VectorXd b_eq{{0.0}};
    const Eigen::MatrixXd A_in{{-1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}};
    const Eigen::Vector3d c{1.3, -0.7, 0.4};
    const Eigen::Vector3d starts[] = {{0.0, 0.0, 0.0}, {0.1, 0.2, 0.1}, {-0.37, 0.11, 0.02}};

    for(const double s : {1e5, 1e6, 1e7})
    {
        const Eigen::VectorXd d = -G * (s * c);
        const Eigen::VectorXd b_in{{-0.5 * s, -10.0 * s}};
        for(const Eigen::Vector3d& start : starts)
        {
            const auto result = solve_stateful(G, d, A_eq, b_eq, A_in, b_in, s * start);
            CHECK(result.status == qp_status::optimal);
            CHECK(result.iterations < 5);
            CHECK(result.x[0] == Approx(0.5 * s).epsilon(1e-12));
        }
    }
}

TEST_CASE("active-set takes a rounding-sized step before declaring a warm start stationary",
          "[qp][qp_kkt]")
{
    // A start 1e-12 relative from the solution of a stiff objective: the step is under
    // tol (1 + ||x||), yet skipping it leaves a gradient of order 1e6 times the offset, which the
    // terminal verification rightly refuses. Taking the step lands on the minimizer.
    const Eigen::MatrixXd G = 1e6 * Eigen::MatrixXd{{2.0, 0.6, 0.1}, {0.6, 1.0, 0.2}, {0.1, 0.2, 1.5}};
    const Eigen::MatrixXd A_eq{{0.3, 1.1, -0.5}};
    const double s = 1e4;
    const Eigen::VectorXd xs = s * Eigen::Vector3d{1.3, -0.7, 0.4};
    const Eigen::VectorXd b_eq = A_eq * xs;
    const Eigen::VectorXd d = -G * xs + 0.8e6 * A_eq.transpose();

    for(const Eigen::Vector3d& direction : {Eigen::Vector3d{1.1, -0.3, 0.0}, Eigen::Vector3d{0.6, -0.3, 0.9}})
    {
        const Eigen::VectorXd x0 = xs + 1e-12 * s * direction;
        const auto result = solve_stateful(G, d, A_eq, b_eq, Eigen::MatrixXd(0, 3), Eigen::VectorXd(0), x0);
        CHECK(result.status == qp_status::optimal);
        CHECK((result.x - xs).lpNorm<Eigen::Infinity>() < 1e-10 * s);
    }
}
