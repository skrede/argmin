#include "argmin/detail/active_set_qp.h"

#include "argmin/options/qp_options.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <cstdint>
#include <utility>
#include <algorithm>

using argmin::detail::qp_status;
using solver_type = argmin::detail::active_set_qp_solver<double>;

namespace
{

// The options both fuzz inputs decode to.
argmin::qp_options<double> fuzz_options()
{
    argmin::qp_options<double> opts;
    opts.tolerance = 1e-6;
    opts.max_iterations = 4000;
    return opts;
}

// l <= A x <= u split as the dense adapter splits it: rows with l == u are equality rows, then each finite bound of
// another row is an inequality row, the upper one reflected. P = F F^T is shifted as the fuzz target builds it.
struct split_problem
{
    split_problem(const Eigen::MatrixXd& F, Eigen::VectorXd linear, Eigen::MatrixXd rows, Eigen::VectorXd lower, Eigen::VectorXd upper)
        : G(F * F.transpose()), q(std::move(linear)), A(std::move(rows)), l(std::move(lower)), u(std::move(upper)), A_eq(0, A.cols()), b_eq(0),
          A_in(0, A.cols()), b_in(0)
    {
        G = 0.5 * (G + G.transpose()).eval();
        G.diagonal().array() += 1e-2 * (1.0 + G.diagonal().maxCoeff());
        for(Eigen::Index i = 0; i < A.rows(); ++i)
        {
            if(l[i] == u[i])
                append(A_eq, b_eq, A.row(i), l[i]);
            if(l[i] != u[i] && std::isfinite(l[i]))
                append(A_in, b_in, A.row(i), l[i]);
            if(l[i] != u[i] && std::isfinite(u[i]))
                append(A_in, b_in, -A.row(i), -u[i]);
        }
    }

    static void append(Eigen::MatrixXd& M, Eigen::VectorXd& v, const Eigen::RowVectorXd& row, double rhs)
    {
        M.conservativeResize(M.rows() + 1, Eigen::NoChange);
        v.conservativeResize(v.size() + 1);
        M.row(M.rows() - 1) = row;
        v[v.size() - 1] = rhs;
    }

    solver_type::result_type solve(const Eigen::VectorXd& x0) const
    {
        solver_type solver(static_cast<std::int32_t>(A.cols()), static_cast<std::int32_t>(A_eq.rows() + A_in.rows()));
        return solver.solve(G, q, A_eq, b_eq, A_in, b_in, x0, fuzz_options());
    }

    Eigen::MatrixXd G;
    Eigen::VectorXd q;
    Eigen::MatrixXd A;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
    Eigen::MatrixXd A_eq;
    Eigen::VectorXd b_eq;
    Eigen::MatrixXd A_in;
    Eigen::VectorXd b_in;
};

// Rows whose only common points have |x| ~ 1e9 while |A x| stays near 3e4. A least-distance move that long misses a
// row by far more than tol, within the componentwise terminal band, and the loop holds a working row at that residual.
split_problem far_feasible_rows()
{
    const double c = -0.0849609375;
    const Eigen::MatrixXd F{{-64, 0, 0, c, c, 0, -64, -64}, {-464, 0, 0, c, c, 0, -64, 0}, {464, 0, 0, c, c, 0, -64, 0},
                            {1, 0, 0, c, 0, 0, -64, 0}, {0, 0, -0.00390625, c, 1, 0, -64, 0}, {0.01171875, 0, c, c, 0, 0, -64, 0},
                            {0, 0, c, c, 0, 0, -64, 0}, {0, 0, c, c, 0.0048828125, 1, -64, 0}};
    const Eigen::MatrixXd A{{0, 0, 0, 0, c, 0.00390625, 0.0068359375, -64}, {0, -5.125, 0.015625, c, c, 0, 0, -64},
                            {0, -64, 0, c, c, 0, 0, -64}, {0.0009765625, -256, 0, c, c, 0, 4, -64},
                            {0, 0.001953125, 0, c, c, 0, -64, -0.0625}, {1, -0.244140625, 0, c, c, 0, -64, 0},
                            {8, 0.078125, 0, c, c, 0, -64, 0}, {0.00390625, 0, 0, c, -236, 0, -64, 0}};
    return {F, Eigen::VectorXd{{-64.0, -256.0, 464.0, 464.0, 0.00390625, 0.0, 0.0, 0.0}}, A,
            Eigen::VectorXd{{-53.578125, -53.125, -53.125, 1802.875, -29685.1875, -29726.125, -0.2421875, -14586.56640625}},
            Eigen::VectorXd{{-53.578125, -53.125, -53.125, 1802.875, -29685.1875, -29621.125, 0.24609375, -14586.53125}}};
}

// Three equality rows nearly dependent on x2 and x7 carry multipliers near 1e13, and from the origin the restored start
// admits the lower bound of row 2, of norm 464, by its distance while it is slack by 4e-4.
split_problem degenerate_multiplier_rows()
{
    const double inf = std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd F{{-64, 0, -0.25, 464, 0.0009765625, 0.04296875, 0, 0.01171875}, {464, 0, 0, 0.00390625, 0, 0.0380859375, 0, 0},
                            {464, -0.25, 0, 0, 1, -64, -64, 0.0009765625}, {1, -0.25, 0, 0, 8, -0.0625, -64, 0},
                            {0, -0.25, 0, 0, 0.00390625, 0, 464, 0}, {0.01171875, -0.25, 0, 0, 0, 0, 464, 0},
                            {0, -0.25, -64, 0, 0, 0, 1, 0}, {0.0009765625, -0.25, -256, 0, 0, 0, 0, 0}};
    const Eigen::MatrixXd A{{0.03125, 0, 0, 0.01171875, 0.015625, -64, -64, 0}, {0.00390625, 0, 0, 0, 1, 0, -256, 0},
                            {0.03125, 0, 0, 0.0009765625, 0, 0, 464, 0}, {0, 0, 0, 0, 0.01171875, 0, 464, 0.0009765625},
                            {0, 0, -64, 0, 0, 0, 0.00390625, 0}, {0.0029296875, 0, 464, 0, 0, 0, 0, 1},
                            {0, 0, 1, 0, 0, 0, 0, 8}, {0, 0, 0, 0, 0, 0, 0, 0.00390625}};
    return {F, Eigen::VectorXd{{0.015625, 1.0, 0.0, 0.01171875, 0.0, 0.0, 0.0, 0.0}}, A,
            Eigen::VectorXd{{10.6260986328125, -inf, 36.250041961669922, 36.250446319580078, -inf, -0.0625, 0.0, 0.0}},
            Eigen::VectorXd{{10.6260986328125, inf, inf, 36.250446319580078, 3.25030517578125, 0.0, 0.0, 0.0}}};
}

// Eight equality rows, exactly nonsingular but singular to working precision (condition near 4e15): the rows as given
// factor at rank 7 and miss by far more than tol, while their equilibrated factor reaches full rank. P plays no part.
split_problem near_singular_equalities()
{
    const Eigen::MatrixXd A{{0, -0.0849609375, 0, -64, 0, -256, 0, 1.5}, {0, -0.0849609375, 0, -64, 0, 464, 0, -41},
                            {0, 0, 0, -0.0625, 0, 464, 0, -64}, {0.0009765625, 1, 0, 0, 0, 0.00390625, 0, 0.453125},
                            {0, 0, 0, 0, 0, 0, 0, 0.0078125}, {1, 0, 0, 0, 0, 0, 0.015625, 0.03125},
                            {8, 0.0048828125, 1, 8, 0, 0, 1, 0.00390625}, {-0.0849609375, 0, -64, -64, -64, 0, 0, 0.03125}};
    const Eigen::VectorXd b{{0.0, 215296.0, 215296.0, 1.8125, 0.0, 0.015625, 1.0029296875, -0.1875}};
    return {Eigen::MatrixXd::Identity(8, 8), Eigen::VectorXd::Zero(8), A, b, b};
}

// The result oracle's primal certificate leg on the split rows, with y = -lambda: a nonzero lambda, nonnegative on the
// inequality rows, with |A^T lambda| <= 10 tol |lambda| and b^T lambda > 0.
bool farkas_certified(const split_problem& p, const solver_type::result_type& r, double tol)
{
    const Eigen::Index m_eq = p.A_eq.rows();
    const Eigen::Index m_in = p.A_in.rows();
    const Eigen::VectorXd lambda_eq = r.lambda.head(m_eq);
    const Eigen::VectorXd lambda_in = r.lambda.segment(m_eq, m_in);
    const double norm = r.lambda.head(m_eq + m_in).cwiseAbs().maxCoeff();
    const Eigen::VectorXd aty = p.A_eq.transpose() * lambda_eq + p.A_in.transpose() * lambda_in;
    const bool signed_in = m_in == 0 || lambda_in.minCoeff() >= 0.0;
    return norm > 0.0 && signed_in && aty.cwiseAbs().maxCoeff() <= 10.0 * tol * norm && p.b_eq.dot(lambda_eq) + p.b_in.dot(lambda_in) > 0.0;
}

// The result oracle's complementarity leg on the split rows: no inequality row slack beyond 10 tol (1 + |A x|) may carry
// a multiplier beyond 10 tol (1 + max(|G x|, |A^T lambda|, |q|)).
bool complementary(const split_problem& p, const solver_type::result_type& r, double tol)
{
    const Eigen::Index m_eq = p.A_eq.rows();
    const Eigen::VectorXd slack = p.A_in * r.x - p.b_in;
    const Eigen::VectorXd lambda_in = r.lambda.segment(m_eq, p.A_in.rows());
    const Eigen::VectorXd aty = p.A_eq.transpose() * r.lambda.head(m_eq) + p.A_in.transpose() * lambda_in;
    const double primal_band = 10.0 * tol * (1.0 + (p.A * r.x).cwiseAbs().maxCoeff());
    const double dual_band = 10.0 * tol * (1.0 + std::max({(p.G * r.x).cwiseAbs().maxCoeff(), aty.cwiseAbs().maxCoeff(), p.q.cwiseAbs().maxCoeff()}));
    for(Eigen::Index i = 0; i < slack.size(); ++i)
        if(slack[i] > primal_band && std::abs(lambda_in[i]) > dual_band)
            return false;
    return true;
}

}

TEST_CASE("active_set_qp_solver refines a restored start the least-distance move leaves outside a row", "[qp]")
{
    const split_problem p = far_feasible_rows();
    for(const Eigen::VectorXd& x0 : {Eigen::VectorXd{{0.0, 0.0, 0.0, -64.0, -64.0, 464.0, 464.0, 1.0}}, Eigen::VectorXd::Zero(8).eval()})
    {
        const auto r = p.solve(x0);
        const Eigen::VectorXd ax = p.A * r.x;
        CAPTURE(x0[3]);
        CHECK(r.status == qp_status::optimal);
        CHECK((p.l - ax).cwiseMax(ax - p.u).cwiseMax(0.0).maxCoeff() <= fuzz_options().tolerance * (1.0 + ax.cwiseAbs().maxCoeff()));
    }
}

TEST_CASE("active_set_qp_solver claims optimal only with every significant multiplier on an active row", "[qp][qp_kkt]")
{
    const split_problem p = degenerate_multiplier_rows();
    const auto r = p.solve(Eigen::VectorXd::Zero(8));
    CHECK(r.status != qp_status::infeasible);
    CHECK((r.status != qp_status::optimal || complementary(p, r, fuzz_options().tolerance)));
}

TEST_CASE("active_set_qp_solver reports rows infeasible only with a Farkas certificate", "[qp][qp_certificate]")
{
    const split_problem p = near_singular_equalities();
    const auto r = p.solve(Eigen::VectorXd::Zero(8));
    CHECK((r.status != qp_status::infeasible || farkas_certified(p, r, fuzz_options().tolerance)));
}
