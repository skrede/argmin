#ifndef HPP_GUARD_ARGMIN_TESTS_SUPPORT_CASES_ACTIVE_SET_SPLIT_PROBLEM_H
#define HPP_GUARD_ARGMIN_TESTS_SUPPORT_CASES_ACTIVE_SET_SPLIT_PROBLEM_H

#include "argmin/detail/active_set_qp.h"

#include "argmin/options/qp_options.h"

#include <Eigen/Core>

#include <cmath>
#include <cstdint>
#include <utility>
#include <algorithm>

namespace argmin::cases
{

using active_set_solver = argmin::detail::active_set_qp_solver<double>;

// The options the active-set fuzz inputs decode to.
inline argmin::qp_options<double> fuzz_options()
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

    active_set_solver::result_type solve(const Eigen::VectorXd& x0) const
    {
        active_set_solver solver(static_cast<std::int32_t>(A.cols()), static_cast<std::int32_t>(A_eq.rows() + A_in.rows()));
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

// The result oracle's primal leg: no row of l <= A x <= u violated beyond 10 tol (1 + |A x|).
inline bool within_oracle_band(const split_problem& p, const active_set_solver::result_type& r, double tol)
{
    const Eigen::VectorXd ax = p.A * r.x;
    return (p.l - ax).cwiseMax(ax - p.u).cwiseMax(0.0).maxCoeff() <= 10.0 * tol * (1.0 + ax.cwiseAbs().maxCoeff());
}

// The result oracle's primal certificate leg on the split rows, with y = -lambda: a nonzero lambda, nonnegative on the
// inequality rows, with |A^T lambda| <= 10 tol |lambda| and b^T lambda > 0.
inline bool farkas_certified(const split_problem& p, const active_set_solver::result_type& r, double tol)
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
inline bool complementary(const split_problem& p, const active_set_solver::result_type& r, double tol)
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

#endif
