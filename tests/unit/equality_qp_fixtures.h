#ifndef HPP_GUARD_ARGMIN_TESTS_UNIT_EQUALITY_QP_FIXTURES_H
#define HPP_GUARD_ARGMIN_TESTS_UNIT_EQUALITY_QP_FIXTURES_H

#include "argmin/detail/active_set_qp.h"

#include <Eigen/Core>

namespace argmin::equality_qp
{

// min 0.5 ||x||^2 + d^T x over A_eq x = b_eq, each row and its right-hand side scaled by scale.
template <typename Scalar>
typename argmin::detail::active_set_qp_solver<Scalar>::result_type solve_scaled(
    const Eigen::Matrix<Scalar, -1, -1>& A, const Eigen::Vector<Scalar, -1>& b, const Eigen::Vector<Scalar, -1>& scale,
    const Eigen::Vector<Scalar, -1>& x0, const argmin::qp_options<Scalar>& opts = {})
{
    const auto n = static_cast<int>(x0.size());
    const Eigen::Matrix<Scalar, -1, -1> A_eq = scale.asDiagonal() * A;
    const Eigen::Vector<Scalar, -1> b_eq = scale.cwiseProduct(b);
    argmin::detail::active_set_qp_solver<Scalar> solver(n, static_cast<int>(A.rows()));
    return solver.solve(Eigen::Matrix<Scalar, -1, -1>::Identity(n, n).eval(), Eigen::Vector<Scalar, -1>::Zero(n).eval(), A_eq,
                        b_eq, Eigen::Matrix<Scalar, -1, -1>(0, n), Eigen::Vector<Scalar, -1>(0), x0, opts);
}

template <typename Scalar>
argmin::qp_options<Scalar> landing_only()
{
    argmin::qp_options<Scalar> opts;
    opts.max_iterations = 0;
    return opts;
}

template <typename Scalar>
argmin::detail::qp_result<Scalar> solve_free(const Eigen::Matrix<Scalar, -1, -1>& A, const Eigen::Vector<Scalar, -1>& b,
                                             const argmin::qp_options<Scalar>& opts = {})
{
    const auto n = static_cast<int>(A.cols());
    return argmin::detail::solve_qp<Scalar>(Eigen::Matrix<Scalar, -1, -1>::Identity(n, n).eval(), Eigen::Vector<Scalar, -1>::Zero(n).eval(), A, b,
                                            Eigen::Matrix<Scalar, -1, -1>(0, n), Eigen::Vector<Scalar, -1>(0), Eigen::Vector<Scalar, -1>::Zero(n).eval(), opts);
}

}

#endif
