#ifndef HPP_GUARD_ARGMIN_TESTS_SUPPORT_ORACLE_SIGN_CONSTRAINED_FIT_H
#define HPP_GUARD_ARGMIN_TESTS_SUPPORT_ORACLE_SIGN_CONSTRAINED_FIT_H

#include <Eigen/QR>
#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace argmin::oracle
{

template <typename Scalar>
Eigen::VectorX<Scalar> passive_least_squares(const Eigen::MatrixX<Scalar>& A, const Eigen::VectorX<Scalar>& b, const std::vector<bool>& passive)
{
    std::vector<Eigen::Index> cols;
    for(Eigen::Index j = 0; j < A.cols(); ++j)
        if(passive[static_cast<std::size_t>(j)])
            cols.push_back(j);
    Eigen::VectorX<Scalar> z = Eigen::VectorX<Scalar>::Zero(A.cols());
    if(cols.empty())
        return z;
    const Eigen::VectorX<Scalar> fit = A(Eigen::all, cols).colPivHouseholderQr().solve(b);
    for(std::size_t k = 0; k < cols.size(); ++k)
        z[cols[k]] = fit[static_cast<Eigen::Index>(k)];
    return z;
}

template <typename Scalar>
Eigen::Index blocking_column(const Eigen::VectorX<Scalar>& y, const Eigen::VectorX<Scalar>& z, const std::vector<bool>& passive, Scalar& alpha)
{
    Eigen::Index blocking = -1;
    for(Eigen::Index j = 0; j < y.size(); ++j)
    {
        if(!passive[static_cast<std::size_t>(j)] || z[j] > Scalar(0))
            continue;
        const Scalar ratio = y[j] - z[j] > Scalar(0) ? y[j] / (y[j] - z[j]) : Scalar(0);
        if(blocking < 0 || ratio < alpha)
        {
            blocking = j;
            alpha = ratio;
        }
    }
    return blocking;
}

// Each pass drops the blocking column, so the loop ends within as many passes as there are passive columns.
template <typename Scalar>
void solve_passive_set(const Eigen::MatrixX<Scalar>& A, const Eigen::VectorX<Scalar>& b, Eigen::VectorX<Scalar>& y, std::vector<bool>& passive)
{
    for(;;)
    {
        const Eigen::VectorX<Scalar> z = passive_least_squares(A, b, passive);
        Scalar alpha(1);
        const Eigen::Index blocking = blocking_column(y, z, passive, alpha);
        if(blocking < 0)
        {
            y = z;
            return;
        }
        y = (y + alpha * (z - y)).cwiseMax(Scalar(0));
        y[blocking] = Scalar(0);
        for(Eigen::Index j = 0; j < y.size(); ++j)
            passive[static_cast<std::size_t>(j)] = passive[static_cast<std::size_t>(j)] && y[j] > Scalar(0);
    }
}

template <typename Scalar>
Eigen::Index entering_column(const Eigen::VectorX<Scalar>& w, const std::vector<bool>& passive, Scalar tol)
{
    Eigen::Index best = -1;
    for(Eigen::Index j = 0; j < w.size(); ++j)
    {
        if(!passive[static_cast<std::size_t>(j)] && w[j] > tol && (best < 0 || w[j] > w[best]))
            best = j;
    }
    return best;
}

// Lawson and Hanson, Solving Least Squares Problems (1974), ch. 23: nonnegative least squares (NNLS).
template <typename Scalar>
Eigen::VectorX<Scalar> nonnegative_least_squares(const Eigen::MatrixX<Scalar>& A, const Eigen::VectorX<Scalar>& b)
{
    const Scalar tol = Scalar(10) * std::numeric_limits<Scalar>::epsilon() * static_cast<Scalar>(A.cols()) * A.norm() * b.norm();
    Eigen::VectorX<Scalar> y = Eigen::VectorX<Scalar>::Zero(A.cols());
    std::vector<bool> passive(static_cast<std::size_t>(A.cols()), false);
    for(std::int32_t round = 0; round < 3 * static_cast<std::int32_t>(A.cols()); ++round)
    {
        const Eigen::Index t = entering_column<Scalar>(A.transpose() * (b - A * y), passive, tol);
        if(t < 0)
            break;
        passive[static_cast<std::size_t>(t)] = true;
        solve_passive_set(A, b, y, passive);
    }
    return y;
}

// A free column is split into a nonnegative pair a and -a whose difference is its coefficient.
template <typename Scalar>
Eigen::VectorX<Scalar> sign_constrained_fit(const Eigen::MatrixX<Scalar>& A, const Eigen::VectorX<Scalar>& b, const std::vector<bool>& free)
{
    std::vector<Eigen::Index> free_cols;
    for(Eigen::Index j = 0; j < A.cols(); ++j)
        if(free[static_cast<std::size_t>(j)])
            free_cols.push_back(j);
    Eigen::MatrixX<Scalar> split(A.rows(), A.cols() + static_cast<Eigen::Index>(free_cols.size()));
    split << A, -A(Eigen::all, free_cols);
    const Eigen::VectorX<Scalar> u = nonnegative_least_squares<Scalar>(split, b);
    Eigen::VectorX<Scalar> y = u.head(A.cols());
    for(std::size_t k = 0; k < free_cols.size(); ++k)
        y[free_cols[k]] -= u[A.cols() + static_cast<Eigen::Index>(k)];
    return y;
}

template <typename Scalar>
bool signs_hold(const Eigen::VectorX<Scalar>& y, const std::vector<bool>& free)
{
    for(Eigen::Index j = 0; j < y.size(); ++j)
    {
        if(!free[static_cast<std::size_t>(j)] && y[j] < Scalar(0))
            return false;
    }
    return true;
}

// Dependent columns make the least-squares fit non-unique, and the basic solution QR returns can break a sign that
// another fit as close to b keeps; that fit is taken then, and a fit the signs cannot match is returned unchanged.
template <typename Scalar>
Eigen::VectorX<Scalar> sign_preferring_fit(const Eigen::MatrixX<Scalar>& A, const Eigen::VectorX<Scalar>& b, const std::vector<bool>& free)
{
    const Eigen::VectorX<Scalar> y = A.colPivHouseholderQr().solve(b);
    if(signs_hold(y, free))
        return y;
    const Eigen::VectorX<Scalar> signed_fit = sign_constrained_fit(A, b, free);
    const Scalar slack = std::sqrt(std::numeric_limits<Scalar>::epsilon()) * (Scalar(1) + b.template lpNorm<Eigen::Infinity>());
    return (A * signed_fit - b).norm() <= (A * y - b).norm() + slack ? signed_fit : y;
}

}

#endif
