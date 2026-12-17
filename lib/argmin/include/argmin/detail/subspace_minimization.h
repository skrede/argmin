#ifndef HPP_GUARD_ARGMIN_DETAIL_SUBSPACE_MINIMIZATION_H
#define HPP_GUARD_ARGMIN_DETAIL_SUBSPACE_MINIMIZATION_H

#include "argmin/detail/leading_ldlt.h"
#include "argmin/detail/compact_lbfgs.h"
#include "argmin/detail/bound_projection.h"

#include <Eigen/Core>
#include <Eigen/Cholesky>

#include <vector>

namespace argmin::detail
{

// Stateful subspace minimizer with pre-allocated workspace.
//
// Given the Cauchy point x_cauchy and the set of free indices (variables not at
// bounds), solves the reduced system B_FF * d_hat = -r_F where B_FF is the reduced
// Hessian and r_F is the reduced gradient at the Cauchy point. The result is
// projected to bounds for numerical safety.
//
// Reference: N&W Section 16.6, p. 478, eq. 16.49.
//            Byrd, Lu, Nocedal, Zhu 1995 (L-BFGS-B algorithm).

template <typename Scalar = double, int N = argmin::dynamic_dimension>
class subspace_minimizer
{
public:
    explicit subspace_minimizer(int n)
        : Bd_(reduced_vector::Zero(n))
        , r_F_(reduced_vector::Zero(n))
        , d_hat_(reduced_vector::Zero(n))
        , x_new_(Eigen::Vector<Scalar, N>::Zero(n))
        , B_FF_(reduced_matrix::Identity(n, n))
        , ldlt_(n)
    {
    }

    subspace_minimizer() = default;

    // Reference: N&W Section 16.6, p. 478, eq. 16.49.
    const Eigen::Vector<Scalar, N>& solve(
        const Eigen::Vector<Scalar, N>& x,
        const Eigen::Vector<Scalar, N>& x_cauchy,
        const Eigen::Vector<Scalar, N>& g,
        const Eigen::Vector<Scalar, N>& lower,
        const Eigen::Vector<Scalar, N>& upper,
        const std::vector<int>& free_indices,
        const auto& B)
    {
        if(free_indices.empty())
            return x_cauchy;

        const int nf = static_cast<int>(free_indices.size());
        x_new_ = x_cauchy - x;
        B.multiply_into(x_new_, Bd_);
        if constexpr(N == Eigen::Dynamic)
            solve_reduced_in_place(g, free_indices, B);
        else
            solve_reduced(g, free_indices, B);

        x_new_ = x_cauchy;
        for(int j = 0; j < nf; ++j)
            x_new_[free_indices[static_cast<std::size_t>(j)]] += d_hat_[j];
        project_into<Scalar, N>(x_new_, lower, upper, x_new_);
        return x_new_;
    }

private:
    // Max-bounded reduced Hessian: free-variable count varies per call but ≤ N.
    using reduced_matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, 0, N, N>;
    using reduced_vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, 0, N, 1>;

    reduced_vector Bd_;
    reduced_vector r_F_;
    reduced_vector d_hat_;
    Eigen::Vector<Scalar, N> x_new_;
    reduced_matrix B_FF_;
    leading_ldlt<reduced_matrix> ldlt_;

    // Reduced gradient at the Cauchy point r_F = g_F + (B (x_c - x))_F, then B_FF d_hat = -r_F.
    template <typename Hessian>
    void solve_reduced(const Eigen::Vector<Scalar, N>& g, const std::vector<int>& free_indices, const Hessian& B)
    {
        const int nf = static_cast<int>(free_indices.size());
        r_F_.resize(nf);
        for(int j = 0; j < nf; ++j)
            r_F_[j] = g[free_indices[static_cast<std::size_t>(j)]] + Bd_[free_indices[static_cast<std::size_t>(j)]];
        B_FF_ = B.reduced_hessian(free_indices);
        ldlt_.compute(B_FF_);
        if(ldlt_.info() == Eigen::Success && ldlt_.isPositive())
        {
            d_hat_.resize(nf);
            d_hat_ = ldlt_.solve(-r_F_);
        }
        else
        {
            d_hat_ = -r_F_ / B.theta();
        }
    }

    // The same over leading blocks of storage held at the full order n, so a change of free count does not reallocate.
    template <typename Hessian>
    void solve_reduced_in_place(const Eigen::Vector<Scalar, N>& g, const std::vector<int>& free_indices, const Hessian& B)
    {
        const Eigen::Index nf = static_cast<Eigen::Index>(free_indices.size());
        reserve(x_new_.size());
        Eigen::Map<Eigen::Vector<Scalar, Eigen::Dynamic>, Eigen::AlignedMax> r_F(r_F_.data(), nf);
        Eigen::Map<Eigen::Vector<Scalar, Eigen::Dynamic>, Eigen::AlignedMax> d_hat(d_hat_.data(), nf);
        Eigen::Map<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>, Eigen::AlignedMax> B_FF(B_FF_.data(), nf, nf);
        for(Eigen::Index j = 0; j < nf; ++j)
            r_F[j] = g[free_indices[static_cast<std::size_t>(j)]] + Bd_[free_indices[static_cast<std::size_t>(j)]];
        B.reduced_hessian_into(free_indices, B_FF);
        ldlt_.compute_leading(B_FF);
        if(ldlt_.info() == Eigen::Success && ldlt_.isPositive())
            ldlt_.solve_leading(-r_F, d_hat);
        else
            d_hat = -r_F / B.theta();
    }

    void reserve(Eigen::Index n)
    {
        if(r_F_.size() >= n)
            return;
        r_F_.resize(n);
        d_hat_.resize(n);
        B_FF_.resize(n, n);
    }
};

// Backward-compatible free function wrapper.
//
// Reference: N&W Section 16.6, p. 478, eq. 16.49.
//            Byrd, Lu, Nocedal, Zhu 1995 (L-BFGS-B algorithm).
template <typename Scalar = double, int N = argmin::dynamic_dimension, int M = 7>
Eigen::Vector<Scalar, N> subspace_minimize(
    const Eigen::Vector<Scalar, N>& x,
    const Eigen::Vector<Scalar, N>& x_cauchy,
    const Eigen::Vector<Scalar, N>& g,
    const Eigen::Vector<Scalar, N>& lower,
    const Eigen::Vector<Scalar, N>& upper,
    const std::vector<int>& free_indices,
    const compact_lbfgs<Scalar, N, M>& B)
{
    subspace_minimizer<Scalar, N> sm(static_cast<int>(x.size()));
    return sm.solve(x, x_cauchy, g, lower, upper, free_indices, B);
}

}

#endif
