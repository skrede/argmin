#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_POSE_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_POSE_H

#include "argmin/qp/dense_admm_qp.h"

#include <Eigen/Core>
#include <Eigen/Cholesky>

#include <cmath>
#include <limits>
#include <cstdint>
#include <optional>
#include <algorithm>

namespace argmin
{

template <scalar Scalar, int N>
inline dense_admm_qp_solver<Scalar, N>::dense_admm_qp_solver(std::int32_t n, std::int32_t m)
    : n_cap_(n)
    , m_cap_(m)
    , seed_consumed_(false)
    , P_(n, n)
    , q_(n)
    , A_(m, n)
    , l_(m)
    , u_(m)
    , P_scaled_(n, n)
    , q_scaled_(n)
    , A_scaled_(m, n)
    , l_scaled_(m)
    , u_scaled_(m)
    , D_(n)
    , E_(m)
    , Einv_(m)
    , scan_n_(n)
    , scan_m_(m)
    , rho_vec_(m)
    , rho_inv_vec_(m)
    , base_mult_(m)
    , K_(n, n)
    , llt_(n)
    , ldlt_P_(n)
    , scratch_mn_(m, n)
    , x_(n)
    , x_tilde_(n)
    , rhs_(n)
    , z_(m)
    , z_tilde_(m)
    , z_prev_(m)
    , y_(m)
    , x_iter_prev_(n)
    , y_iter_prev_(m)
    , x_unscaled_(n)
    , Px_buf_(n)
    , Aty_buf_(n)
    , rd_(n)
    , y_unscaled_(m)
    , z_unscaled_(m)
    , Ax_buf_(m)
    , rp_(m)
    , ntmp_(n)
    , ntmp2_(n)
    , mtmp_(m)
    , mtmp2_(m)
    , ws_x_(vector<Scalar, N>::Zero(n))
    , ws_y_(vector<Scalar>::Zero(m))
    , ws_y_len_(0)
    , K_red_(n + m, n + m)
    , K_red_reg_(n + m, n + m)
    , lu_(n + m)
    , rhs_red_(n + m)
    , sol_red_(n + m)
    , refine_res_(n + m)
    , refine_corr_(n + m)
    , polish_set_(m)
    , px_x_(n)
    , px_y_(m)
{
}

template <scalar Scalar, int N>
inline dense_admm_qp_solver<Scalar, N>::dense_admm_qp_solver()
    : seed_consumed_(false)
    , ws_y_len_(0)
    , polish_set_(0)
{
}

template <scalar Scalar, int N>
inline std::optional<qp_error> dense_admm_qp_solver<Scalar, N>::pose(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q, const matrix<Scalar, dynamic_dimension, N>& A,
                                                                     const vector<Scalar>& l, const vector<Scalar>& u, const dense_qp_options<Scalar>& opts)
{
    if(opts.validate_convexity && !problem_is_convex(P))
        return qp_error::invalid_problem;
    posed_ = false;
    n_ = static_cast<std::int32_t>(P.rows());
    m_ = static_cast<std::int32_t>(A.rows());
    sigma_ = static_cast<Scalar>(opts.sigma);
    P_ = P;
    q_.head(n_) = q;
    if(m_ > 0)
    {
        A_.topRows(m_) = A;
        l_.head(m_) = l;
        u_.head(m_) = u;
    }
    ruiz(opts);
    if(m_ > 0)
        Einv_.head(m_) = E_.head(m_).cwiseInverse();
    init_rho(opts);
    if(!build_and_factor_K())
        return qp_error::factorization_failed;
    seed_iterates(opts);
    posed_ = true;
    return std::nullopt;
}

// Symmetry and inertia share one relative tolerance, 10 n eps: a P assembled from floating-point products carries
// asymmetry and semidefinite round-off of that order.
template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::problem_is_convex(const matrix<Scalar, N, N>& P)
{
    const std::int32_t n = static_cast<std::int32_t>(P.rows());
    const Scalar tol = Scalar(10) * static_cast<Scalar>(n) * std::numeric_limits<Scalar>::epsilon();
    Scalar asymmetry = Scalar(0);
    for(std::int32_t j = 0; j < n; ++j)
        for(std::int32_t i = j + 1; i < n; ++i)
            asymmetry = std::max(asymmetry, std::abs(P(i, j) - P(j, i)));
    if(asymmetry > tol * std::max(Scalar(1), P.cwiseAbs().maxCoeff()))
        return false;
    ldlt_P_.compute(P.template selfadjointView<Eigen::Lower>());
    if(ldlt_P_.info() != Eigen::Success)
        return false;
    const Scalar d_max = std::max(ldlt_P_.vectorD().maxCoeff(), Scalar(0));
    return ldlt_P_.vectorD().minCoeff() >= -tol * d_max;
}

}

#endif
