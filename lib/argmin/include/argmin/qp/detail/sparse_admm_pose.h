#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_POSE_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_POSE_H

// Posing copies and compresses the problem, sizes every workspace, equilibrates, and analyzes and factors the
// quasi-definite KKT once; the sparsity pattern is fixed from here until the next pose.

#include "argmin/qp/detail/admm_rho.h"

#include "argmin/qp/sparse_admm_qp.h"

#include <Eigen/SparseCore>

#include <cmath>
#include <limits>
#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <algorithm>
#include <functional>

namespace argmin
{

// The single site at which the iteration KKT is analyzed, reached only by pose, so nothing on the resolve path
// analyzes it; the polish analyzes its own reduced KKT.
template <scalar Scalar>
inline bool sparse_admm_qp_solver<Scalar>::factor_fresh(detail::sparse_kkt<Scalar>& kkt, const sparse_type& P, const sparse_type& A, Scalar sigma,
                                                        const std::vector<Scalar>& rho_inv)
{
    return kkt.analyze(P, A, sigma, rho_inv) && kkt.refactorize(rho_inv);
}

template <scalar Scalar>
inline std::optional<qp_error> sparse_admm_qp_solver<Scalar>::pose(const sparse_type& P, const vector<Scalar>& q, const sparse_type& A, const vector<Scalar>& l,
                                                                   const vector<Scalar>& u, const sparse_qp_options<Scalar>& opts)
{
    if(opts.validate_convexity && !objective_is_symmetric(P))
        return qp_error::invalid_problem;
    store_problem(P, q, A, l, u);
    sigma_ = static_cast<Scalar>(opts.sigma);
    ruiz(opts);
    if(m_ > 0)
        Einv_ = E_.cwiseInverse();
    init_rho(opts);
    if(!factor_fresh(kkt_, *P_scaled_, *A_scaled_, sigma_, rho_inv_))
        return qp_error::factorization_failed;
    seed_iterates(opts);
    posed_ = true;
    return std::nullopt;
}

// The system factor reads only the lower triangle of P while the residuals and the objective read all of it, so P
// must be symmetric to the relative 10 n eps that floating-point assembly leaves. Positive semidefiniteness is assumed
// on this path, not verified.
template <scalar Scalar>
inline bool sparse_admm_qp_solver<Scalar>::objective_is_symmetric(const sparse_type& P) const
{
    const sparse_type transposed = P.transpose();
    const sparse_type difference = P - transposed;
    Scalar asymmetry = Scalar(0);
    for(std::int32_t j = 0; j < static_cast<std::int32_t>(difference.cols()); ++j)
        for(typename sparse_type::InnerIterator it(difference, j); it; ++it)
            asymmetry = std::max(asymmetry, std::abs(it.value()));
    Scalar magnitude = Scalar(1);
    for(std::int32_t j = 0; j < static_cast<std::int32_t>(P.cols()); ++j)
        for(typename sparse_type::InnerIterator it(P, j); it; ++it)
            magnitude = std::max(magnitude, std::abs(it.value()));
    const Scalar n = static_cast<Scalar>(P.rows());
    return asymmetry <= Scalar(10) * n * std::numeric_limits<Scalar>::epsilon() * magnitude;
}

// A retained iterate from a differently shaped problem carries no meaning, so a shape change drops it rather than
// truncating it. A re-pose can change P, A or the shape, so a cached polish factor is no longer bit-identical to a
// freshly analyzed one and is dropped.
template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::store_problem(const sparse_type& P, const vector<Scalar>& q, const sparse_type& A, const vector<Scalar>& l,
                                                         const vector<Scalar>& u)
{
    const std::int32_t n = static_cast<std::int32_t>(P.rows());
    const std::int32_t m = static_cast<std::int32_t>(A.rows());
    if(n != n_ || m != m_)
        has_warm_ = false;
    posed_ = false;
    n_ = n;
    m_ = m;
    P_ = std::make_unique<sparse_type>(P);
    A_ = std::make_unique<sparse_type>(A);
    P_->makeCompressed();
    A_->makeCompressed();
    q_ = q;
    l_ = l;
    u_ = u;
    size_workspaces();
    polish_kkt_.invalidate();
}

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::size_workspaces()
{
    using workspace = std::reference_wrapper<vector<Scalar>>;
    for(workspace v : {workspace(D_), workspace(scan_n_), workspace(q_scaled_), workspace(x_), workspace(x_tilde_), workspace(x_iter_prev_), workspace(x_unscaled_),
                       workspace(Px_buf_), workspace(Aty_buf_), workspace(rd_), workspace(ntmp_), workspace(ntmp2_), workspace(px_x_)})
        v.get().resize(n_);
    for(workspace v : {workspace(E_), workspace(Einv_), workspace(scan_m_), workspace(l_scaled_), workspace(u_scaled_), workspace(rho_vec_), workspace(rho_inv_vec_),
                       workspace(base_mult_), workspace(z_), workspace(z_tilde_), workspace(z_prev_), workspace(y_), workspace(y_iter_prev_), workspace(y_unscaled_),
                       workspace(z_unscaled_), workspace(Ax_buf_), workspace(rp_), workspace(mtmp_), workspace(mtmp2_), workspace(px_y_)})
        v.get().resize(m_);
    rhs_kkt_.resize(n_ + m_);
    sol_kkt_.resize(n_ + m_);
    rho_inv_.assign(static_cast<std::size_t>(m_), Scalar(1));
    polish_set_.resize(m_);
    polish_kkt_.resize(m_);
}

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::init_rho(const sparse_qp_options<Scalar>& opts)
{
    current_rho_ = static_cast<Scalar>(opts.rho);
    detail::equality_rho_multipliers(l_, u_, base_mult_, m_);
    rebuild_rho_vec();
}

// The factor reads the inverse as a std::vector, so the inverse is mirrored there.
template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::rebuild_rho_vec()
{
    detail::clamped_rho_vector(current_rho_, base_mult_, rho_vec_, m_);
    if(m_ > 0)
    {
        rho_inv_vec_ = rho_vec_.cwiseInverse();
        for(std::int32_t i = 0; i < m_; ++i)
            rho_inv_[static_cast<std::size_t>(i)] = rho_inv_vec_[i];
    }
}

}

#endif
