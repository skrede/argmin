#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_SCALING_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_SCALING_H

// Modified Ruiz equilibration over the stored entries of the stacked KKT form [P A^T; A 0] plus a cost scaling c. The
// factors are computed once at pose time and frozen, so a vectors-only resolve rescales q, l and u with the same D, E
// and c. Reference: Stellato et al. 2020, "OSQP", Section 5.1.

#include "argmin/qp/detail/sparse_kkt_assembly.h"

#include "argmin/qp/sparse_admm_qp.h"

#include "argmin/types.h"

#include <Eigen/SparseCore>

#include <cmath>
#include <memory>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

template <class Scalar, class Index>
inline void ruiz_inverse_norms(const column_major_sparse<Scalar, Index>& P, const column_major_sparse<Scalar, Index>& A, vector<Scalar>& scan_n, vector<Scalar>& scan_m,
                               std::int32_t n, std::int32_t m)
{
    for(std::int32_t j = 0; j < n; ++j)
    {
        Scalar d = Scalar(0);
        for(typename column_major_sparse<Scalar, Index>::InnerIterator pit(P, j); pit; ++pit)
            d = std::max(d, std::abs(pit.value()));
        for(typename column_major_sparse<Scalar, Index>::InnerIterator ait(A, j); ait; ++ait)
            d = std::max(d, std::abs(ait.value()));
        scan_n[j] = d > Scalar(0) ? Scalar(1) / std::sqrt(d) : Scalar(1);
    }
    if(m == 0)
        return;
    scan_m.setZero();
    for(std::int32_t j = 0; j < n; ++j)
        for(typename column_major_sparse<Scalar, Index>::InnerIterator ait(A, j); ait; ++ait)
        {
            const std::int32_t i = static_cast<std::int32_t>(ait.row());
            scan_m[i] = std::max(scan_m[i], std::abs(ait.value()));
        }
    for(std::int32_t i = 0; i < m; ++i)
        scan_m[i] = scan_m[i] > Scalar(0) ? Scalar(1) / std::sqrt(scan_m[i]) : Scalar(1);
}

template <class Scalar, class Index>
inline void ruiz_equilibrate(column_major_sparse<Scalar, Index>& P, vector<Scalar>& q, column_major_sparse<Scalar, Index>& A, vector<Scalar>& D, vector<Scalar>& E,
                             const vector<Scalar>& scan_n, const vector<Scalar>& scan_m, std::int32_t n, std::int32_t m)
{
    for(std::int32_t j = 0; j < n; ++j)
        for(typename column_major_sparse<Scalar, Index>::InnerIterator pit(P, j); pit; ++pit)
            pit.valueRef() *= scan_n[static_cast<std::int32_t>(pit.row())] * scan_n[j];
    for(std::int32_t j = 0; j < n; ++j)
        for(typename column_major_sparse<Scalar, Index>::InnerIterator ait(A, j); ait; ++ait)
            ait.valueRef() *= scan_m[static_cast<std::int32_t>(ait.row())] * scan_n[j];
    q.array() *= scan_n.array();
    D.array() *= scan_n.array();
    if(m > 0)
        E.array() *= scan_m.array();
}

template <class Scalar, class Index>
inline Scalar ruiz_cost_factor(const column_major_sparse<Scalar, Index>& P, const vector<Scalar>& q, std::int32_t n)
{
    Scalar mean_pcol = Scalar(0);
    for(std::int32_t j = 0; j < n; ++j)
    {
        Scalar cmax = Scalar(0);
        for(typename column_major_sparse<Scalar, Index>::InnerIterator pit(P, j); pit; ++pit)
            cmax = std::max(cmax, std::abs(pit.value()));
        mean_pcol += cmax;
    }
    mean_pcol /= static_cast<Scalar>(n);
    const Scalar qn = q.cwiseAbs().maxCoeff();
    const Scalar denom = std::max(mean_pcol, qn);
    return denom > Scalar(0) ? Scalar(1) / denom : Scalar(1);
}

}

namespace argmin
{

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::ruiz(const sparse_qp_options<Scalar>& opts)
{
    P_scaled_ = std::make_unique<sparse_type>(*P_);
    A_scaled_ = std::make_unique<sparse_type>(*A_);
    q_scaled_ = q_;
    D_.setOnes();
    if(m_ > 0)
        E_.setOnes();
    c_ = Scalar(1);
    for(std::int32_t it = 0; it < static_cast<std::int32_t>(opts.scaling); ++it)
    {
        detail::ruiz_inverse_norms(*P_scaled_, *A_scaled_, scan_n_, scan_m_, n_, m_);
        detail::ruiz_equilibrate(*P_scaled_, q_scaled_, *A_scaled_, D_, E_, scan_n_, scan_m_, n_, m_);
        const Scalar gamma = detail::ruiz_cost_factor(*P_scaled_, q_scaled_, n_);
        P_scaled_->coeffs() *= gamma;
        q_scaled_ *= gamma;
        c_ *= gamma;
    }
    if(m_ > 0)
    {
        l_scaled_ = E_.cwiseProduct(l_);
        u_scaled_ = E_.cwiseProduct(u_);
    }
}

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::rescale_vectors()
{
    q_scaled_ = c_ * D_.cwiseProduct(q_);
    if(m_ > 0)
    {
        l_scaled_ = E_.cwiseProduct(l_);
        u_scaled_ = E_.cwiseProduct(u_);
    }
}

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::compute_unscaled_from_scaled()
{
    x_unscaled_ = D_.cwiseProduct(x_);
    if(m_ > 0)
    {
        y_unscaled_ = E_.cwiseProduct(y_) / c_;
        z_unscaled_ = Einv_.cwiseProduct(z_);
    }
}

}

#endif
