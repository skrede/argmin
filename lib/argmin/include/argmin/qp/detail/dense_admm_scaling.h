#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_SCALING_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_SCALING_H

// Modified Ruiz equilibration on the stacked KKT form [P A^T; A 0] plus a cost scaling c. The factors are computed
// once at pose time and frozen, so a vectors-only resolve rescales q, l and u with the same D, E and c.
// Reference: Stellato et al. 2020, "OSQP", Section 5.1.

#include "argmin/qp/dense_admm_qp.h"

#include "argmin/types.h"

#include <Eigen/Core>

#include <cmath>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

template <class Scalar, int N>
inline void ruiz_inverse_norms(const matrix<Scalar, N, N>& P, const matrix<Scalar, dynamic_dimension, N>& A, vector<Scalar, N>& scan_n, vector<Scalar>& scan_m, std::int32_t n,
                               std::int32_t m)
{
    for(std::int32_t j = 0; j < n; ++j)
    {
        Scalar d = P.col(j).cwiseAbs().maxCoeff();
        if(m > 0)
            d = std::max(d, A.col(j).head(m).cwiseAbs().maxCoeff());
        scan_n[j] = d > Scalar(0) ? Scalar(1) / std::sqrt(d) : Scalar(1);
    }
    for(std::int32_t i = 0; i < m; ++i)
    {
        const Scalar e = A.row(i).cwiseAbs().maxCoeff();
        scan_m[i] = e > Scalar(0) ? Scalar(1) / std::sqrt(e) : Scalar(1);
    }
}

template <class Scalar, int N>
inline void ruiz_equilibrate(matrix<Scalar, N, N>& P, vector<Scalar, N>& q, matrix<Scalar, dynamic_dimension, N>& A, vector<Scalar, N>& D, vector<Scalar>& E,
                             const vector<Scalar, N>& scan_n, const vector<Scalar>& scan_m, std::int32_t n, std::int32_t m)
{
    P.array().rowwise() *= scan_n.head(n).transpose().array();
    P.array().colwise() *= scan_n.head(n).array();
    q.head(n).array() *= scan_n.head(n).array();
    if(m > 0)
    {
        A.topRows(m).array().rowwise() *= scan_n.head(n).transpose().array();
        A.topRows(m).array().colwise() *= scan_m.head(m).array();
    }
    D.head(n).array() *= scan_n.head(n).array();
    if(m > 0)
        E.head(m).array() *= scan_m.head(m).array();
}

template <class Scalar, int N>
inline Scalar ruiz_cost_factor(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q, std::int32_t n)
{
    Scalar mean_pcol = Scalar(0);
    for(std::int32_t j = 0; j < n; ++j)
        mean_pcol += P.col(j).cwiseAbs().maxCoeff();
    mean_pcol /= static_cast<Scalar>(n);
    const Scalar qn = q.head(n).cwiseAbs().maxCoeff();
    const Scalar denom = std::max(mean_pcol, qn);
    return denom > Scalar(0) ? Scalar(1) / denom : Scalar(1);
}

}

namespace argmin
{

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::ruiz(const dense_qp_options<Scalar>& opts)
{
    P_scaled_ = P_;
    q_scaled_.head(n_) = q_.head(n_);
    if(m_ > 0)
        A_scaled_.topRows(m_) = A_.topRows(m_);
    D_.head(n_).setOnes();
    if(m_ > 0)
        E_.head(m_).setOnes();
    c_ = Scalar(1);
    for(std::int32_t it = 0; it < static_cast<std::int32_t>(opts.scaling); ++it)
    {
        detail::ruiz_inverse_norms(P_scaled_, A_scaled_, scan_n_, scan_m_, n_, m_);
        detail::ruiz_equilibrate(P_scaled_, q_scaled_, A_scaled_, D_, E_, scan_n_, scan_m_, n_, m_);
        const Scalar gamma = detail::ruiz_cost_factor(P_scaled_, q_scaled_, n_);
        P_scaled_ *= gamma;
        q_scaled_.head(n_) *= gamma;
        c_ *= gamma;
    }
    if(m_ > 0)
    {
        l_scaled_.head(m_) = E_.head(m_).cwiseProduct(l_.head(m_));
        u_scaled_.head(m_) = E_.head(m_).cwiseProduct(u_.head(m_));
    }
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::rescale_vectors()
{
    q_scaled_.head(n_) = c_ * D_.head(n_).cwiseProduct(q_.head(n_));
    if(m_ > 0)
    {
        l_scaled_.head(m_) = E_.head(m_).cwiseProduct(l_.head(m_));
        u_scaled_.head(m_) = E_.head(m_).cwiseProduct(u_.head(m_));
    }
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::compute_unscaled_from_scaled()
{
    x_unscaled_.head(n_) = D_.head(n_).cwiseProduct(x_.head(n_));
    if(m_ > 0)
    {
        y_unscaled_.head(m_) = E_.head(m_).cwiseProduct(y_.head(m_)) / c_;
        z_unscaled_.head(m_) = Einv_.head(m_).cwiseProduct(z_.head(m_));
    }
}

}

#endif
