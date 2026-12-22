#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_ADMM_RHO_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_ADMM_RHO_H

// The ADMM step-size schedule: a per-row rho boosted on equality rows, and the adaptive update from the ratio of the
// normalized primal and dual residuals. Reference: Stellato et al. (2020), "OSQP", Section 5.2.

#include "argmin/qp/qp_types.h"

#include "argmin/options/admm_defaults.h"

#include <Eigen/Core>

#include <cmath>
#include <cstdint>
#include <optional>
#include <algorithm>

namespace argmin::detail
{

template <class LD, class UD, class MD>
void equality_rho_multipliers(const Eigen::MatrixBase<LD>& l, const Eigen::MatrixBase<UD>& u, Eigen::MatrixBase<MD>& base_mult, std::int32_t m)
{
    using Scalar = typename LD::Scalar;
    for(std::int32_t i = 0; i < m; ++i)
    {
        const bool eq = is_equality_bound(l[i], u[i], admm_defaults<Scalar>::eq_tol);
        base_mult[i] = eq ? admm_defaults<Scalar>::eq_boost : Scalar(1);
    }
}

template <class Scalar>
Scalar clamped_rho(Scalar rho, Scalar mult)
{
    return std::clamp(rho * mult, admm_defaults<Scalar>::rho_min, admm_defaults<Scalar>::rho_max);
}

template <class MD, class RD>
void clamped_rho_vector(typename MD::Scalar rho, const Eigen::MatrixBase<MD>& base_mult, Eigen::MatrixBase<RD>& rho_vec, std::int32_t m)
{
    for(std::int32_t i = 0; i < m; ++i)
        rho_vec[i] = clamped_rho(rho, base_mult[i]);
}

// The new rho, or nothing while the residual ratio stays inside [1 / tolerance, tolerance] or a residual is zero.
template <class Scalar>
std::optional<Scalar> adapted_rho(Scalar rho, Scalar rp_norm, Scalar rd_norm, Scalar prim_scale, Scalar dual_scale, Scalar tolerance)
{
    const Scalar num = prim_scale > Scalar(0) ? rp_norm / prim_scale : rp_norm;
    const Scalar den = dual_scale > Scalar(0) ? rd_norm / dual_scale : rd_norm;
    if(num <= Scalar(0) || den <= Scalar(0))
        return std::nullopt;
    const Scalar ratio = std::sqrt(num / den);
    if(ratio > tolerance || ratio < Scalar(1) / tolerance)
        return std::clamp(rho * ratio, admm_defaults<Scalar>::rho_min, admm_defaults<Scalar>::rho_max);
    return std::nullopt;
}

}

#endif
