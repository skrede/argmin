#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_ADMM_TERMINATION_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_ADMM_TERMINATION_H

// ADMM termination on unscaled residuals and the infeasibility certificates from successive-iterate deltas.
// Reference: Banjac, Goulart, Stellato, Boyd (2019), "Infeasibility detection in the alternating direction method of
//            multipliers for convex optimization"; Stellato et al. (2020), "OSQP", Section 3.4.

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

inline constexpr std::int32_t admm_inaccurate_factor = 10;

// The multiplier of a row whose auxiliary z is not at the bound y pushes against, projected onto the normal cone of [l, u] at
// z. In exact arithmetic the y-update lands there by itself (Stellato et al. 2020, Section 3.3); in floating point it leaves
// round-off of the size of the terms that cancelled, which the unscaling multiplies by E / c.
template <class Scalar>
Scalar normal_cone_multiplier(Scalar y, Scalar z, Scalar l, Scalar u)
{
    if(z < u)
        y = std::min(y, Scalar(0));
    return z > l ? std::max(y, Scalar(0)) : y;
}

template <class Options, class Scalar>
bool admm_converged(const Options& o, Scalar rp_norm, Scalar rd_norm, Scalar prim_scale, Scalar dual_scale, bool has_rows)
{
    const Scalar ep = static_cast<Scalar>(o.eps_abs);
    const Scalar er = static_cast<Scalar>(o.eps_rel);
    const bool p = !has_rows || rp_norm <= ep + er * prim_scale;
    const bool d = rd_norm <= ep + er * dual_scale;
    return p && d;
}

template <class Options, class Scalar>
bool admm_relaxed_converged(const Options& o, Scalar rp_norm, Scalar rd_norm, Scalar prim_scale, Scalar dual_scale, bool has_rows)
{
    const Scalar ep = Scalar(admm_inaccurate_factor) * static_cast<Scalar>(o.eps_abs);
    const Scalar er = Scalar(admm_inaccurate_factor) * static_cast<Scalar>(o.eps_rel);
    const bool p = !has_rows || rp_norm <= ep + er * prim_scale;
    const bool d = rd_norm <= ep + er * dual_scale;
    return p && d;
}

// A delta so short that the relative tolerance underflows makes every comparison below read 0 <= 0, so it certifies nothing.
template <class Scalar>
bool certificate_resolvable(Scalar tol)
{
    return tol >= std::numeric_limits<Scalar>::min();
}

// dy, A, l and u must share one metric, either the caller's or the equilibrated one.
template <class DY, class AM, class LD, class UD, class Scratch>
bool primal_infeasibility_certified(const Eigen::MatrixBase<DY>& dy, const AM& A, const Eigen::MatrixBase<LD>& l, const Eigen::MatrixBase<UD>& u,
                                    typename DY::Scalar eps, Scratch&& aty)
{
    using Scalar = typename DY::Scalar;
    const Scalar dy_inf = dy.cwiseAbs().maxCoeff();
    if(!certificate_resolvable(eps * dy_inf))
        return false;
    aty.noalias() = A.transpose() * dy;
    if(aty.cwiseAbs().maxCoeff() > eps * dy_inf)
        return false;
    Scalar sup = Scalar(0);
    for(Eigen::Index i = 0; i < dy.size(); ++i)
    {
        const Scalar d = dy[i];
        if(d > Scalar(0))
            sup += u[i] * d;
        else if(d < Scalar(0))
            sup += l[i] * d;
    }
    // Scaled rather than a bare sign test: when dy lands in the null space of A^T -- which redundant rows produce --
    // sup is a round-off quantity whose sign is arbitrary, and a bare test would certify a feasible problem as infeasible.
    return sup < -eps * dy_inf;
}

template <class ADX, class LD, class UD>
bool bounds_admit_ray(const Eigen::MatrixBase<ADX>& adx, const Eigen::MatrixBase<LD>& l, const Eigen::MatrixBase<UD>& u, typename ADX::Scalar tol)
{
    for(Eigen::Index i = 0; i < adx.size(); ++i)
    {
        if(std::isfinite(u[i]) && adx[i] > tol)
            return false;
        if(std::isfinite(l[i]) && adx[i] < -tol)
            return false;
    }
    return true;
}

// dx, P, q, A, l and u must share one metric; the ray must leave the objective unbounded below while A dx respects every finite bound.
template <class DX, class PM, class QD, class AM, class LD, class UD, class PScratch, class AScratch>
bool dual_infeasibility_certified(const Eigen::MatrixBase<DX>& dx, const PM& P, const Eigen::MatrixBase<QD>& q, const AM& A, const Eigen::MatrixBase<LD>& l,
                                  const Eigen::MatrixBase<UD>& u, typename DX::Scalar eps, PScratch&& pdx, AScratch&& adx)
{
    using Scalar = typename DX::Scalar;
    const Scalar dx_inf = dx.cwiseAbs().maxCoeff();
    if(!certificate_resolvable(eps * dx_inf))
        return false;
    pdx.noalias() = P * dx;
    if(pdx.cwiseAbs().maxCoeff() > eps * dx_inf)
        return false;
    if(q.dot(dx) > -eps * dx_inf)
        return false;
    if(A.rows() == 0)
        return true;
    adx.noalias() = A * dx;
    return bounds_admit_ray(adx, l, u, eps * dx_inf);
}

}

#endif
