#ifndef HPP_GUARD_ARGMIN_DETAIL_KKT_RESIDUAL_H
#define HPP_GUARD_ARGMIN_DETAIL_KKT_RESIDUAL_H

// L-infinity first-order optimality error, zero iff the KKT conditions hold.
// Reference: Nocedal and Wright, "Numerical Optimization" 2e, Definition 12.1 (KKT conditions); eq. 12.34 (Lagrangian
//            stationarity); Section 16.7 (projected gradient optimality for bound-constrained problems).

#include "argmin/detail/bound_projection.h"

#include "argmin/result/step_result.h"

#include "argmin/types.h"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>

namespace argmin::detail
{

// The composite and its primal-feasibility group, taken from the same leg values so a test can scale the rest alone.
template <typename Scalar>
struct kkt_parts
{
    Scalar residual;
    Scalar primal;
};

template <typename Scalar>
void report_kkt(step_result<Scalar>& r, const kkt_parts<Scalar>& k)
{
    r.kkt_residual = k.residual;
    r.kkt_primal_residual = k.primal;
}

// Complementarity max_i |mu_i c_i|, the product form of N&W 2e Definition 12.1 (eq. 12.34e) and of IPOPT's
// complementarity error at mu = 0 (Waechter and Biegler 2006, eq. 5), unscaled (no s_c). min(|mu_i|, |c_i|) is the
// product divided by max(|mu_i|, |c_i|), so wherever that exceeds 1 it certifies points the product rejects.
// The loop is bounded by the shorter vector so mismatched lengths never read past either.
template <typename Multiplier, typename Slack>
typename Multiplier::Scalar complementarity_leg(const Eigen::DenseBase<Multiplier>& mu, const Eigen::DenseBase<Slack>& c)
{
    typename Multiplier::Scalar complementarity(0);
    const Eigen::Index m = std::min(mu.size(), c.size());
    for(Eigen::Index i = 0; i < m; ++i)
        complementarity = std::max(complementarity, std::abs(mu.coeff(i) * c.coeff(i)));
    return complementarity;
}

// grad_L minus its box projection is the bound multiplier and the projection its slack; the projection alone is their min form.
template <typename Scalar, int N>
Scalar bound_complementarity_leg(const Eigen::Ref<const Eigen::Vector<Scalar, N>>& grad_L,
                                 const Eigen::Ref<const Eigen::Vector<Scalar, N>>& x,
                                 const Eigen::Ref<const Eigen::Vector<Scalar, N>>& lower,
                                 const Eigen::Ref<const Eigen::Vector<Scalar, N>>& upper)
{
    const auto projected = grad_L.cwiseMax(x - upper).cwiseMin(x - lower);
    return complementarity_leg(grad_L - projected, projected);
}

// The std::max argument order decides which NaN leg survives, so the composite keeps it and the primal group is a
// separate maximum over the same two values.
template <typename Scalar, int Meq, int Mineq>
kkt_parts<Scalar> kkt_feasibility_legs(
    const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>& mu_ineq,
    const Eigen::Ref<const Eigen::Vector<Scalar, Meq>>&   c_eq,
    const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>& c_ineq)
{
    const Scalar primal_eq = c_eq.size() > 0
        ? c_eq.template lpNorm<Eigen::Infinity>()
        : Scalar(0);

    Scalar primal_ineq = Scalar(0);
    for(Eigen::Index i = 0; i < c_ineq.size(); ++i)
        primal_ineq = std::max(primal_ineq, std::max(-c_ineq[i], Scalar(0)));

    Scalar dual_feas = Scalar(0);
    for(Eigen::Index i = 0; i < mu_ineq.size(); ++i)
        dual_feas = std::max(dual_feas, std::max(-mu_ineq[i], Scalar(0)));

    return {std::max({primal_eq, primal_ineq, dual_feas, complementarity_leg(mu_ineq, c_ineq)}), std::max(primal_eq, primal_ineq)};
}

// Composite first-order optimality error for min f(x) s.t. c_eq(x) = 0, c_ineq(x) >= 0: the maximum of the stationarity,
// primal feasibility, dual feasibility (mu_ineq >= 0) and complementarity legs, unscaled.
// Reference: N&W 2e Definition 12.1; eq. 12.34.
template <typename Scalar, int N, int Meq, int Mineq, typename Storage>
kkt_parts<Scalar> kkt_residual(const Eigen::Ref<const Eigen::Vector<Scalar, N>>&       grad_f,
                               const Eigen::Ref<const Eigen::Matrix<Scalar, Meq, N>>&  J_eq,
                               const Eigen::Ref<const Eigen::Matrix<Scalar, Mineq, N>>& J_ineq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Meq>>&     lambda_eq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>&   mu_ineq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Meq>>&     c_eq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>&   c_ineq,
                               Eigen::MatrixBase<Storage>&                             grad_L)
{
    grad_L = grad_f;
    if(J_eq.rows()   > 0) grad_L.noalias() -= J_eq.transpose()   * lambda_eq;
    if(J_ineq.rows() > 0) grad_L.noalias() -= J_ineq.transpose() * mu_ineq;
    const Scalar stationarity = grad_L.size() > 0
        ? grad_L.template lpNorm<Eigen::Infinity>()
        : Scalar(0);

    const kkt_parts<Scalar> legs = kkt_feasibility_legs<Scalar, Meq, Mineq>(mu_ineq, c_eq, c_ineq);
    return {std::max(stationarity, legs.residual), legs.primal};
}

template <typename Scalar, int N, int Meq, int Mineq>
kkt_parts<Scalar> kkt_residual(const Eigen::Ref<const Eigen::Vector<Scalar, N>>& grad_f, const Eigen::Ref<const Eigen::Matrix<Scalar, Meq, N>>& J_eq,
                               const Eigen::Ref<const Eigen::Matrix<Scalar, Mineq, N>>& J_ineq, const Eigen::Ref<const Eigen::Vector<Scalar, Meq>>& lambda_eq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>& mu_ineq, const Eigen::Ref<const Eigen::Vector<Scalar, Meq>>& c_eq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>& c_ineq)
{
    Eigen::Vector<Scalar, N> grad_L = grad_f;
    return kkt_residual<Scalar, N, Meq, Mineq>(grad_f, J_eq, J_ineq, lambda_eq, mu_ineq, c_eq, c_ineq, grad_L);
}

// The composite above with the projected gradient as the stationarity leg and the box's multipliers held to the
// product complementarity; where the box clips nothing it equals the raw composite.
// Reference: N&W 2e Definition 12.1; Section 16.7.
template <typename Scalar, int N, int Meq, int Mineq, typename Storage>
kkt_parts<Scalar> kkt_residual(const Eigen::Ref<const Eigen::Vector<Scalar, N>>&       grad_f,
                               const Eigen::Ref<const Eigen::Matrix<Scalar, Meq, N>>&  J_eq,
                               const Eigen::Ref<const Eigen::Matrix<Scalar, Mineq, N>>& J_ineq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Meq>>&     lambda_eq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>&   mu_ineq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Meq>>&     c_eq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>&   c_ineq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, N>>&       x,
                               const Eigen::Ref<const Eigen::Vector<Scalar, N>>&       lower,
                               const Eigen::Ref<const Eigen::Vector<Scalar, N>>&       upper,
                               Eigen::MatrixBase<Storage>&                             grad_L)
{
    grad_L = grad_f;
    if(J_eq.rows()   > 0) grad_L.noalias() -= J_eq.transpose()   * lambda_eq;
    if(J_ineq.rows() > 0) grad_L.noalias() -= J_ineq.transpose() * mu_ineq;
    const Scalar stationarity = grad_L.size() > 0
        ? projected_gradient_inf_norm<Scalar, N>(grad_L.derived(), x, lower, upper)
        : Scalar(0);

    const Scalar bound_complementarity = bound_complementarity_leg<Scalar, N>(grad_L.derived(), x, lower, upper);
    const kkt_parts<Scalar> legs = kkt_feasibility_legs<Scalar, Meq, Mineq>(mu_ineq, c_eq, c_ineq);
    return {std::max({stationarity, bound_complementarity, legs.residual}), legs.primal};
}

template <typename Scalar, int N, int Meq, int Mineq>
kkt_parts<Scalar> kkt_residual(const Eigen::Ref<const Eigen::Vector<Scalar, N>>& grad_f, const Eigen::Ref<const Eigen::Matrix<Scalar, Meq, N>>& J_eq,
                               const Eigen::Ref<const Eigen::Matrix<Scalar, Mineq, N>>& J_ineq, const Eigen::Ref<const Eigen::Vector<Scalar, Meq>>& lambda_eq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>& mu_ineq, const Eigen::Ref<const Eigen::Vector<Scalar, Meq>>& c_eq,
                               const Eigen::Ref<const Eigen::Vector<Scalar, Mineq>>& c_ineq, const Eigen::Ref<const Eigen::Vector<Scalar, N>>& x,
                               const Eigen::Ref<const Eigen::Vector<Scalar, N>>& lower, const Eigen::Ref<const Eigen::Vector<Scalar, N>>& upper)
{
    Eigen::Vector<Scalar, N> grad_L = grad_f;
    return kkt_residual<Scalar, N, Meq, Mineq>(grad_f, J_eq, J_ineq, lambda_eq, mu_ineq, c_eq, c_ineq, x, lower, upper, grad_L);
}

// KKT residual for bound-constrained problems: the projected step ||P(x - grad_f, lower, upper) - x||_inf, P the
// component-wise box projection (||grad_f||_inf at an interior point), with the box multipliers held to the product
// complementarity as in the composite above.
// Reference: N&W 2e Section 16.7 (projected gradient optimality); Definition 12.1.
template <typename Scalar, int N, typename Storage>
Scalar kkt_residual_bound(const Eigen::Vector<Scalar, N>& x, const Eigen::Vector<Scalar, N>& grad_f, const Eigen::Vector<Scalar, N>& lower,
                          const Eigen::Vector<Scalar, N>& upper, Eigen::MatrixBase<Storage>& projected_step)
{
    projected_step = (x - grad_f).cwiseMax(lower).cwiseMin(upper) - x;
    const Scalar stationarity = projected_step.size() > 0 ? projected_step.template lpNorm<Eigen::Infinity>() : Scalar(0);
    return std::max(stationarity, bound_complementarity_leg<Scalar, N>(grad_f, x, lower, upper));
}

template <typename Scalar, int N>
Scalar kkt_residual_bound(const Eigen::Vector<Scalar, N>& x, const Eigen::Vector<Scalar, N>& grad_f, const Eigen::Vector<Scalar, N>& lower,
                          const Eigen::Vector<Scalar, N>& upper)
{
    Eigen::Vector<Scalar, N> projected_step(x.size());
    return kkt_residual_bound<Scalar, N>(x, grad_f, lower, upper, projected_step);
}

// kkt_residual_bound(z, grad_L, lower, upper) with the caller supplying the displaced box (lower - z, upper - z), so the
// projected step is clamp(-grad_L, lower - z, upper - z); the trust-region SQP policies already hold that box for
// Steihaug-CG.
// Reference: N&W 2e Section 16.7 (projected gradient optimality).
template <typename Scalar>
Scalar projected_stationarity_displaced(
    const Eigen::Ref<const Eigen::Vector<Scalar, Eigen::Dynamic>>& grad_L,
    const Eigen::Ref<const Eigen::Vector<Scalar, Eigen::Dynamic>>& lower_disp,
    const Eigen::Ref<const Eigen::Vector<Scalar, Eigen::Dynamic>>& upper_disp)
{
    if(grad_L.size() == 0)
        return Scalar(0);
    return (-grad_L).cwiseMax(lower_disp).cwiseMin(upper_disp)
        .template lpNorm<Eigen::Infinity>();
}

}

#endif
