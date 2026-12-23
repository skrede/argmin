#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_RESULT_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_RESULT_H

#include "argmin/qp/detail/admm_termination.h"

#include "argmin/qp/sparse_admm_qp.h"

#include <Eigen/SparseCore>

#include <cstdint>

namespace argmin
{

// The ADMM iterate's primal residual is Ax - z against the operator-splitting auxiliary z (Stellato et al. 2020,
// Section 3.4), not the feasibility violation: z and Ax generally differ, so this residual is the honest metric the
// polish must beat.
template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::finalize(const sparse_qp_options<Scalar>& o, result_type& out)
{
    compute_unscaled_from_scaled();
    Scalar rpn = Scalar(0);
    Scalar rdn = Scalar(0);
    Scalar ps = Scalar(0);
    Scalar ds = Scalar(0);
    residual_norms(x_unscaled_, y_unscaled_, z_unscaled_, rpn, rdn, ps, ds);
    ntmp_.noalias() = *P_ * x_unscaled_;
    const Scalar iterate_objective = Scalar(0.5) * x_unscaled_.dot(ntmp_) + q_.dot(x_unscaled_);
    bool polished = false;
    if(o.polish && (status_ == qp_solve_status::solved || status_ == qp_solve_status::solved_inaccurate))
        polished = adopt_polish(o, iterate_objective, rpn, rdn, ps, ds);
    write_result(out, polished, rpn, rdn);
    if(o.warm_start)
        store_warm_start();
}

template <scalar Scalar>
inline bool sparse_admm_qp_solver<Scalar>::adopt_polish(const sparse_qp_options<Scalar>& o, Scalar iterate_objective, Scalar& rpn, Scalar& rdn, Scalar& ps, Scalar& ds)
{
    if(!try_polish(o, rpn, rdn, iterate_objective))
        return false;
    x_unscaled_ = px_x_;
    if(m_ > 0)
    {
        y_unscaled_ = px_y_;
        Ax_buf_.noalias() = *A_ * x_unscaled_;
        z_unscaled_ = Ax_buf_.cwiseMax(l_).cwiseMin(u_);
    }
    residual_norms(x_unscaled_, y_unscaled_, z_unscaled_, rpn, rdn, ps, ds);
    return true;
}

// On an infeasibility status x or y is the unscaled successive-iterate delta the termination test certified in this
// call, recomputed from the same two iterates (Stellato et al. 2020, Section 3.4).
template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::write_result(result_type& out, bool polished, Scalar rpn, Scalar rdn)
{
    if(status_ == qp_solve_status::dual_infeasible)
        out.x = D_.cwiseProduct(x_ - x_iter_prev_);
    else
        out.x = x_unscaled_;
    if(m_ == 0)
        out.y.resize(0);
    else if(status_ == qp_solve_status::primal_infeasible)
        out.y = E_.cwiseProduct(y_ - y_iter_prev_) / c_;
    else
        out.y = y_unscaled_;
    if(!polished && status_ != qp_solve_status::primal_infeasible)
        for(std::int32_t i = 0; i < m_; ++i)
            out.y[i] = detail::normal_cone_multiplier(y_unscaled_[i], z_[i], l_scaled_[i], u_scaled_[i]);
    out.status = status_;
    out.iterations = iters_;
    out.polished = polished;
    out.warm_started = seed_consumed_;
    out.primal_residual = m_ > 0 ? rpn : Scalar(0);
    out.dual_residual = rdn;
    ntmp_.noalias() = *P_ * x_unscaled_;
    out.objective_value = Scalar(0.5) * x_unscaled_.dot(ntmp_) + q_.dot(x_unscaled_);
}

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::store_warm_start()
{
    ws_x_ = x_unscaled_;
    if(m_ > 0)
        ws_y_ = y_unscaled_;
    has_warm_ = true;
}

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::seed_iterates(const sparse_qp_options<Scalar>& opts)
{
    seed_consumed_ = opts.warm_start && has_warm_ && static_cast<std::int32_t>(ws_x_.size()) == n_;
    if(seed_consumed_)
    {
        seed_from_warm_start();
        return;
    }
    x_.setZero();
    if(m_ > 0)
    {
        y_.setZero();
        z_.setZero();
    }
}

// A dual seed of the wrong length is replaced by zeros while the primal seed is kept, which leaves exactly the state an
// explicit zero dual seed produces.
template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::seed_from_warm_start()
{
    x_ = ws_x_.cwiseQuotient(D_);
    if(m_ == 0)
        return;
    if(static_cast<std::int32_t>(ws_y_.size()) == m_)
        y_ = c_ * ws_y_.cwiseQuotient(E_);
    else
        y_.setZero();
    mtmp_.noalias() = *A_scaled_ * x_;
    z_ = mtmp_.cwiseMax(l_scaled_).cwiseMin(u_scaled_);
}

}

#endif
