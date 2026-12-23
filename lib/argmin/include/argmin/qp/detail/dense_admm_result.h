#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_RESULT_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_RESULT_H

#include "argmin/qp/detail/admm_termination.h"

#include "argmin/qp/dense_admm_qp.h"

#include <Eigen/Core>

#include <cstdint>

namespace argmin
{

// The ADMM iterate's primal residual is Ax - z against the operator-splitting auxiliary z (Stellato et al. 2020,
// Section 3.4), not the feasibility violation: z and Ax generally differ, so this residual is the honest metric the
// polish must beat. residual_norms leaves P*x in Px_buf_.
template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::finalize(const dense_qp_options<Scalar>& o, result_type& out)
{
    compute_unscaled_from_scaled();
    Scalar rpn = Scalar(0);
    Scalar rdn = Scalar(0);
    Scalar ps = Scalar(0);
    Scalar ds = Scalar(0);
    residual_norms(x_unscaled_, y_unscaled_, z_unscaled_, rpn, rdn, ps, ds);
    const Scalar iterate_objective = Scalar(0.5) * x_unscaled_.head(n_).dot(Px_buf_.head(n_))
                                     + q_.head(n_).dot(x_unscaled_.head(n_));
    bool polished = false;
    if(o.polish
       && (status_ == qp_solve_status::solved || status_ == qp_solve_status::solved_inaccurate))
        polished = adopt_polish(o, iterate_objective, rpn, rdn, ps, ds);
    write_result(out, polished, rpn, rdn);
    if(o.warm_start)
        store_warm_start();
}

// Ax_buf_ holds the A*x product so the box-projection chain does not allocate; the residual_norms call that follows
// overwrites it.
template <scalar Scalar, int N>
inline bool dense_admm_qp_solver<Scalar, N>::adopt_polish(const dense_qp_options<Scalar>& o, Scalar iterate_objective, Scalar& rpn, Scalar& rdn, Scalar& ps, Scalar& ds)
{
    if(!try_polish(o, rpn, rdn, iterate_objective))
        return false;
    x_unscaled_.head(n_) = px_x_.head(n_);
    if(m_ > 0)
    {
        y_unscaled_.head(m_) = px_y_.head(m_);
        Ax_buf_.head(m_).noalias() = A_.topRows(m_) * x_unscaled_.head(n_);
        z_unscaled_.head(m_) = Ax_buf_.head(m_)
                                   .cwiseMax(l_.head(m_))
                                   .cwiseMin(u_.head(m_));
    }
    residual_norms(x_unscaled_, y_unscaled_, z_unscaled_, rpn, rdn, ps, ds);
    return true;
}

// On an infeasibility status x or y is the unscaled successive-iterate delta the termination test certified in this
// call, recomputed from the same two iterates (Stellato et al. 2020, Section 3.4).
template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::write_result(result_type& out, bool polished, Scalar rpn, Scalar rdn)
{
    if(status_ == qp_solve_status::dual_infeasible)
        out.x = D_.head(n_).cwiseProduct(x_.head(n_) - x_iter_prev_.head(n_));
    else
        out.x = x_unscaled_.head(n_);
    if(m_ == 0)
        out.y.resize(0);
    else if(status_ == qp_solve_status::primal_infeasible)
        out.y = E_.head(m_).cwiseProduct(y_.head(m_) - y_iter_prev_.head(m_)) / c_;
    else
        out.y = y_unscaled_.head(m_);
    if(!polished && status_ != qp_solve_status::primal_infeasible)
        for(std::int32_t i = 0; i < m_; ++i)
            out.y[i] = detail::normal_cone_multiplier(y_unscaled_[i], z_[i], l_scaled_[i], u_scaled_[i]);
    out.status = status_;
    out.iterations = iters_;
    out.polished = polished;
    out.warm_started = seed_consumed_;
    out.primal_residual = m_ > 0 ? rpn : Scalar(0);
    out.dual_residual = rdn;
    ntmp_.head(n_).noalias() = P_ * x_unscaled_.head(n_);
    out.objective_value = Scalar(0.5) * x_unscaled_.head(n_).dot(ntmp_.head(n_))
                          + q_.head(n_).dot(x_unscaled_.head(n_));
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::store_warm_start()
{
    ws_x_.head(n_) = x_unscaled_.head(n_);
    if(m_ > 0)
        ws_y_.head(m_) = y_unscaled_.head(m_);
    ws_y_len_ = m_;
    has_warm_ = true;
}

// A stored seed is consumed only when its length matches the posed problem, not the capacity; a dual seed that does
// not match is replaced by zeros.
template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::seed_iterates(const dense_qp_options<Scalar>& opts)
{
    seed_consumed_ = opts.warm_start && has_warm_ && static_cast<std::int32_t>(ws_x_.size()) == n_;
    if(seed_consumed_)
    {
        seed_from_warm_start();
        return;
    }
    x_.head(n_).setZero();
    if(m_ > 0)
    {
        y_.head(m_).setZero();
        z_.head(m_).setZero();
    }
}

// The A*x product is evaluated into a scratch member first: a matrix-vector product nested inside a coefficient-wise
// cwiseMax/cwiseMin chain forces Eigen to heap-allocate the intermediate, which would break the resolve() allocation
// contract at fixed N.
template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::seed_from_warm_start()
{
    x_.head(n_) = ws_x_.head(n_).cwiseQuotient(D_.head(n_));
    if(m_ == 0)
        return;
    if(ws_y_len_ == m_)
        y_.head(m_) = c_ * ws_y_.head(m_).cwiseQuotient(E_.head(m_));
    else
        y_.head(m_).setZero();
    mtmp_.head(m_).noalias() = A_scaled_.topRows(m_) * x_.head(n_);
    z_.head(m_) = mtmp_.head(m_)
                      .cwiseMax(l_scaled_.head(m_))
                      .cwiseMin(u_scaled_.head(m_));
}

}

#endif
