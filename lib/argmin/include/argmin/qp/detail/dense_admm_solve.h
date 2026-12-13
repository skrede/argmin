#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_SOLVE_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_DENSE_ADMM_SOLVE_H

#include "argmin/qp/detail/canonical_validation.h"

#include "argmin/qp/dense_admm_qp.h"

#include <Eigen/Core>

#include <cstdint>
#include <optional>

namespace argmin
{

template <scalar Scalar, int N>
inline expected<qp_result<Scalar, N>, qp_error> dense_admm_qp_solver<Scalar, N>::solve(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q,
                                                                                      const matrix<Scalar, dynamic_dimension, N>& A, const vector<Scalar>& l,
                                                                                      const vector<Scalar>& u, const dense_qp_options<Scalar>& opts)
{
    result_type out;
    if(auto err = solve_into(P, q, A, l, u, out, opts))
        return argmin::unexpected<qp_error>{*err};
    return out;
}

template <scalar Scalar, int N>
inline expected<qp_result<Scalar, N>, qp_error> dense_admm_qp_solver<Scalar, N>::resolve(const vector<Scalar, N>& q, const vector<Scalar>& l, const vector<Scalar>& u,
                                                                                        const dense_qp_options<Scalar>& opts)
{
    result_type out;
    if(auto err = resolve_into(q, l, u, out, opts))
        return argmin::unexpected<qp_error>{*err};
    return out;
}

template <scalar Scalar, int N>
inline std::optional<qp_error> dense_admm_qp_solver<Scalar, N>::solve_into(const matrix<Scalar, N, N>& P, const vector<Scalar, N>& q, const matrix<Scalar, dynamic_dimension, N>& A,
                                                                           const vector<Scalar>& l, const vector<Scalar>& u, result_type& out,
                                                                           const dense_qp_options<Scalar>& opts)
{
    if(auto err = detail::validate_admm_options(opts))
        return err;
    if(auto err = detail::validate_dense_form(P, q, A, l, u, n_cap_, m_cap_))
        return err;
    if(auto err = detail::validate_bound_rows(l, u))
        return err;
    if(auto err = pose(P, q, A, l, u, opts))
        return err;
    if(auto err = run_admm(opts))
        return err;
    finalize(opts, out);
    return std::nullopt;
}

template <scalar Scalar, int N>
inline std::optional<qp_error> dense_admm_qp_solver<Scalar, N>::resolve_into(const vector<Scalar, N>& q, const vector<Scalar>& l, const vector<Scalar>& u, result_type& out,
                                                                             const dense_qp_options<Scalar>& opts)
{
    if(auto err = detail::validate_admm_options(opts))
        return err;
    if(!posed_)
        return qp_error::invalid_problem;
    if(q.size() != n_ || static_cast<std::int32_t>(l.size()) != m_ || static_cast<std::int32_t>(u.size()) != m_)
        return qp_error::dimension_mismatch;
    if(!q.allFinite())
        return qp_error::non_finite_input;
    if(auto err = detail::validate_bound_rows(l, u))
        return err;
    q_.head(n_) = q;
    if(m_ > 0)
    {
        l_.head(m_) = l;
        u_.head(m_) = u;
    }
    rescale_vectors();
    seed_iterates(opts);
    if(auto err = run_admm(opts))
        return err;
    finalize(opts, out);
    return std::nullopt;
}

template <scalar Scalar, int N>
inline std::optional<qp_error> dense_admm_qp_solver<Scalar, N>::warm_start(const vector<Scalar, N>& x, const vector<Scalar>& y)
{
    if(x.size() < n_cap_ || static_cast<std::int32_t>(y.size()) > m_cap_)
        return qp_error::dimension_mismatch;
    if(!x.head(n_cap_).allFinite() || (y.size() > 0 && !y.allFinite()))
        return qp_error::non_finite_input;
    ws_x_.head(n_cap_) = x.head(n_cap_);
    if(y.size() > 0)
        ws_y_.head(static_cast<std::int32_t>(y.size())) = y;
    ws_y_len_ = static_cast<std::int32_t>(y.size());
    has_warm_ = true;
    return std::nullopt;
}

template <scalar Scalar, int N>
inline void dense_admm_qp_solver<Scalar, N>::reset()
{
    has_warm_ = false;
    x_.setZero();
    y_.setZero();
    z_.setZero();
}

}

#endif
