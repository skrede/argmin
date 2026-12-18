#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_SOLVE_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_SPARSE_ADMM_SOLVE_H

#include "argmin/qp/detail/canonical_validation.h"

#include "argmin/qp/sparse_admm_qp.h"

#include <cstdint>
#include <optional>

namespace argmin
{

template <scalar Scalar>
inline expected<qp_result<Scalar>, qp_error> sparse_admm_qp_solver<Scalar>::solve(const sparse_type& P, const vector<Scalar>& q, const sparse_type& A, const vector<Scalar>& l,
                                                                                 const vector<Scalar>& u, const sparse_qp_options<Scalar>& opts)
{
    result_type out;
    if(auto err = solve_into(P, q, A, l, u, out, opts))
        return argmin::unexpected<qp_error>{*err};
    return out;
}

template <scalar Scalar>
inline expected<qp_result<Scalar>, qp_error> sparse_admm_qp_solver<Scalar>::resolve(const vector<Scalar>& q, const vector<Scalar>& l, const vector<Scalar>& u,
                                                                                   const sparse_qp_options<Scalar>& opts)
{
    result_type out;
    if(auto err = resolve_into(q, l, u, out, opts))
        return argmin::unexpected<qp_error>{*err};
    return out;
}

template <scalar Scalar>
inline std::optional<qp_error> sparse_admm_qp_solver<Scalar>::solve_into(const sparse_type& P, const vector<Scalar>& q, const sparse_type& A, const vector<Scalar>& l,
                                                                         const vector<Scalar>& u, result_type& out, const sparse_qp_options<Scalar>& opts)
{
    if(auto err = detail::validate_admm_options(opts))
        return err;
    if(auto err = detail::validate_sparse_form(P, q, A, l, u))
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

template <scalar Scalar>
inline std::optional<qp_error> sparse_admm_qp_solver<Scalar>::resolve_into(const vector<Scalar>& q, const vector<Scalar>& l, const vector<Scalar>& u, result_type& out,
                                                                           const sparse_qp_options<Scalar>& opts)
{
    if(auto err = detail::validate_admm_options(opts))
        return err;
    if(!posed_)
        return qp_error::invalid_problem;
    if(auto err = validate_vectors(q, l, u))
        return err;
    q_ = q;
    if(m_ > 0)
    {
        l_ = l;
        u_ = u;
    }
    rescale_vectors();
    seed_iterates(opts);
    if(auto err = run_admm(opts))
        return err;
    finalize(opts, out);
    return std::nullopt;
}

template <scalar Scalar>
inline std::optional<qp_error> sparse_admm_qp_solver<Scalar>::validate_vectors(const vector<Scalar>& q, const vector<Scalar>& l, const vector<Scalar>& u) const
{
    if(static_cast<std::int32_t>(q.size()) != n_ || static_cast<std::int32_t>(l.size()) != m_ || static_cast<std::int32_t>(u.size()) != m_)
        return qp_error::dimension_mismatch;
    if(!q.allFinite())
        return qp_error::non_finite_input;
    return detail::validate_bound_rows(l, u);
}

// Before the first pose there are no sizes to hold a seed to, so its length is judged when the pose consumes it. The
// seed is stored whole, so once posed a primal longer than the problem is refused rather than left unconsumed.
template <scalar Scalar>
inline std::optional<qp_error> sparse_admm_qp_solver<Scalar>::warm_start(const vector<Scalar>& x, const vector<Scalar>& y)
{
    const std::int32_t n = posed_ ? n_ : static_cast<std::int32_t>(x.size());
    const std::int32_t m = posed_ ? m_ : static_cast<std::int32_t>(y.size());
    if(static_cast<std::int32_t>(x.size()) > n)
        return qp_error::dimension_mismatch;
    if(auto err = detail::validate_warm_start(x, y, n, m))
        return err;
    ws_x_ = x;
    ws_y_ = y;
    has_warm_ = true;
    return std::nullopt;
}

template <scalar Scalar>
inline void sparse_admm_qp_solver<Scalar>::reset()
{
    has_warm_ = false;
    x_.setZero();
    y_.setZero();
    z_.setZero();
}

}

#endif
