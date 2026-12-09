#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_POLISH_ACTIVE_SET_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_POLISH_ACTIVE_SET_H

// The active set of the reduced-KKT polish. It is first read from the ADMM multipliers, then corrected by the
// primal-dual active-set strategy: after each reduced solve a row whose multiplier has the wrong sign leaves the
// set and an inactive row the solution violates joins it, until the set is a fixed point.
//
// Reference: M. Hintermueller, K. Ito, K. Kunisch, "The primal-dual active set strategy as a semismooth Newton
//            method", SIAM J. Optim. 13(3):865-888, 2002.

#include "argmin/qp/qp_types.h"

#include "argmin/types.h"

#include <Eigen/Core>

#include <cmath>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

template <scalar Scalar>
class polish_active_set
{
public:
    using values = Eigen::Ref<const vector<Scalar>>;
    using target = Eigen::Ref<vector<Scalar>>;

    explicit polish_active_set(std::int32_t capacity)
        : m_side(static_cast<std::size_t>(capacity), 0)
    {
        m_lower.reserve(static_cast<std::size_t>(capacity));
        m_upper.reserve(static_cast<std::size_t>(capacity));
    }

    void resize(std::int32_t m)
    {
        m_side.assign(static_cast<std::size_t>(m), 0);
        m_lower.clear();
        m_upper.clear();
        m_lower.reserve(static_cast<std::size_t>(m));
        m_upper.reserve(static_cast<std::size_t>(m));
    }

    void select(values y, std::int32_t m, Scalar tol)
    {
        for(std::int32_t i = 0; i < m; ++i)
            m_side[static_cast<std::size_t>(i)] = y[i] < -tol ? std::int8_t{-1} : std::int8_t{y[i] > tol};
        rebuild(m);
    }

    // Every row moves from its membership before the call, so the order of the rows cannot matter. A NaN
    // compares false and moves nothing, so the caller must fail a non-finite solve before correcting.
    bool correct(values y, values ax, values l, values u, std::int32_t m, Scalar sign_tol, Scalar violation_tol, Scalar eq_tol)
    {
        bool changed = false;
        for(std::int32_t i = 0; i < m; ++i)
        {
            std::int8_t& side = m_side[static_cast<std::size_t>(i)];
            const std::int8_t next = side == 0 ? joined(ax[i], l[i], u[i], violation_tol) : kept(side, y[i], l[i], u[i], sign_tol, eq_tol);
            changed = changed || next != side;
            side = next;
        }
        if(changed)
            rebuild(m);
        return changed;
    }

    void fill_bounds(target rhs_tail, values l, values u) const
    {
        const std::size_t nl = m_lower.size();
        for(std::size_t k = 0; k < nl; ++k)
            rhs_tail[static_cast<Eigen::Index>(k)] = l[m_lower[k]];
        for(std::size_t k = 0; k < m_upper.size(); ++k)
            rhs_tail[static_cast<Eigen::Index>(nl + k)] = u[m_upper[k]];
    }

    void scatter(values sol_tail, target y, std::int32_t m) const
    {
        const std::size_t nl = m_lower.size();
        y.head(m).setZero();
        for(std::size_t k = 0; k < nl; ++k)
            y[m_lower[k]] = sol_tail[static_cast<Eigen::Index>(k)];
        for(std::size_t k = 0; k < m_upper.size(); ++k)
            y[m_upper[k]] = sol_tail[static_cast<Eigen::Index>(nl + k)];
    }

    const std::vector<std::int32_t>& lower() const { return m_lower; }
    const std::vector<std::int32_t>& upper() const { return m_upper; }
    std::int32_t size() const { return static_cast<std::int32_t>(m_lower.size() + m_upper.size()); }

private:
    std::vector<std::int8_t> m_side;
    std::vector<std::int32_t> m_lower;
    std::vector<std::int32_t> m_upper;

    static std::int8_t kept(std::int8_t side, Scalar y, Scalar l, Scalar u, Scalar sign_tol, Scalar eq_tol)
    {
        const bool wrong_sign = side < 0 ? y > sign_tol : y < -sign_tol;
        return wrong_sign && !is_equality_bound(l, u, eq_tol) ? std::int8_t{0} : side;
    }

    static std::int8_t joined(Scalar ax, Scalar l, Scalar u, Scalar violation_tol)
    {
        const Scalar slack = violation_tol * std::max(Scalar(1), std::abs(ax));
        if(ax < l - slack)
            return std::int8_t{-1};
        return std::int8_t{ax > u + slack};
    }

    void rebuild(std::int32_t m)
    {
        m_lower.clear();
        m_upper.clear();
        for(std::int32_t i = 0; i < m; ++i)
        {
            const std::int8_t side = m_side[static_cast<std::size_t>(i)];
            if(side < 0)
                m_lower.push_back(i);
            else if(side > 0)
                m_upper.push_back(i);
        }
    }
};

}

#endif
