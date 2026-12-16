#ifndef HPP_GUARD_ARGMIN_DETAIL_SQP_STEP_SCRATCH_H
#define HPP_GUARD_ARGMIN_DETAIL_SQP_STEP_SCRATCH_H

#include "argmin/detail/dynamic_scratch.h"

#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

// The per-step locals of the active-set line-search SQP policies. The QP results are sized for the solves the step
// makes, so every write keeps their length and the multipliers read the same as from a fresh result.
template <typename Scalar, int N, typename QpResult>
struct line_search_sqp_scratch
{
    QpResult qp;
    QpResult qp_soc;
    Eigen::Vector<Scalar, N> p0;
    Eigen::Vector<Scalar, N> x_soc;
    Eigen::Vector<Scalar, N> p0_soc;
    Eigen::Vector<Scalar, N> grad_L;
    Eigen::Vector<Scalar, N> x_full;

    void resize(std::int32_t n, std::int32_t m_total)
    {
        qp.x.resize(n);
        qp.lambda.resize(m_total);
        qp_soc.x.resize(n);
        qp_soc.lambda.resize(m_total);
        p0.resize(n);
        x_soc.resize(n);
        p0_soc.resize(n);
        grad_L.resize(n);
        x_full.resize(n);
    }
};

template <typename Scalar, int N>
struct slsqp_step_scratch
{
    Eigen::Vector<Scalar, N> grad_L;
    Eigen::Vector<Scalar, N> x_full;

    void resize(std::int32_t n)
    {
        grad_L.resize(n);
        x_full.resize(n);
    }
};

}

#endif
