#ifndef HPP_GUARD_ARGMIN_DETAIL_LBFGSB_STEP_SCRATCH_H
#define HPP_GUARD_ARGMIN_DETAIL_LBFGSB_STEP_SCRATCH_H

#include "argmin/line_search/result.h"

#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

template <typename Scalar, int N>
struct lbfgsb_attempt
{
    lbfgsb_attempt()
        : value(0)
        , accepted(false)
        , non_finite(false)
        , cached_alpha(-1)
        , evaluations(0)
        , x()
        , g()
        , ls()
    {}

    // A step starts every attempt as a freshly constructed one, the trial point and gradient zero-filled.
    void restart(Eigen::Index n)
    {
        value = Scalar(0);
        accepted = false;
        non_finite = false;
        cached_alpha = Scalar(-1);
        evaluations = 0;
        x.setZero(n);
        g.setZero(n);
        ls = line_search_result<Scalar>{};
    }

    Scalar value;
    bool accepted;
    bool non_finite;
    Scalar cached_alpha;
    std::uint32_t evaluations;
    Eigen::Vector<Scalar, N> x;
    Eigen::Vector<Scalar, N> g;
    line_search_result<Scalar> ls;
};

template <typename Scalar, int N>
struct lbfgsb_step_scratch
{
    lbfgsb_attempt<Scalar, N> attempt;
    Eigen::Vector<Scalar, N> d;
    Eigen::Vector<Scalar, N> q;
    Eigen::Vector<Scalar, N> r;
    Eigen::Vector<Scalar, N> sk;
    Eigen::Vector<Scalar, N> yk;
    Eigen::Vector<Scalar, N> x_eval;
    Eigen::Vector<Scalar, N> kkt_step;
    Eigen::Vector<Scalar, N> g_refresh;

    void resize(Eigen::Index n)
    {
        attempt.restart(n);
        d.resize(n);
        q.resize(n);
        r.resize(n);
        sk.resize(n);
        yk.resize(n);
        x_eval.resize(n);
        kkt_step.resize(n);
        g_refresh.resize(n);
    }
};

}

#endif
