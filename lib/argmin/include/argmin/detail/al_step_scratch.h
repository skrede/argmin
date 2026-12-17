#ifndef HPP_GUARD_ARGMIN_DETAIL_AL_STEP_SCRATCH_H
#define HPP_GUARD_ARGMIN_DETAIL_AL_STEP_SCRATCH_H

#include <Eigen/Core>

namespace argmin::detail
{

template <typename Scalar, int N>
struct al_step_scratch
{
    Eigen::Vector<Scalar, N> x_old;
    Eigen::Vector<Scalar, N> grad_f;
    Eigen::Vector<Scalar, N> grad_L;
    Eigen::Vector<Scalar, N> aug_grad;

    void resize(Eigen::Index n)
    {
        x_old.resize(n);
        grad_f.resize(n);
        grad_L.resize(n);
        aug_grad.resize(n);
    }
};

}

#endif
