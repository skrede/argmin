#ifndef HPP_GUARD_ARGMIN_TESTS_DEFECTS_QP_ALLOC_SEQUENCE_H
#define HPP_GUARD_ARGMIN_TESTS_DEFECTS_QP_ALLOC_SEQUENCE_H

#include "qp_alloc_problems.h"

#include "argmin/detail/diagnostics/alloc_counter.h"

#include <vector>
#include <cstddef>
#include <cstdint>

namespace argmin::defects
{

// witnessed counts the armed steps on which the path under test ran.
struct qp_window
{
    std::int32_t witnessed;
    std::size_t eigen_malloc;
};

// Steps 0-2 pose the problem and warm the iterate unarmed; steps 3-8 are measured, each as one armed tick.
template <typename Step>
std::size_t armed_sequence(Step&& step)
{
    std::size_t mallocs = 0;
    for(std::size_t k = 0; k < 9; ++k)
    {
        detail::bench::reset_alloc_count();
        if(k >= 3)
            detail::bench::arm_alloc_trace();
        step(k);
        detail::bench::disarm_alloc_trace();
        mallocs += k >= 3 ? detail::bench::read_eigen_malloc_count() : 0;
    }
    return mallocs;
}

// A held sequence keeps the set and the bounds of step 2 and varies the gradient only.
inline std::vector<canonical_qp> qp_sequence(const mpc_layout& s, bool held, double odd_q_scale)
{
    std::vector<canonical_qp> seq;
    for(std::int32_t k = 0; k < 9; ++k)
    {
        seq.push_back(mpc_canonical_qp(s, held ? 2 : k));
        seq.back().q = mpc_canonical_qp(s, k).q * (k % 2 != 0 ? odd_q_scale : 1.0);
    }
    return seq;
}

}

#endif
