#ifndef HPP_GUARD_ARGMIN_QP_DETAIL_POLISH_PASSES_H
#define HPP_GUARD_ARGMIN_QP_DETAIL_POLISH_PASSES_H

#include "argmin/types.h"

#include <limits>
#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

enum class polish_pass : std::uint8_t
{
    failed,
    settled,
    corrected
};

// A correction that has not settled after max_corrections corrections may be cycling on a degenerate set, so it
// is rejected rather than accepted; at most max_corrections + 1 reduced systems are solved.
template <typename Pass>
bool run_polish_passes(Pass&& pass, std::int32_t max_corrections)
{
    for(std::int32_t corrections = 0;; ++corrections)
    {
        const polish_pass outcome = pass();
        if(outcome != polish_pass::corrected)
            return outcome == polish_pass::settled;
        if(corrections >= max_corrections)
            return false;
    }
}

// Iterative refinement against the unregularized reduced KKT, with the delta-regularized factor as the
// preconditioner (Stellato et al. 2020, Section 5.3). Past fixed_passes a pass runs only while the residual is
// above floor and still falling: beyond round-off a further pass only reshuffles the bits of a converged solve.
template <scalar Scalar, typename Residual, typename Apply>
std::int32_t refine_polish(Residual&& residual, Apply&& apply, std::int32_t fixed_passes, std::int32_t max_passes, Scalar floor)
{
    if(fixed_passes <= 0)
        return 0;
    const std::int32_t total = std::max(fixed_passes, max_passes);
    Scalar previous = std::numeric_limits<Scalar>::infinity();
    std::int32_t pass = 0;
    for(; pass < total; ++pass)
    {
        const Scalar norm = residual();
        if(pass >= fixed_passes && !(norm > floor && norm < previous))
            break;
        previous = norm;
        apply();
    }
    return pass;
}

}

#endif
