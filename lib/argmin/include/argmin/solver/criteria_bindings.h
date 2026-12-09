#ifndef HPP_GUARD_ARGMIN_SOLVER_CRITERIA_BINDINGS_H
#define HPP_GUARD_ARGMIN_SOLVER_CRITERIA_BINDINGS_H

#include "argmin/types.h"

#include "argmin/options/convergence_defaults.h"

#include <cstdint>
#include <optional>

namespace argmin
{

// The stall settings the current policy suggests, each empty where it suggests none. A setting the caller made on the
// criterion takes precedence over its hint.
template <scalar S>
struct stall_hints
{
    std::optional<S> threshold;
    std::optional<std::uint16_t> window;
    std::optional<bool> track_best_seen_feasible;
};

// What a criterion is checked under besides the step: the feasibility tolerance an iterate must meet before the
// criterion claims it, and the current policy's stall hints. The solver passes the tolerance in force with every check,
// so a criterion checked without bindings gates at the library floor and sees no hint.
template <scalar S>
struct criteria_bindings
{
    S feasibility_bound{convergence_defaults<S>::feasibility_tolerance};
    stall_hints<S> hints{};
};

}

#endif
