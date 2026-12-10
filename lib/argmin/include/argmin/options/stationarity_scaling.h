#ifndef HPP_GUARD_ARGMIN_OPTIONS_STATIONARITY_SCALING_H
#define HPP_GUARD_ARGMIN_OPTIONS_STATIONARITY_SCALING_H

#include <cstdint>

namespace argmin
{

// initial_gradient measures the first-order tests against tol * max(1, ||grad f(x0)||_inf), capped at
// convergence_defaults::stationarity_scale_cap; absolute measures them against tol.
enum class stationarity_scaling_mode : std::uint8_t
{
    initial_gradient,
    absolute
};

}

#endif
