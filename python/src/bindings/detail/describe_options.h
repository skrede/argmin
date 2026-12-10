#ifndef HPP_GUARD_ARGMIN_PYTHON_BINDINGS_DETAIL_DESCRIBE_OPTIONS_H
#define HPP_GUARD_ARGMIN_PYTHON_BINDINGS_DETAIL_DESCRIBE_OPTIONS_H

#include "bindings/detail/format_number.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/line_search/options.h"

#include <tuple>
#include <string>
#include <optional>

namespace argmin::python
{

using driver_options = solver_options<>;

template <typename Criterion>
const Criterion& criterion_of(const driver_options& opts)
{
    return std::get<Criterion>(opts.convergence.criteria);
}

template <typename T>
std::string describe_optional(const std::optional<T>& value)
{
    return value ? format_number(*value) : std::string("None");
}

inline std::string describe_scaling(stationarity_scaling_mode mode)
{
    return mode == stationarity_scaling_mode::initial_gradient ? "initial_gradient" : "absolute";
}

inline std::string describe_line_search(const line_search_options<>& opts)
{
    return "LineSearchOptions(c1=" + format_number(opts.c1) + ", c2=" + format_number(opts.c2)
           + ", rho=" + format_number(opts.rho) + ", max_alpha=" + format_number(opts.max_alpha)
           + ", max_iterations=" + format_number(opts.max_iterations)
           + ", relative_value_noise=" + format_number(opts.relative_value_noise) + ")";
}

inline std::string describe_driver_options(const driver_options& opts)
{
    const auto& tolerance = opts.constraint_tolerance;
    return "SolverOptions(max_iterations=" + format_number(opts.max_iterations)
           + ", constraint_tolerance="
           + (tolerance ? format_number(*tolerance) : std::string("None"))
           + ", feasibility_tolerance=" + format_number(opts.feasibility_tolerance)
           + ", acceptable_stationarity=" + format_number(opts.acceptable_stationarity)
           + ", stationarity_scaling=" + describe_scaling(opts.stationarity_scaling)
           + ", gradient_threshold="
           + format_number(criterion_of<gradient_tolerance_criterion<>>(opts).threshold)
           + ", objective_threshold="
           + format_number(criterion_of<objective_tolerance_criterion<>>(opts).threshold)
           + ", stationarity_threshold="
           + format_number(criterion_of<objective_tolerance_criterion<>>(opts).stationarity_threshold)
           + ", step_threshold="
           + format_number(criterion_of<step_tolerance_criterion<>>(opts).threshold)
           + ", stall_threshold=" + describe_optional(criterion_of<stall_tolerance_criterion<>>(opts).threshold)
           + ", stall_window=" + describe_optional(criterion_of<stall_tolerance_criterion<>>(opts).window) + ")";
}

}

#endif
