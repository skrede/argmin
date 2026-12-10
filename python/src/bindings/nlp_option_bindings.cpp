#include "bindings/registrations.h"
#include "bindings/detail/format_number.h"
#include "bindings/detail/describe_options.h"

#include "argmin/solver/options.h"
#include "argmin/options/qp_options.h"
#include "argmin/solver/convergence.h"
#include "argmin/line_search/options.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>

#include <string>

namespace nb = nanobind;

namespace argmin::python
{

namespace
{

void bind_line_search_options(nb::module_& m)
{
    nb::class_<line_search_options<>>(m, "LineSearchOptions",
                                   "Read-only view of the line-search parameters a policy is "
                                   "configured with: the two Wolfe constants, the backtracking "
                                   "factor, the maximum step, the evaluation cap and the relative "
                                   "value-noise band.")
        .def(nb::init<>())
        .def_ro("c1", &line_search_options<>::c1)
        .def_ro("c2", &line_search_options<>::c2)
        .def_ro("rho", &line_search_options<>::rho)
        .def_ro("max_alpha", &line_search_options<>::max_alpha)
        .def_ro("max_iterations", &line_search_options<>::max_iterations)
        .def_ro("relative_value_noise", &line_search_options<>::relative_value_noise)
        .def("__repr__", &describe_line_search);
}

void bind_stationarity_scaling(nb::module_& m)
{
    nb::enum_<stationarity_scaling_mode>(m, "StationarityScalingMode",
                                         "Which scale the first-order stopping tests measure the "
                                         "stationarity residual against.")
        .value("initial_gradient", stationarity_scaling_mode::initial_gradient,
               "The tolerance is multiplied by the largest magnitude of the objective gradient at "
               "the starting point, floored at one and capped.")
        .value("absolute", stationarity_scaling_mode::absolute,
               "The tolerance is compared against the residual as it is.");
}

void bind_driver_options(nb::module_& m)
{
    nb::class_<driver_options>(m,
                               "SolverOptions",
                               "Read-only view of the driver configuration shared by every "
                               "bound nonlinear method: the iteration budget, the feasibility "
                               "tolerances, the convergence thresholds and the stationarity scaling. Construct one to "
                               "read the library defaults; pass values as keyword arguments "
                               "to a solver to change them.")
        .def(nb::init<>())
        .def_ro("max_iterations", &driver_options::max_iterations)
        .def_ro("constraint_tolerance", &driver_options::constraint_tolerance)
        .def_ro("feasibility_tolerance", &driver_options::feasibility_tolerance)
        .def_ro("acceptable_stationarity", &driver_options::acceptable_stationarity)
        .def_ro("stationarity_scaling", &driver_options::stationarity_scaling)
        .def_prop_ro("gradient_threshold", [](const driver_options& opts) { return criterion_of<gradient_tolerance_criterion<>>(opts).threshold; })
        .def_prop_ro("objective_threshold", [](const driver_options& opts) { return criterion_of<objective_tolerance_criterion<>>(opts).threshold; })
        .def_prop_ro("stationarity_threshold", [](const driver_options& opts) { return criterion_of<objective_tolerance_criterion<>>(opts).stationarity_threshold; })
        .def_prop_ro("step_threshold", [](const driver_options& opts) { return criterion_of<step_tolerance_criterion<>>(opts).threshold; })
        .def_prop_ro("stall_threshold", [](const driver_options& opts) { return criterion_of<stall_tolerance_criterion<>>(opts).threshold; })
        .def_prop_ro("stall_window", [](const driver_options& opts) { return criterion_of<stall_tolerance_criterion<>>(opts).window; })
        .def_prop_ro("stall_window_in_force", [](const driver_options& opts) { return criterion_of<stall_tolerance_criterion<>>(opts).window_in_force(opts.convergence.policy_hints()); })
        .def("__repr__", &describe_driver_options);
}

void bind_qp_subproblem_options(nb::module_& m)
{
    nb::class_<qp_options<>>(m, "QpOptions",
                          "Read-only view of the quadratic subproblem parameters carried by "
                          "the sequential quadratic programming policy.")
        .def(nb::init<>())
        .def_ro("max_iterations", &qp_options<>::max_iterations)
        .def_ro("tolerance", &qp_options<>::tolerance)
        .def("__repr__",
             [](const qp_options<>& opts)
             {
                 return "QpOptions(max_iterations=" + format_number(opts.max_iterations)
                        + ", tolerance=" + format_number(opts.tolerance) + ")";
             });
}

}

void register_nlp_options(nb::module_& m)
{
    bind_line_search_options(m);
    bind_stationarity_scaling(m);
    bind_driver_options(m);
    bind_qp_subproblem_options(m);
}

}
