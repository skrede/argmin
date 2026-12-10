#include "bindings/registrations.h"
#include "bindings/detail/validate.h"
#include "bindings/detail/keyword_options.h"
#include "bindings/detail/native_dispatch.h"
#include "bindings/detail/native_problems.h"

#include "argmin/types.h"
#include "argmin/solver/options.h"
#include "argmin/solver/cobyla_policy.h"
#include "argmin/solver/tr_sqp_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/filter_slsqp_policy.h"

#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string_view.h>

#include <optional>
#include <string_view>

namespace nb = nanobind;

namespace argmin::python
{

namespace
{

result_type solve_constrained_native(const constrained_test_problem& problem,
                                     std::string_view method,
                                     const std::optional<vector<double>>& start,
                                     const solver_options<>& opts)
{
    const vector<double> x0 = start ? *start : problem.initial_point();
    check_vector_length(x0, problem.dimension(), "x0");
    check_all_finite(x0, "x0");

    if(method == "kraft_slsqp")
        return run_native<kraft_slsqp_policy<>>(problem, x0, opts);
    if(method == "filter_slsqp")
        return run_native<filter_slsqp_policy<>>(problem, x0, opts);
    if(method == "tr_sqp")
        return run_native<tr_sqp_policy<>>(problem, x0, opts);
    if(method == "cobyla")
        return run_native<cobyla_policy<>>(problem, x0, opts);
    reject_top_level_method(method, "'kraft_slsqp', 'filter_slsqp', 'tr_sqp', 'cobyla'");
}

void bind_constrained_problem(nb::module_& m)
{
    nb::class_<constrained_test_problem>(
        m, "ConstrainedTestProblem",
        "A two-variable equality-constrained problem compiled into the extension, with the "
        "same callback-free solve_native() entry point as the Rosenbrock valley.")
        .def(nb::init<>(),
             "Hock and Schittkowski problem six: minimize (1 - x0)^2 subject to the equality "
             "10 (x1 - x0^2) = 0, with the solution at the all-ones point and an optimal value "
             "of zero.")
        .def("dimension", &constrained_test_problem::dimension)
        .def("num_equality", &constrained_test_problem::num_equality)
        .def("num_inequality", &constrained_test_problem::num_inequality)
        .def("optimal_value", &constrained_test_problem::optimal_value)
        .def("initial_point", &constrained_test_problem::initial_point)
        .def(
            "value",
            [](const constrained_test_problem& problem, const vector<double>& x)
            {
                check_vector_length(x, problem.dimension(), "x");
                return problem.value(x);
            },
            nb::arg("x"))
        .def(
            "gradient",
            [](const constrained_test_problem& problem, const vector<double>& x)
            {
                check_vector_length(x, problem.dimension(), "x");
                vector<double> g;
                problem.gradient(x, g);
                return g;
            },
            nb::arg("x"))
        .def(
            "constraints",
            [](const constrained_test_problem& problem, const vector<double>& x)
            {
                check_vector_length(x, problem.dimension(), "x");
                vector<double> c;
                problem.constraints(x, c);
                return c;
            },
            nb::arg("x"))
        .def(
            "constraint_jacobian",
            [](const constrained_test_problem& problem, const vector<double>& x)
            {
                check_vector_length(x, problem.dimension(), "x");
                matrix<double> J;
                problem.constraint_jacobian(x, J);
                return J;
            },
            nb::arg("x"))
        .def(
            "solve_native",
            [](const constrained_test_problem& problem, std::string_view method,
               const std::optional<vector<double>>& x0, std::optional<int> max_iterations,
               std::optional<double> feasibility_tolerance,
               std::optional<double> constraint_tolerance,
               std::optional<double> gradient_threshold,
               std::optional<double> objective_threshold, std::optional<double> step_threshold,
               std::optional<double> stall_threshold, std::optional<int> stall_window,
               std::optional<double> acceptable_stationarity,
               std::optional<stationarity_scaling_mode> stationarity_scaling)
            {
                const solver_options<> opts =
                    configure({max_iterations, feasibility_tolerance, constraint_tolerance,
                               gradient_threshold, objective_threshold, step_threshold,
                               stall_threshold, stall_window, acceptable_stationarity, stationarity_scaling});
                return solve_constrained_native(problem, method, x0, opts);
            },
            nb::arg("method"), nb::arg("x0") = nb::none(),
            nb::arg("max_iterations") = nb::none(),
            nb::arg("feasibility_tolerance") = nb::none(),
            nb::arg("constraint_tolerance") = nb::none(),
            nb::arg("gradient_threshold") = nb::none(),
            nb::arg("objective_threshold") = nb::none(),
            nb::arg("step_threshold") = nb::none(), nb::arg("stall_threshold") = nb::none(),
            nb::arg("stall_window") = nb::none(),
            nb::arg("acceptable_stationarity") = nb::none(),
            nb::arg("stationarity_scaling") = nb::none())
        .def("__repr__",
             [](const constrained_test_problem&) { return "ConstrainedTestProblem()"; });
}

}

void register_constrained_test_problem(nb::module_& m)
{
    bind_constrained_problem(m);
}

}
