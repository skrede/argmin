# Getting Started

Zero to a first solve in a few minutes: add argmin to a CMake project, solve a
built-in problem, then wire up your own.

## Prerequisites

- A C++20 compiler (GCC 10+, Clang 13+, or MSVC 17.0+).
- CMake 3.28 or newer.
- Eigen 3.4+ -- auto-fetched by argmin when you enable `ARGMIN_CMAKE_FETCH_DEPS`, so you do not need to install it yourself.

argmin is header-only: there is no library to build or link, only headers to include.

## Add argmin to your project

In your `CMakeLists.txt`:

```cmake
include(FetchContent)
FetchContent_Declare(
    argmin
    GIT_REPOSITORY https://github.com/skrede/argmin.git
    GIT_TAG        master
)
FetchContent_MakeAvailable(argmin)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE argmin::argmin)
```

`FetchContent_MakeAvailable(argmin)` brings in argmin; the configure command
below enables `ARGMIN_CMAKE_FETCH_DEPS`, which brings in Eigen as well. Linking
`argmin::argmin` puts argmin's headers and Eigen on your include path.

## Your first solve

Minimize the 2-D Rosenbrock function with L-BFGS-B (`main.cpp`):

```cpp
#include <argmin/argmin.h>
#include <argmin/solver/lbfgsb_policy.h>
#include <argmin/test_functions/rosenbrock.h>

#include <Eigen/Core>
#include <iostream>

int main()
{
    using namespace argmin;

    rosenbrock<> problem{.n = 2};
    Eigen::VectorXd x0{{-1.2, 1.0}};

    solver_options opts;
    opts.set_gradient_threshold(1e-6);
    opts.max_iterations = 200;

    step_budget_solver solver{lbfgsb_policy<>{}, problem, x0, opts};
    auto result = solver.solve(opts);

    std::cout << "x:    " << result.x.transpose()   << '\n'    // -> 1 1
              << "f(x): " << result.objective_value << '\n';   // -> ~0
}
```

Build and run:

```bash
cmake -B build -DARGMIN_CMAKE_FETCH_DEPS=ON
cmake --build build
./build/my_app
```

Every solver follows this shape: pick a **policy** (`lbfgsb_policy`,
`kraft_slsqp_policy`, `lm_policy`, ...), wrap it in a `step_budget_solver`
together with the problem, a starting point, and `solver_options`, then call
`solve()` and read the `result`.

## Bring your own problem

A problem is any type that satisfies the concept the chosen policy requires --
there is no base class to inherit. Every problem declares its dimension as a
`static constexpr int problem_dimension` (use `argmin::dynamic_dimension` for a
runtime size) and exposes the members its problem class needs:

| Concept | Required members (beyond `value(x)` / `dimension()`) |
|---|---|
| `objective` | `value(x)`, `dimension()` |
| `differentiable` | `gradient(x, g)` |
| `bound_constrained` | `lower_bounds()`, `upper_bounds()` |
| `constrained` | `constraints(x, c)`, `constraint_jacobian(x, J)`, `num_equality()`, `num_inequality()` |
| `least_squares` | `residuals(x, r)`, `jacobian(x, J)`, `num_residuals()` |

Constraints are written with the equality rows first, inequality rows second,
inequalities in `g(x) >= 0` form. The box-only families (`lbfgsb`,
`byrd_lbfgsb`, `lm`, `projected_gn`, `projected_gradient_gn`, `bobyqa`, and
CMA-ES: `cmaes_policy` and the variants under `solver/alternative/cmaes/`),
including inside `multistart_policy` or `restarting_policy`, handle box bounds
only: a problem that declares an equality or inequality row is rejected as
`invalid_problem` before it is evaluated, rather than solved with its rows
ignored. A problem with the row members and zero rows is box-only and runs. A
small differentiable problem:

```cpp
struct paraboloid
{
    static constexpr int problem_dimension = 2;

    int dimension() const { return 2; }
    double value(const Eigen::Vector<double, 2>& x) const { return x.squaredNorm(); }
    void gradient(const Eigen::Vector<double, 2>& x, Eigen::Vector<double, 2>& g) const { g = 2.0 * x; }
};
```

The full concept definitions are in
`lib/argmin/include/argmin/formulation/concepts.h`.

## Reading the result

`solve()` returns a `solve_result` with:

- `result.status` -- a `solver_status` enum. `converged` and `ftol_reached`
  are first-order stops: the first-order measure met the gradient or the
  stationarity threshold. `xtol_reached` and `stalled` are small-step stops,
  reported only where the first-order measure is within
  `solver_options::acceptable_stationarity` (1e-3 for double, 1e-2 for float,
  set independently of the gradient threshold), as Ipopt's acceptable level
  is; a small step outside that level, or at an infeasible point, is not a
  claim, and the solve goes on until as many consecutive small-step stops have
  been refused as the stall window in force, where it ends `objective_stalled`;
  COBYLA and BOBYQA, which end on their own final trust radius, are exempt. The
  window is `set_stall_window`'s, else the method's own, else 50, when the
  convergence carries a `stall_tolerance_criterion`, and 50 when it does not.
  `max_iterations`, `line_search_failed`, and `invalid_problem` are the common
  non-success codes. `line_search_failed` comes from the L-BFGS-B policies: a
  line-search step was rejected and so was
  its retry from a reset curvature memory (or the memory was already empty),
  and the iterate was held at the last accepted point. `non_finite_evaluation`
  means the objective, a constraint, the gradient or the Jacobian evaluated
  non-finite at the start point, or later at a point the method cannot recover
  from. `inner_solve_failed` means an inner solve (the main QP, a dual
  subproblem, the trust-region linear program, a restoration phase or an
  augmented Lagrangian inner solve) failed with no recovery left. `converged`,
  `ftol_reached`, `xtol_reached` and `stalled` describe the final iterate and
  are reported only where both its constraint violation and its distance
  outside the bounds are within `constraint_tolerance` (or
  `feasibility_tolerance` when that is unset). The convergence criteria test
  that tolerance themselves, so a criterion checked on its own makes no claim
  at an infeasible point either. A `constraint_tolerance` looser than the
  default does not loosen the first-order tests: the KKT residual a constrained
  policy reports includes the constraint violation, which `converged` and
  `ftol_reached` still compare with the gradient and stationarity thresholds.
  A solver whose own stopping test ends at a point the claim gate rejects
  (outside that tolerance, or a small step outside the acceptable level)
  reports `objective_stalled`, which claims nothing about the point.
- `result.x` -- the solution vector.
- `result.objective_value` -- the objective at `result.x`.
- `result.gradient_norm` -- the gradient-like norm the step that produced
  `result.x` reported; NaN when `result.x` is the start point, where no step
  evaluated one.
- `result.constraint_violation` -- the infinity-norm of the constraint residual
  at `result.x`; bounds are not constraint rows and are not included.
- `result.stationarity_scale` -- the scale the first-order tests were measured
  on: 1 for derivative-free methods and under
  `stationarity_scaling_mode::absolute`.

The first-order tests are measured on the problem's own gradient scale. Under
the default `stationarity_scaling_mode::initial_gradient` of
`solver_options::stationarity_scaling`, the gradient threshold, the
stationarity threshold of the objective tests and `acceptable_stationarity` are
each multiplied by `max(1, ||grad f(x0)||_inf)`, the largest magnitude of the
objective gradient at the start point, capped at
`convergence_defaults<Scalar>::stationarity_scale_cap`. The cap is argmin's own
bound, 1000 in every scalar type: the ratio of Knitro's default `opttol_abs` and
`opttol`, the most Knitro's scaled test loosens at its defaults. It keeps a very
steep start from loosening the tests without limit. The
scale is fixed for a solve, and `reset` and `reset_clear` recompute it at their
new start; least-squares methods take it from `J^T r` at the start. It
multiplies only the first-order part of the KKT residual (stationarity, dual
feasibility and complementarity): primal feasibility stays on the unscaled
`constraint_tolerance`, or `feasibility_tolerance` when that is unset.
Derivative-free methods (COBYLA, BOBYQA, CMA-ES and ISRES) evaluate no gradient
and always use a scale of 1. `result.gradient_norm` and a step's `kkt_residual`
are reported unscaled; `result.stationarity_scale` is the scale in force, so the
test can be repeated from the reported values. The scaled test has the shape of
Knitro's scaled optimality test (Knitro user guide, "Termination criteria"),
which evaluates that gradient at the current iterate; argmin fixes it at the
start point, as Ipopt's default gradient-based NLP scaling computes its factors
at the starting point (Ipopt options reference, `nlp_scaling_method`).
`stationarity_scaling_mode::initial_gradient` is the default;
`stationarity_scaling_mode::absolute` measures the tests against the tolerances
as given. A start far steeper than the problem near its stationary points loosens
the tests there by the same factor; the known limitations in
[Choosing a Solver](choosing-a-solver.md) list a case where that admits a saddle
point. Set `absolute` where the tolerances must hold as given.

For a constrained solve, the driver also exposes
`solver.constraint_violation()` (the infinity-norm of the constraint
residual) and `solver.bound_violation()` (the current iterate's infinity-norm
distance outside the bounds). `result.x` is the best iterate seen, ranked first
on the larger of the two, so a point within the tolerance on both beats any
point outside it.

A problem rejected as `invalid_problem` at construction or on `reset` is never
evaluated: its solve takes no step, so `result.iterations` and
`result.function_evaluations` are 0 and `result.objective_value`,
`result.gradient_norm` and `result.constraint_violation` are NaN, as are
`solver.gradient_norm()`, `solver.constraint_violation()` and
`solver.bound_violation()`. A NaN is never read as a feasible or stationary
point; a 0 would be.

## Choosing an execution mode

The same policy runs in three modes on `step_budget_solver`:

```cpp
solver.solve(opts);        // run to convergence / max_iterations
solver.step_n(budget);     // run at most `budget` iterations
solver.step();             // exactly one iteration
```

A terminal status stays until `reset(x0)` or `reset_clear(x0)`. `step()` never
advances from one: it returns the status with an unevaluated step result (NaN
values, no evaluations). `step_n()` and `solve()` continue only from
`budget_exhausted` or `time_limit_reached`, the statuses meaning the previous
call's own iteration or time budget ran out; from any other terminal status,
`max_iterations` included, they take no step, evaluate nothing and return the
result the call that ended the solve returned. `abort()`
is honored by `step()` as by the loops: the next call ends `aborted` without
running the policy.

On a `stepper`, `finished()` is true for any status other than `running` and
drives the tick loop, `while(!st.finished()) st.step();`. `converged()` is true
only for a status that claims the final iterate: `converged`, `ftol_reached`,
`xtol_reached` or `stalled`.

For a control loop or IK tick that cannot afford a blocking `solve()`, the
`stepper` primitive has no internal loop at all -- the caller's scheduler owns
the budget and calls `step()` once per tick. See
[examples/step_level_control.cpp](../examples/step_level_control.cpp).

## Resetting a solver

`reset_clear(x0)` makes the solver what constructing it at `x0` would make it:
a solve after it returns the same result, field for field. `reset(x0)` does the
same except for the policy's warm set, the state it keeps to start the next
solve informed. Everything else starts fresh on both: the iteration and
evaluation counts, the terminal status, the convergence criteria's history,
the best point and the random stream (a fixed seed retraces the same run, an
unset seed draws a new one). A solve on a caller's `solver_options` object
clears that object's criteria history first, so reusing one options object
carries nothing from one solve into the next.

| Policy | Warm set kept by `reset` |
|--------|--------------------------|
| `lbfgsb_policy`, `byrd_lbfgsb_policy` | L-BFGS curvature pairs |
| `multistart_policy`, `restarting_policy` | the inner policy's warm set |
| `augmented_lagrangian_policy` | multipliers, penalty, previous violation and the inner solver with its own warm set |
| `kraft_slsqp_policy`, `nw_sqp_policy`, `filter_nw_sqp_policy` | quasi-Newton Hessian and merit penalty |
| `filter_slsqp_policy` | quasi-Newton Hessian |
| `tr_sqp_policy`, `filter_trsqp_policy` | quasi-Newton Hessian and multipliers |
| `ccsa_quadratic_policy` | per-variable trust radii |
| `mma_policy`, the GCMMA variants, the CMA-ES and ISRES variants, the least-squares and derivative-free policies | none: `reset` equals `reset_clear` |

The quadratic-program solvers have no reset; a re-solve warm-starts by design.

## Next steps

- [Choosing a Solver](choosing-a-solver.md) -- match a problem class to a policy.
- [examples/](../examples/) -- runnable programs for each problem class.
- [Real-Time Safety Matrix](rt-safety-matrix.md) -- allocation-freedom and determinism per solver.
