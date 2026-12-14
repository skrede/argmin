"""The five curated nonlinear methods: each solves, terminates, and refuses
arguments it cannot use."""

import gc
import weakref

import numpy as np
import pytest

import argmin
import argmin.experimental as experimental

from nlp_factories import (
    BOUNDED,
    CONSTRAINED,
    FACTORIES,
    FEASIBLE_START,
    X0,
    make_bobyqa,
    make_cmaes,
    make_lbfgsb,
    rosenbrock,
    rosenbrock_gradient,
    unit_disk,
)

TERMINAL_STATUSES = frozenset(
    status
    for status in argmin.SolverStatus.__members__.values()
    if status != argmin.SolverStatus.running
)


ALL_METHODS = pytest.mark.parametrize("method", sorted(FACTORIES))


@ALL_METHODS
def test_the_method_constructs_and_reports_its_dimension(method):
    solver = FACTORIES[method]()
    assert solver.n == 2
    assert repr(solver).endswith("(n=2)")


@ALL_METHODS
def test_the_method_solves_and_reports_a_terminal_status(method):
    solver = FACTORIES[method]()
    result = solver.solve()
    assert result.status in TERMINAL_STATUSES
    assert solver.status() in TERMINAL_STATUSES
    assert result.x.shape == (2,)


@ALL_METHODS
def test_the_method_materially_reduces_the_objective(method):
    solver = FACTORIES[method]()
    start = rosenbrock(solver.x)
    result = solver.solve()
    assert result.objective_value < 0.5 * start


@pytest.mark.parametrize("method", CONSTRAINED)
def test_a_constrained_result_is_feasible_to_the_driver_tolerance(method):
    solver = FACTORIES[method]()
    result = solver.solve()
    tolerance = solver.options().feasibility_tolerance
    assert result.constraint_violation <= tolerance
    assert unit_disk(result.x)[0] >= -tolerance


@ALL_METHODS
def test_the_options_snapshot_reads_back_the_effective_configuration(method):
    solver = FACTORIES[method]()
    driver = solver.options()
    assert driver.max_iterations > 0
    assert driver.gradient_threshold > 0.0
    assert repr(solver.policy_options()).endswith(")")


@ALL_METHODS
def test_an_unspecified_keyword_keeps_the_library_default(method):
    specified = FACTORIES[method](gradient_threshold=1e-3)
    unspecified = FACTORIES[method]()
    assert specified.options().gradient_threshold == 1e-3
    assert (
        unspecified.options().gradient_threshold
        == argmin.SolverOptions().gradient_threshold
    )


@ALL_METHODS
def test_the_acceptable_stationarity_keyword_is_the_level_in_force(method):
    assert FACTORIES[method](acceptable_stationarity=0.5).options().acceptable_stationarity == 0.5
    assert (
        FACTORIES[method]().options().acceptable_stationarity
        == argmin.SolverOptions().acceptable_stationarity
    )


# A step threshold every step passes makes the second step a small-step stop far from the minimizer; the keyword's
# level decides whether that stop is a stalled claim or the solve goes on.
def test_the_acceptable_stationarity_keyword_decides_a_small_step_claim():
    claimed = make_lbfgsb(step_threshold=1e6, acceptable_stationarity=1e6).solve()
    assert claimed.status == argmin.SolverStatus.stalled
    assert claimed.iterations == 2
    assert make_lbfgsb(step_threshold=1e6).solve().iterations > 2


def start_scale(gradient):
    return max(1.0, min(1000.0, float(np.max(np.abs(gradient)))))


DERIVATIVE_FREE = ("bobyqa", "cobyla", "cmaes")


def default_scale(method):
    if method in DERIVATIVE_FREE:
        return 1.0
    return start_scale(rosenbrock_gradient(X0 if method == "lbfgsb" else FEASIBLE_START))


@ALL_METHODS
def test_a_default_solve_reports_the_stationarity_scale_in_force(method):
    assert FACTORIES[method]().solve().stationarity_scale == default_scale(method)
    assert argmin.SolveResult(stationarity_scale=3.0).stationarity_scale == 3.0


SCALING_MODES = pytest.mark.parametrize(
    "mode", sorted(argmin.StationarityScalingMode.__members__.values(), key=lambda mode: mode.name)
)
INITIAL_GRADIENT = argmin.StationarityScalingMode.initial_gradient
ABSOLUTE = argmin.StationarityScalingMode.absolute


def test_the_default_solve_reports_the_start_gradient_scale():
    scaled = make_lbfgsb(stationarity_scaling=INITIAL_GRADIENT).solve()
    assert scaled.stationarity_scale == start_scale(rosenbrock_gradient(X0))
    assert scaled.stationarity_scale > 1.0
    unset = make_lbfgsb()
    assert unset.solve().stationarity_scale == scaled.stationarity_scale
    assert unset.options().stationarity_scaling == INITIAL_GRADIENT
    assert make_lbfgsb(stationarity_scaling=ABSOLUTE).solve().stationarity_scale == 1.0


def test_the_stationarity_scaling_keyword_refuses_a_value_outside_the_enumeration():
    with pytest.raises(TypeError):
        make_lbfgsb(stationarity_scaling="initial_gradient")


@ALL_METHODS
@SCALING_MODES
def test_the_stationarity_scaling_keyword_is_the_mode_in_force(method, mode):
    assert FACTORIES[method](stationarity_scaling=mode).options().stationarity_scaling == mode
    assert (
        FACTORIES[method]().options().stationarity_scaling
        == argmin.SolverOptions().stationarity_scaling
    )


def test_a_derivative_free_solve_is_judged_on_scale_one():
    assert make_bobyqa(stationarity_scaling=INITIAL_GRADIENT).solve().stationarity_scale == 1.0


def native_rosenbrock_scale():
    problem = argmin.Rosenbrock(2)
    return start_scale(problem.gradient(problem.initial_point()))


def native_constrained_scale():
    x0 = argmin.ConstrainedTestProblem().initial_point()
    return start_scale([2.0 * (x0[0] - 1.0), 0.0])


NATIVE = {
    "rosenbrock": (
        lambda **kw: argmin.Rosenbrock(2).solve_native("lbfgsb", **kw),
        native_rosenbrock_scale,
    ),
    "constrained": (
        lambda **kw: argmin.ConstrainedTestProblem().solve_native("kraft_slsqp", **kw),
        native_constrained_scale,
    ),
    "experimental": (
        lambda **kw: experimental.solve_native(argmin.Rosenbrock(2), "bobyqa", **kw),
        lambda: 1.0,
    ),
}


@pytest.mark.parametrize("entry", sorted(NATIVE))
def test_the_native_entry_points_take_the_stationarity_scaling_keyword(entry):
    solve, expected = NATIVE[entry]
    assert solve(stationarity_scaling=INITIAL_GRADIENT).stationarity_scale == expected()
    assert solve().stationarity_scale == expected()
    assert solve(stationarity_scaling=ABSOLUTE).stationarity_scale == 1.0


# Every policy bound here carries its own stall window. It is a hint: the
# driver keyword wins when given, and the snapshot reports the unset window as
# None while the policy's window is the one in force.
@ALL_METHODS
def test_the_driver_stall_window_keyword_wins_over_the_policy_window(method):
    solver = FACTORIES[method](stall_window=7, policy_stall_window=9)
    assert solver.options().stall_window == 7
    assert solver.options().stall_window_in_force == 7

    hinted = FACTORIES[method](policy_stall_window=9)
    assert hinted.options().stall_window is None
    assert hinted.options().stall_window_in_force == 9


def test_the_stochastic_method_is_reproducible_at_a_fixed_seed():
    first = make_cmaes(seed=4242).solve()
    again = make_cmaes(seed=4242).solve()
    other = make_cmaes(seed=4243).solve()
    assert first.objective_value == again.objective_value
    assert np.array_equal(first.x, again.x)
    assert other.objective_value != first.objective_value


def test_the_seed_is_visible_in_the_policy_options_snapshot():
    assert make_cmaes(seed=99).policy_options().seed == 99
    assert make_cmaes().policy_options().seed is not None


@ALL_METHODS
def test_a_non_callable_objective_is_rejected(method):
    with pytest.raises(argmin.ArgminError) as raised:
        FACTORIES[method](objective=3.0)
    assert raised.value.kind == argmin.ErrorKind.invalid_callback


@ALL_METHODS
def test_an_empty_starting_point_is_rejected(method):
    with pytest.raises(argmin.ArgminError) as raised:
        FACTORIES[method](x0=np.array([]))
    assert raised.value.kind == argmin.ErrorKind.dimension_mismatch


@ALL_METHODS
def test_a_wrong_length_starting_point_is_rejected_on_reset(method):
    solver = FACTORIES[method]()
    with pytest.raises(argmin.ArgminError) as raised:
        solver.reset(np.array([0.0, 0.0, 0.0]))
    assert raised.value.kind == argmin.ErrorKind.dimension_mismatch


@ALL_METHODS
def test_a_non_finite_starting_point_is_rejected(method):
    with pytest.raises(argmin.ArgminError) as raised:
        FACTORIES[method](x0=np.array([np.nan, 1.0]))
    assert raised.value.kind == argmin.ErrorKind.non_finite_input


@pytest.mark.parametrize("method", BOUNDED)
def test_a_wrong_length_bound_is_rejected(method):
    with pytest.raises(argmin.ArgminError) as raised:
        FACTORIES[method](lower_bounds=np.array([-1.0, -1.0, -1.0]))
    assert raised.value.kind == argmin.ErrorKind.dimension_mismatch


@pytest.mark.parametrize("method", CONSTRAINED)
def test_a_non_callable_constraint_is_rejected(method):
    with pytest.raises(argmin.ArgminError) as raised:
        FACTORIES[method](constraints=np.array([1.0]))
    assert raised.value.kind == argmin.ErrorKind.invalid_callback


@pytest.mark.parametrize("method", CONSTRAINED)
def test_a_constraint_vector_of_the_wrong_length_is_rejected(method):
    with pytest.raises(argmin.ArgminError) as raised:
        FACTORIES[method](constraints=lambda x: np.array([1.0, 2.0])).solve()
    assert raised.value.kind == argmin.ErrorKind.invalid_callback


@pytest.mark.parametrize("method", CONSTRAINED)
def test_a_constraint_count_that_is_negative_is_rejected(method):
    with pytest.raises(argmin.ArgminError) as raised:
        FACTORIES[method](num_inequality=-1)
    assert raised.value.kind == argmin.ErrorKind.dimension_mismatch


# The cycle runs interpreter -> solver -> adapter -> bound method -> owner ->
# solver, and the collector cannot see the C++ leg of it without the wrapper's
# traverse and clear slots. Observing the owner is how the cycle becomes visible
# from the interpreter, since the solver itself is not weak-referenceable.
@ALL_METHODS
def test_the_solver_is_collectable_inside_a_reference_cycle(method):
    class Owner:
        def __init__(self):
            self.solver = None

        def objective(self, x):
            return rosenbrock(x)

    owner = Owner()
    owner.solver = FACTORIES[method](objective=owner.objective)
    owner.solver.solve()
    observer = weakref.ref(owner)

    del owner
    gc.collect()

    assert observer() is None
