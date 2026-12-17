#ifndef HPP_GUARD_ARGMIN_DETAIL_SOLVE_LOOP_H
#define HPP_GUARD_ARGMIN_DETAIL_SOLVE_LOOP_H

#include "argmin/detail/best_point.h"
#include "argmin/detail/iterate_rank.h"
#include "argmin/detail/status_claim.h"
#include "argmin/detail/criteria_state.h"

#include "argmin/result/step_result.h"
#include "argmin/result/solve_result.h"
#include "argmin/result/status.h"
#include "argmin/solver/options.h"

#include <limits>
#include <cstdint>

namespace argmin
{
namespace detail
{

constexpr solver_status budget_status(std::uint32_t iterations, std::uint32_t max_iterations) noexcept
{
    return iterations >= max_iterations ? solver_status::max_iterations : solver_status::budget_exhausted;
}

// A solve continues from running and from the two statuses meaning the previous call's own iteration or time budget
// ran out; every other terminal status stays until a reset.
constexpr bool resumable(solver_status status) noexcept
{
    return status == solver_status::running || status == solver_status::budget_exhausted || status == solver_status::time_limit_reached;
}

template <typename Core, typename OptsConvergence>
solver_status finish_solve_loop(Core& core, const solver_options<OptsConvergence>& opts, solver_status status)
{
    core.set_status(status);
    core.back_copy_convergence(opts.convergence);
    return status;
}

// A rejected problem is never evaluated, not even at x_0, so its solve takes no step and its result agrees with the
// solver's accessors.
template <typename Core>
typename Core::solve_result_type rejected_solve(const Core& core)
{
    return typename Core::solve_result_type{
        .status = solver_status::invalid_problem,
        .iterations = core.iteration_count(),
        .function_evaluations = core.evaluation_count(),
        .objective_value = std::numeric_limits<typename Core::scalar_type>::quiet_NaN(),
        .gradient_norm = core.gradient_norm(),
        .constraint_violation = core.constraint_violation(),
        .stationarity_scale = core.stationarity_scale(),
        .x = core.state().x,
    };
}

// The single solve loop body shared by every driver facade: abort, budget predicate, policy step, policy status,
// convergence and best-seen tracking, once. It reads no clock: a time-budget driver passes a predicate that captures
// its own deadline and is handed the loop index, so it can poll only every K iterations; a true verdict maps to
// time_limit_reached, and wall time is measured by that driver around the loop.
template <typename Core, typename OptsConvergence, typename BudgetExhausted, typename Best>
solver_status iterate_solve_loop(Core& core, std::uint32_t budget, const solver_options<OptsConvergence>& opts,
                                 BudgetExhausted& budget_exhausted, Best& best)
{
    using scalar_type = typename Core::scalar_type;
    solver_status status = resumable(core.status()) ? solver_status::running : core.status();
    const scalar_type feas_tol = static_cast<scalar_type>(opts.feasibility_tolerance_in_force());
    for(std::uint32_t i = 0; status == solver_status::running && i < budget; ++i)
    {
        if(core.abort_requested())
            return finish_solve_loop(core, opts, solver_status::aborted);
        if(budget_exhausted(i))
            return finish_solve_loop(core, opts, solver_status::time_limit_reached);
        // step_impl(), not step(): the loop owns the stopping decision; a second consult would double-advance windows.
        const step_result<scalar_type> last = core.step_impl();
        status = resolve_step_status(last, opts.convergence, core.iteration_count(), feas_tol, static_cast<scalar_type>(opts.acceptable_stationarity));
        best.offer(status, last, core.state().x, feas_tol);
    }
    if(status == solver_status::running)
        status = budget_status(core.iteration_count(), opts.max_iterations);
    return finish_solve_loop(core, opts, status);
}

template <typename Core>
iterate_rank<typename Core::scalar_type> best_seed(Core& core)
{
    return {solver_status::running, core.seed_best_f(), core.seed_best_cv(), core.seed_best_bv()};
}

template <typename Core, typename Best>
void write_solve_result(const Core& core, solver_status status, const Best& best, typename Core::solve_result_type& out)
{
    out.status = status;
    out.iterations = core.iteration_count();
    out.function_evaluations = core.evaluation_count();
    out.objective_value = best.objective_value();
    out.gradient_norm = best.gradient_norm();
    out.constraint_violation = best.constraint_violation();
    out.stationarity_scale = best.stationarity_scale();
}

template <typename Core, typename OptsConvergence, typename BudgetExhausted>
typename Core::solve_result_type run_solve_loop(Core& core, std::uint32_t budget, const solver_options<OptsConvergence>& opts,
                                                BudgetExhausted&& budget_exhausted)
{
    core.bind_solve_options(opts);
    if(core.status() == solver_status::invalid_problem || !within_capacity(opts.convergence))
        return rejected_solve(core);
    if(!resumable(core.status()) && core.last_result())
        return *core.last_result();
    best_point<typename Core::vector_type, typename Core::scalar_type> best{core.state().x, best_seed(core), core.stationarity_scale()};
    const solver_status status = iterate_solve_loop(core, budget, opts, budget_exhausted, best);
    typename Core::solve_result_type result{.x = best.x()};
    write_solve_result(core, status, best, result);
    core.record_result(result);
    return result;
}

// The loop above writing into the caller's result: its best point tracks x in out.x, so a result reused across calls
// of one dimension keeps its storage.
template <typename Core, typename OptsConvergence, typename BudgetExhausted>
void run_solve_loop_into(Core& core, std::uint32_t budget, const solver_options<OptsConvergence>& opts,
                         BudgetExhausted&& budget_exhausted, typename Core::solve_result_type& out)
{
    core.bind_solve_options(opts);
    if(core.status() == solver_status::invalid_problem || !within_capacity(opts.convergence))
        out = rejected_solve(core);
    else if(!resumable(core.status()) && core.last_result())
        out = *core.last_result();
    else
    {
        out.x = core.state().x;
        best_point<typename Core::vector_type&, typename Core::scalar_type> best{out.x, best_seed(core), core.stationarity_scale()};
        write_solve_result(core, iterate_solve_loop(core, budget, opts, budget_exhausted, best), best, out);
        core.record_result(out);
    }
}

}
}

#endif
