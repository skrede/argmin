#ifndef HPP_GUARD_ARGMIN_TESTS_UNIT_CREEPING_POLICY_H
#define HPP_GUARD_ARGMIN_TESTS_UNIT_CREEPING_POLICY_H

#include "scripted_claim_policy.h"

#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/step_budget_solver.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/options/convergence_defaults.h"

#include <Eigen/Core>

#include <cstdint>
#include <optional>

namespace argmin::test
{

// Creeps by steps under the step threshold at a first-order residual of 1, outside the acceptable level, so every
// step-criterion stop is rejected; every period-th step moves a full unit instead, and a period of zero never does. With
// OwnStop it declares, as COBYLA and BOBYQA do, that it ends on its own small-step test.
template <typename S, bool OwnStop = false>
struct creeping_policy
{
    using scalar_type = S;

    template <int>
    using rebind = creeping_policy;

    struct options_type
    {
        static constexpr bool ends_on_own_small_step = OwnStop;

        options_type()
            : stall_window{convergence_defaults<S>::stall_window}
        {}

        std::uint16_t stall_window;
    };

    struct state_type
    {
        Eigen::VectorX<S> x;
        S objective_value;
        std::uint32_t step_count;
    };

    options_type options;
    std::uint32_t period;

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorX<S>& x0, const solver_options<Convergence>&)
    {
        return {x0, problem.value(x0), 0};
    }

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorX<S>& x0, const solver_options<Convergence>& opts, const options_type&)
    {
        return init(problem, x0, opts);
    }

    step_result<S> step(state_type& s)
    {
        ++s.step_count;
        const bool moves = period != 0 && s.step_count % period == 0;
        return {.objective_value = s.objective_value, .gradient_norm = S(1), .step_size = moves ? S(1) : convergence_defaults<S>::step_threshold / S(2), .kkt_residual = S(1)};
    }

    solver_status reset(state_type& s, const Eigen::VectorX<S>& x0)
    {
        s.x = x0;
        s.step_count = 0;
        return solver_status::running;
    }

    solver_status reset_clear(state_type& s, const Eigen::VectorX<S>& x0) { return reset(s, x0); }
};

template <typename S, bool OwnStop = false>
creeping_policy<S, OwnStop> creeping(std::uint32_t period, std::optional<std::uint16_t> hint = std::nullopt)
{
    creeping_policy<S, OwnStop> policy{};
    policy.period = period;
    if(hint)
        policy.options.stall_window = *hint;
    return policy;
}

template <typename S>
solver_options<default_convergence<S>> with_window(std::optional<std::uint16_t> window)
{
    solver_options<default_convergence<S>> opts;
    opts.max_iterations = 200;
    if(window)
        opts.set_stall_window(*window);
    return opts;
}

template <typename S, bool OwnStop>
step_budget_solver<creeping_policy<S, OwnStop>, dynamic_dimension, line<S>> make_creeping(const creeping_policy<S, OwnStop>& policy, const solver_options<default_convergence<S>>& opts)
{
    static const line<S> problem{};
    return {policy, problem, Eigen::VectorX<S>::Constant(1, S(3)), opts};
}

}

#endif
