#ifndef HPP_GUARD_ARGMIN_DETAIL_CRITERIA_RUN_H
#define HPP_GUARD_ARGMIN_DETAIL_CRITERIA_RUN_H

#include "argmin/detail/hint_precedence.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/options/convergence_defaults.h"

#include <array>
#include <tuple>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <optional>

namespace argmin
{
namespace detail
{

template <typename S>
struct criteria_bindings
{
    S feasibility_bound{convergence_defaults<S>::feasibility_tolerance};
    stall_hints<S> hints{};
};

// An empty best_seen_feasible reads as the +infinity no objective has improved on yet.
template <typename S, std::uint16_t Capacity>
struct stall_history
{
    std::uint32_t null_steps;
    std::array<S, Capacity> buffer;
    std::optional<S> best_seen_feasible;
};

struct no_history
{
};

template <typename Criterion>
struct history_of
{
    using type = no_history;
};

template <typename Criterion>
    requires requires { typename Criterion::history_type; }
struct history_of<Criterion>
{
    using type = typename Criterion::history_type;
};

template <typename Criterion>
using history_of_t = typename history_of<Criterion>::type;

// The richest check a criterion declares is called, so a criterion with only the two-argument check keeps working.
template <typename Criterion, typename S, typename History>
std::optional<solver_status> check_criterion(const Criterion& criterion, const step_result<S>& r, std::uint32_t iteration, const criteria_bindings<S>& bindings, History& history)
{
    if constexpr(requires { criterion.check(r, iteration, bindings, history); })
        return criterion.check(r, iteration, bindings, history);
    else if constexpr(requires { criterion.check(r, iteration, bindings); })
        return criterion.check(r, iteration, bindings);
    else
        return criterion.check(r, iteration);
}

// The run state a convergence policy keeps for its criteria, so the criteria themselves stay configuration: a history
// per criterion that declares one, and the policy's stall hints, which a restart keeps.
template <typename S, typename... Criteria>
class criteria_run
{
public:
    criteria_run()
        : hints_{}
        , histories_{}
    {}

    void restart() { histories_ = {}; }

    void take_hints(const stall_hints<S>& hints) { hints_ = hints; }

    const stall_hints<S>& hints() const { return hints_; }

    void check(const std::tuple<Criteria...>& criteria, const step_result<S>& r, std::uint32_t iteration, S feasibility_bound, std::array<std::optional<solver_status>, sizeof...(Criteria)>& results)
    {
        const criteria_bindings<S> bindings{feasibility_bound, hints_};
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((results[I] = check_criterion(std::get<I>(criteria), r, iteration, bindings, std::get<I>(histories_))), ...);
        }(std::index_sequence_for<Criteria...>{});
    }

private:
    stall_hints<S> hints_;
    std::tuple<history_of_t<Criteria>...> histories_;
};

}
}

#endif
