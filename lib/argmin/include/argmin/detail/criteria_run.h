#ifndef HPP_GUARD_ARGMIN_DETAIL_CRITERIA_RUN_H
#define HPP_GUARD_ARGMIN_DETAIL_CRITERIA_RUN_H

#include "argmin/detail/hint_precedence.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/solver/criteria_bindings.h"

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
        : m_hints{}
        , m_histories{}
    {}

    void restart() { m_histories = {}; }

    void take_hints(const stall_hints<S>& hints) { m_hints = hints; }

    const stall_hints<S>& hints() const { return m_hints; }

    void check(const std::tuple<Criteria...>& criteria, const step_result<S>& r, std::uint32_t iteration, S feasibility_bound, std::array<std::optional<solver_status>, sizeof...(Criteria)>& results)
    {
        const criteria_bindings<S> bindings{feasibility_bound, m_hints};
        [&]<std::size_t... I>(std::index_sequence<I...>) { ((results[I] = check_criterion(std::get<I>(criteria), r, iteration, bindings, std::get<I>(m_histories))), ...); }(std::index_sequence_for<Criteria...>{});
    }

private:
    stall_hints<S> m_hints;
    std::tuple<history_of_t<Criteria>...> m_histories;
};

}
}

#endif
