#ifndef HPP_GUARD_ARGMIN_TESTS_SUPPORT_CASES_KNOWN_DEFECT_CASES_H
#define HPP_GUARD_ARGMIN_TESTS_SUPPORT_CASES_KNOWN_DEFECT_CASES_H

#include "cases/case_options.h"

#include <array>
#include <algorithm>
#include <string_view>

namespace argmin::cases
{

struct known_defect
{
    std::string_view key;
    std::string_view problem_class;
    std::string_view reason;
};

// Each entry is skipped by the oracle coverage and asserted by an expected-fail case under tests/defects.
inline constexpr std::array<known_defect, 13> known_defect_cases{{
    {"projected_gradient_gn",
     "bound",
     "projecting the full Gauss-Newton step onto the box crawls along the free variable once a bound is active, so the "
     "bounded Rosenbrock case runs out of iterations far from stationarity"},
    {"tr_sqp_fast",
     "inequality",
     "the trust region reaches its roundoff floor at the hs076 optimum, so the run ends roundoff_limited and claims nothing "
     "at a point that meets the converged tolerance"},
    {"mma",
     "bound",
     "with zero constraint rows the iterate stops changing at a non-stationary point of the Wood function, so the run "
     "ends max_iterations"},
    {"gcmma_move_limit_shrink",
     "bound",
     "the shrinking move limit slows progress on the Wood function so far that the run ends max_iterations short of "
     "stationarity"},
    {"cobyla",
     "bound",
     "from the default initial radius the linear models stall near the saddle of the Wood function at f = 7.877, so the run "
     "ends max_iterations far from stationarity"},
    {"cobyla",
     "inequality",
     "the trust radius reaches its final value at the hs076 optimum, but the gradient proxy the stop is judged on is the "
     "objective's model gradient, not the Lagrangian's, so the run ends objective_stalled, claiming nothing"},
    {"cobyla",
     "mixed",
     "the trust radius reaches its final value at the hs071 optimum, but the gradient proxy the stop is judged on is the "
     "objective's model gradient, not the Lagrangian's, so the run ends objective_stalled, claiming nothing"},
    {"cmaes_pwq_reparameterization", "bound", "on hs005 the run reports converged after 65 generations and returns the initial point, which is not stationary"},
    {"cmaes_no_repair_adaptive_penalty", "bound", "on hs005 the step size collapses at a non-stationary interior point and the run reports converged"},
    {"isres_original_argmin", "bound", "the run ends max_iterations on the Wood function far from stationarity"},
    {"isres_original_argmin",
     "equality",
     "the frozen search does not settle on hs028 within the budget, so the run ends max_iterations, claiming nothing, at a "
     "feasible point far from the optimum"},
    {"isres_original_argmin",
     "mixed",
     "the frozen search does not settle on hs071 within the budget, so the run ends max_iterations, claiming nothing, at a "
     "feasible point far from the optimum"},
    {"isres_runarsson_yao_paper", "bound", "the run ends max_iterations on the Wood function far from stationarity"},
}};

inline bool same_case(const known_defect& defect, const case_id& id)
{
    return defect.key == id.key && defect.problem_class == id.problem_class;
}

inline bool is_known_defect(const case_id& id)
{
    return std::ranges::any_of(known_defect_cases, [&](const known_defect& defect) { return same_case(defect, id); });
}

}

#endif
