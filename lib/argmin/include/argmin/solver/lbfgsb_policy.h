#ifndef HPP_GUARD_ARGMIN_SOLVER_LBFGSB_POLICY_H
#define HPP_GUARD_ARGMIN_SOLVER_LBFGSB_POLICY_H

// L-BFGS-B solver policy for step_budget_solver.
//
// Implements the Limited-memory BFGS algorithm for Bound-constrained optimization. Each step computes: (1) Generalized
// Cauchy Point via breakpoint search along the projected gradient path, (2) subspace minimization over free variables
// using the compact L-BFGS reduced Hessian, (3) strong Wolfe line search capped at the maximum feasible step length.
//
// When the problem satisfies only differentiable (no bounds), all bounds default to +/-infinity and the algorithm
// reduces to standard L-BFGS with projected steps. A problem with equality or inequality rows is rejected as invalid_problem.
//
// Reference: Byrd, Lu, Nocedal, Zhu (1995) "A Limited Memory Algorithm for Bound Constrained Optimization", SIAM J. Sci.
//            Comput. 16(5), pp. 1190-1208; N&W Sections 9.2 (compact representation), 16.6 (GCP + subspace
//            minimization); K&W Section 6.5 (quasi-Newton methods).

#include "argmin/detail/kkt_residual.h"
#include "argmin/detail/compact_lbfgs.h"
#include "argmin/detail/problem_shape.h"
#include "argmin/detail/dynamic_scratch.h"
#include "argmin/detail/bound_projection.h"
#include "argmin/detail/evaluation_count.h"
#include "argmin/detail/lbfgsb_direction.h"
#include "argmin/detail/lbfgsb_step_attempt.h"
#include "argmin/detail/lbfgsb_step_scratch.h"
#include "argmin/line_search/options.h"
#include "argmin/result/step_result.h"
#include "argmin/solver/options.h"

#include "argmin/formulation/concepts.h"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace argmin
{

// Line search strategy for L-BFGS-B policies.
// Reference: Byrd et al. 1995 (original uses Armijo), N&W Section 3.1.
enum class lbfgsb_line_search : std::uint8_t
{
    strong_wolfe,
    armijo
};

template <scalar Scalar = double, int N = dynamic_dimension>
struct lbfgsb_policy
{
    using scalar_type = Scalar;

    template <int M>
    using rebind = lbfgsb_policy<Scalar, M>;

    struct options_type
    {
        line_search_options<Scalar> line_search{};
        lbfgsb_line_search line_search_type{lbfgsb_line_search::strong_wolfe};
        std::uint16_t stall_window{convergence_defaults<scalar_type>::stall_window};
    };

    options_type options{};

    // The problem passed to init() must outlive the solver: the state keeps its address for direct, inlinable calls.
    template <typename P = void>
    struct state_type
    {
        const P* problem{nullptr};
        Eigen::Vector<Scalar, N> x;
        Eigen::Vector<Scalar, N> g;
        Eigen::Vector<Scalar, N> lower;
        Eigen::Vector<Scalar, N> upper;
        Scalar objective_value{};
        detail::compact_lbfgs<Scalar, N, 10> B;
        detail::cauchy_point_solver<Scalar, N> gcp_solver;
        detail::subspace_minimizer<Scalar, N> ssm_solver;
        std::uint32_t iteration{0};
        std::uint32_t evaluations{0};
        bool invalid_problem{false};
        detail::dynamic_scratch<detail::lbfgsb_step_scratch<Scalar, N>, N> scratch;
    };

    template <typename Problem, typename Convergence>
    state_type<Problem> init(const Problem& problem,
                    const Eigen::Vector<Scalar, N>& x0,
                    const solver_options<Convergence>& opts, const options_type& policy_opts)
    {
        options = policy_opts;
        return init(problem, x0, opts);
    }

    template <typename Problem, typename Convergence = default_convergence<scalar_type>>
    state_type<Problem> init(const Problem& problem,
                    const Eigen::Vector<Scalar, N>& x0,
                    const solver_options<Convergence>& /*opts*/)
    {
        const int n = problem.dimension();
        state_type<Problem> s;
        s.problem = &problem;
        s.x = x0;
        s.g.setZero(n);
        if constexpr(bound_constrained<Problem, Scalar>)
        {
            s.lower = problem.lower_bounds();
            s.upper = problem.upper_bounds();
        }
        else
        {
            constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();
            s.lower = Eigen::Vector<Scalar, N>::Constant(n, -inf);
            s.upper = Eigen::Vector<Scalar, N>::Constant(n, inf);
        }
        s.B = detail::compact_lbfgs<Scalar, N, 10>{};
        s.gcp_solver = detail::cauchy_point_solver<Scalar, N>{n};
        s.ssm_solver = detail::subspace_minimizer<Scalar, N>{n};
        s.scratch.resize(n);
        if(detail::latch_rejection<Scalar>(s, detail::declares_constraint_rows(problem)))
            return s;
        s.objective_value = detail::counted_value<Scalar>(s.evaluations, problem, x0);
        problem.gradient(x0, s.g);
        return s;
    }

    template <typename P>
    step_result<Scalar> step(state_type<P>& s)
    {
        if(s.invalid_problem)
            return detail::rejected_step<Scalar>(s);
        if(s.iteration != 0)
            detail::refresh_lbfgsb_gradient<Scalar, N>(s);

        using scratch = detail::lbfgsb_step_scratch<Scalar, N>;
        auto&& d = s.scratch.reuse(&scratch::d);
        auto&& q = s.scratch.reuse(&scratch::q);
        auto&& h_g = s.scratch.reuse(&scratch::r);
        const std::optional<Scalar> alpha_max = detail::compute_direction<P, Scalar, N>(s.x, s.g, s.lower, s.upper, s.B, s.gcp_solver, s.ssm_solver, q, h_g, d);
        if(!alpha_max)
            return null_direction_step(s, 0);
        auto&& a = s.scratch.reuse(&scratch::attempt);
        a.restart(s.x.size());
        std::optional<step_result<Scalar>> r;
        if(detail::attempt_lbfgsb_step<P>(s, d, *alpha_max, options, a))
            r = detail::commit_lbfgsb_step<Scalar, N>(s, a);
        else
            r = detail::retry_lbfgsb_step<P>(s, options, a, d);
        step_result<Scalar> result = r ? *r : null_direction_step(s, 1);
        // Read only by a decorator whose own state keeps no count; for this state the core reports its counter.
        result.evaluations = a.evaluations;
        return result;
    }

    template <typename P>
    solver_status reset(state_type<P>& s, Eigen::Ref<const Eigen::Vector<Scalar, N>> x0)
    {
        if(detail::latch_rejection<Scalar>(s, detail::declares_constraint_rows(*s.problem)))
            return solver_status::invalid_problem;
        s.x = x0;
        s.objective_value = detail::counted_value<Scalar>(s.evaluations, *s.problem, s.x);
        s.problem->gradient(s.x, s.g);
        s.iteration = 0;
        // B (compact_lbfgs) is NOT reset -- preserves curvature pairs
        return detail::latch_status(s);
    }

    template <typename P>
    solver_status reset_clear(state_type<P>& s, Eigen::Ref<const Eigen::Vector<Scalar, N>> x0)
    {
        const solver_status status = reset(s, x0);
        s.B.reset();
        return status;
    }

private:
    // Reference: N&W 2e Section 16.7 (projected gradient optimality).
    template <typename P>
    step_result<Scalar> null_direction_step(state_type<P>& s, std::size_t resets) const
    {
        auto&& projected_step = s.scratch.reuse(&detail::lbfgsb_step_scratch<Scalar, N>::kkt_step);
        const Scalar kkt = detail::kkt_residual_bound<Scalar, N>(s.x, s.g, s.lower, s.upper, projected_step);
        return step_result<Scalar>{
            .objective_value = s.objective_value,
            .gradient_norm = s.g.norm(),
            .step_size = Scalar(0.0),
            .objective_change = Scalar(0.0),
            .improved = false,
            .x_norm = s.x.norm(),
            .kkt_residual = kkt,
            .evaluations = 0,
            .diagnostics = {.bfgs_reset_count = resets},
        };
    }
};

}

#endif
