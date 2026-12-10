#ifndef HPP_GUARD_ARGMIN_SOLVER_AUGMENTED_LAGRANGIAN_POLICY_H
#define HPP_GUARD_ARGMIN_SOLVER_AUGMENTED_LAGRANGIAN_POLICY_H

// Augmented Lagrangian (method of multipliers) wrapper policy.
//
// Converts any unconstrained or bound-constrained inner policy (e.g.,
// lbfgsb_policy, bobyqa_policy) into a constrained solver. Each outer
// step() performs a full inner solve on the augmented Lagrangian
// subproblem followed by a multiplier/penalty update. The inner
// subproblem satisfies differentiable + bound_constrained so that
// gradient-based and derivative-free inner solvers both work.
//
// Warm-start: the inner step_budget_solver is persisted across outer
// iterations, preserving compact_lbfgs curvature pairs via
// lbfgsb_policy::reset(). The subproblem's penalty parameter is
// stored as a pointer to the outer state's mu, so multiplier and
// penalty updates propagate automatically without reconstruction.
//
// Adaptive inner tolerance: follows the Conn-Gould-Toint (1991)
// schedule where inner tolerance loosens in early outer iterations
// and tightens as mu decreases (N&W Algorithm 17.4).
//
// Constrained inner solvers (the moving-asymptotes family) are also
// supported, by partial elimination (Bertsekas 1982, Section 4.2; the
// NLopt AUGLAG_EQ pattern): ONLY the equalities are lifted into the
// augmented objective, while the inequalities and the box are forwarded
// unmodified to the inner solver, which handles them natively. The inner
// solver is fed the equality-lifting subproblem view (eq_subproblem) via a
// compile-time concept-probe fork; the outer method of multipliers then
// updates the equality multipliers only.
//
// Convergence-guarantee scope for the constrained-inner composition. Under
// the standard augmented-Lagrangian assumptions -- the inner stopping
// tolerance driven to zero on the inner problem's KKT residual, finite box
// bounds, a constraint qualification (MFCQ) on the pass-through
// inequalities, and a constraint qualification at limit points -- the
// composition inherits a convergence guarantee when the inner solver is
// the globally convergent variant or its quadratic-penalty sibling, both of
// which converge to a KKT point of their (relaxed) inner subproblem. The
// plain moving-asymptotes inner solver carries NO such guarantee: the
// original 1987 method is a heuristic with no convergence theorem and can
// cycle, so composing it under the augmented Lagrangian is permitted but
// guarantee-free. Inner termination therefore keys on the inner KKT
// residual (step_result::kkt_residual), NOT the raw objective-gradient
// norm, which for the moving-asymptotes family is not a stationarity
// measure of the constrained inner subproblem.
//
// Reference: K&W Section 10.9, Algorithm 10.2;
//            N&W Section 17.4, Algorithm 17.4;
//            Conn, Gould, Toint (1991) "A globally convergent
//            augmented Lagrangian algorithm for optimization with
//            general constraints and simple bounds".

#include "argmin/detail/augmented_lagrangian.h"
#include "argmin/detail/lagrangian.h"
#include "argmin/detail/kkt_residual.h"
#include "argmin/detail/problem_shape.h"
#include "argmin/detail/bound_projection.h"
#include "argmin/detail/evaluation_count.h"
#include "argmin/detail/stationarity_scale.h"
#include "argmin/options/augmented_lagrangian_defaults.h"
#include "argmin/solver/lbfgsb_policy.h"
#include "argmin/solver/options.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/result/step_result.h"
#include "argmin/types.h"

#include "argmin/formulation/concepts.h"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>

namespace argmin
{

namespace detail
{

// Classifies an inner-solver state as constrained or bound-constrained by
// the structural presence of an inequality-constraint field. A constrained
// separable-approximation inner solver (moving-asymptotes and its globally
// convergent / quadratic-penalty variants) lifts the problem's inequality
// constraints into its own per-problem state; a bound-constrained inner
// solver (limited-memory BFGS for bounds, derivative-free quadratic
// interpolation) carries no such field. The augmented Lagrangian uses this
// signal to decide whether the inner solver handles inequalities natively,
// and therefore which synthetic subproblem view to feed it.
template <typename State>
concept inner_state_tracks_inequalities = requires(const State& s)
{
    { s.c_ineq };
};

}

template <typename InnerPolicy = lbfgsb_policy<>, int N = dynamic_dimension>
struct augmented_lagrangian_policy
{
    using scalar_type = typename InnerPolicy::scalar_type;

    template <int M>
    using rebind = augmented_lagrangian_policy<InnerPolicy, M>;

    struct options_type
    {
        scalar_type mu_init{augmented_lagrangian_defaults<scalar_type>::mu_init};          // Conn-Gould-Toint
        scalar_type mu_decrease{augmented_lagrangian_defaults<scalar_type>::mu_decrease};  // Conn-Gould-Toint
        scalar_type mu_min{augmented_lagrangian_defaults<scalar_type>::mu_min};            // Conn-Gould-Toint
        std::uint32_t inner_max_iterations{200};

        // Per-tick bound on inner-solver iterations. Each outer step()
        // advances the persisted inner solver by at most inner_chunk
        // iterations and then returns, resuming the same inner solve on the
        // next step() until it reaches its convergence-or-budget terminal --
        // only then does the outer method-of-multipliers update run. This
        // bounds per-tick latency for real-time / embedded callers WITHOUT
        // changing the outer trajectory: the per-chunk budget is clamped so
        // the inner solve consumes the same iteration sequence and yields the
        // same best-seen iterate regardless of chunk size, making the outer
        // mu / multiplier schedule chunk-size-invariant by construction. The
        // default bounds one tick well below a full inner_max_iterations
        // solve; set inner_chunk >= inner_max_iterations to recover
        // single-tick outer iterations (a full inner solve per step()).
        std::uint32_t inner_chunk{32};
        // The outer feasibility test uses the solver's constraint_tolerance when set, then this, then the default.
        std::optional<scalar_type> constraint_tolerance{};                                                          // K&W 10.9
        scalar_type inner_gradient_tolerance{augmented_lagrangian_defaults<scalar_type>::inner_gradient_tolerance};  // K&W 10.9
        scalar_type feasibility_progress{augmented_lagrangian_defaults<scalar_type>::feasibility_progress};          // N&W 17.4
        typename InnerPolicy::options_type inner_opts = {};

        // Persist the inner solver across outer iterations, preserving
        // compact_lbfgs curvature pairs via lbfgsb_policy::reset().
        bool warm_start_inner{true};

        // Conn-Gould-Toint (1991) / N&W Algorithm 17.4 adaptive inner
        // stopping-tolerance (omega_k) schedule. omega_0 = eta * mu^alpha;
        // thereafter omega tightens multiplicatively (omega *= mu^alpha) on
        // every multiplier update and is re-derived (omega = eta * mu^alpha)
        // whenever the penalty is reduced. Because mu < 1, both branches
        // shrink omega, so omega_k -> 0 even under multiplier-only progress.
        // Reference: N&W Algorithm 17.4, Step 2; CGT 1991 Section 3.
        scalar_type inner_tolerance_eta{augmented_lagrangian_defaults<scalar_type>::inner_tolerance_eta};
        scalar_type inner_tolerance_alpha{augmented_lagrangian_defaults<scalar_type>::inner_tolerance_alpha};
        std::uint16_t stall_window{convergence_defaults<scalar_type>::stall_window};
    };

    options_type options{};

    template <typename P = void>
    struct state_type
    {
        static constexpr int M = [] {
            if constexpr(has_constraint_count<P>) return constraint_count_v<P>;
            else return dynamic_dimension;
        }();

        // Inner-solver dimension for the gradient bridge buffer.
        // P::problem_dimension when P is a real problem; falls back to
        // Eigen::Dynamic for state_type<void> (concept-satisfaction probe).
        static constexpr int g_tmp_buf_dim = [] {
            if constexpr(has_problem_dimension<P>) return P::problem_dimension;
            else return Eigen::Dynamic;
        }();

        const P* problem{nullptr};
        Eigen::Vector<scalar_type, N> x;
        scalar_type f{};
        Eigen::VectorX<scalar_type> c_eq;
        Eigen::VectorX<scalar_type> c_ineq;

        Eigen::VectorX<scalar_type> lambda_eq;
        Eigen::VectorX<scalar_type> lambda_ineq;

        scalar_type mu{};
        scalar_type prev_viol{};
        // Penalty value used by the most recent inner solve. Tracked so
        // step() can detect a mu change between outer iters and force a
        // cold-start: the inner solver's L-BFGS curvature pairs are
        // built from the *previous* penalty's augmented Lagrangian and
        // become a stale Hessian approximation once mu shrinks (CGT 1991
        // §3 prescribes a fresh inner state after each penalty
        // reduction). Multiplier-only updates leave mu fixed and are
        // small enough that warm-starting is OK.
        std::optional<scalar_type> mu_at_last_inner_solve{};

        // Adaptive inner stopping tolerance (omega_k) of the CGT/N&W Algorithm 17.4 two-branch schedule. Persisted across
        // outer iterations so the schedule can tighten multiplicatively on multiplier updates (penalty pinned) and
        // re-derive from the penalty regime on penalty reductions -- driving omega_k -> 0 even when the penalty never
        // moves. Lazily initialized on the first step from the initial penalty.
        std::optional<scalar_type> omega{};

        // Chunked inner-solve state machine (bounded per-tick work).
        //
        // While a single outer iteration's inner solve is spread across
        // several resumed step() calls, inner_active is true and
        // inner_iters_done tracks the inner solver's accumulated iteration
        // count. Each chunk's budget is clamped to (inner_max_iterations -
        // inner_iters_done) so the inner solve consumes EXACTLY the same total
        // iterations -- and therefore the same iterate sequence and best-seen
        // solution -- whether the budget is spent in one call or across many.
        // That clamp is what makes the outer mu / multiplier trajectory
        // chunk-size-invariant.
        //
        // best_inner and best_inner_x accumulate the inner driver's feasibility-first
        // best-seen iterate across chunks so the point handed to the outer
        // update equals a single full-budget solve's. last_inner_advance is
        // the iterations executed by the most recent step() (<= inner_chunk),
        // the directly observable per-tick work bound.
        bool inner_active = false;
        std::uint32_t inner_iters_done = 0;
        std::uint32_t inner_evaluations_done = 0;
        std::uint32_t last_inner_advance = 0;
        detail::iterate_rank<scalar_type> best_inner{};
        Eigen::Vector<scalar_type, N> best_inner_x;

        Eigen::Vector<scalar_type, N> lower;
        Eigen::Vector<scalar_type, N> upper;

        int n_eq = 0;
        int n_ineq = 0;
        bool invalid_problem{false};
        std::uint32_t outer_iter = 0;
        std::uint32_t evaluations = 0;

        options_type opts;
        scalar_type constraint_tolerance_in_force{};
        // The outer objective's gradient norm at the start, recorded by the first inner gradient evaluated there; an inner
        // solve that evaluated none leaves NaN, so a later gradient at another point is never taken as the start.
        std::optional<scalar_type> start_gradient_inf{};
        stationarity_scaling_mode scaling_mode{stationarity_scaling_mode::absolute};

        template <typename SolverOptions>
        void bind_constraint_tolerance(const SolverOptions& solver_opts)
        {
            constraint_tolerance_in_force = static_cast<scalar_type>(solver_opts.constraint_tolerance.value_or(opts.constraint_tolerance.value_or(augmented_lagrangian_defaults<scalar_type>::constraint_tolerance)));
        }

        void bind_stationarity_scaling(stationarity_scaling_mode mode) { scaling_mode = mode; }

        template <typename Outer>
        static void outer_gradient(const Outer& outer, const Eigen::Vector<scalar_type, N>& xin, Eigen::Vector<scalar_type, N>& g, Eigen::Vector<scalar_type, g_tmp_buf_dim>& g_tmp, std::optional<scalar_type>& start)
        {
            if constexpr(N == Outer::problem_dimension)
                outer.gradient(xin, g);
            else
            {
                outer.gradient(Eigen::Vector<scalar_type, N>(xin), g_tmp);
                g = g_tmp;
            }
            if(!start)
                start = detail::largest_magnitude<scalar_type>(g.size(), [&](Eigen::Index i) -> scalar_type { return g[i]; });
        }

        // Synthetic subproblem for the inner solver.
        // Stores const P* and penalty state; satisfies differentiable + bound_constrained.
        // Penalty parameter is stored as a pointer to outer state's mu, so
        // multiplier/penalty updates propagate automatically without reconstruction.
        struct subproblem
        {
            enum : int { problem_dimension = N };
            const P* outer;
            int dim;
            const Eigen::Vector<scalar_type, N>* lo;
            const Eigen::Vector<scalar_type, N>* hi;
            const Eigen::VectorX<scalar_type>* lam_eq;
            const Eigen::VectorX<scalar_type>* lam_ineq;
            const scalar_type* pen;
            // The boxed per-inner-iteration buffers, mutated by value() and gradient() so an inner solve allocates none.
            Eigen::VectorX<scalar_type>* c_all_buf;
            Eigen::MatrixX<scalar_type>* J_all_buf;
            Eigen::Vector<scalar_type, g_tmp_buf_dim>* g_tmp_buf;
            Eigen::VectorX<scalar_type>* shift_eq_buf;
            Eigen::VectorX<scalar_type>* shift_ineq_buf;
            std::optional<scalar_type>* start_gradient_inf;
            int neq, nineq;

            [[nodiscard]] int dimension() const { return dim; }

            [[nodiscard]] scalar_type value(const Eigen::Vector<scalar_type, N>& xin) const
            {
                scalar_type fval = outer->value(xin);
                const int m = neq + nineq;
                if(m > 0)
                    outer->constraints(xin, *c_all_buf);
                return detail::augmented_lagrangian_value(
                    fval,
                    c_all_buf->head(neq),
                    c_all_buf->tail(nineq),
                    *lam_eq, *lam_ineq, *pen);
            }

            void gradient(const Eigen::Vector<scalar_type, N>& xin,
                          Eigen::Vector<scalar_type, N>& g) const
            {
                outer_gradient(*outer, xin, g, *g_tmp_buf, *start_gradient_inf);
                const int m = neq + nineq;
                if(m > 0)
                {
                    outer->constraints(xin, *c_all_buf);
                    outer->constraint_jacobian(xin, *J_all_buf);
                }
                // In-place mat-vec gradient. topRows / bottomRows /
                // head / tail are passed as Eigen expressions the helper
                // consumes via DenseBase deduction; the multiplier-shift
                // vectors are formed in the caller-owned shift workspaces so
                // no per-inner-iteration heap temporary is materialized.
                detail::augmented_lagrangian_gradient_inplace(
                    g,
                    J_all_buf->topRows(neq),
                    J_all_buf->bottomRows(nineq),
                    c_all_buf->head(neq),
                    c_all_buf->tail(nineq),
                    *lam_eq, *lam_ineq, *pen,
                    *shift_eq_buf, *shift_ineq_buf);
            }

            [[nodiscard]] Eigen::Vector<scalar_type, N> lower_bounds() const { return *lo; }
            [[nodiscard]] Eigen::Vector<scalar_type, N> upper_bounds() const { return *hi; }
            std::optional<scalar_type> inherited_start_gradient_inf() const { return *start_gradient_inf; }
        };

        // Equality-lifting synthetic subproblem for a constrained inner
        // solver (moving-asymptotes family). This is the partial-elimination
        // (Bertsekas 1982, Section 4.2) / NLopt AUGLAG_EQ view: ONLY the
        // equalities are absorbed into the augmented objective (quadratic
        // penalty + Hestenes-Powell multiplier term over the equalities),
        // while the inequalities and the box are forwarded UNMODIFIED so the
        // constrained inner solver handles them natively with its own
        // guarantees intact. It reports num_equality() -> 0 (the equalities
        // are gone from the constraint set, folded into value/gradient) and
        // num_inequality() -> the outer inequality count, so it satisfies the
        // constrained concept the inner solver static_asserts.
        //
        // Holds the same raw pointers into outer state as `subproblem` and is
        // re-seeded identically at the top of every step() (move-safety).
        struct eq_subproblem
        {
            enum : int { problem_dimension = N };
            const P* outer;
            int dim;
            const Eigen::Vector<scalar_type, N>* lo;
            const Eigen::Vector<scalar_type, N>* hi;
            const Eigen::VectorX<scalar_type>* lam_eq;
            const Eigen::VectorX<scalar_type>* lam_ineq;
            const scalar_type* pen;
            Eigen::VectorX<scalar_type>* c_all_buf;
            Eigen::MatrixX<scalar_type>* J_all_buf;
            Eigen::Vector<scalar_type, g_tmp_buf_dim>* g_tmp_buf;
            Eigen::VectorX<scalar_type>* shift_eq_buf;
            Eigen::VectorX<scalar_type>* shift_ineq_buf;
            std::optional<scalar_type>* start_gradient_inf;
            int neq, nineq;

            [[nodiscard]] int dimension() const { return dim; }

            [[nodiscard]] scalar_type value(const Eigen::Vector<scalar_type, N>& xin) const
            {
                scalar_type fval = outer->value(xin);
                if(neq + nineq > 0)
                    outer->constraints(xin, *c_all_buf);
                // Augment ONLY the equalities. The empty inequality block
                // (tail(0)) zeroes the inequality contribution: the helper's
                // inequality loop runs over c_ineq.size() == 0 iterations and
                // never touches lam_ineq.
                return detail::augmented_lagrangian_value(
                    fval,
                    c_all_buf->head(neq),
                    c_all_buf->tail(0),
                    *lam_eq, *lam_ineq, *pen);
            }

            void gradient(const Eigen::Vector<scalar_type, N>& xin,
                          Eigen::Vector<scalar_type, N>& g) const
            {
                outer_gradient(*outer, xin, g, *g_tmp_buf, *start_gradient_inf);
                if(neq > 0)
                {
                    outer->constraints(xin, *c_all_buf);
                    outer->constraint_jacobian(xin, *J_all_buf);
                }
                // Only the equality rows contribute; the empty inequality
                // block leaves J_ineq unread (guarded by c_ineq.size() > 0)
                // and its shift workspace untouched.
                detail::augmented_lagrangian_gradient_inplace(
                    g,
                    J_all_buf->topRows(neq),
                    J_all_buf->topRows(0),
                    c_all_buf->head(neq),
                    c_all_buf->tail(0),
                    *lam_eq, *lam_ineq, *pen,
                    *shift_eq_buf, *shift_ineq_buf);
            }

            // Forward ONLY the outer inequalities (argmin convention: c >= 0
            // feasible). outer->constraints writes neq + nineq entries with
            // the equalities first, so the inequalities are the trailing
            // nineq entries.
            void constraints(const Eigen::Vector<scalar_type, N>& xin,
                             Eigen::VectorX<scalar_type>& c) const
            {
                if(neq + nineq > 0)
                    outer->constraints(xin, *c_all_buf);
                c = c_all_buf->tail(nineq);
            }

            void constraint_jacobian(const Eigen::Vector<scalar_type, N>& xin,
                                     Eigen::MatrixX<scalar_type>& J) const
            {
                if(neq + nineq > 0)
                    outer->constraint_jacobian(xin, *J_all_buf);
                J = J_all_buf->bottomRows(nineq);
            }

            [[nodiscard]] int num_equality() const { return 0; }
            [[nodiscard]] int num_inequality() const { return nineq; }

            [[nodiscard]] Eigen::Vector<scalar_type, N> lower_bounds() const { return *lo; }
            [[nodiscard]] Eigen::Vector<scalar_type, N> upper_bounds() const { return *hi; }
            std::optional<scalar_type> inherited_start_gradient_inf() const { return *start_gradient_inf; }
        };

        using rebound_inner = typename InnerPolicy::template rebind<N>;

        // AUGLAG_EQ concept-probe fork. A constrained inner solver (the
        // moving-asymptotes family) tracks the problem's inequalities in its
        // per-problem state; a bound-constrained inner solver does not. When
        // the inner solver is constrained, lift ONLY the equalities into the
        // augmented objective and pass the inequalities + box straight
        // through (eq_subproblem); when it is bound-constrained, fold ALL
        // constraints into the augmented objective (subproblem).
        static constexpr bool lift_equalities_only = []
        {
            if constexpr(requires {
                typename rebound_inner::template state_type<eq_subproblem>; })
                return detail::inner_state_tracks_inequalities<
                    typename rebound_inner::template state_type<eq_subproblem>>;
            else
                return false;
        }();

        using active_subproblem =
            std::conditional_t<lift_equalities_only, eq_subproblem, subproblem>;

        // Heap-boxed inner context.
        //
        // The subproblem stores raw pointers to its evaluation buffers and to
        // outer state (multipliers, penalty, bounds), and the persisted inner
        // solver caches the address of the subproblem. step_budget_solver's move is
        // an unconditional noexcept memberwise move, so holding these directly
        // in the state would leave every such pointer dangling after a move.
        //
        // Boxing the subproblem, its buffers, and the inner solver in one heap
        // node keeps their addresses stable across a move: the node is reached
        // through a single owning pointer, so a memberwise move transfers
        // ownership and every address inside the node survives. The subproblem
        // pointers that must address genuine outer-state fields (mu,
        // multipliers, bounds) -- which a memberwise move does relocate -- are
        // re-seeded against the live state at the top of every step().
        struct al_inner_context
        {
            // Pre-allocated subproblem evaluation buffers. Mutated per-inner-
            // iter by subproblem::value / gradient via pointers held in the
            // subproblem struct; storing them here lets the subproblem remain
            // a stateless view while inner f / g calls stay alloc-free.
            // c_all_buf is sized (m_eq + m_ineq); J_all_buf is sized
            // (m_eq + m_ineq, dim); g_tmp_buf is the dimension-bridge
            // fast-path temporary used when the inner solver's compile-time N
            // differs from the outer problem's.
            Eigen::VectorX<scalar_type> c_all_buf;
            Eigen::MatrixX<scalar_type> J_all_buf;
            Eigen::Vector<scalar_type, g_tmp_buf_dim> g_tmp_buf;

            // Outer-loop constraint scratch (m = m_eq + m_ineq), sized once at
            // init and reused by step() to evaluate the outer constraints at
            // the current / post-inner-solve iterate. Kept distinct from
            // c_all_buf (the inner subproblem's evaluation buffer) so an
            // in-flight inner solve is never aliased by an outer constraint
            // evaluation, and so step() incurs no per-call constraint-buffer
            // allocation.
            Eigen::VectorX<scalar_type> c_all_outer_buf;

            // Outer-iteration reporting scratch, sized once at init. The
            // equality / inequality Jacobian row-blocks (m_eq x n and
            // m_ineq x n) are materialized here from J_all_buf so the
            // Lagrangian-gradient and KKT-residual reporting reuses contiguous
            // fixed-N-column buffers instead of allocating per completed outer
            // iteration. mu_ineq_buf snapshots the AUGLAG_EQ inner dual.
            Eigen::Matrix<scalar_type, Eigen::Dynamic, N> J_eq_report_buf;
            Eigen::Matrix<scalar_type, Eigen::Dynamic, N> J_ineq_report_buf;
            Eigen::VectorX<scalar_type> mu_ineq_buf;
            Eigen::VectorX<scalar_type> multiplier_fit_buf;
            detail::kkt_multiplier_workspace<scalar_type, N> kkt_ws;

            // Multiplier-shift workspaces (m_eq and m_ineq), sized once at
            // init. The augmented-Lagrangian gradient forms the shift vectors
            // (lambda - c/mu, and its non-negative part for inequalities) here
            // before the Jacobian-transpose products, so feeding a live
            // expression into a gemv -- which would materialize a per-call heap
            // temporary because gemv reads each rhs coefficient once per output
            // row -- is avoided on both the inner-subproblem gradient path and
            // the outer reporting path.
            Eigen::VectorX<scalar_type> shift_eq_buf;
            Eigen::VectorX<scalar_type> shift_ineq_buf;

            // Synthetic subproblem for the inner solver, plus the persisted
            // inner solver itself (warm-started across outer iterations to
            // preserve compact_lbfgs curvature pairs).
            std::optional<active_subproblem> sub_storage;
            std::optional<step_budget_solver<rebound_inner, N, active_subproblem>> inner_solver;
            // Built when an inner solve starts and handed to each of its chunks, so the convergence history (the stall
            // window, the run of refused small-step stops) spans the chunks as it would a single call.
            solver_options<default_convergence<scalar_type>> inner_solve_opts;
        };

        std::unique_ptr<al_inner_context> ctx;
    };

    template <typename Problem, typename Convergence>
    state_type<Problem> init(const Problem& problem,
                             const Eigen::Vector<scalar_type, N>& x0,
                             const solver_options<Convergence>& solver_opts,
                             const options_type& policy_opts)
    {
        options = policy_opts;
        auto s = init(problem, x0, solver_opts);
        s.mu = policy_opts.mu_init;
        s.prev_viol = detail::constraint_violation(s.c_eq, s.c_ineq);
        return s;
    }

    template <typename Problem, typename Convergence = default_convergence<scalar_type>>
    state_type<Problem> init(const Problem& problem,
                             const Eigen::Vector<scalar_type, N>& x0,
                             const solver_options<Convergence>& solver_opts)
    {
        static_assert(constrained<Problem, scalar_type>,
                      "augmented_lagrangian_policy requires constrained<Problem>");

        const int n = problem.dimension();
        state_type<Problem> s;
        s.problem = &problem;
        s.opts = options;

        s.n_eq = problem.num_equality();
        s.n_ineq = problem.num_inequality();

        s.x = x0;
        s.f = detail::counted_value<scalar_type>(s.evaluations, problem, x0);

        // Allocate the heap-boxed inner context and pre-size its per-inner-
        // iter subproblem buffers. Reused across all inner f / g calls; the
        // subproblem mutates them via pointers held in its struct. Boxing
        // keeps these addresses stable across a solver move.
        s.ctx = std::make_unique<typename state_type<Problem>::al_inner_context>();
        auto& ctx = *s.ctx;
        const int m = s.n_eq + s.n_ineq;
        ctx.c_all_buf.resize(m);
        ctx.J_all_buf.resize(m, n);
        ctx.g_tmp_buf.resize(n);
        ctx.c_all_outer_buf.resize(m);
        ctx.J_eq_report_buf.resize(s.n_eq, n);
        ctx.J_ineq_report_buf.resize(s.n_ineq, n);
        ctx.mu_ineq_buf.resize(s.n_ineq);
        ctx.multiplier_fit_buf.resize(m);
        ctx.shift_eq_buf.resize(s.n_eq);
        ctx.shift_ineq_buf.resize(s.n_ineq);

        if(m > 0)
            problem.constraints(x0, ctx.c_all_buf);
        s.c_eq = ctx.c_all_buf.head(s.n_eq);
        s.c_ineq = ctx.c_all_buf.tail(s.n_ineq);

        s.lambda_eq = Eigen::VectorX<scalar_type>::Zero(s.n_eq);
        s.lambda_ineq = Eigen::VectorX<scalar_type>::Zero(s.n_ineq);

        s.bind_constraint_tolerance(solver_opts);
        s.mu = s.opts.mu_init;
        s.prev_viol = detail::constraint_violation(s.c_eq, s.c_ineq);
        s.outer_iter = 0;

        if constexpr(bound_constrained<Problem, scalar_type>)
        {
            s.lower = problem.lower_bounds();
            s.upper = problem.upper_bounds();
        }
        else
        {
            constexpr scalar_type inf = std::numeric_limits<scalar_type>::infinity();
            s.lower = Eigen::Vector<scalar_type, N>::Constant(n, -inf);
            s.upper = Eigen::Vector<scalar_type, N>::Constant(n, inf);
        }

        return s;
    }

    template <typename P>
    step_result<scalar_type> step(state_type<P>& s)
    {
        if(s.invalid_problem)
            return detail::rejected_step<scalar_type>(s);
        const int n = static_cast<int>(s.x.size());

        const scalar_type inner_grad_tol = s.opts.inner_gradient_tolerance;
        const std::uint32_t inner_max = s.opts.inner_max_iterations;
        const scalar_type feas_progress = s.opts.feasibility_progress;
        const scalar_type con_tol = s.constraint_tolerance_in_force;

        // Re-seed the subproblem's self-references at the TOP of every step, including a resume step in the middle of
        // an inner solve. The outer-state pointers (bounds, multipliers, penalty) address state fields that a memberwise
        // move relocates, so they must be refreshed against the live state before the inner solve dereferences them;
        // the buffer pointers and the subproblem's own address live in the heap node and survive a move. A solver
        // moved between two chunks of the same inner solve thus resumes on freshly re-seeded pointers.
        using active_subproblem = typename state_type<P>::active_subproblem;
        constexpr bool lift_equalities_only = state_type<P>::lift_equalities_only;
        auto& ctx = *s.ctx;
        if(!ctx.sub_storage.has_value())
            ctx.sub_storage.emplace();
        {
            active_subproblem& sp = *ctx.sub_storage;
            sp.outer = s.problem;
            sp.dim = n;
            sp.lo = &s.lower;
            sp.hi = &s.upper;
            sp.lam_eq = &s.lambda_eq;
            sp.lam_ineq = &s.lambda_ineq;
            sp.pen = &s.mu;
            sp.c_all_buf = &ctx.c_all_buf;
            sp.J_all_buf = &ctx.J_all_buf;
            sp.g_tmp_buf = &ctx.g_tmp_buf;
            sp.shift_eq_buf = &ctx.shift_eq_buf;
            sp.shift_ineq_buf = &ctx.shift_ineq_buf;
            sp.start_gradient_inf = &s.start_gradient_inf;
            sp.neq = s.n_eq;
            sp.nineq = s.n_ineq;
        }

        // Adaptive inner stopping tolerance (Conn-Gould-Toint 1991; N&W Algorithm 17.4). omega_k is seeded once per
        // inner solve and held fixed across that solve's chunks, so every chunk gates the inner solver on the same
        // threshold and the inner convergence verdict fires at the same inner iteration regardless of chunk boundaries.
        // It is updated by the two-branch schedule at the end of a COMPLETED outer iteration (below): tightening
        // multiplicatively on multiplier updates and re-deriving from the penalty regime on penalty reductions.
        // omega_0 = eta * mu^alpha and, since mu < 1, every subsequent update strictly shrinks omega -- so omega_k -> 0
        // (floored at inner_grad_tol) even when the penalty parameter is pinned across multiplier-only outer
        // iterations. CGT 1991 §3 prescribes alpha >= 0.9 to couple the inner and outer iterations meaningfully.
        if(!s.inner_active && !s.omega.has_value())
            s.omega = s.opts.inner_tolerance_eta * std::pow(s.mu, s.opts.inner_tolerance_alpha);

        if(!s.inner_active)
        {
            // Evaluate constraints at the current outer iterate (hoisted
            // scratch). These feed the constraint_violation reported on the
            // resume ticks of this inner solve, during which s.x does not move.
            {
                const int m = s.n_eq + s.n_ineq;
                auto& c_all = s.ctx->c_all_outer_buf;
                if(m > 0)
                    s.problem->constraints(s.x, c_all);
                s.c_eq = c_all.head(s.n_eq);
                s.c_ineq = c_all.tail(s.n_ineq);
            }

            ctx.inner_solve_opts = inner_solve_options(inner_max, std::max(*s.omega, inner_grad_tol), s.scaling_mode);

            // Conn, Gould and Toint (1991) section 3 prescribe a fresh inner state after each penalty reduction, since the
            // curvature pairs of the previous penalty's augmented Lagrangian are stale; a multiplier-only update warm-starts.
            const bool warm_start_requested = s.opts.warm_start_inner;
            const bool mu_changed = s.mu_at_last_inner_solve.has_value()
                                    && *s.mu_at_last_inner_solve != s.mu;
            const bool warm_start = warm_start_requested && !mu_changed;
            if(!ctx.inner_solver.has_value())
                ctx.inner_solver.emplace(*ctx.sub_storage, s.x, ctx.inner_solve_opts, detail::rebound_options<typename state_type<P>::rebound_inner::options_type>(s.opts.inner_opts));
            else if(warm_start)
                ctx.inner_solver->reset(s.x);
            else
                ctx.inner_solver->reset_clear(s.x);
            if(!s.start_gradient_inf)
                s.start_gradient_inf = std::numeric_limits<scalar_type>::quiet_NaN();
            s.mu_at_last_inner_solve = s.mu;

            // Arm the chunk state machine for this inner solve. The inner
            // solver's iteration counter was just reset to zero by the
            // emplace / reset / reset_clear above, so inner_iters_done starts
            // at zero. The feasibility-first best-seen accumulator starts at
            // the +inf sentinel so the first chunk's result always wins.
            s.inner_active = true;
            s.inner_iters_done = 0;
            s.inner_evaluations_done = 0;
            s.best_inner = {solver_status::running, std::numeric_limits<scalar_type>::infinity(), std::numeric_limits<scalar_type>::infinity(), std::numeric_limits<scalar_type>::infinity()};
            s.best_inner_x = s.x;
        }

        // Advance the inner solve by a bounded chunk. The per-call budget is
        // clamped to (inner_max - inner_iters_done) so the accumulated inner
        // iteration count never overshoots inner_max_iterations: a small chunk
        // lands EXACTLY on the budget rather than overrunning it, which is
        // what makes the terminal iterate (and therefore the whole outer
        // trajectory) identical for every chunk size.
        const std::uint32_t inner_chunk =
            std::max<std::uint32_t>(1, s.opts.inner_chunk);
        const std::uint32_t remaining = (s.inner_iters_done < inner_max)
            ? (inner_max - s.inner_iters_done) : std::uint32_t(0);
        const std::uint32_t chunk = std::min(inner_chunk, remaining);
        const std::uint32_t prev_inner = s.inner_iters_done;
        auto inner_result = ctx.inner_solver->step_n(chunk, ctx.inner_solve_opts);
        s.inner_iters_done = inner_result.iterations;
        // The inner count restarts with each fresh inner solve and includes its init or reset calls.
        s.evaluations += inner_result.function_evaluations - s.inner_evaluations_done;
        s.inner_evaluations_done = inner_result.function_evaluations;
        s.last_inner_advance = s.inner_iters_done - prev_inner;

        // Accumulate the feasibility-first best-seen inner iterate across
        // chunks, folding each chunk's best with detail::run_solve_loop's own
        // comparator so the extracted solution equals a single full-budget
        // solve's. The inner driver reports the best over each chunk (seeded
        // from where the prior chunk left off); folding those recovers the
        // best over the whole solve, and the final chunk's status certifies its
        // iterate exactly when the single solve's would. The subproblem has no rows, so only its box separates two chunks.
        {
            constexpr scalar_type inner_feas_tol = augmented_lagrangian_defaults<scalar_type>::inner_feasibility_tolerance;
            const scalar_type inner_box = detail::box_violation_inf<scalar_type, N>(inner_result.x, s.lower, s.upper);
            const detail::iterate_rank<scalar_type> inner_rank{inner_result.status, inner_result.objective_value, inner_result.constraint_violation, inner_box};
            if(detail::is_better(inner_rank, s.best_inner, inner_feas_tol))
            {
                s.best_inner = inner_rank;
                s.best_inner_x = inner_result.x;
            }
        }

        // budget_exhausted means the chunk ran out before the inner solve
        // reached convergence or its own iteration budget: more chunks are
        // needed. Return a bounded null step now and resume on the next call.
        // The null step reports the (unchanged) current iterate with an
        // infinite gradient norm and no KKT residual so the outer convergence
        // gate cannot fire mid-inner-solve. Any other terminal status -- a
        // convergence verdict, or max_iterations once the clamp lands the
        // accumulated count on inner_max_iterations -- completes the solve.
        const scalar_type held_violation = detail::primal_feasibility_inf(s.c_eq, s.c_ineq);
        if(inner_result.status == solver_status::budget_exhausted)
            return detail::held_step(s.f, held_violation, s.x.norm());

        s.inner_active = false;
        // An inner solve that latched at its start met a non-finite value at this iterate, which it cannot step from.
        if(inner_result.status == solver_status::non_finite_evaluation && s.inner_iters_done == 0)
            return detail::held_step(s.f, held_violation, s.x.norm(), solver_status::non_finite_evaluation);

        scalar_type f_old = s.f;
        Eigen::Vector<scalar_type, N> x_old = s.x;
        const scalar_type f_trial = detail::counted_value<scalar_type>(s.evaluations, *s.problem, s.best_inner_x);
        {
            const int m = s.n_eq + s.n_ineq;
            auto& c_all = s.ctx->c_all_outer_buf;
            if(m > 0)
                s.problem->constraints(s.best_inner_x, c_all);
            if(!std::isfinite(f_trial) || !c_all.allFinite())
            {
                const bool tightened = tighten_penalty(s);
                return detail::held_step(s.f, held_violation, s.x.norm(), tightened ? std::nullopt : std::optional{solver_status::non_finite_evaluation});
            }
            s.x = s.best_inner_x;
            s.f = f_trial;
            s.c_eq = c_all.head(s.n_eq);
            s.c_ineq = c_all.tail(s.n_ineq);
        }

        // step_result.constraint_violation reports primal feasibility at the
        // L-infinity norm: max(||c_eq||_inf, ||max(-c_ineq, 0)||_inf). The
        // single-scalar form is scale-invariant per CGT 1991 Section 3 and
        // dimensionally consistent with kkt_residual (N&W 2e Definition 12.1).
        // augmented_lagrangian adopts this convention via the combined
        // measure; the outer-loop multiplier update machinery
        // (Hestenes-Powell) is unaffected.
        // Reference: N&W 2e Definition 12.1 (KKT primal feasibility);
        //            Conn-Gould-Toint 1991 Section 3 (scale invariance of
        //            feasibility-progress gates).
        // Reported feasibility is always the full (equality + inequality)
        // residual. The feasibility-progress gate that drives the outer
        // multiplier/penalty update, however, must track only the
        // constraints the outer loop owns: on the AUGLAG_EQ branch the
        // inequalities are the inner solver's responsibility, so the gate
        // keys on the equality residual alone.
        scalar_type viol = detail::primal_feasibility_inf(s.c_eq, s.c_ineq);
        scalar_type gate_viol;
        if constexpr(lift_equalities_only)
        {
            const Eigen::VectorX<scalar_type> empty_ineq(0);
            gate_viol = detail::primal_feasibility_inf(s.c_eq, empty_ineq);
        }
        else
        {
            gate_viol = viol;
        }

        scalar_type step_norm = (s.x - x_old).norm();
        // An inner solve stuck at a non-finite region is a null step, and at the penalty floor it ends the solve.
        const bool failed_in_place = inner_result.status == solver_status::non_finite_evaluation && step_norm == scalar_type(0);
        const bool ends_at_penalty_floor = failed_in_place && s.mu <= s.opts.mu_min;

        // Actual augmented Lagrangian gradient norm at current iterate, and the KKT residual. For derivative-free inner
        // solvers we have no objective gradient at hand and leave the KKT residual unset; the convergence criteria then
        // fall back to gradient_norm.value_or(step_norm).
        // Reference: N&W 2e Section 12.3 / eq. 12.34 (Lagrangian stationarity); N&W 2e Section 12.1 (KKT conditions).
        scalar_type reported_grad_norm;
        std::optional<detail::kkt_parts<scalar_type>> kkt{};
        if constexpr(differentiable<P, scalar_type>)
        {
            constexpr int PD = P::problem_dimension;
            Eigen::Vector<scalar_type, N> grad_f(n);
            if constexpr(N == PD)
                s.problem->gradient(s.x, grad_f);
            else
            {
                Eigen::Vector<scalar_type, PD> g_tmp(n);
                s.problem->gradient(Eigen::Vector<scalar_type, N>(s.x), g_tmp);
                grad_f = g_tmp;
            }

            const int m = s.n_eq + s.n_ineq;
            // Materialize the constraint Jacobian and its equality / inequality row-blocks into the hoisted reporting
            // buffers (J_all reuses the inner-subproblem Jacobian buffer, free now that the inner solve is complete).
            // The row-blocks are contiguous fixed-N-column buffers so the kkt_residual / Lagrangian-gradient calls bind
            // them by Ref with no per-iteration allocation.
            if(m > 0)
                s.problem->constraint_jacobian(s.x, ctx.J_all_buf);
            ctx.J_eq_report_buf = ctx.J_all_buf.topRows(s.n_eq);
            ctx.J_ineq_report_buf = ctx.J_all_buf.bottomRows(s.n_ineq);

            // kkt_residual is instantiated with the policy's compile-time N (not fully dynamic) so its Ref parameters
            // bind grad_f (Vector<Scalar, N>) and the fixed-N-column Jacobian blocks without conversion copies, and its
            // internal Lagrangian-gradient vector is fixed-N (stack, not heap) at fixed N. Meq / Mineq stay dynamic to
            // match the runtime constraint counts.
            if constexpr(lift_equalities_only)
            {
                // AUGLAG_EQ KKT residual. The equality multipliers are the
                // outer Hestenes-Powell estimates (s.lambda_eq); the
                // inequality multipliers live in the inner constrained
                // solver's dual (state().y_dual), snapshotted into the hoisted
                // mu_ineq buffer with no sign flip (the inner dual already
                // uses the argmin c_ineq >= 0 convention). The reported
                // gradient norm is the stationarity leg of the ORIGINAL
                // Lagrangian, not the equality-augmented objective, since the
                // inequalities are now carried by mu_ineq rather than folded
                // into the penalty.
                //
                // Reference: N&W 2e Definition 12.1 / eq. 12.34; Bertsekas
                //            1982 Section 4.2 (partial elimination).
                ctx.mu_ineq_buf = ctx.inner_solver->state().y_dual;
                Eigen::Vector<scalar_type, N> grad_L = grad_f;
                if(s.n_eq > 0)
                    grad_L.noalias() -= ctx.J_eq_report_buf.transpose() * s.lambda_eq;
                if(s.n_ineq > 0)
                    grad_L.noalias() -= ctx.J_ineq_report_buf.transpose() * ctx.mu_ineq_buf;
                reported_grad_norm = grad_L.norm();
            }
            else
            {
                // In-place Lagrangian-gradient reporting into a fixed-N stack
                // vector (the return-by-value wrapper is avoided so nothing
                // heap-allocates on the completed-outer-iteration path).
                Eigen::Vector<scalar_type, N> aug_grad = grad_f;
                detail::augmented_lagrangian_gradient_inplace(aug_grad, ctx.J_eq_report_buf, ctx.J_ineq_report_buf, s.c_eq, s.c_ineq, s.lambda_eq, s.lambda_ineq, s.mu, ctx.shift_eq_buf, ctx.shift_ineq_buf);
                reported_grad_norm = aug_grad.norm();
            }
            // The outer multipliers are a first-order update that lags the inner solve, so the claim is judged, as in the
            // SQP solvers, on least-squares multipliers fitted at the committed point.
            detail::compute_kkt_multipliers_active_set<scalar_type, N, Eigen::Dynamic, Eigen::Dynamic>(
                grad_f, ctx.J_eq_report_buf, ctx.J_ineq_report_buf, s.c_ineq, s.x, s.lower, s.upper, ctx.kkt_ws, ctx.multiplier_fit_buf.head(s.n_eq), ctx.multiplier_fit_buf.tail(s.n_ineq));
            kkt = detail::kkt_residual<scalar_type, N, Eigen::Dynamic, Eigen::Dynamic>(
                grad_f, ctx.J_eq_report_buf, ctx.J_ineq_report_buf, ctx.multiplier_fit_buf.head(s.n_eq), ctx.multiplier_fit_buf.tail(s.n_ineq), s.c_eq, s.c_ineq, s.x, s.lower, s.upper);
        }
        else
        {
            reported_grad_norm = step_norm;
        }

        // K&W Algorithm 10.2 / N&W Algorithm 17.4:
        // Conn, Gould & Toint (1991) recommend updating multipliers only
        // when sufficient feasibility progress is observed, and decreasing
        // the penalty parameter otherwise. The inner stopping tolerance
        // omega_k follows the same two-branch split: tighten on the
        // multiplier-update (success) branch, re-derive from the new penalty
        // on the penalty-reduction (failure) branch.
        if(gate_viol < feas_progress * s.prev_viol || s.outer_iter == 0)
        {
            if constexpr(lift_equalities_only)
            {
                // AUGLAG_EQ (Bertsekas 1982 Section 4.2 partial elimination):
                // the outer method of multipliers owns the equalities only.
                // Update lambda_eq alone (Hestenes-Powell); the inequality
                // multipliers live in the inner constrained solver's dual.
                // Passing a fresh empty vector as the inequality-multiplier
                // argument leaves the real s.lambda_ineq untouched (the
                // inequality loop iterates over the empty vector's size).
                Eigen::VectorX<scalar_type> empty_ineq(0);
                detail::update_multipliers(
                    s.lambda_eq, empty_ineq, s.c_eq, empty_ineq, s.mu);
            }
            else
            {
                detail::update_multipliers(
                    s.lambda_eq, s.lambda_ineq, s.c_eq, s.c_ineq, s.mu);
            }

            // Success branch: penalty is pinned, so tighten the inner
            // tolerance multiplicatively (mu < 1). This is what drives
            // omega_k -> 0 across multiplier-only outer iterations, where
            // the from-scratch mu^alpha form would sit flat forever.
            s.omega = *s.omega * std::pow(s.mu, s.opts.inner_tolerance_alpha);
        }
        else
            tighten_penalty(s);
        s.prev_viol = gate_viol;

        ++s.outer_iter;

        return step_result<scalar_type>{
            .objective_value = s.f,
            .gradient_norm = reported_grad_norm,
            .step_size = step_norm,
            .objective_change = s.f - f_old,
            .improved = s.f < f_old || viol < con_tol,
            .is_null_step = failed_in_place,
            .constraint_violation = viol,
            .x_norm = s.x.norm(),
            .kkt_residual = kkt ? std::optional{kkt->residual} : std::nullopt,
            .kkt_primal_residual = kkt ? std::optional{kkt->primal} : std::nullopt,
            .policy_status = ends_at_penalty_floor ? std::optional{solver_status::non_finite_evaluation} : std::nullopt,
        };
    }

    // The failure branch, taken by an infeasible or a non-finite outer trial: omega is re-derived from the tighter
    // penalty, not carried over from a regime where it may be unreachable. False once the penalty is at its floor.
    template <typename P>
    static bool tighten_penalty(state_type<P>& s)
    {
        const bool tightened = s.mu > s.opts.mu_min;
        s.mu = std::max(s.mu * s.opts.mu_decrease, s.opts.mu_min);
        s.omega = s.opts.inner_tolerance_eta * std::pow(s.mu, s.opts.inner_tolerance_alpha);
        return tightened;
    }

    // The inner solve is gated on its KKT residual, which every supported inner solver reports as the stationarity of its
    // subproblem (for the moving-asymptotes family, the projected inner-KKT residual of its dual solve): the omega_k -> 0
    // quantity of the outer schedule, where the raw gradient norm would be the wrong measure.
    static solver_options<default_convergence<scalar_type>> inner_solve_options(std::uint32_t max_iterations, scalar_type gradient_threshold, stationarity_scaling_mode mode)
    {
        solver_options<default_convergence<scalar_type>> opts;
        opts.max_iterations = max_iterations;
        opts.stationarity_scaling = mode;
        auto& criteria = opts.convergence.criteria;
        std::get<gradient_tolerance_criterion<scalar_type>>(criteria).threshold = gradient_threshold;
        std::get<objective_tolerance_criterion<scalar_type>>(criteria).threshold = augmented_lagrangian_defaults<scalar_type>::inner_stall_threshold;
        std::get<step_tolerance_criterion<scalar_type>>(criteria).threshold = augmented_lagrangian_defaults<scalar_type>::inner_stall_threshold;
        return opts;
    }

    template <typename P>
    solver_status reset(state_type<P>& s, Eigen::Ref<const Eigen::Vector<scalar_type, N>> x0)
    {
        s.invalid_problem = detail::constraint_rows_changed(*s.problem, s.n_eq, s.n_ineq);
        if(s.invalid_problem)
            return solver_status::invalid_problem;
        s.x = x0;
        s.f = detail::counted_value<scalar_type>(s.evaluations, *s.problem, x0);
        {
            const int m = s.n_eq + s.n_ineq;
            auto& c_all = s.ctx->c_all_outer_buf;
            if(m > 0)
                s.problem->constraints(x0, c_all);
            s.c_eq = c_all.head(s.n_eq);
            s.c_ineq = c_all.tail(s.n_ineq);
        }
        s.outer_iter = 0;
        // Abandon any mid-chunk inner solve. The inner solver, its algorithm state (e.g. compact_lbfgs curvature pairs) and the
        // subproblem storage are kept and warm-restarted at x0, so a warm per-tick reset is reconstruction-free and allocation-free.
        s.inner_active = false;
        s.last_inner_advance = 0;
        // The adaptive inner tolerance is re-seeded from the current penalty regime, and the start gradient recaptured, on the next step.
        s.omega.reset();
        s.start_gradient_inf.reset();
        return detail::latch_status(s);
    }

    template <typename P>
    solver_status reset_clear(state_type<P>& s,
                              Eigen::Ref<const Eigen::Vector<scalar_type, N>> x0)
    {
        const solver_status status = reset(s, x0);
        if(status != solver_status::running)
            return status;
        s.lambda_eq.setZero();
        s.lambda_ineq.setZero();
        s.mu = s.opts.mu_init;
        s.prev_viol = detail::constraint_violation(s.c_eq, s.c_ineq);
        s.mu_at_last_inner_solve.reset();
        // Full teardown: unlike the state-preserving reset(), reset_clear()
        // discards ALL algorithm state, so the subproblem view and the inner
        // solver are dropped and rebuilt from scratch on the next step().
        if(s.ctx)
        {
            s.ctx->sub_storage.reset();
            s.ctx->inner_solver.reset();
        }
        return status;
    }
};

}

#endif
