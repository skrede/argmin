# RT-safety matrix

This page states, per shipped solver and driver, what real-time (RT) guarantees
argmin makes and — for every "yes" — either names the test or CI artifact that proves it or
marks the claim as argued from reasoning with nothing standing behind it. A property that does
not hold as an intrinsic guarantee is stated as a reasoned exclusion, not dressed up as a "yes".
The discipline is deliberate: a "yes" whose strength a reader cannot see would export a false
guarantee to a downstream worst-case-execution-time budget. The honest "no" cells, the "yes"
cells marked argued, and the reasoned exclusions are what make the rest of the table trustworthy.

argmin is a passive RT kernel: it owns no thread, scheduler, timer, or loop. The caller
owns scheduling. Every property below is a *local* property argmin achieves on its own,
with no dependency on any consumer. The stack-wide contract this table feeds lives in
the ctrlpp/plexus real-time coordination charter (`STACK-RT-SAFETY-CONTRACT.md`); publish
argmin rows against the same ratified column set. That contract is still a living document
and has not frozen its schema, so the column set is agreed rather than final.

## What each column means

- **allocation-free?** — no heap allocation on the warm-started steady-state `step()` at a
  fixed compile-time dimension `N`, as measured by the un-blinded allocation-counting gate
  (a global `operator new`/`delete` counter plus `malloc` interposition, armed over a
  warm-reset window after a warm-up solve). A "yes" here is certified by a gate registered
  in **zero mode** (fails the build if a single allocation fires on an armed step); a "no"
  citing a **witness-mode** gate reports the measured steady-state count without asserting
  zero. Allocation-freedom is a property of the *policy at fixed `N`*, not of the driver.
- **bounded-iterations?** — the solve terminates in a finite iteration count: every loop,
  outer and inner, carries a cap, so no path can spin unboundedly. The outer loop honors
  `max_iterations`; each inner leaf loop carries a documented cap (line search ≤ 40
  evaluations, NNLS ≤ 3n, Steihaug-CG ≤ 2·(n+m), feasibility restoration ≤ 10 steps). Those
  bounds are *configured*, not static: the NNLS `3n` cap is hard-coded, but the other three
  are option defaults a caller may raise, and a caller that raises one raises its own
  worst-case bound with it. This is still a usable real-time property — a real-time
  integrator pins its options at the configuration it ships, and at that configuration each
  default cap is a real bound. The column separates two claims a single verdict used to
  conflate. Where a policy runs one of the intrinsic inner leaves, a test drives that leaf to
  its cap and asserts it surfaces an honest non-converged status rather than a silent accept,
  so the cell is **gated** on that cap-hit behavior. Where the only bound is a caller-set
  budget — the drivers, the moving-asymptotes / derivative-free / stochastic families, and the
  augmented-Lagrangian inner solve — or a single bounded step with no inner iterative leaf
  (`lm`, `projected_gn`), there is no intrinsic cap to gate: the honest verdict is *not
  intrinsically bounded*, rendered as a reasoned exclusion. See "Bounded iterations: an
  intrinsic cap or a caller's budget" below.
- **wall-clock-free?** — the `step()` path reads no wall clock. This falls out of the
  **driver type**: `step_budget_solver` and `stepper` never include `<chrono>`, so a
  translation unit that budgets purely by iterations cannot transitively acquire the clock.
  The clock-bearing `time_budget_solver` / `step_and_time_budget_solver` are the only drivers
  that read a clock, and only there. Three probe translation units — one including the two
  drivers, one including every policy, one calling every QP solver — are scanned with the
  compiler's own dependency dump,
  which fails if `<chrono>` appears anywhere in the transitive include graph. The scan reads
  the real include set rather than a guard macro, and it walks the graph rather than the
  literal include lines, so a header that reaches a clock indirectly is caught. The probes are
  separate so that each claim fails on its own evidence rather than on the other's.
- **exceptions-off-clean?** — compiles *and links* under `-fno-exceptions -fno-rtti` at the
  C++20 floor: no `throw`, no `dynamic_cast`/`typeid`. A header parse is not enough to show
  this, and the reason is the same one that makes the probe work: in an *uninstantiated*
  template body neither construct is diagnosed at all, so a syntax-only check over these
  headers would pass with live throw sites still in them. The instantiation probe therefore
  drives every RT-claimed policy, and every driver, through concrete `init()` / `step()` /
  `solve()` / `reset()` bodies and links the result. Anything the probe does not instantiate
  it does not gate, so the probe covers the whole claimed surface rather than a sample of it:
  each policy is driven through the step-budget driver, and each driver is driven with both a
  constrained and an unconstrained policy.
- **deterministic(seeded)?** — identical inputs (and, for the stochastic policies, an
  identical seed) reproduce the same trajectory bit-for-bit *on a fixed target*. The SQP /
  L-BFGS-B / LM / Gauss-Newton / MMA families carry no RNG; the CMA-ES and ISRES families take
  an injectable, seed-deterministic RNG. Where the claim rests on a policy or a QP solver
  carrying no RNG, a probe translation unit including those policies, or calling those solvers,
  is scanned for one: no `<random>` in the
  transitive include graph, and no RNG facility named in any argmin header that graph reaches.
  The second half is not redundant — `<cstdlib>` is reachable in every build, so `rand()` is
  always callable, and a hand-rolled generator needs no header at all. `cobyla` is the
  exception and is excluded from that scan: it jitters degenerate geometry steps with a
  self-contained linear congruential generator (inherited from the NLopt/SGJ line), seeded
  from the problem dimensions. It reproduces, but it reproduces *because of how it is seeded*
  rather than because there is no generator in it, so it cannot ride the no-RNG scan. Its cell
  is instead gated on a reset-reproducibility test: the test drives the policy, resets it, and
  asserts the post-reset trajectory is bit-for-bit identical — `reset()` re-seeds the generator
  to the same function of the (unchanged) problem dimensions. This
  column is a per-policy property; what is and is not guaranteed once you cross an
  architecture or an instantiation boundary is a different question, and it is answered by the
  tiered claim in [Determinism](determinism.md).
- **evidence** — for a gated cell, the named artifact proving the "yes"; for an argued cell or
  a reasoned exclusion, the reasoning it rests on, published next to the claim rather than left
  implicit. Alloc
  gates run under the ctest label `alloc-gate` (CI job *labeled instruments (alloc-gate,
  oracle-pin)*). The exceptions-off probe is `argmin_no_exceptions_probe` (for the QP solvers
  `qp_no_exceptions_probe`), which also runs under the standards matrix; that matrix builds and tests at C++20 and C++23 as two separate
  legs (CI jobs *c++20 (build + ctest)* and *c++23 (build + ctest)*).

### Gated, argued, and reasoned exclusion

Every cell in the tables below wears its strength on its face, and the distinction is the point
of the table rather than a caveat on it. Three renderings appear:

- **yes** *(gated)* — a named check stands behind the claim and turns red if the claim stops
  being true. The artifact is named in the evidence column, it exists, and a named CI job
  runs it.
- yes *(argued)* — the claim rests on reasoning with no artifact behind it. It is a claim the
  maintainers believe and have stated their grounds for, but nothing fails if it silently
  becomes false.
- not intrinsically bounded *(reasoned exclusion)* — a non-"yes" verdict, distinct from both of
  the above and from a "no". The property does not hold as an intrinsic guarantee, and the cell
  says why in the evidence column. It is deliberately not a "yes" of any kind: minting a "yes"
  for it would export a guarantee nothing stands behind, which is the failure the whole table
  refuses. This rendering carries no gate because there is nothing intrinsic to gate.

A gated cell is a property this repository defends on every commit; an argued cell is one you
may wish to re-verify against your own configuration; a reasoned exclusion is one you should
not assume at all. A reader budgeting worst-case execution time must treat the three
differently.

### Bounded iterations: an intrinsic cap or a caller's budget

"Bounded iterations" is not one property but two, and the `bounded-iterations?` column keeps
them apart. An iterative optimizer's outer step count to a tolerance depends on the problem's
conditioning — it is data-dependent, with no a-priori bound. What *is* intrinsically bounded is
the inner leaf work: line search, NNLS, Steihaug-CG, and feasibility restoration each carry a
documented per-step cap, and a policy that runs one of those leaves earns a **gated** cell —
the gate drives the leaf to its cap and asserts it reports an honest non-converged status
instead of silently accepting.

Everything else in the column is bounded only by a number the caller chose. The four drivers,
the derivative-free (`bobyqa`, `cobyla`) and moving-asymptotes (`mma`, `gcmma`,
`ccsa_quadratic`) and stochastic-global (`cmaes`, `isres`) families, and `augmented_lagrangian`
(whose outer step delegates to an inner solver's budget) all terminate only when a self-set
`maxfun` / `maxiter` / `max_iterations` budget runs out. `lm` and `projected_gn` take a single
bounded step per iteration with no inner iterative leaf at all. None of these has an intrinsic
cap, so none is gated: they render as a reasoned exclusion. Gating them would assert only that
the caller's own budget binds — a check that cannot fail, and a check that cannot fail, trusted
as evidence, is worse than none: it launders an unverified claim as a verified one. That is the
precise failure this table exists to refuse, so these cells state the honest verdict instead —
*not intrinsically bounded* — rather than a "yes" gated by nothing.

## Drivers

Driver rows carry the taxonomy properties; the `allocation-free?` and `deterministic?`
cells are inherited from whichever policy is plugged in (see the policy rows). All four
satisfy the behavioral solving concepts, so solver groups and benchmark adapters stay
uniform across driver choices.

Both tables below are rendered from the checked-in cell data file
`scripts/rt_matrix_cells.json` by `scripts/rt_matrix.py`. A hand edit between the generated
markers is overwritten by the next render, so a correction to a claim, its class, or its
evidence belongs in the data file. Everything outside the markers — the column legend, the
scope argument below, and the footnotes — is hand-written analysis and is never generated.

<!-- BEGIN GENERATED: drivers -->
| module | allocation-free? | bounded-iterations? | wall-clock-free? | exceptions-off-clean? | deterministic(seeded)? | evidence |
|---|---|---|---|---|---|---|
| `step_budget_solver` | per policy | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | per policy | the driver bound is the caller's budget / max_iterations option default -- a uniform runner property, not a per-solver intrinsic cap; runner_chrono_freedom_scan (GCC/Clang only); runner_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe (the probe drives every policy through this driver) |
| `stepper` | per policy | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | per policy | the driver bound is the caller's budget / max_iterations option default -- a uniform runner property, not a per-solver intrinsic cap; runner_chrono_freedom_scan (GCC/Clang only); runner_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe (the probe drives this driver through step(), solve()/reset() on a constrained and an unconstrained policy) |
| `time_budget_solver` | per policy | not intrinsically bounded *(reasoned exclusion)* | no (adds a steady_clock deadline; owns the wall-time reporting) | **yes** *(gated)* | no (the termination point is wall-clock-dependent) | the driver bound is the caller's budget / max_iterations option default -- a uniform runner property, not a per-solver intrinsic cap; argmin_no_exceptions_probe (the probe drives this driver through step(), solve()/reset() on a constrained and an unconstrained policy); c++20 (build + ctest); c++23 (build + ctest) |
| `step_and_time_budget_solver` | per policy | not intrinsically bounded *(reasoned exclusion)* | no (both caps; whichever fires first) | **yes** *(gated)* | no (the termination point is wall-clock-dependent) | the driver bound is the caller's budget / max_iterations option default -- a uniform runner property, not a per-solver intrinsic cap; argmin_no_exceptions_probe (the probe drives this driver through step(), solve()/reset() on a constrained and an unconstrained policy); c++20 (build + ctest); c++23 (build + ctest) |
<!-- END GENERATED: drivers -->

## Policies

Every "yes" in the `allocation-free?` column below names a zero-mode gate. The SQP zero-mode
gates certify the **warm-started pre-convergence RT operating regime** (bounded per-tick
steps, never idling); see the footnotes for the two characterized off-hot-loop residuals, and
"Scope of the allocation-free claim" below for the size bounds these gates hold in.

<!-- BEGIN GENERATED: policies -->
| module | allocation-free? | bounded-iterations? | wall-clock-free? | exceptions-off-clean? | deterministic(seeded)? | evidence |
|---|---|---|---|---|---|---|
| `kraft_slsqp` | **yes** *(gated)* (fixed N, up to 48 variables left free by the equality rows, 47 when infeasible linearized constraints send a step to the recovery QP, which has one variable more; gated to 84 rows on 124 variables; dynamic n up to 89 variables on the NMPC layout n = 3h + 2: at 92 the elimination's reduced bound-row product exceeds Eigen's 128 KiB stack limit and allocates; gated at 62 variables before and at the solution, on a null step and in a loop whose active inequality rows change) | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | sqp_alloc_gate_kraft (zero-allocation assertion over the armed steady-state window); sqp_alloc_gate_first_solve_half_box (zero-allocation assertion over the first solve after construction, on a box with infinite entries); kraft_slsqp steps without heap allocation at 48 and 84 equality rows (warm-reset ticks whose armed step runs LSEI at 48 rows on 48 variables and at 84 rows on 124); kraft_slsqp steps on a 62-variable pendulum without heap allocation (ctrlpp's 2/1 NMPC pendulum at horizon 20 at dynamic n; three armed steps after a warm-up from the start, each a real iteration); kraft_slsqp steps at the solution of a 62-variable pendulum without heap allocation (five ticks, each resetting to the solution unarmed and taking one armed step that solves the QP and runs the line search); kraft_slsqp takes a null step at 62 dynamic variables without heap allocation (three ticks, each resetting to a solved start where the QP direction is zero and taking one armed step, the first right after construction); kraft_slsqp runs a rate-limited 62-variable loop without heap allocation (ctrlpp's du_max rows on the pendulum at horizon 20 at dynamic n; a twelve-tick closed loop, every step armed from the first after construction, and the number of active rate rows changes along it); labeled instruments (alloc-gate, oracle-pin); line search exhaustion surfaces a null step rather than a silent accept; nnls exhaustion returns mode 3 rather than a silent accept; restoration exhaustion returns max_iter_reached rather than a silent accept; c++20 (build + ctest); c++23 (build + ctest); policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `filter_slsqp` | **yes** *(gated)* (fixed N, up to 48 variables left free by the equality rows, 47 when infeasible linearized constraints send a step to the recovery QP, which has one variable more; gated to 84 rows on 124 variables; dynamic n up to 89 variables on the NMPC layout n = 3h + 2: at 92 the elimination's reduced bound-row product exceeds Eigen's 128 KiB stack limit and allocates; gated at 62 variables before and at the solution, on a null step, through a restoration and in a loop whose active inequality rows change) [^restore] | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | sqp_alloc_gate_filter_slsqp (zero-allocation assertion over the warm-started armed window); sqp_alloc_gate_first_solve_half_box (zero-allocation assertion over the first solve after construction, on a box with infinite entries); sqp_alloc_gate_restoration (a counting window over the policy's hybrid restoration on its own state, entered from an infeasible start where the L1 leaf exhausts its budget and the feasibility QP runs); sqp_alloc_gate_degenerate_vertex (warm-reset ticks at a degenerate vertex, including the steps that enter restoration in an -O3 -march=native build); filter_slsqp steps without heap allocation at 48 and 84 equality rows (warm-reset ticks whose armed step runs LSEI at 48 rows on 48 variables and at 84 rows on 124); filter_slsqp steps on a 62-variable pendulum without heap allocation (ctrlpp's 2/1 NMPC pendulum at horizon 20 at dynamic n; three armed steps after a warm-up from the start, each a real iteration); filter_slsqp steps at the solution of a 62-variable pendulum without heap allocation (five ticks, each resetting to the solution unarmed and taking one armed step that solves the QP and runs the line search); filter_slsqp takes a null step at 62 dynamic variables without heap allocation (three ticks, each resetting to a solved start where the QP direction is zero and taking one armed step, the first right after construction); filter_slsqp runs a rate-limited 62-variable loop without heap allocation (ctrlpp's du_max rows on the pendulum at horizon 20 at dynamic n; a twelve-tick closed loop, every step armed from the first after construction, and the number of active rate rows changes along it); filter_slsqp restores feasibility at 62 dynamic variables without heap allocation (three ticks from construction on, each resetting to a start whose every line-search trial is non-finite, so the armed step runs the hybrid restoration through its feasibility QP); labeled instruments (alloc-gate, oracle-pin); line search exhaustion surfaces a null step rather than a silent accept; nnls exhaustion returns mode 3 rather than a silent accept; restoration exhaustion returns max_iter_reached rather than a silent accept; c++20 (build + ctest); c++23 (build + ctest); policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `nw_sqp` | **yes** *(gated)* (fixed N; dynamic n up to 128 variables per step: from 129 (131 on the NMPC layout n = 3h + 2) the active-set subproblem's reduced-space matrix products exceed Eigen's 128 KiB stack limit and allocate; gated at 62 variables before and at the solution, on a null step and in a loop whose active inequality rows change) | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | sqp_alloc_gate_nw (zero-allocation assertion over the fixed-N steady-state window; the inner active-set solves in that window run the always-on terminal KKT verification and the equality-projection rank screen, so both are covered without a separate gate); sqp_alloc_gate_first_solve_phase1 (zero-allocation assertion over the first solve after construction, from a start whose first QP takes the active-set phase-1 projection); sqp_alloc_gate_first_solve_half_box (zero-allocation assertion over the first solve after construction, on a box with infinite entries); qp_escalation_allocation_probe (no armed gate window reaches the escalated pivoted equality projection, which runs only on rank-deficient or inconsistent equality rows; this probe arms a counting window over that path on a degenerate input); nw_sqp steps on a 62-variable pendulum without heap allocation (ctrlpp's 2/1 NMPC pendulum at horizon 20 at dynamic n; three armed steps after a warm-up from the start, each a real iteration); nw_sqp steps at the solution of a 62-variable pendulum without heap allocation (five ticks, each resetting to the solution unarmed and taking one armed step that solves the QP and runs the line search); nw_sqp takes a null step at 62 dynamic variables without heap allocation (three ticks, each resetting to a solved start where the QP direction is zero and taking one armed step, the first right after construction); nw_sqp runs a rate-limited 62-variable loop without heap allocation (ctrlpp's du_max rows on the pendulum at horizon 20 at dynamic n; a twelve-tick closed loop, every step armed from the first after construction, and the number of active rate rows changes along it); labeled instruments (alloc-gate, oracle-pin); line search exhaustion surfaces a null step rather than a silent accept; nnls exhaustion returns mode 3 rather than a silent accept; c++20 (build + ctest); c++23 (build + ctest); policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `filter_nw_sqp` | **yes** *(gated)* (fixed N; dynamic n up to 128 variables per step: from 129 (131 on the NMPC layout n = 3h + 2) the active-set subproblem's reduced-space matrix products exceed Eigen's 128 KiB stack limit and allocate; gated at 62 variables before and at the solution, on a null step, through a restoration and in a loop whose active inequality rows change) [^restore] | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | sqp_alloc_gate_filter_nw (zero-allocation assertion over the fixed-N steady-state window; the inner active-set solves in that window run the always-on terminal KKT verification and the equality-projection rank screen, so both are covered without a separate gate); sqp_alloc_gate_first_solve_phase1 (zero-allocation assertion over the first solve after construction, from a start whose first QP takes the active-set phase-1 projection); sqp_alloc_gate_first_solve_half_box (zero-allocation assertion over the first solve after construction, on a box with infinite entries); qp_escalation_allocation_probe (no armed gate window reaches the escalated pivoted equality projection, which runs only on rank-deficient or inconsistent equality rows; this probe arms a counting window over that path on a degenerate input); sqp_alloc_gate_restoration (a counting window over the policy's hybrid restoration on its own state, entered from an infeasible start where the L1 leaf exhausts its budget and the feasibility QP runs); filter_nw_sqp steps on a 62-variable pendulum without heap allocation (ctrlpp's 2/1 NMPC pendulum at horizon 20 at dynamic n; three armed steps after a warm-up from the start, each a real iteration); filter_nw_sqp steps at the solution of a 62-variable pendulum without heap allocation (five ticks, each resetting to the solution unarmed and taking one armed step that solves the QP and runs the line search); filter_nw_sqp takes a null step at 62 dynamic variables without heap allocation (three ticks, each resetting to a solved start where the QP direction is zero and taking one armed step, the first right after construction); filter_nw_sqp runs a rate-limited 62-variable loop without heap allocation (ctrlpp's du_max rows on the pendulum at horizon 20 at dynamic n; a twelve-tick closed loop, every step armed from the first after construction, and the number of active rate rows changes along it); filter_nw_sqp restores feasibility at 62 dynamic variables without heap allocation (three ticks from construction on, each resetting to a start whose every line-search trial is non-finite, so the armed step runs the hybrid restoration through its feasibility QP); labeled instruments (alloc-gate, oracle-pin); line search exhaustion surfaces a null step rather than a silent accept; restoration exhaustion returns max_iter_reached rather than a silent accept; c++20 (build + ctest); c++23 (build + ctest); policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `tr_sqp` | **yes** *(gated)* [^nullspace] | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | sqp_alloc_gate_tr_sqp (zero-allocation assertion on an equality-constrained fixture); labeled instruments (alloc-gate, oracle-pin); steihaug-cg exhaustion returns max_iterations rather than a silent accept; restoration exhaustion returns max_iter_reached rather than a silent accept (the restoration inner leaf caps at 10 steps); c++20 (build + ctest); c++23 (build + ctest); policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `filter_trsqp` | **yes** *(gated)* [^restore] [^nullspace] | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | sqp_alloc_gate_filter_trsqp (zero-allocation assertion on an equality-constrained fixture); labeled instruments (alloc-gate, oracle-pin); steihaug-cg exhaustion returns max_iterations rather than a silent accept; restoration exhaustion returns max_iter_reached rather than a silent accept (the restoration inner leaf caps at 10 steps); c++20 (build + ctest); c++23 (build + ctest); policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `lbfgsb` | **yes** *(gated)* (fixed N; dynamic n per step measured allocation-free through 368 variables, the largest size measured (no allocating size found); gated at 62 variables before the solution, across a change of the free-variable count, and at the solution) | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | alloc_gate_lbfgsb (zero-allocation assertion including the bound-active generalized-Cauchy-point/subspace branch); alloc_gate_lbfgsb_line_search_failure (zero-allocation assertion across the reset-and-retry and terminal line-search-failure branches); lbfgsb steps on a 62-variable box-constrained quadratic without heap allocation (six armed steps after a warm-up from the start, the fourth from a reset to the start, so the bound-active Cauchy and subspace branch runs and the free-variable count changes inside the window; then five ticks, each resetting to the solution unarmed and taking one armed step); labeled instruments (alloc-gate, oracle-pin); L-BFGS-B line-search failure: a second consecutive failure ends the solve non-converged - lbfgsb_2; L-BFGS-B line-search failure: an empty memory terminates without a retry - lbfgsb_2; c++20 (build + ctest); c++23 (build + ctest); policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `byrd_lbfgsb` | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | alloc_gate_byrd_lbfgsb (zero-allocation assertion on the bound-active path); alloc_gate_byrd_lbfgsb_line_search_failure (zero-allocation assertion across the reset-and-retry and terminal line-search-failure branches); labeled instruments (alloc-gate, oracle-pin); L-BFGS-B line-search failure: a second consecutive failure ends the solve non-converged - byrd_lbfgsb_2; L-BFGS-B line-search failure: an empty memory terminates without a retry - byrd_lbfgsb_2; c++20 (build + ctest); c++23 (build + ctest); policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `lm` | **yes** *(gated)* [^fdjac] | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | alloc_gate_lm (zero-allocation assertion over the fixed-N steady-state window); labeled instruments (alloc-gate, oracle-pin); no inner iterative leaf; per-step work is a single bounded factorization; the outer count is the uniform caller-budget property, not an intrinsic cap; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `projected_gn` | **yes** *(gated)* [^fdjac] | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | alloc_gate_projected_gn (zero-allocation assertion on an active-bound fixture); labeled instruments (alloc-gate, oracle-pin); single projected trust-region step per iteration; no inner iterative leaf; the outer count is the caller budget; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe; projected_gn_policy: trajectory is run-to-run deterministic on a fixed target (run-to-run and post-reset bit-exactness) |
| `projected_gradient_gn` | **yes** *(gated)* [^fdjac] | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | alloc_gate_projected_gradient_gn (zero-allocation assertion on an active-bound fixture); labeled instruments (alloc-gate, oracle-pin); line search exhaustion surfaces a null step rather than a silent accept; c++20 (build + ctest); c++23 (build + ctest); policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; argmin_no_exceptions_probe (the probe drives this policy through the step-budget driver's init/step/reset); policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `augmented_lagrangian` | **yes** *(gated)* (fixed N; dynamic n over the lbfgsb inner solver per step measured allocation-free through 368 variables (the pendulum NMPC layout n = 3h + 2 at horizon 122), the largest size measured (no allocating size found); gated at 62 variables over a window that completes an inner solve, at the solution, and in a loop whose active inequality rows change) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | alloc_gate_augmented_lagrangian (zero-allocation assertion; bounded resumable inner solve, mu-change and warm-reset armed); the augmented Lagrangian over lbfgsb steps on a 62-variable pendulum without heap allocation (ctrlpp's 2/1 NMPC pendulum at horizon 20 at dynamic n; twelve armed steps after a warm-up from the start, completing the first inner solve; then five ticks, each resetting to the solution unarmed and taking one armed step); the augmented Lagrangian over lbfgsb runs a rate-limited 62-variable loop without heap allocation (ctrlpp's du_max rows on the pendulum at horizon 20 at dynamic n; a six-tick closed loop, every step armed after the first tick, which builds the inner solver, and the number of active rate rows changes along it); labeled instruments (alloc-gate, oracle-pin); the outer bound is delegated to an inner solver's caller-set budget; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe; policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `bobyqa` | not RT-claimed (no alloc gate; the derivative-free quadratic-model rebuild allocates) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | not an RT-claimed bounded-iterations guarantee; the only outer bound is a caller-set maxfun/maxiter budget, not an intrinsic leaf cap; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe (the probe drives this policy through the step-budget driver's init/step/reset); policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `cobyla` | not RT-claimed (no alloc gate) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | not an RT-claimed bounded-iterations guarantee; the only outer bound is a caller-set maxfun/maxiter budget, not an intrinsic leaf cap; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe (the probe drives this policy through the step-budget driver's init/step/reset); cobyla reset re-seeds the generator so the post-reset run is identical |
| `cmaes` | not RT-claimed (no alloc gate; stochastic population sampling allocates) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | not an RT-claimed bounded-iterations guarantee; the only outer bound is a caller-set maxfun/maxiter budget, not an intrinsic leaf cap; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe (throw sites converted to status returns); a box-only family rejects a problem with constraint rows as an invalid problem without evaluating it - box_only_families - 0 (pwq; box bounds only: a constraint row is a status return, never ignored); cmaes: one hand-derived generation pins mean, p_sigma, p_c, and sigma; cmaes: one hand-derived generation pins the rank-mu covariance C; cmaes_sampling: marsaglia_normal is bit-identical across identically-seeded odd-consumption sequences |
| `isres` | not RT-claimed (no alloc gate; stochastic) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | not an RT-claimed bounded-iterations guarantee; the only outer bound is a caller-set maxfun/maxiter budget, not an intrinsic leaf cap; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe (the probe drives this policy through the step-budget driver's init/step/reset); isres_policy: a fixed seed is bit-for-bit deterministic within one process (same process, same seed); isres_policy: determinism is seed-specific, not accidental; isres variants: a fixed seed retraces a fresh run after reset and reset_clear |
| `mma` | not RT-claimed (no alloc gate; the separable-approximation subproblem allocates) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | not an RT-claimed bounded-iterations guarantee; the only outer bound is a caller-set maxfun/maxiter budget, not an intrinsic leaf cap; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe (the probe drives this policy through the step-budget driver's init/step/reset); policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `gcmma` | not RT-claimed (no alloc gate) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | not an RT-claimed bounded-iterations guarantee; the only outer bound is a caller-set maxfun/maxiter budget, not an intrinsic leaf cap; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe (the probe drives this policy through the step-budget driver's init/step/reset); policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
| `ccsa_quadratic` | not RT-claimed (no alloc gate) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | not an RT-claimed bounded-iterations guarantee; the only outer bound is a caller-set maxfun/maxiter budget, not an intrinsic leaf cap; policy_chrono_freedom_scan (GCC/Clang only); policy_chrono_freedom_compiles; c++20 (build + ctest); c++23 (build + ctest); argmin_no_exceptions_probe (the probe drives this policy through the step-budget driver's init/step/reset); policy_rng_freedom_scan (GCC/Clang only); policy_rng_freedom_compiles |
<!-- END GENERATED: policies -->

## QP solvers

The QP solvers are neither policies plugged into a driver nor drivers
themselves, so they carry their own table. The first two rows are the dense solver at its two
instantiations. At a fixed compile-time dimension `N` every buffer and decomposition is a member
sized at construction, so the vectors-only warm-started `resolve()` control-step path allocates
nothing after setup — and that claim is gated, not asserted, by the `qp_alloc_gate_dense_admm`
zero-mode gate. At `N = Dynamic` the same solver sizes its workspace from the runtime dimensions
at construction. The polish LU, whose blocked kernels would pack above Eigen's stack limit, packs
into the solver's own reduced-KKT storage, and a new rho rebuilds the condensed matrix from Gram
blocks formed at pose, with no matrix product. Its claim is therefore bounded by size: the resolve is
allocation-free up to n = 387, m = 774 on ctrlpp's condensed tracking layout, which covers ctrlpp's
largest benchmark size (n = 300, m = 600), and a gate runs it at that size. Past the bound a
refactorization for a changed rho allocates in Eigen's blocked Cholesky, and the row says so.

The third row is the sparse solver, and its allocation column is a qualified gated `yes` scoped to
the resolve. It sizes all of its storage from the data at pose, and pose allocates. The KKT
pattern is analyzed once at pose. An adaptive-rho update writes the new diagonal into a permuted
copy of the KKT that the factorization keeps and refactors it in place. A polish on an unchanged
active set reuses its factor; on a changed set it extracts the reduced KKT from P and the active
rows of A into storage sized at pose and factors it with an in-house sparse LDL^T in the order the
iteration KKT's analysis induces, so its factor fits the storage of the iteration factor. So given
a warm pose a `resolve()` performs no pattern work and no heap allocation, rho updates and the
polish included, up to a KKT dimension `n + m` of 16384 (32768 for float); above that the rho
refactorization's scratch exceeds Eigen's stack-allocation limit, while the polish uses no stack
scratch. The plain iteration, the rho refactorization, the polish on an unchanged set and the
polish on a changing set are each held by a zero-mode gate (`qp_alloc_gate_sparse_admm_resolve`
and the three sparse ADMM resolve gates); the solver is host-tier and makes no whole-solver
real-time claim.

The last two rows are the dense active-set solver. It maps each `l <= A x <= u` row to an
equality row or to one or two inequality rows and delegates to the active-set method that
`nw_sqp` and `filter_nw_sqp` run. Its partition storage is sized at construction, so a resolve
whose partition changes allocates nothing. At a fixed `N` that is gated at 17 variables across
partition changes. At `N = Dynamic` it is gated at 62 variables across partition changes and at
32 with the partition held, and it holds only up to 128 variables: above that, the reduced-space
matrix products exceed Eigen's 128 KiB stack limit and allocate. Its cell also names the one
path outside the claim, a phase-1 equality projection over a changed number of equality rows.
The fixed-`N` row claims nothing above 128 variables either.

The `wall-clock-free?`, `exceptions-off-clean?`, and `deterministic(seeded)?` cells of every row
are gated by one probe translation unit, `tests/compile/qp_rt_probe.cpp`. It calls `solve`,
`resolve`, `solve_into`, `resolve_into`, `warm_start` and `reset` on each solver and
instantiation in the table. It is built and linked under `-fno-exceptions -fno-rtti`
(`qp_no_exceptions_probe`) and with the default flags (`qp_rt_probe_compiles`), and both builds
exit nonzero unless every call succeeds. Its include graph is scanned for `<chrono>`
(`qp_chrono_freedom_scan`) and for any RNG facility (`qp_rng_freedom_scan`) by the same scans the
policy probes use. The chrono scan proves that no `<chrono>` reaches these solvers; the ADMM
wall-clock claim also rests on the adaptive-`rho` schedule triggering on an iteration interval
rather than a measured duration. On the sparse row, an allocation failure inside Eigen's sparse
containers cannot throw in an exceptions-off build: it ends the program instead.
`bounded-iterations?` is a reasoned exclusion for the same reason it is on `lm` and the drivers:
the ADMM outer loop, the polish refinement, and the active-set working-set loop are bounded only
by a caller-set budget, not an intrinsic leaf cap. This table is rendered from
`scripts/rt_matrix_cells.json` by `scripts/rt_matrix.py`; a hand edit between the markers is
overwritten by the next render.

<!-- BEGIN GENERATED: qp-solvers -->
| module | allocation-free? | bounded-iterations? | wall-clock-free? | exceptions-off-clean? | deterministic(seeded)? | evidence |
|---|---|---|---|---|---|---|
| `dense_admm_qp (fixed N)` | **yes** *(gated)* | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | qp_alloc_gate_dense_admm (zero-allocation assertion over the warm-started resolve hot loop; every armed resolve runs the option-domain validation and consumes the retained seed through the length-checked seeding path, so both are covered without a separate gate); labeled instruments (alloc-gate, oracle-pin); the ADMM outer loop is bounded by the caller's max_iterations; the polish solves at most polish_max_corrections + 1 reduced-KKT systems, each refined at most max(polish_refine_iter, polish_refine_max) times, all caller options, and rejects a polish whose active-set correction does not settle within that cap; no intrinsic inner iterative leaf to gate; qp_chrono_freedom_scan (GCC/Clang only); qp_rt_probe_compiles (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation); c++20 (build + ctest); c++23 (build + ctest); qp_no_exceptions_probe (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation); qp_rng_freedom_scan (GCC/Clang only) |
| `dense_admm_qp (dynamic N)` | **yes** *(gated)* (resolve, polish and adaptive rho on: allocation-free up to n = 387, m = 774 on ctrlpp's condensed tracking layout (m = 2n); this covers ctrlpp's largest benchmark size, n = 300, m = 600; from n = 390 a refactorization for a changed rho allocates in the blocked Cholesky's rank update, which exceeds Eigen's 128 KiB stack limit, while a resolve without a rho change measured allocation-free through n = 600, m = 1200; pose allocates) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | the dense ADMM QP resolves at dynamic size without heap allocation (ctrlpp's condensed tracking cell at horizon 100 (300 inputs, 600 rows) at the defaults; six armed resolves, each polished, with an adaptive-rho refactorization inside the window and the KKT conditions checked unarmed); labeled instruments (alloc-gate, oracle-pin); the ADMM outer loop is bounded by the caller's max_iterations; the polish solves at most polish_max_corrections + 1 reduced-KKT systems, each refined at most max(polish_refine_iter, polish_refine_max) times, all caller options, and rejects a polish whose active-set correction does not settle within that cap; no intrinsic inner iterative leaf to gate; qp_chrono_freedom_scan (GCC/Clang only); qp_rt_probe_compiles (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation); c++20 (build + ctest); c++23 (build + ctest); qp_no_exceptions_probe (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation); qp_rng_freedom_scan (GCC/Clang only) |
| `sparse_admm_qp` | **yes** *(gated)* (resolve given a warm pose, polish and adaptive rho on: the KKT pattern is analyzed once at pose, an adaptive-rho update refactors it in place, and a polish reuses its factor on an unchanged active set and on a changed one extracts and factors its reduced KKT in storage sized at pose (n + m columns, nnz(P) + 2 nnz(A) entries, the iteration factor's nonzeros), all with no heap allocation up to a KKT dimension n + m of 16384 (32768 for float; first allocating at 16385 and 32769, where the rho refactorization's scratch exceeds Eigen's default stack-allocation limit of 128 KiB); the polish uses no stack scratch and measured allocation-free with a changing set through n + m = 22016; pose allocates its storage one-time; host-tier) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | qp_alloc_gate_sparse_admm_resolve (zero-allocation assertion over the warm-started resolve hot loop with polish and adaptive-rho off; every armed resolve runs the option-domain validation and consumes the retained seed through the length-checked seeding path, so both are covered without a separate gate); the sparse ADMM QP resolves with adaptive rho without heap allocation (ctrlpp's 2/1 MPC layout at horizon 20 (62 variables), polish off, tolerances 1e-8; the gradient swings by 100 between steps, every armed resolve iterates and the window refactors for a rho update); the sparse ADMM QP resolves at its defaults without heap allocation while the polish set is unchanged (polish, warm start and adaptive rho on; every armed resolve polishes, the polish analysis count does not grow across the window and the window refactors for a rho update); the sparse ADMM QP polishes a changing active set without heap allocation (ctrlpp's linear MPC cell (8 states, 3 inputs, horizon 20: 228 variables) at ctrlpp's settings, tolerances 1e-3 with polish, warm start and adaptive rho on; the initial state moves every step, the window re-analyzes the polish system, the polished sets differ across the window and every answer meets the KKT conditions, checked unarmed); labeled instruments (alloc-gate, oracle-pin); the ADMM outer loop is bounded by the caller's max_iterations; the polish solves at most polish_max_corrections + 1 reduced-KKT systems, each refined at most max(polish_refine_iter, polish_refine_max) times, all caller options, and rejects a polish whose active-set correction does not settle within that cap; no intrinsic inner iterative leaf to gate; qp_chrono_freedom_scan (GCC/Clang only); qp_rt_probe_compiles (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation); c++20 (build + ctest); c++23 (build + ctest); qp_no_exceptions_probe (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation; built with -fno-exceptions, an allocation failure in Eigen's sparse containers ends the program instead of throwing, so no exception reaches the caller); qp_rng_freedom_scan (GCC/Clang only) |
| `dense_active_set_qp (fixed N)` | **yes** *(gated)* (fixed N, gated at 17 variables across partition changes; no claim above 128 variables, the active-set bound of the dynamic row) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | the dense active-set QP resolves across partition changes without heap allocation (ctrlpp's 2/1 NMPC layout at horizon 5; every armed resolve is seeded through warm_start, iterates, and changes the equality-row count across the window); qp_alloc_gate_active_set_phase1_first_solve (the delegated fixed-N active-set solver's first solve after construction through the equality phase-1 projection); qp_alloc_gate_active_set_inequality_phase1_first_solve (the same through the inequality phase-1 projection); labeled instruments (alloc-gate, oracle-pin); the working-set loop is bounded by the caller's max_iterations; Bland's rule after 2(n + m) iterations prevents cycling but is no cap; the phase-1 inequality projection's Lawson-Hanson NNLS caps itself at 3 times its column count and the equality projection is a direct factorization; no intrinsic outer cap to gate; qp_chrono_freedom_scan (GCC/Clang only); qp_rt_probe_compiles (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation); c++20 (build + ctest); c++23 (build + ctest); qp_no_exceptions_probe (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation); qp_rng_freedom_scan (GCC/Clang only) |
| `dense_active_set_qp (dynamic N)` | **yes** *(gated)* (per resolve, up to 128 variables: from 129 (131 on the NMPC layout n = 3h + 2) the reduced-space matrix products exceed Eigen's 128 KiB stack limit and allocate; gated at 62 variables across partition changes and at 32 with the partition held; the phase-1 equality projection, which runs only when the start misses an equality row, allocates its factor the first time it runs and again when the number of equality rows changes) | not intrinsically bounded *(reasoned exclusion)* | **yes** *(gated)* | **yes** *(gated)* | **yes** *(gated)* | the dense active-set QP resolves at 62 variables without heap allocation (ctrlpp's 2/1 NMPC layout at horizon 20; every armed resolve iterates and the equality-row count changes across the window); the dense active-set QP resolves with the partition held at 32 variables without heap allocation (resolves from the last solution with no reseed while only q moves); the active-set QP solves its equality subproblem at 62 variables without heap allocation (the delegated solver's null-space and equality factorizations above Eigen's 48-column block size); labeled instruments (alloc-gate, oracle-pin); the working-set loop is bounded by the caller's max_iterations; Bland's rule after 2(n + m) iterations prevents cycling but is no cap; the phase-1 inequality projection's Lawson-Hanson NNLS caps itself at 3 times its column count and the equality projection is a direct factorization; no intrinsic outer cap to gate; qp_chrono_freedom_scan (GCC/Clang only); qp_rt_probe_compiles (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation); c++20 (build + ctest); c++23 (build + ctest); qp_no_exceptions_probe (the probe calls solve, resolve, solve_into, resolve_into, warm_start and reset on this instantiation); qp_rng_freedom_scan (GCC/Clang only) |
<!-- END GENERATED: qp-solvers -->

## Scope of the allocation-free claim

Each `allocation-free?` cell states its own size bound in parentheses; a gate holds the claim at
the sizes the cell names, and the bound is where the measured first allocation appears. Two Eigen
limits set those bounds:

- **Blocked Householder (48 reflectors).** Eigen's `HouseholderQR` and `HouseholderSequence` switch
  from their unblocked per-reflector kernels to blocked ones above a block size of 48
  (`enum { BlockSize = 48 }` in `Eigen/src/Householder/HouseholderSequence.h`), and the blocked
  branch allocates its block-reflector workspace. The active-set null-space factorization and the
  LSEI constraint elimination run their own transcription of that blocked branch, with the block
  reflectors in workspace storage, so this limit no longer bounds the active-set QP or the
  active-set SQP policies. The SLSQP policies' reduced least-squares QR still runs Eigen's own
  kernel, which is why their cells bound the variables left free by the equality rows at 48, or 47 for
  a step that needs the recovery QP.
- **Stack temporaries (128 KiB).** A matrix product whose temporary exceeds
  `EIGEN_STACK_ALLOCATION_LIMIT` (128 KiB by default) goes to the heap. This sets the
  dynamic-size bounds: 128 variables for the dense active-set QP, `nw_sqp` and `filter_nw_sqp`,
  89 for `kraft_slsqp` and `filter_slsqp` on the NMPC layout, and `n + m` = 16384 (32768 for
  float) for the sparse ADMM refactorization. A lower user-set limit lowers these bounds.

A row whose cell states no size bound keeps the original regime: a fixed compile-time dimension
`N < 49`, where every Householder apply is unblocked. **No allocation-free claim is made or
advertised beyond the bound a cell states.**

Per-algo level reached (measured at the pinned Release config; the alloc-gate evidence certifies
it): the three separately-gated real-time-path solvers — `nw_sqp`, `filter_nw_sqp`, and `lm` —
each reach **steady-state 0.00 allocations/step, gated red-on-regression** (four, three, and two
armed windows respectively); restoration has its own gate (see the restoration footnote).
`nw_sqp` and `filter_nw_sqp` also reach the stricter **zero-after-construction** on their gated
fixtures: their workspaces are sized at construction, and `sqp_alloc_gate_first_solve_phase1` and
`sqp_alloc_gate_first_solve_half_box` hold the whole first solve after construction at zero
allocations, from a start whose first QP takes the active-set phase-1 projection and on a box
with infinite entries. `lm` does not: a one-time setup cost of **5** allocations survives at
construction plus the first step (per-state buffer resizes, warmed by the harness before any
armed steady window), documented and deferred, not gated.

The matrix is certified on host. Carrying the zero-alloc claim onto a
cross-compiled bare-metal target additionally requires Eigen's stack-temporary
path to be enabled explicitly (`-DEIGEN_ALLOCA=__builtin_alloca`): on newlib
targets built at strict `-std=c++20`, Eigen silently routes its internal
kernel temporaries to the heap instead of the stack, which is measurable as
per-step allocations (`kraft_slsqp` measured 2.80/step on the bare-metal
NUCLEO-H753ZI without the flag, against 0.00/step with it — on-device A/B, and
0.00/step on host and ESP32 throughout). With the flag, all four RT-claimed
policies measure 0.00 allocs/step on real bare-metal hardware
(`mcu/nucleo_h753zi/onchip-result.md`). Mechanism, attribution, and the
stack-budgeting rule: [Embedded Cross-Compiling](embedded.md).

## Footnotes on the allocation-free cells

[^restore]: **Feasibility restoration (filter families).** `filter_slsqp` and `filter_nw_sqp`
    restore with the hybrid strategy by default: the shared L1 steepest-descent leaf first, then a
    feasibility QP when that leaf returns unsuccessfully (stalled progress, no descent direction,
    exhausted backtracking, or its step budget). Both legs work on storage held in the policy's
    state and sized at construction, and the QP leg solves with the policy's own state-held QP
    solver (`filter_slsqp` its Kraft LSQ solver including the augmented recovery,
    `filter_nw_sqp` its active-set solver), so within the row's bounds a restoration allocates nothing.
    `sqp_alloc_gate_restoration` arms a counting window over each policy's restoration entry on
    its own state from an infeasible start where the L1 leaf exhausts its budget, so the window
    covers both legs and the claim does not depend on the filter happening to block a step. Of the
    solver gate windows only the degenerate-vertex ticks reach restoration, and only by rounding:
    in an `-O3 -march=native` build the filter rejects a QP step of order `1e-15` at the converged
    vertex, where the constraint violation is zero, and the L1 leaf returns success on entry;
    `sqp_alloc_gate_degenerate_vertex` holds those `filter_slsqp` steps at zero allocations.
    `filter_trsqp` uses neither leg: its Levenberg-Marquardt restoration runs on buffers held in
    its state and is entered only when a step is rejected with the trust radius below its floor
    (`min_trust_radius`, raised to the relative machine precision of `x` where that is larger) at an
    infeasible iterate. No armed window reaches it and no gate holds it;
    a direct counting window over that leaf on the policy's state buffers measured zero
    allocations at its step-budget and converged exits. `kraft_slsqp` has no restoration path.

[^nullspace]: **Box/inequality free-set-restart projection (trust-region families).** The
    trust-region gates are certified on an equality-constrained fixture, which never engages the
    Lin-More free-set restart. On a bound- or inequality-constrained iterate whose pinned set
    exhausts the reduced free dimension, the augmented normal equations go rank-deficient and the
    shared `detail::null_space_project` takes a pivoted-QR fallback branch that heap-allocates per
    projection. Removing this in place would require a numerics-changing ridge (it flips
    box-active suite cells), so it is a characterized shared-subsystem residual pending an
    allocation-free rewrite of the shared projection helper.

[^fdjac]: **Finite-difference Jacobian (least-squares families).** The gates for `lm`,
    `projected_gn` and `projected_gradient_gn` use fixtures that supply `jacobian()`. Without it,
    each Jacobian evaluation goes through `fd_jacobian`, which heap-allocates its two
    output-sized work vectors on every call, so the allocation-free claim holds only with a
    user-supplied Jacobian. This is a characterized residual pending an allocation-free rewrite of
    the finite-difference helper.
