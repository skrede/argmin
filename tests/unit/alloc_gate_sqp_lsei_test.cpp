#include "alloc_gate_support.h"

#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/filter_slsqp_policy.h"

#include "argmin/result/status.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <memory>
#include <cstdint>

namespace
{

using argmin::alloc_gate::run_armed;
using argmin::alloc_gate::window_counts;
using argmin::detail::qp_status;

// A convex quadratic with a cyclic coupling term, ME linear equality rows x_k + 0.5 x_{k+1} = 1.2 and the row
// 3 - x_0^2 >= 0, inactive at the solution.
template <std::int32_t N, std::int32_t ME>
struct equality_rich_quadratic
{
    using vector_type = Eigen::Vector<double, N>;

    static constexpr std::int32_t problem_dimension = N;
    static constexpr std::int32_t constraint_count = ME + 1;

    std::int32_t dimension() const { return N; }

    std::int32_t num_equality() const { return ME; }

    std::int32_t num_inequality() const { return 1; }

    double value(const vector_type& x) const
    {
        double f = 0.0;
        for(std::int32_t i = 0; i < N; ++i)
            f += (x[i] - 1.0 - 0.01 * i) * (x[i] - 1.0 - 0.01 * i) + 0.1 * x[i] * x[(i + 1) % N];
        return f;
    }

    void gradient(const vector_type& x, vector_type& g) const
    {
        for(std::int32_t i = 0; i < N; ++i)
            g[i] = 2.0 * (x[i] - 1.0 - 0.01 * i) + 0.1 * x[(i + 1) % N] + 0.1 * x[(i + N - 1) % N];
    }

    template <typename Values>
    void constraints(const vector_type& x, Values& c) const
    {
        for(std::int32_t k = 0; k < ME; ++k)
            c[k] = x[k] + 0.5 * x[(k + 1) % N] - 1.2;
        c[ME] = 3.0 - x[0] * x[0];
    }

    template <typename Jacobian>
    void constraint_jacobian(const vector_type& x, Jacobian& J) const
    {
        J.setZero();
        for(std::int32_t k = 0; k < ME; ++k)
        {
            J(k, k) = 1.0;
            J(k, (k + 1) % N) += 0.5;
        }
        J(ME, 0) = -2.0 * x[0];
    }

    vector_type initial_point() const { return vector_type::Constant(0.3); }
};

// Feasible, with the gradient orthogonal to the equality rows' null space.
template <typename Problem>
void check_answer(const Problem& problem, const typename Problem::vector_type& x)
{
    const std::int32_t n = problem.dimension(), m_eq = problem.num_equality();
    Eigen::VectorXd c(m_eq + 1);
    Eigen::MatrixXd J(m_eq + 1, n);
    typename Problem::vector_type g;
    problem.constraints(x, c);
    problem.constraint_jacobian(x, J);
    problem.gradient(x, g);
    CHECK(c.head(m_eq).lpNorm<Eigen::Infinity>() < 1e-10);
    CHECK(c[m_eq] > 1e-3);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(J.topRows(m_eq).transpose());
    const Eigen::MatrixXd Q = qr.householderQ();
    if(n > m_eq)
        CHECK((Q.rightCols(n - m_eq).transpose() * g).template lpNorm<Eigen::Infinity>() < 1e-6);
}

// The first tick resets to the solution; the others shift it, so the armed step solves a fresh QP and moves x.
template <typename Policy, typename Problem>
void check_equality_rich_ticks(const Problem& problem)
{
    using solver_type = argmin::step_budget_solver<Policy, Problem::problem_dimension, Problem>;
    const auto solver = std::make_unique<solver_type>(Policy{}, problem, problem.initial_point(), argmin::alloc_gate::sqp_gate_opts());
    const argmin::solver_status status = solver->solve().status;
    REQUIRE((status == argmin::solver_status::converged || status == argmin::solver_status::ftol_reached || status == argmin::solver_status::stalled));
    check_answer(problem, solver->state().x);
    const typename Problem::vector_type solution = solver->state().x;
    for(std::int32_t k = 0; k < 6; ++k)
    {
        const typename Problem::vector_type start = solution.array() + 1e-3 * k;
        solver->reset(start);
        const window_counts counts = run_armed([&] { solver->step(); });
        INFO("tick " << k);
        CHECK(counts.eigen == 0);
        CHECK(counts.c == 0);
        CHECK(solver->state().n_eq == problem.num_equality());
        CHECK(solver->state().qp_res.status == qp_status::optimal);
        CHECK((k == 0 || (solver->state().iteration == 1 && (solver->state().x - start).norm() > 0.0)));
    }
}

}

// 48 rows on 48 variables form Q_c by the blocked path alone; 84 rows on 124 variables, the size of ctrlpp's
// 4-state, 2-input NMPC at horizon 20, add the blocked QR's trailing update and the reduced inequality solve.
TEST_CASE("kraft_slsqp steps without heap allocation at 48 and 84 equality rows", "[alloc-gate]")
{
    check_equality_rich_ticks<argmin::kraft_slsqp_policy<double, 48>>(equality_rich_quadratic<48, 48>{});
    check_equality_rich_ticks<argmin::kraft_slsqp_policy<double, 124>>(equality_rich_quadratic<124, 84>{});
}

TEST_CASE("filter_slsqp steps without heap allocation at 48 and 84 equality rows", "[alloc-gate]")
{
    check_equality_rich_ticks<argmin::filter_slsqp_policy<double, 48>>(equality_rich_quadratic<48, 48>{});
    check_equality_rich_ticks<argmin::filter_slsqp_policy<double, 124>>(equality_rich_quadratic<124, 84>{});
}
