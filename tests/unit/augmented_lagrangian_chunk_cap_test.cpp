#include "argmin/solver/options.h"
#include "argmin/solver/convergence.h"
#include "argmin/solver/step_budget_solver.h"
#include "argmin/solver/augmented_lagrangian_policy.h"

#include "argmin/result/status.h"
#include "argmin/result/step_result.h"

#include "argmin/options/convergence_defaults.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <vector>
#include <cstdint>

using namespace argmin;

namespace
{

// |x|^2 on x0 + x1 = 1.
struct sum_row
{
    static constexpr std::int32_t problem_dimension = dynamic_dimension;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 1; }
    std::int32_t num_inequality() const { return 0; }
    double value(const Eigen::VectorXd& x) const { return x.squaredNorm(); }
    void gradient(const Eigen::VectorXd& x, Eigen::VectorXd& g) const { g = 2.0 * x; }
    void constraints(const Eigen::VectorXd& x, Eigen::VectorXd& c) const { c = Eigen::VectorXd::Constant(1, x.sum() - 1.0); }
    void constraint_jacobian(const Eigen::VectorXd&, Eigen::MatrixXd& J) const { J = Eigen::MatrixXd::Ones(1, 2); }
};

// Holds its iterate on zero-length steps at a first-order residual of 1, outside the acceptable level, so every
// small-step stop of its solve is refused.
struct frozen_policy
{
    using scalar_type = double;

    template <int>
    using rebind = frozen_policy;

    struct options_type
    {
    };

    struct state_type
    {
        Eigen::VectorXd x;
    };

    template <typename Problem, typename Convergence>
    state_type init(const Problem&, const Eigen::VectorXd& x0, const solver_options<Convergence>&)
    {
        return {x0};
    }

    template <typename Problem, typename Convergence>
    state_type init(const Problem& problem, const Eigen::VectorXd& x0, const solver_options<Convergence>& opts, const options_type&)
    {
        return init(problem, x0, opts);
    }

    step_result<double> step(state_type&) { return {.objective_value = 0.0, .gradient_norm = 1.0, .step_size = 0.0, .kkt_residual = 1.0}; }

    solver_status reset(state_type& s, const Eigen::VectorXd& x0)
    {
        s.x = x0;
        return solver_status::running;
    }

    solver_status reset_clear(state_type& s, const Eigen::VectorXd& x0) { return reset(s, x0); }
};

struct inner_record
{
    solver_status status;
    std::uint32_t iterations;
    double mu;
    double lambda;

    bool operator==(const inner_record&) const = default;
};

std::vector<inner_record> completed_inner_solves(std::uint32_t chunk, std::uint32_t outer_iterations)
{
    using policy_type = augmented_lagrangian_policy<frozen_policy>;
    static const sum_row problem{};
    policy_type::options_type policy_opts;
    policy_opts.inner_chunk = chunk;
    solver_options<default_convergence<double>> opts;
    step_budget_solver solver{policy_type{}, problem, Eigen::VectorXd::Zero(2), opts, policy_opts};
    std::vector<inner_record> records;
    for(std::uint32_t steps = 0; steps < 2000 && records.size() < outer_iterations; ++steps)
    {
        solver.step();
        const auto& s = solver.state();
        if(s.outer_iter > records.size())
            records.push_back({s.ctx->inner_solver->status(), s.inner_iters_done, s.mu, s.lambda_eq(0)});
    }
    return records;
}

}

// A resumed chunk continues the inner solve's convergence history, so the refused small-step count reaches the stall
// window whether the solve runs in one call or one iteration per call.
TEST_CASE("an augmented lagrangian inner solve reaches the refused small-step cap at every chunk size", "[augmented_lagrangian][chunking][rejected-stop-cap]")
{
    const std::uint32_t inner_max = augmented_lagrangian_policy<frozen_policy>::options_type{}.inner_max_iterations;
    const std::vector<inner_record> single_call = completed_inner_solves(inner_max, 3);
    REQUIRE(single_call.size() == 3);
    for(const inner_record& record : single_call)
    {
        CHECK(record.status == solver_status::objective_stalled);
        CHECK(record.iterations == convergence_defaults<double>::stall_window + 1u);
    }
    for(const std::uint32_t chunk : {1u, 32u})
    {
        INFO("inner_chunk " << chunk);
        CHECK(completed_inner_solves(chunk, 3) == single_call);
    }
}
