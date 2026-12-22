// The ADMM polish over a changing MPC problem: each tick draws a new initial state and slides the reference, so
// rows move between binding and slack and the polish starts from an iterate warm-started on the previous tick's
// data. Every solved resolve is judged by the QP oracle at the solver's tolerance.

#include "sparse_control_qp_family.h"

#include "oracle/qp_oracle.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_admm_qp.h"
#include "argmin/qp/sparse_admm_qp.h"

#include "argmin/options/dense_qp_options.h"
#include "argmin/options/sparse_qp_options.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <catch2/catch_test_macros.hpp>

#include <random>
#include <string>
#include <vector>
#include <cstdint>
#include <optional>

using namespace argmin;
using argmin::control_qp_data::control_qp;
using argmin::control_qp_data::make_control_qp;

namespace
{

constexpr std::int32_t churn_steps = 300;
constexpr double churn_eps = 1e-3;
constexpr double input_bound = 0.5;
constexpr double state_amplitude = 2.0;

struct sparse_kind
{
    using solver = sparse_admm_qp_solver<double>;
    using options = sparse_qp_options<double>;

    static solver make(const control_qp&)
    {
        return solver();
    }

    static std::optional<qp_error> pose(solver& s, const control_qp& c, const Eigen::VectorXd& q, const Eigen::VectorXd& l, const Eigen::VectorXd& u, qp_result<double>& out,
                                        const options& o)
    {
        return s.solve_into(c.P, q, c.A, l, u, out, o);
    }
};

struct dense_kind
{
    using solver = dense_admm_qp_solver<double>;
    using options = dense_qp_options<double>;

    static solver make(const control_qp& c)
    {
        return solver(c.n_variables(), c.n_rows());
    }

    static std::optional<qp_error> pose(solver& s, const control_qp& c, const Eigen::VectorXd& q, const Eigen::VectorXd& l, const Eigen::VectorXd& u, qp_result<double>& out,
                                        const options& o)
    {
        return s.solve_into(Eigen::MatrixXd(c.P), q, Eigen::MatrixXd(c.A), l, u, out, o);
    }
};

struct churn_tally
{
    churn_tally()
        : solved(0)
        , polished(0)
        , unclean(0)
        , set_changes(0)
        , failures()
        , support()
    {
    }

    std::int32_t solved;
    std::int32_t polished;
    std::int32_t unclean;
    std::int32_t set_changes;
    std::string failures;
    std::vector<std::int32_t> support;
};

control_qp tight_input_cell(std::int32_t n_state, std::int32_t n_input)
{
    control_qp c = make_control_qp(10, n_state, n_input, true, 1000003u);
    for(std::int32_t k = 0; k < c.horizon; ++k)
        for(std::int32_t j = 0; j < n_input; ++j)
        {
            c.l[c.input_box_row(k, j)] = -input_bound;
            c.u[c.input_box_row(k, j)] = input_bound;
        }
    return c;
}

// The raw mt19937 output is fixed by the standard, unlike std::uniform_real_distribution, so the sequence is the
// same on every standard library.
void draw_initial_state(const control_qp& c, std::mt19937& rng, Eigen::VectorXd& l, Eigen::VectorXd& u)
{
    for(std::int32_t j = 0; j < c.n_state; ++j)
    {
        const double unit = static_cast<double>(rng()) / 4294967296.0;
        l[c.initial_row(j)] = state_amplitude * (2.0 * unit - 1.0);
        u[c.initial_row(j)] = l[c.initial_row(j)];
    }
}

void track_support(const control_qp& c, const qp_result<double>& out, std::int32_t k, churn_tally& tally)
{
    std::vector<std::int32_t> rows;
    for(std::int32_t i = c.n_state; i < out.y.size(); ++i)
        if(out.y[i] != 0.0)
            rows.push_back(i);
    tally.set_changes += k > 0 && rows != tally.support ? 1 : 0;
    tally.support = rows;
}

void judge_tick(const control_qp& c, const Eigen::VectorXd& q, const Eigen::VectorXd& l, const Eigen::VectorXd& u, const qp_result<double>& out, std::int32_t k,
                churn_tally& tally)
{
    if(out.status != qp_solve_status::solved)
        return;
    ++tally.solved;
    tally.polished += out.polished ? 1 : 0;
    const oracle::qp_verdict v = oracle::judge_qp(c.P, q, c.A, l, u, out, oracle::qp_tolerances<double>(churn_eps, churn_eps, 1e-4, 1e-4));
    if(v.ok)
        return;
    ++tally.unclean;
    tally.failures += "step " + std::to_string(k) + (out.polished ? " polished: " : ": ") + v.failing + "; ";
}

template <typename Kind>
typename Kind::options churn_options()
{
    typename Kind::options opts;
    opts.eps_abs = churn_eps;
    opts.eps_rel = churn_eps;
    return opts;
}

template <typename Kind>
churn_tally churn(const control_qp& c)
{
    typename Kind::solver solver = Kind::make(c);
    const typename Kind::options opts = churn_options<Kind>();
    std::mt19937 rng(7u);
    qp_result<double> out;
    churn_tally tally;
    for(std::int32_t k = 0; k < churn_steps; ++k)
    {
        Eigen::VectorXd l = c.l;
        Eigen::VectorXd u = c.u;
        draw_initial_state(c, rng, l, u);
        const Eigen::VectorXd q = c.gradient_for(c.reference_at(k));
        const std::optional<qp_error> error = k == 0 ? Kind::pose(solver, c, q, l, u, out, opts) : solver.resolve_into(q, l, u, out, opts);
        REQUIRE_FALSE(error.has_value());
        track_support(c, out, k, tally);
        judge_tick(c, q, l, u, out, k, tally);
    }
    return tally;
}

template <typename Kind>
void check_churn_is_clean(std::int32_t n_state, std::int32_t n_input)
{
    const churn_tally tally = churn<Kind>(tight_input_cell(n_state, n_input));
    CAPTURE(n_state, n_input, tally.solved, tally.polished, tally.set_changes, tally.failures);
    CHECK(tally.unclean == 0);
    CHECK(tally.solved > churn_steps / 2);
    CHECK(tally.polished > churn_steps / 2);
    CHECK(tally.set_changes > churn_steps / 2);
}

}

TEST_CASE("dense ADMM polish keeps complementarity across a churning MPC sequence", "[qp][polish_correction][qp_polish_churn]")
{
    check_churn_is_clean<dense_kind>(2, 1);
    check_churn_is_clean<dense_kind>(4, 2);
}

TEST_CASE("sparse ADMM polish keeps complementarity across a churning MPC sequence", "[qp][polish_correction][qp_polish_churn]")
{
    check_churn_is_clean<sparse_kind>(2, 1);
    check_churn_is_clean<sparse_kind>(4, 2);
}
