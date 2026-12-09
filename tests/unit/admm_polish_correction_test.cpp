// The ADMM polish against problems whose ADMM multipliers misidentify the active set: a weakly active bound
// left out of the set under a large linear cost, and rows kept with a wrong-signed multiplier. Every polished
// point is judged by the QP oracle, so a polish that is not a KKT point of the full problem fails here.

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

#include <cmath>
#include <limits>
#include <string>
#include <cstdint>
#include <optional>

using namespace argmin;
using argmin::control_qp_data::control_qp;
using argmin::control_qp_data::make_control_qp;

namespace
{

template <typename S>
struct qp_data
{
    Eigen::SparseMatrix<S> P;
    Eigen::SparseMatrix<S> A;
    Eigen::VectorX<S> q;
    Eigen::VectorX<S> l;
    Eigen::VectorX<S> u;
};

struct sparse_kind
{
    template <typename S>
    using options = sparse_qp_options<S>;

    template <typename S>
    static sparse_admm_qp_solver<S> make(int, int)
    {
        return sparse_admm_qp_solver<S>();
    }

    template <typename S>
    static std::optional<qp_error> pose(sparse_admm_qp_solver<S>& s, const qp_data<S>& d, qp_result<S>& out, const options<S>& o)
    {
        return s.solve_into(d.P, d.q, d.A, d.l, d.u, out, o);
    }
};

struct dense_kind
{
    template <typename S>
    using options = dense_qp_options<S>;

    template <typename S>
    static dense_admm_qp_solver<S> make(int n, int m)
    {
        return dense_admm_qp_solver<S>(n, m);
    }

    template <typename S>
    static std::optional<qp_error> pose(dense_admm_qp_solver<S>& s, const qp_data<S>& d, qp_result<S>& out, const options<S>& o)
    {
        return s.solve_into(Eigen::MatrixX<S>(d.P), d.q, Eigen::MatrixX<S>(d.A), d.l, d.u, out, o);
    }
};

template <typename S>
qp_data<S> cast_data(const control_qp& c, const Eigen::VectorXd& q, const Eigen::VectorXd& l, const Eigen::VectorXd& u)
{
    return {c.P.cast<S>(), c.A.cast<S>(), q.cast<S>(), l.cast<S>(), u.cast<S>()};
}

control_qp weighted_cell(std::uint32_t seed, double slack_linear)
{
    control_qp c = make_control_qp(10, 2, 1, true, seed);
    c.slack_linear = slack_linear;
    c.q = c.gradient_for(c.reference_at(0));
    return c;
}

void set_initial_state(const control_qp& c, const Eigen::VectorXd& state, Eigen::VectorXd& l, Eigen::VectorXd& u)
{
    for(int j = 0; j < c.n_state; ++j)
    {
        l[c.initial_row(j)] = state[j];
        u[c.initial_row(j)] = state[j];
    }
}

// x >= 2 and x = 2 below the unconstrained minimizer 10: the one-sided row must carry no multiplier.
template <typename S>
qp_data<S> duplicated_bound_qp()
{
    const S inf = std::numeric_limits<S>::infinity();
    Eigen::Matrix<S, 2, 1> a(S(1), S(1));
    return {Eigen::MatrixX<S>::Identity(1, 1).sparseView(), a.sparseView(), Eigen::VectorX<S>::Constant(1, S(-10)),
            Eigen::Vector2<S>(S(2), S(2)), Eigen::Vector2<S>(inf, S(2))};
}

const oracle::qp_tolerances<double> tight_double(1e-6, 1e-9, 1e-4, 1e-4);

template <typename Kind>
void check_cold_weakly_active_bound()
{
    const control_qp c = weighted_cell(1u, 1e3);
    const qp_data<double> d = cast_data<double>(c, c.q, c.l, c.u);
    auto solver = Kind::template make<double>(c.n_variables(), c.n_rows());
    typename Kind::template options<double> opts;
    opts.eps_abs = 1e-3;
    opts.eps_rel = 1e-3;
    qp_result<double> out;
    REQUIRE_FALSE(Kind::pose(solver, d, out, opts).has_value());
    REQUIRE(out.status == qp_solve_status::solved);
    CHECK(out.polished);
    const oracle::qp_verdict v = oracle::judge_qp(d.P, d.q, d.A, d.l, d.u, out, tight_double);
    CAPTURE(out.iterations, v.failing);
    CHECK(v.ok);
}

struct rollout_tally
{
    int polished{0};
    int unclean{0};
    std::string failures;
};

template <typename Kind, typename S>
rollout_tally closed_loop(const control_qp& c, int steps, S eps, const oracle::qp_tolerances<S>& tol)
{
    auto solver = Kind::template make<S>(c.n_variables(), c.n_rows());
    typename Kind::template options<S> opts;
    opts.eps_abs = eps;
    opts.eps_rel = eps;
    qp_result<S> out;
    Eigen::VectorXd state = c.x0;
    rollout_tally tally;
    for(int k = 0; k < steps; ++k)
    {
        Eigen::VectorXd l = c.l;
        Eigen::VectorXd u = c.u;
        set_initial_state(c, state, l, u);
        const qp_data<S> d = cast_data<S>(c, c.gradient_for(c.reference_at(k)), l, u);
        if(k == 0)
            REQUIRE_FALSE(Kind::pose(solver, d, out, opts).has_value());
        else
            REQUIRE_FALSE(solver.resolve_into(d.q, d.l, d.u, out, opts).has_value());
        if(out.polished)
        {
            ++tally.polished;
            const oracle::qp_verdict v = oracle::judge_qp(d.P, d.q, d.A, d.l, d.u, out, tol);
            if(!v.ok)
            {
                ++tally.unclean;
                tally.failures += "step " + std::to_string(k) + ": " + v.failing + "; ";
            }
        }
        Eigen::VectorXd u0(c.n_input);
        for(int axis = 0; axis < c.n_input; ++axis)
            u0[axis] = static_cast<double>(out.x[c.input_index(0, axis)]);
        state = c.Ad * state + c.Bd * u0;
    }
    return tally;
}

template <typename Kind, typename S>
void check_rollout_polish_is_clean(int steps, S eps, const oracle::qp_tolerances<S>& tol)
{
    const control_qp c = weighted_cell(1000003u, 5.0);
    const rollout_tally tally = closed_loop<Kind, S>(c, steps, eps, tol);
    CAPTURE(tally.polished, tally.failures);
    CHECK(tally.unclean == 0);
    REQUIRE(tally.polished > steps / 2);
}

template <typename Kind>
void check_float_duplicated_bound()
{
    const qp_data<float> d = duplicated_bound_qp<float>();
    auto solver = Kind::template make<float>(1, 2);
    qp_result<float> out;
    REQUIRE_FALSE(Kind::pose(solver, d, out, typename Kind::template options<float>{}).has_value());
    CHECK(out.polished);
    const oracle::qp_verdict v = oracle::judge_qp(d.P, d.q, d.A, d.l, d.u, out, oracle::qp_tolerances<float>(1e-3f, 1e-4f, 1e-4f, 1e-4f));
    CAPTURE(out.y[0], out.y[1], v.failing);
    CHECK(v.ok);
}

const oracle::qp_tolerances<float> float_rollout_tolerances(1e-3f, 1e-6f, 1e-2f, 1e-2f);

// The ADMM multipliers put the one-sided row in the set with a multiplier the reduced solve turns positive, so
// the polish needs one correction: without one it must be rejected, with the default budget it settles.
template <typename Kind>
void check_correction_budget()
{
    const qp_data<double> d = duplicated_bound_qp<double>();
    auto capped_solver = Kind::template make<double>(1, 2);
    typename Kind::template options<double> capped;
    capped.polish_max_corrections = 0;
    qp_result<double> out;
    REQUIRE_FALSE(Kind::pose(capped_solver, d, out, capped).has_value());
    CHECK(out.status == qp_solve_status::solved);
    CHECK_FALSE(out.polished);
    auto default_solver = Kind::template make<double>(1, 2);
    REQUIRE_FALSE(Kind::pose(default_solver, d, out, typename Kind::template options<double>{}).has_value());
    CHECK(out.polished);
    CAPTURE(out.y[0], out.y[1]);
    CHECK(std::abs(out.y[0]) <= 1e-9);
    CHECK(std::abs(out.y[1] - 8.0) <= 1e-9);
}

}

TEST_CASE("sparse ADMM polish keeps a weakly active bound under a large linear cost", "[qp][polish_correction][sparse_polish_correction]")
{
    check_cold_weakly_active_bound<sparse_kind>();
}

TEST_CASE("dense ADMM polish keeps a weakly active bound under a large linear cost", "[qp][polish_correction][dense_polish_correction]")
{
    check_cold_weakly_active_bound<dense_kind>();
}

TEST_CASE("sparse ADMM polished steps of a warm rollout carry no wrong-signed multiplier", "[qp][polish_correction][sparse_polish_correction]")
{
    check_rollout_polish_is_clean<sparse_kind, double>(30, 1e-3, tight_double);
}

TEST_CASE("dense ADMM polished steps of a warm rollout carry no wrong-signed multiplier", "[qp][polish_correction][dense_polish_correction]")
{
    check_rollout_polish_is_clean<dense_kind, double>(30, 1e-3, tight_double);
}

TEST_CASE("sparse ADMM polish in float keeps a multiplier off the one-sided row of a duplicated bound", "[qp][polish_correction][sparse_polish_correction]")
{
    check_float_duplicated_bound<sparse_kind>();
}

TEST_CASE("dense ADMM polish in float keeps a multiplier off the one-sided row of a duplicated bound", "[qp][polish_correction][dense_polish_correction]")
{
    check_float_duplicated_bound<dense_kind>();
}

TEST_CASE("sparse ADMM rejects a polish whose active set needs more corrections than allowed", "[qp][polish_correction][sparse_polish_correction]")
{
    check_correction_budget<sparse_kind>();
}

TEST_CASE("dense ADMM rejects a polish whose active set needs more corrections than allowed", "[qp][polish_correction][dense_polish_correction]")
{
    check_correction_budget<dense_kind>();
}

TEST_CASE("sparse ADMM polished steps of a float warm rollout carry no wrong-signed multiplier", "[qp][polish_correction][sparse_polish_correction]")
{
    check_rollout_polish_is_clean<sparse_kind, float>(60, 2e-3f, float_rollout_tolerances);
}

TEST_CASE("dense ADMM polished steps of a float warm rollout carry no wrong-signed multiplier", "[qp][polish_correction][dense_polish_correction]")
{
    check_rollout_polish_is_clean<dense_kind, float>(60, 2e-3f, float_rollout_tolerances);
}
