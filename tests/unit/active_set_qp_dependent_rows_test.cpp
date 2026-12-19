#include "equality_qp_fixtures.h"

#include "oracle_tolerances.h"

#include "oracle/qp_oracle.h"

#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_active_set_qp.h"

#include "argmin/detail/active_set_qp.h"

#include "argmin/options/dense_active_set_qp_options.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>

using argmin::qp_solve_status;
using argmin::detail::qp_status;
using argmin::equality_qp::solve_scaled;

TEST_CASE("active_set_qp_solver reports infeasible dependent equality rows that miss each other at every norm", "[qp]")
{
    const Eigen::MatrixXd A{{1.0, 1.0}, {1.0, 1.0}};
    const Eigen::VectorXd b{{0.0, 1.0}};
    for(const double s : {1e-4, 1.0, 1e4, 1e8})
    {
        CAPTURE(s);
        for(const Eigen::VectorXd& scale : {Eigen::VectorXd{{s, s}}, Eigen::VectorXd{{1.0, s}}, Eigen::VectorXd{{s, 1.0}}})
        {
            const auto r = solve_scaled<double>(A, b, scale, Eigen::VectorXd{{0.5, 0.0}});
            CHECK(r.status == qp_status::infeasible);
            CHECK_FALSE(r.primal_feasible);
        }
    }
}

TEST_CASE("active_set_qp_solver reports infeasible equality rows parallel to rounding that miss each other", "[qp]")
{
    const Eigen::MatrixXd A{{-150.00079590797355, 384.01035640096256, 340.1964604198414},
                            {-0.19808317738468709, 0.50710391957650502, 0.44924558837893502}};
    const Eigen::VectorXd b{{-262.70120451507427, -0.34642565787074669}};
    const auto r = solve_scaled<double>(A, b, Eigen::VectorXd::Ones(2), Eigen::VectorXd::Zero(3));
    CHECK(r.status == qp_status::infeasible);
    CHECK(r.iterations == 0);
    CHECK_FALSE(r.primal_feasible);
}

// An unpivoted QR screens rank against its largest diagonal, which is the small first row's norm here, so the rounding
// residue of the larger dependent row passes as independent.
TEST_CASE("active_set_qp_solver reports infeasible equality rows parallel to rounding that miss each other with the smaller row first", "[qp]")
{
    const Eigen::MatrixXd A{{-0.19808317738468709, 0.50710391957650502, 0.44924558837893502},
                            {-150.00079590797355, 384.01035640096256, 340.1964604198414}};
    const Eigen::VectorXd b{{-0.34642565787074669, -262.70120451507427}};
    const auto r = solve_scaled<double>(A, b, Eigen::VectorXd::Ones(2), Eigen::VectorXd::Zero(3));
    CHECK(r.status == qp_status::infeasible);
    CHECK_FALSE(r.primal_feasible);
}

TEST_CASE("active_set_qp_solver keeps consistent dependent equality rows of different norms", "[qp]")
{
    const Eigen::MatrixXd A{{1.0, 1.0}, {2.0, 2.0}};
    const Eigen::VectorXd b{{1.0, 2.0}};
    for(const double s : {1e-12, 1.0, 1e12})
    {
        CAPTURE(s);
        const auto r = solve_scaled<double>(A, b, Eigen::VectorXd{{1.0, s}}, Eigen::VectorXd{{3.0, -1.0}});
        CHECK(r.status == qp_status::optimal);
        CHECK(r.primal_feasible);
    }
}

TEST_CASE("active_set_qp_solver does not report infeasible a dependent row of small norm that a point meets within tolerance", "[qp]")
{
    // Equilibrated, the rows x0 = 1 and x0 = 2 miss each other; as given, the second row's residual at x0 = 1 is 1e-17.
    const auto r = solve_scaled<double>(Eigen::MatrixXd{{1.0, 0.0}, {1.0, 0.0}}, Eigen::VectorXd{{1.0, 2.0}},
                                        Eigen::VectorXd{{1.0, 1e-17}}, Eigen::VectorXd{{0.0, 0.0}});
    REQUIRE(r.status == qp_status::optimal);
    CHECK(r.primal_feasible);
    CHECK(std::abs(r.x[0] - 1.0) <= 1e-12);
}

namespace
{

struct dense_problem
{
    Eigen::MatrixXd P;
    Eigen::VectorXd q;
    Eigen::MatrixXd A;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
};

// Columns 3 and 4 agree in every row, so the upper bound of row 1 lies in the span of the six equality rows. At the
// vertex the start reaches it blocks only by rounding of a^T p = 0, and admitting it would leave the working-set factor
// singular.
dense_problem blocking_row_in_equality_span()
{
    const double inf = std::numeric_limits<double>::infinity();
    const double c = 0.076171875;
    const Eigen::MatrixXd P{{6507.7193750095366, -29439.8125, -29440.004638671875, -63.875, 0.0595703125, -0.07421875, 16, 12.0615234375},
                            {-29439.8125, 217707.71937596321, 215551.99536132812, 464.125, 0.0595703125, 0.44140625, 16, 12.0615234375},
                            {-29440.004638671875, 215551.99536132812, 217707.59463536262, 464.125244140625, 0.0628814697265625, 0.51621150970458984, 16.063018798828125, 16.12530517578125},
                            {-63.875, 464.125, 464.125244140625, 2172.6568902683257, 0.15625, 0.061279296875, 0.07421875, -0.87109375},
                            {0.0595703125, 0.0595703125, 0.0628814697265625, 0.15625, 2155.6570123386382, 0.06060028076171875, 0.070556640625, 0.185577392578125},
                            {-0.07421875, 0.44140625, 0.51621150970458984, 0.061279296875, 0.06060028076171875, 2155.5959037494658, 0.06341552734375, 0.060451507568359375},
                            {16, 16, 16.063018798828125, 0.07421875, 0.070556640625, 0.06341552734375, 2156.5963281345366, 1.0704345703125},
                            {12.0615234375, 12.0615234375, 16.12530517578125, -0.87109375, 0.185577392578125, 0.060451507568359375, 1.0704345703125, 2412.7193902683257}};
    const Eigen::VectorXd q{{0, 0, -16.25, 0.02734375, -0.25, 0.0390625, -0.001953125, 0}};
    const Eigen::MatrixXd A{{0.005859375, 0, 0, c, c, c, 0.0390625, 0}, {0, 0, 0, c, c, c, -0.125, 0}, {0, 0, 0, c, c, c, -0.0537109375, 0},
                            {0, -0.375, 0, c, c, c, 0, 0}, {c, 0, 0, c, c, 0, 0, 0}, {c, 0.0009765625, 0.0009765625, c, c, -0.25, 0, 0},
                            {0, 0, c, c, c, 0.02734375, 0, 0}, {0, 0, c, c, c, -0.25, -64, 0}};
    const Eigen::VectorXd l{{29.09375, -inf, -13.953125, 10.96875, -24.375, -140.375, -inf, -29836.375}};
    const Eigen::VectorXd u{{29.09375, -47.03125, -13.953125, 10.96875, -24.375, -140.375, inf, -29836.375}};
    return {P, q, A, l, u};
}

}

TEST_CASE("dense active-set QP passes over a blocking row that depends on its working set", "[qp]")
{
    const dense_problem p = blocking_row_in_equality_span();
    const argmin::dense_active_set_qp_options<double> opts;
    argmin::dense_active_set_qp_solver<double> solver(8, 8);
    const auto r = solver.solve(p.P, p.q, p.A, p.l, p.u, opts);
    REQUIRE(r);
    CAPTURE(static_cast<int>(r->status), r->iterations);
    CHECK(r->x.allFinite());
    CHECK(r->y.allFinite());
    if(r->status == qp_solve_status::solved)
    {
        const argmin::oracle::qp_verdict v = argmin::oracle::judge_qp(p.P, p.q, p.A, p.l, p.u, *r, argmin::oracle::qp_tolerances_of(opts));
        CAPTURE(v.failing);
        CHECK(v.ok);
    }
}
