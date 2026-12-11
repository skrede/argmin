#include "oracle/kkt_measure.h"

#include "cases/linear_quadratic_problems.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

using namespace argmin;

namespace
{

// Both rows are active at x, x3 and x4 sit on their lower bounds, and x2 lies 5.4e-7 below its upper bound, inside the
// activity tolerance: five active gradients in four variables, so the multipliers are not unique.
cases::linearly_constrained_quadratic near_degenerate_quadratic()
{
    cases::linearly_constrained_quadratic p;
    p.Q.resize(4, 4);
    p.Q << 2.341992, 2.399186, 2.485286, 1.88551, 2.399186, 3.111881, 2.973731, 2.571335, 2.485286, 2.973731, 3.158081, 2.461085, 1.88551, 2.571335, 2.461085, 2.38635;
    p.c = Eigen::Vector4d(-1.0, -1.0, -1.0, 0.084);
    p.lower = Eigen::Vector4d(-1.1, -0.217, -1.151, -0.876);
    p.upper = Eigen::Vector4d(-0.603, 0.035, -0.897, -0.668);
    p.start = p.lower;
    p.G.resize(2, 4);
    p.G << -0.023, -0.765, -0.385, -0.519, -0.688, -0.516, -0.862, -0.396;
    p.h = Eigen::Vector2d(0.884942, 1.737914);
    p.E.resize(0, 4);
    p.e.resize(0);
    return p;
}

}

TEST_CASE("the oracle finds nonnegative multipliers when a near-active bound makes them non-unique", "[oracle]")
{
    const Eigen::VectorXd x = Eigen::Vector4d(-0.605982155769629, 0.0349994635068058, -1.151, -0.876);
    const oracle::kkt_legs<double> legs = oracle::measure_kkt(near_degenerate_quadratic(), x, 1e-5);
    CAPTURE(legs.stationarity, legs.dual_sign_breach, legs.complementarity);
    CHECK(legs.stationarity <= 1e-5);
    CHECK(legs.dual_sign_breach == 0.0);
}
