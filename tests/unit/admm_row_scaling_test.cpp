// Rows with tiny coefficients: the unscaling magnifies round-off in their multipliers, and their unscaled residual is too
// small to show that a polish has lost them.

#include "argmin/qp/qp_types.h"
#include "argmin/qp/dense_admm_qp.h"
#include "argmin/qp/sparse_admm_qp.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <limits>
#include <cstdint>

using namespace argmin;

namespace
{

constexpr double inf = std::numeric_limits<double>::infinity();

const Eigen::MatrixXd P = Eigen::MatrixXd::Identity(1, 1);

struct sparse_kind
{
    using solver = sparse_admm_qp_solver<double>;

    static solver make(std::int32_t) { return solver(); }

    static Eigen::SparseMatrix<double> matrix(const Eigen::MatrixXd& M) { return M.sparseView(); }
};

struct dense_kind
{
    using solver = dense_admm_qp_solver<double>;

    static solver make(std::int32_t m) { return solver(1, m); }

    static Eigen::MatrixXd matrix(const Eigen::MatrixXd& M) { return M; }
};

// min 0.5 x^2 - g x s.t. a x <= u, with u at a fraction of the unconstrained a g in the solve and far above it in the
// resolve, where the row must carry no multiplier.
template <typename Kind>
double released_multiplier(double a, double g, double fraction)
{
    const Eigen::VectorXd q = Eigen::VectorXd::Constant(1, -g), l = Eigen::VectorXd::Constant(1, -inf);
    auto solver = Kind::make(1);
    REQUIRE(solver.solve(Kind::matrix(P), q, Kind::matrix(Eigen::MatrixXd::Constant(1, 1, a)), l, Eigen::VectorXd::Constant(1, fraction * a * g)).has_value());
    const auto out = solver.resolve(q, l, Eigen::VectorXd::Constant(1, 10.0));
    REQUIRE(out.has_value());
    REQUIRE(out->status == qp_solve_status::solved);
    return out->y[0];
}

// One case may round to zero by chance, so the whole grid is counted.
template <typename Kind>
std::int32_t nonzero_released_multipliers()
{
    std::int32_t nonzero = 0;
    for(std::int32_t exponent = 0; exponent <= 14; ++exponent)
        for(std::int32_t g = 1; g <= 30; g += 2)
            for(std::int32_t tenths = 1; tenths <= 9; ++tenths)
                nonzero += released_multiplier<Kind>(std::pow(10.0, -exponent), g / 10.0, tenths / 10.0) != 0.0 ? 1 : 0;
    return nonzero;
}

// min 0.5 x^2 s.t. 1e-8 x = 1e-4, 1000 x <= 2e7: x = 1e4 is the only feasible point.
template <typename Kind>
void check_tiny_equality_holds()
{
    const Eigen::MatrixXd A = Eigen::Vector2d(1e-8, 1e3);
    auto solver = Kind::make(2);
    const auto out = solver.solve(Kind::matrix(P), Eigen::VectorXd::Zero(1), Kind::matrix(A), Eigen::Vector2d(1e-4, -inf), Eigen::Vector2d(1e-4, 2e7));
    REQUIRE(out.has_value());
    REQUIRE(out->status == qp_solve_status::solved);
    CAPTURE(out->polished);
    CHECK_THAT(out->x[0], Catch::Matchers::WithinRel(1e4, 1e-3));
}

}

TEST_CASE("sparse ADMM reports a zero multiplier on a released row of any scale", "[qp]")
{
    CHECK(nonzero_released_multipliers<sparse_kind>() == 0);
}

TEST_CASE("dense ADMM reports a zero multiplier on a released row of any scale", "[qp]")
{
    CHECK(nonzero_released_multipliers<dense_kind>() == 0);
}

TEST_CASE("sparse ADMM polish does not lose an equality row with a tiny coefficient", "[qp][polish_correction]")
{
    check_tiny_equality_holds<sparse_kind>();
}

TEST_CASE("dense ADMM polish does not lose an equality row with a tiny coefficient", "[qp][polish_correction]")
{
    check_tiny_equality_holds<dense_kind>();
}
