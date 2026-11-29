#include "argmin/detail/active_set_qp.h"
#include "argmin/detail/inner_failure.h"
#include "argmin/detail/dense_ldl_bfgs.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstddef>

using namespace argmin;

TEST_CASE("an unfinished active-set QP point is used only when it satisfies its rows", "[sqp][inner-failure]")
{
    detail::qp_result<double> qp;
    for(const detail::qp_status unfinished : {detail::qp_status::max_iterations, detail::qp_status::unverified})
    {
        qp.status = unfinished;
        qp.primal_feasible = true;
        CHECK_FALSE(detail::active_set_qp_failed(qp));
        qp.primal_feasible = false;
        CHECK(detail::active_set_qp_failed(qp));
    }
    qp.primal_feasible = true;
    qp.status = detail::qp_status::infeasible;
    CHECK(detail::active_set_qp_failed(qp));
    qp.status = detail::qp_status::indefinite_hessian;
    CHECK(detail::active_set_qp_failed(qp));
    qp.status = detail::qp_status::optimal;
    CHECK_FALSE(detail::active_set_qp_failed(qp));
}

TEST_CASE("a BFGS reset is spent only on a QP it changes and only under the reset cap", "[sqp][inner-failure]")
{
    detail::dense_ldl_bfgs<double, 2> hessian(2);
    std::size_t resets = 0;
    CHECK_FALSE(detail::reset_for_retry(detail::qp_status::max_iterations, hessian, resets, 5));
    hessian.push(Eigen::Vector2d(1.0, 0.0), Eigen::Vector2d(2.0, 0.5));
    REQUIRE_FALSE(hessian.at_identity());
    CHECK_FALSE(detail::reset_for_retry(detail::qp_status::infeasible, hessian, resets, 5));
    CHECK(resets == 0);
    CHECK(detail::reset_for_retry(detail::qp_status::indefinite_hessian, hessian, resets, 5));
    CHECK((resets == 1 && hessian.at_identity()));
    hessian.push(Eigen::Vector2d(1.0, 0.0), Eigen::Vector2d(2.0, 0.5));
    REQUIRE_FALSE(hessian.at_identity());
    CHECK_FALSE(detail::reset_for_retry(detail::qp_status::unverified, hessian, resets, 1));
    CHECK((resets == 1 && !hessian.at_identity()));
}
