#include "creeping_policy.h"

#include "argmin/result/status.h"

#include "argmin/options/convergence_defaults.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <cstdint>
#include <optional>

using namespace argmin;
using namespace argmin::test;

TEMPLATE_TEST_CASE("a step without a rejected small-step stop restarts the count", "[solver][convergence][rejected-stop-cap]", double, float)
{
    using S = TestType;

    SECTION("a full step after every three rejections never reaches a window of four")
    {
        const auto result = make_creeping<S>(creeping<S>(4), with_window<S>(4)).solve();
        CHECK(result.status == solver_status::max_iterations);
        CHECK(result.iterations == 200);
    }

    SECTION("three rejections, a full step, then four rejections")
    {
        const auto result = make_creeping<S>(creeping<S>(5), with_window<S>(4)).solve();
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 9);
    }
}

TEMPLATE_TEST_CASE("every solve path counts rejected small-step stops", "[solver][convergence][rejected-stop-cap]", double, float)
{
    using S = TestType;

    SECTION("an explicit solve with the caller's window on a solver built without one")
    {
        const auto result = make_creeping<S>(creeping<S>(0), with_window<S>(std::nullopt)).solve(with_window<S>(4));
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 5);
    }

    SECTION("a resumed budget keeps the count")
    {
        auto solver = make_creeping<S>(creeping<S>(0), with_window<S>(4));
        CHECK(solver.step_n(3).status == solver_status::budget_exhausted);
        const auto result = solver.step_n(3);
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 5);
    }

    SECTION("the public step")
    {
        auto solver = make_creeping<S>(creeping<S>(0), with_window<S>(4));
        std::uint32_t steps = 0;
        for(; solver.status() == solver_status::running && steps < 200; ++steps)
            solver.step();
        CHECK(solver.status() == solver_status::objective_stalled);
        CHECK(steps == 5);
    }

    SECTION("a reset starts the count again")
    {
        auto solver = make_creeping<S>(creeping<S>(0), with_window<S>(4));
        CHECK(solver.solve().status == solver_status::objective_stalled);
        solver.reset(Eigen::VectorX<S>::Constant(1, S(3)));
        const auto result = solver.solve();
        CHECK(result.status == solver_status::objective_stalled);
        CHECK(result.iterations == 5);
    }
}
