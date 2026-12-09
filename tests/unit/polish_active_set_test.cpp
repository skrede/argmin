#include "argmin/qp/detail/polish_passes.h"
#include "argmin/qp/detail/polish_active_set.h"

#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <initializer_list>

using argmin::detail::polish_active_set;
using argmin::detail::polish_pass;
using argmin::detail::refine_polish;
using argmin::detail::run_polish_passes;

namespace
{

using rows = std::vector<std::int32_t>;

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double sign_tol = 1e-12;
constexpr double violation_tol = 1e-9;
constexpr double eq_tol = 1e-9;

Eigen::VectorXd values(std::initializer_list<double> v)
{
    Eigen::VectorXd out(static_cast<Eigen::Index>(v.size()));
    Eigen::Index i = 0;
    for(const double x : v)
        out[i++] = x;
    return out;
}

// Rows 0 and 1 are one-sided, row 2 an equality, row 3 a two-sided box, row 4 unbounded.
struct fixture
{
    Eigen::VectorXd l{values({0.0, -inf, 1.0, -1.0, -inf})};
    Eigen::VectorXd u{values({inf, 0.0, 1.0, 1.0, inf})};
    polish_active_set<double> set{5};

    fixture() { set.select(values({-2.0, 3.0, -1.0, 0.0, 0.0}), 5, sign_tol); }

    bool correct(const Eigen::VectorXd& y, const Eigen::VectorXd& ax)
    {
        return set.correct(y, ax, l, u, 5, sign_tol, violation_tol, eq_tol);
    }
};

// A scripted pass sequence: each call returns the next outcome and counts itself.
struct scripted_passes
{
    std::vector<polish_pass> outcomes;
    std::size_t calls{0};

    polish_pass operator()() { return outcomes[std::min(calls++, outcomes.size() - 1)]; }
};

struct scripted_refinement
{
    std::vector<double> norms;
    std::int32_t applied{0};

    std::int32_t run(std::int32_t fixed, std::int32_t max, double floor)
    {
        std::size_t next = 0;
        const auto residual = [&] { return norms[std::min(next++, norms.size() - 1)]; };
        const auto apply = [&] { ++applied; };
        return refine_polish(residual, apply, fixed, max, floor);
    }
};

}

TEST_CASE("polish active set selects rows whose multiplier clears the threshold, in ascending order", "[qp][polish_active_set]")
{
    const Eigen::VectorXd y = values({0.5, -1e-13, -3.0, 2e-12, 4.0, -0.25, 0.0});
    polish_active_set<double> set(7);
    set.select(y, 7, 1e-12);
    rows lower;
    rows upper;
    for(std::int32_t i = 0; i < 7; ++i)
    {
        if(y[i] < -1e-12)
            lower.push_back(i);
        else if(y[i] > 1e-12)
            upper.push_back(i);
    }
    CHECK(set.lower() == lower);
    CHECK(set.upper() == upper);
    CHECK(set.lower() == rows{2, 5});
    CHECK(set.upper() == rows{0, 3, 4});
    CHECK(set.size() == 5);
}

TEST_CASE("polish active set drops a lower row whose multiplier turned positive", "[qp][polish_active_set]")
{
    fixture f;
    REQUIRE(f.set.lower() == rows{0, 2});
    CHECK(f.correct(values({0.5, 1.0, -1.0, 0.0, 0.0}), values({0.0, 0.0, 1.0, 0.0, 0.0})));
    CHECK(f.set.lower() == rows{2});
    CHECK(f.set.upper() == rows{1});
}

TEST_CASE("polish active set drops an upper row whose multiplier turned negative", "[qp][polish_active_set]")
{
    fixture f;
    REQUIRE(f.set.upper() == rows{1});
    CHECK(f.correct(values({-1.0, -0.5, -1.0, 0.0, 0.0}), values({0.0, 0.0, 1.0, 0.0, 0.0})));
    CHECK(f.set.lower() == rows{0, 2});
    CHECK(f.set.upper().empty());
}

TEST_CASE("polish active set keeps an equality row whatever the sign of its multiplier", "[qp][polish_active_set]")
{
    fixture f;
    CHECK_FALSE(f.correct(values({-1.0, 1.0, 5.0, 0.0, 0.0}), values({0.0, 0.0, 1.0, 0.0, 0.0})));
    CHECK(f.set.lower() == rows{0, 2});
    polish_active_set<double> upper_eq(1);
    upper_eq.select(values({2.0}), 1, sign_tol);
    CHECK_FALSE(upper_eq.correct(values({-7.0}), values({1.0}), values({1.0}), values({1.0}), 1, sign_tol, violation_tol, eq_tol));
    CHECK(upper_eq.upper() == rows{0});
}

TEST_CASE("polish active set adds an inactive row violated beyond the relative tolerance", "[qp][polish_active_set]")
{
    fixture f;
    CHECK(f.correct(values({-1.0, 1.0, -1.0, 0.0, 0.0}), values({0.0, 0.0, 1.0, -1.0 - 1e-6, 0.0})));
    CHECK(f.set.lower() == rows{0, 2, 3});
    fixture g;
    CHECK(g.correct(values({-1.0, 1.0, -1.0, 0.0, 0.0}), values({0.0, 0.0, 1.0, 1.0 + 1e-6, 0.0})));
    CHECK(g.set.upper() == rows{1, 3});
}

TEST_CASE("polish active set ignores a violation within the tolerance and an infinite bound", "[qp][polish_active_set]")
{
    fixture f;
    CHECK_FALSE(f.correct(values({-1.0, 1.0, -1.0, 0.0, 0.0}), values({0.0, 0.0, 1.0, 1.0 + 5e-10, 1e300})));
    CHECK_FALSE(f.correct(values({-1.0, 1.0, -1.0, 0.0, 0.0}), values({0.0, 0.0, 1.0, -1.0 - 5e-10, -1e300})));
    CHECK(f.set.lower() == rows{0, 2});
    CHECK(f.set.upper() == rows{1});
}

TEST_CASE("polish active set reports a fixed point and leaves its lists unchanged", "[qp][polish_active_set]")
{
    fixture f;
    const rows lower = f.set.lower();
    const rows upper = f.set.upper();
    CHECK_FALSE(f.correct(values({-1.0, 1.0, -1.0, 0.0, 0.0}), values({0.0, 0.0, 1.0, 0.5, 3.0})));
    CHECK(f.set.lower() == lower);
    CHECK(f.set.upper() == upper);
}

TEST_CASE("polish active set corrects in float", "[qp][polish_active_set]")
{
    const float finf = std::numeric_limits<float>::infinity();
    const Eigen::VectorXf l = Eigen::Vector3f(0.0f, -finf, -1.0f);
    const Eigen::VectorXf u = Eigen::Vector3f(finf, 0.0f, 1.0f);
    polish_active_set<float> set(3);
    set.select(Eigen::Vector3f(-1.0f, 1.0f, 0.0f), 3, 5e-6f);
    const Eigen::VectorXf y = Eigen::Vector3f(1.0f, 1.0f, 0.0f);
    const Eigen::VectorXf ax = Eigen::Vector3f(0.0f, 0.0f, 1.01f);
    CHECK(set.correct(y, ax, l, u, 3, 5e-6f, 1e-4f, 1e-4f));
    CHECK(set.lower().empty());
    CHECK(set.upper() == rows{1, 2});
}

TEST_CASE("polish pass driver accepts a settled pass and rejects a failed one", "[qp][polish_active_set]")
{
    scripted_passes settled{{polish_pass::settled}};
    CHECK(run_polish_passes(settled, 10));
    CHECK(settled.calls == 1);
    scripted_passes failed{{polish_pass::corrected, polish_pass::failed}};
    CHECK_FALSE(run_polish_passes(failed, 10));
    CHECK(failed.calls == 2);
}

TEST_CASE("polish pass driver rejects a correction that cycles past the cap", "[qp][polish_active_set]")
{
    scripted_passes cycling{{polish_pass::corrected}};
    CHECK_FALSE(run_polish_passes(cycling, 4));
    CHECK(cycling.calls == 5);
    scripted_passes none{{polish_pass::corrected, polish_pass::settled}};
    CHECK_FALSE(run_polish_passes(none, 0));
    CHECK(none.calls == 1);
}

TEST_CASE("polish pass driver accepts a correction that settles on the last allowed pass", "[qp][polish_active_set]")
{
    scripted_passes last{{polish_pass::corrected, polish_pass::corrected, polish_pass::corrected, polish_pass::settled}};
    CHECK(run_polish_passes(last, 3));
    CHECK(last.calls == 4);
}

TEST_CASE("polish refinement never runs fewer than its fixed passes", "[qp][polish_active_set]")
{
    scripted_refinement r{{1e-20, 1e-20, 1e-20, 1e-20}};
    CHECK(r.run(3, 30, 1e-16) == 3);
    CHECK(r.applied == 3);
}

TEST_CASE("polish refinement stops once the residual reaches the round-off floor", "[qp][polish_active_set]")
{
    scripted_refinement r{{1e-2, 1e-6, 1e-10, 1e-13, 1e-17, 1e-18}};
    CHECK(r.run(2, 30, 1e-16) == 4);
    CHECK(r.applied == 4);
}

TEST_CASE("polish refinement stops once the residual stops falling", "[qp][polish_active_set]")
{
    scripted_refinement r{{1e-2, 1e-6, 1e-8, 1e-7, 1e-9}};
    CHECK(r.run(2, 30, 1e-16) == 3);
    CHECK(r.applied == 3);
}

TEST_CASE("polish refinement stops at the larger of its fixed passes and its cap", "[qp][polish_active_set]")
{
    std::vector<double> falling;
    for(std::int32_t k = 0; k < 50; ++k)
        falling.push_back(1.0 / static_cast<double>(k + 1));
    scripted_refinement capped{falling};
    CHECK(capped.run(3, 10, 1e-16) == 10);
    scripted_refinement fixed_wins{falling};
    CHECK(fixed_wins.run(12, 10, 1e-16) == 12);
    CHECK(fixed_wins.applied == 12);
}

TEST_CASE("polish refinement with no fixed passes runs nothing", "[qp][polish_active_set]")
{
    scripted_refinement r{{1.0, 0.5, 0.25}};
    CHECK(r.run(0, 30, 1e-16) == 0);
    CHECK(r.applied == 0);
}
