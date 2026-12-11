#include "precedence_visitor.h"

#include "cases/stochastic_cases.h"
#include "cases/moving_asymptote_cases.h"

#include <catch2/catch_test_macros.hpp>

using namespace argmin;

TEST_CASE("a caller's value wins over every moving-asymptote and stochastic hint on both paths", "[precedence]")
{
    precedence::visitor visitor;
    cases::visit_moving_asymptote_cases(visitor);
    cases::visit_stochastic_cases(visitor);
    CHECK(visitor.asymptote_cells() == cases::moving_asymptote_keys.size());
}
