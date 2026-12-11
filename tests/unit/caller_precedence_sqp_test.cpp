#include "precedence_visitor.h"

#include "cases/sqp_cases.h"
#include "cases/trust_region_sqp_cases.h"

#include <catch2/catch_test_macros.hpp>

using namespace argmin;

TEST_CASE("a caller's value wins over every sequential quadratic programming hint on both paths", "[precedence]")
{
    precedence::visitor visitor;
    cases::visit_sqp_cases(visitor);
    cases::visit_trust_region_sqp_cases(visitor);
}
