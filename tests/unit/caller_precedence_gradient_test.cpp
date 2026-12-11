#include "precedence_visitor.h"

#include "cases/gradient_cases.h"

#include <catch2/catch_test_macros.hpp>

using namespace argmin;

TEST_CASE("a caller's value wins over every gradient-family hint on both paths", "[precedence]")
{
    precedence::visitor visitor;
    cases::visit_gradient_cases(visitor);
}
