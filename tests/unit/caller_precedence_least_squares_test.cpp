#include "precedence_visitor.h"

#include "cases/least_squares_cases.h"
#include "cases/derivative_free_cases.h"

#include <catch2/catch_test_macros.hpp>

using namespace argmin;

TEST_CASE("a caller's value wins over every least-squares and derivative-free hint on both paths", "[precedence]")
{
    precedence::visitor visitor;
    cases::visit_least_squares_cases(visitor);
    cases::visit_derivative_free_cases(visitor);
}
