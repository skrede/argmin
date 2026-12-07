#include "coverage_visitors.h"

#include "margin_table.h"

#include "cases/case_options.h"

#include "argmin/solver/nw_sqp_policy.h"
#include "argmin/solver/kraft_slsqp_policy.h"
#include "argmin/solver/filter_nw_sqp_policy.h"

#include "argmin/test_functions/hock_schittkowski.h"

#include <catch2/catch_test_macros.hpp>

using namespace argmin;

TEST_CASE("oracle accepts the hs076 optimality claim of every line-search SQP solver routed to hs024", "[oracle]")
{
    cases::margin_table margins("sqp_hs076");
    cases::judging_visitor judge(margins);
    const hs076<> problem;
    cases::visit_case(judge, cases::case_id{"kraft_slsqp", "inequality", "hs076"}, kraft_slsqp_policy<>{}, problem, cases::gradient_options());
    cases::visit_case(judge, cases::case_id{"nw_sqp", "inequality", "hs076"}, nw_sqp_policy<>{}, problem, cases::gradient_options());
    cases::visit_case(judge, cases::case_id{"filter_nw_sqp", "inequality", "hs076"}, filter_nw_sqp_policy<>{}, problem, cases::gradient_options());
}
