#include "line_search_sqp_families.h"

#include "argmin/solver/filter_nw_sqp_policy.h"

#include <catch2/catch_test_macros.hpp>

using namespace argmin;
using namespace argmin::float_gate;

// Each pair of fixtures is instantiated in its own translation unit: all four in one peak above a CI runner's memory
// in a Debug sanitizer build.
extern template void argmin::float_gate::check_line_search_tracks_double<argmin::filter_nw_sqp_policy, argmin::hs071>();
extern template void argmin::float_gate::check_line_search_tracks_double<argmin::filter_nw_sqp_policy, argmin::hs024>();
extern template void argmin::float_gate::check_line_search_tracks_double<argmin::filter_nw_sqp_policy, argmin::hs043>();
extern template void argmin::float_gate::check_line_search_tracks_double<argmin::filter_nw_sqp_policy, argmin::sd024>();

TEST_CASE("filter_nw_sqp in float tracks double on constrained Hock-Schittkowski fixtures at its own defaults", "[float]")
{
    check_filter_family<filter_nw_sqp_policy>();
}
