#include "line_search_sqp_families.h"

#include "argmin/solver/nw_sqp_policy.h"

#include <catch2/catch_test_macros.hpp>

using namespace argmin;
using namespace argmin::float_gate;

// Each pair of fixtures is instantiated in its own translation unit: all four in one peak above a CI runner's memory
// in a Debug sanitizer build.
extern template void argmin::float_gate::check_line_search_tracks_double<argmin::nw_sqp_policy, argmin::hs071>();
extern template void argmin::float_gate::check_line_search_tracks_double<argmin::nw_sqp_policy, argmin::hs035>();
extern template void argmin::float_gate::check_line_search_tracks_double<argmin::nw_sqp_policy, argmin::hs028>();
extern template void argmin::float_gate::check_line_search_tracks_double<argmin::nw_sqp_policy, argmin::sd012>();

TEST_CASE("nw_sqp in float tracks double on constrained Hock-Schittkowski fixtures at its own defaults", "[float]")
{
    check_line_search_family<nw_sqp_policy>();
}
