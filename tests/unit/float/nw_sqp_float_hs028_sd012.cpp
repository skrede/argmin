#include "line_search_sqp_families.h"

#include "argmin/solver/nw_sqp_policy.h"

template void argmin::float_gate::check_line_search_tracks_double<argmin::nw_sqp_policy, argmin::hs028>();
template void argmin::float_gate::check_line_search_tracks_double<argmin::nw_sqp_policy, argmin::sd012>();
