#include "line_search_sqp_families.h"

#include "argmin/solver/filter_slsqp_policy.h"

template void argmin::float_gate::check_line_search_tracks_double<argmin::filter_slsqp_policy, argmin::hs043>();
template void argmin::float_gate::check_line_search_tracks_double<argmin::filter_slsqp_policy, argmin::sd024>();
