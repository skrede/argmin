#ifndef HPP_GUARD_ARGMIN_OPTIONS_CONVERGENCE_DEFAULTS_H
#define HPP_GUARD_ARGMIN_OPTIONS_CONVERGENCE_DEFAULTS_H

#include "argmin/types.h"

#include <cstdint>

namespace argmin
{

template <scalar S>
struct convergence_defaults;

template <>
struct convergence_defaults<double>
{
    static constexpr double gradient_threshold = 1e-5;
    static constexpr double objective_threshold = 1e-10;
    // The default of Ipopt's tol option (Ipopt options reference), its bound on the scaled first-order optimality
    // error of Wachter and Biegler 2006, Math. Program. 106(1):25-57, Section 2.1.
    static constexpr double stationarity_threshold = 1e-8;
    static constexpr double step_threshold = 1e-8;
    // SNOPT's Major feasibility tolerance default (Gill, Murray and Saunders, User's Guide for SNOPT 7), applied here as
    // an absolute bound on the raw violation with no scaling by the constraint or iterate size.
    static constexpr double feasibility_tolerance = 1e-6;
    // 100 times the gradient threshold: Ipopt's acceptable_tol over its tol (Ipopt options reference, Termination) and
    // Knitro's near-optimal return code -100, "within a factor of 100" of its stopping tests (Knitro return codes).
    static constexpr double acceptable_stationarity = 1e-3;
    // The pair matches the FunctionTolerance and MaxStallGenerations defaults of MATLAB's ga, which stops on a test of
    // the same shape: the average relative change of the best value over the window falls below the tolerance. The
    // longest plateau before a later improvement measured on the pinned cases is 21 iterations for CMA-ES, 5 for BOBYQA
    // and 0 for the augmented Lagrangian, so the window holds twice each.
    static constexpr double stall_threshold = 1e-6;
    static constexpr std::uint16_t stall_window = 50;
    // The bound on the start-gradient stationarity scale is the ratio of Knitro's default opttol_abs (1e-3) to its
    // opttol (1e-6), the most a scaled first-order test loosens there (Knitro user guide, "Termination criteria").
    static constexpr double stationarity_scale_cap = 1e3;
};

template <>
struct convergence_defaults<float>
{
    // A precision-class value keeps the double row's fraction of the available precision:
    // t_f = eps_f ^ (ln t_d / ln eps_d), rounded to one significant figure.
    static constexpr float gradient_threshold = 6e-3f;      // rule
    static constexpr float objective_threshold = 4e-5f;     // rule
    static constexpr float stationarity_threshold = 3e-4f;  // rule
    static constexpr float step_threshold = 3e-4f;          // rule
    static constexpr float feasibility_tolerance = 2e-3f;   // rule
    // Measured on the float SQP stall probes: the rule's 5e-2 still admits 9 of 141 stalls far from the optimum, 1e-2 admits 2.
    static constexpr float acceptable_stationarity = 1e-2f; // measured
    static constexpr float stall_threshold = 2e-3f;         // rule
    static constexpr std::uint16_t stall_window = 50;
    static constexpr float stationarity_scale_cap = 1e3f;
};

}

#endif
