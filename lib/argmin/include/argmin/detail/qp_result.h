#ifndef HPP_GUARD_ARGMIN_DETAIL_QP_RESULT_H
#define HPP_GUARD_ARGMIN_DETAIL_QP_RESULT_H

#include "argmin/types.h"

#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

// max_iterations: the iteration cap was reached; unverified: the loop stopped earlier at a point its terminal KKT check rejected.
enum class qp_status { optimal, infeasible, max_iterations, indefinite_hessian, unverified };

// MaxM bounds the multiplier storage without fixing its runtime length: a box-constrained solve returns m_eq + m_ineq + 2n
// multipliers, so a solver with compile-time bounds sizes lambda at runtime up to MaxM with inline storage.
template <typename Scalar = double, int N = argmin::dynamic_dimension,
          int M = argmin::dynamic_dimension, int MaxM = M>
struct qp_result
{
    Eigen::Vector<Scalar, N> x;
    Eigen::Matrix<Scalar, M, 1, 0, MaxM, 1> lambda;
    qp_status status{qp_status::optimal};
    std::int32_t iterations{0};
    // x satisfies its rows within the terminal verification tolerance; only active_set_qp_solver sets it.
    bool primal_feasible{false};
    // The slack s at the optimum of the augmented recovery QP (Kraft 1988, section 3.4), in [0, 1], where 1 relaxes the
    // constraints fully; 0 whenever the direct path produced the step.
    Scalar relaxation_factor{Scalar(0)};
};

}

#endif
