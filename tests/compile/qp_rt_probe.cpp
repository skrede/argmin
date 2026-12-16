// Built and linked with -fno-exceptions -fno-rtti as well as with the default flags, and scanned for <chrono> and RNG
// facilities, so every QP entry point called here is held to the real-time claims of the QP rows in the RT matrix.

#include "argmin/qp/dense_admm_qp.h"
#include "argmin/qp/sparse_admm_qp.h"
#include "argmin/qp/dense_active_set_qp.h"

#include "argmin/types.h"
#include "argmin/expected.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <cstdint>
#include <optional>
#include <type_traits>

namespace
{

struct qp_data
{
    Eigen::MatrixXd P;
    Eigen::VectorXd q;
    Eigen::VectorXd q_next;
    Eigen::MatrixXd A;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
};

qp_data make_data()
{
    qp_data d{Eigen::MatrixXd(3, 3), Eigen::VectorXd(3), Eigen::VectorXd(3), Eigen::MatrixXd(4, 3), Eigen::VectorXd(4), Eigen::VectorXd(4)};
    d.P << 4.0, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 2.0;
    d.q << 1.0, -2.0, 0.5;
    d.q_next << -1.0, 1.0, 0.25;
    d.A << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0;
    d.l << -1.0, -1.0, -1.0, 0.0;
    d.u << 1.0, 1.0, 1.0, 0.0;
    return d;
}

template <typename Result>
std::int32_t failures(const argmin::expected<Result, argmin::qp_error>& solved)
{
    return solved.has_value() && solved->status == argmin::qp_solve_status::solved ? 0 : 1;
}

template <typename Result>
std::int32_t failures(const std::optional<argmin::qp_error>& error, const Result& out)
{
    return !error && out.status == argmin::qp_solve_status::solved ? 0 : 1;
}

template <typename Solver, typename X>
std::int32_t seed(Solver& solver, const X& x, const Eigen::VectorXd& y)
{
    if constexpr(std::is_void_v<decltype(solver.warm_start(x, y))>)
    {
        solver.warm_start(x, y);
        return 0;
    }
    else
        return solver.warm_start(x, y) ? 1 : 0;
}

template <typename Solver, typename Pm, typename Am, typename Qv>
std::int32_t exercise(Solver solver, const Pm& P, const Qv& q, const Qv& q_next, const Am& A, const qp_data& d)
{
    const auto solved = solver.solve(P, q, A, d.l, d.u);
    std::int32_t failed = failures(solved);
    if(solved.has_value())
        failed += seed(solver, solved->x, solved->y);
    failed += failures(solver.resolve(q_next, d.l, d.u));
    typename Solver::result_type out;
    failed += failures(solver.solve_into(P, q, A, d.l, d.u, out), out);
    failed += failures(solver.resolve_into(q_next, d.l, d.u, out), out);
    solver.reset();
    return failed;
}

std::int32_t exercise_fixed(const qp_data& d)
{
    const argmin::matrix<double, 3, 3> P = d.P;
    const argmin::vector<double, 3> q = d.q;
    const argmin::vector<double, 3> q_next = d.q_next;
    const argmin::matrix<double, argmin::dynamic_dimension, 3> A = d.A;
    return exercise(argmin::dense_admm_qp_solver<double, 3>(3, 4), P, q, q_next, A, d) + exercise(argmin::dense_active_set_qp_solver<double, 3>(3, 4), P, q, q_next, A, d);
}

std::int32_t exercise_dynamic(const qp_data& d)
{
    const Eigen::SparseMatrix<double> P = d.P.sparseView();
    const Eigen::SparseMatrix<double> A = d.A.sparseView();
    std::int32_t failed = exercise(argmin::dense_admm_qp_solver<double>(3, 4), d.P, d.q, d.q_next, d.A, d);
    failed += exercise(argmin::dense_active_set_qp_solver<double>(3, 4), d.P, d.q, d.q_next, d.A, d);
    return failed + exercise(argmin::sparse_admm_qp_solver<double>(), P, d.q, d.q_next, A, d);
}

}

int main()
{
    const qp_data d = make_data();
    return exercise_fixed(d) + exercise_dynamic(d) == 0 ? 0 : 1;
}
