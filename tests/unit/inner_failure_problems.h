#ifndef HPP_GUARD_ARGMIN_TESTS_UNIT_INNER_FAILURE_PROBLEMS_H
#define HPP_GUARD_ARGMIN_TESTS_UNIT_INNER_FAILURE_PROBLEMS_H

#include <Eigen/Core>

#include <cstdint>

namespace argmin::inner_failure
{

// |x - (2, 3, 5)|^2 on x_i <= 1: from the origin the active-set QP adds one blocking row per iteration.
struct blocking_rows
{
    static constexpr std::int32_t problem_dimension = 3;
    std::int32_t dimension() const { return 3; }
    std::int32_t num_equality() const { return 0; }
    std::int32_t num_inequality() const { return 3; }
    double value(const Eigen::Vector3d& x) const { return (x - Eigen::Vector3d(2.0, 3.0, 5.0)).squaredNorm(); }
    void gradient(const Eigen::Vector3d& x, Eigen::Vector3d& g) const { g = 2.0 * (x - Eigen::Vector3d(2.0, 3.0, 5.0)); }
    void constraints(const Eigen::Vector3d& x, Eigen::VectorXd& c) const { c = Eigen::Vector3d::Ones() - x; }
    void constraint_jacobian(const Eigen::Vector3d&, Eigen::MatrixXd& J) const { J = -Eigen::Matrix3d::Identity(); }
};

// x0 + x1 + 3 = 0 with x1 >= 2 and x1 <= 0: no point is feasible and every linearization is inconsistent.
struct inconsistent_rows
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 1; }
    std::int32_t num_inequality() const { return 2; }
    double value(const Eigen::Vector2d& x) const { return 0.5 * x.squaredNorm() - 10.0 * x.sum(); }
    void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const { g = x - Eigen::Vector2d::Constant(10.0); }
    void constraints(const Eigen::Vector2d& x, Eigen::VectorXd& c) const { c = Eigen::Vector3d(x.sum() + 3.0, x[1] - 2.0, -x[1]); }
    void constraint_jacobian(const Eigen::Vector2d&, Eigen::MatrixXd& J) const { J = (Eigen::Matrix<double, 3, 2>() << 1.0, 1.0, 0.0, 1.0, 0.0, -1.0).finished(); }
};

// x0 + x1 = 1 stated twice: the equality block is rank-deficient, so the least-squares QP of the Kraft family
// cannot solve any linearization of it.
struct repeated_row
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 2; }
    std::int32_t num_inequality() const { return 0; }
    double value(const Eigen::Vector2d& x) const { return (x - Eigen::Vector2d(2.0, 3.0)).squaredNorm(); }
    void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const { g = 2.0 * (x - Eigen::Vector2d(2.0, 3.0)); }
    void constraints(const Eigen::Vector2d& x, Eigen::VectorXd& c) const { c = Eigen::VectorXd::Constant(2, x.sum() - 1.0); }
    void constraint_jacobian(const Eigen::Vector2d&, Eigen::MatrixXd& J) const { J = Eigen::MatrixXd::Ones(2, 2); }
};

// |x - (3, 1)|^2 on x0^2 = 1, solved by (1, 1). The constraint gradient vanishes at x0 = 0, so the linearization
// at the origin is inconsistent and no restoration step leaves it.
struct flat_row
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 1; }
    std::int32_t num_inequality() const { return 0; }
    double value(const Eigen::Vector2d& x) const { return (x - Eigen::Vector2d(3.0, 1.0)).squaredNorm(); }
    void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const { g = 2.0 * (x - Eigen::Vector2d(3.0, 1.0)); }
    void constraints(const Eigen::Vector2d& x, Eigen::VectorXd& c) const { c = Eigen::VectorXd::Constant(1, x[0] * x[0] - 1.0); }
    void constraint_jacobian(const Eigen::Vector2d& x, Eigen::MatrixXd& J) const { J = Eigen::RowVector2d(2.0 * x[0], 0.0); }
};

// x0 + 1e-8 x1 >= 1 and -x0 + 1e-8 x1 >= 1 meet only at x1 >= 1e8, so the active-set QP from the origin stops unverified
// at a point outside its rows.
struct sharp_wedge
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 0; }
    std::int32_t num_inequality() const { return 2; }
    double value(const Eigen::Vector2d& x) const { return 0.5 * x.squaredNorm(); }
    void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const { g = x; }
    void constraints(const Eigen::Vector2d& x, Eigen::VectorXd& c) const { c = Eigen::Vector2d(x[0] + 1e-8 * x[1] - 1.0, -x[0] + 1e-8 * x[1] - 1.0); }
    void constraint_jacobian(const Eigen::Vector2d&, Eigen::MatrixXd& J) const { J = (Eigen::Matrix2d() << 1.0, 1e-8, -1.0, 1e-8).finished(); }
};

// |x - (3, 1)|^2 on (x0 + 0.5)^2 = 4 with -0.5 <= x0 <= 1.5, solved by (1.5, 1). At the origin the linearized row
// needs a step of 3.75 in x0 and the box allows 1.5, so only a restoration step leaves it.
struct box_conflict
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 1; }
    std::int32_t num_inequality() const { return 0; }
    double value(const Eigen::Vector2d& x) const { return (x - Eigen::Vector2d(3.0, 1.0)).squaredNorm(); }
    void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const { g = 2.0 * (x - Eigen::Vector2d(3.0, 1.0)); }
    void constraints(const Eigen::Vector2d& x, Eigen::VectorXd& c) const { c = Eigen::VectorXd::Constant(1, (x[0] + 0.5) * (x[0] + 0.5) - 4.0); }
    void constraint_jacobian(const Eigen::Vector2d& x, Eigen::MatrixXd& J) const { J = Eigen::RowVector2d(2.0 * (x[0] + 0.5), 0.0); }
    Eigen::Vector2d lower_bounds() const { return Eigen::Vector2d(-0.5, -1e30); }
    Eigen::Vector2d upper_bounds() const { return Eigen::Vector2d(1.5, 1e30); }
};

// |x - (3, 1)|^2 on x0^2 = 4 with 0 <= x0 <= 3, solved by (2, 1) inside the box. Near x0 = 0 the linearized row
// needs a step in x0 far past the upper bound, so only a restoration step leaves it.
struct interior_root
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 1; }
    std::int32_t num_inequality() const { return 0; }
    double value(const Eigen::Vector2d& x) const { return (x - Eigen::Vector2d(3.0, 1.0)).squaredNorm(); }
    void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const { g = 2.0 * (x - Eigen::Vector2d(3.0, 1.0)); }
    void constraints(const Eigen::Vector2d& x, Eigen::VectorXd& c) const { c = Eigen::VectorXd::Constant(1, x[0] * x[0] - 4.0); }
    void constraint_jacobian(const Eigen::Vector2d& x, Eigen::MatrixXd& J) const { J = Eigen::RowVector2d(2.0 * x[0], 0.0); }
    Eigen::Vector2d lower_bounds() const { return Eigen::Vector2d(0.0, -1e30); }
    Eigen::Vector2d upper_bounds() const { return Eigen::Vector2d(3.0, 1e30); }
};

// |x|^2 on x0 = 2 with 0 <= x0 <= 1, which no point satisfies. From x0 = 2 the row holds and only the bound is
// violated, so the QP is infeasible while a restoration of the rows succeeds where it stands.
struct row_outside_box
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 1; }
    std::int32_t num_inequality() const { return 0; }
    double value(const Eigen::Vector2d& x) const { return x.squaredNorm(); }
    void gradient(const Eigen::Vector2d& x, Eigen::Vector2d& g) const { g = 2.0 * x; }
    void constraints(const Eigen::Vector2d& x, Eigen::VectorXd& c) const { c = Eigen::VectorXd::Constant(1, x[0] - 2.0); }
    void constraint_jacobian(const Eigen::Vector2d&, Eigen::MatrixXd& J) const { J = Eigen::RowVector2d(1.0, 0.0); }
    Eigen::Vector2d lower_bounds() const { return Eigen::Vector2d(0.0, -10.0); }
    Eigen::Vector2d upper_bounds() const { return Eigen::Vector2d(1.0, 10.0); }
};

// x0^2 + 1e4 x1^2 on x0 + x1 >= 1 in float, solved by (1e4, 1) / 10001 with f* = 1e4 / 10001. Along the way the
// active-set QP stops unverified at a point inside its row.
struct scaled_halfplane
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 0; }
    std::int32_t num_inequality() const { return 1; }
    float value(const Eigen::Vector2f& x) const { return x[0] * x[0] + 1e4f * x[1] * x[1]; }
    void gradient(const Eigen::Vector2f& x, Eigen::Vector2f& g) const { g = Eigen::Vector2f(2.0f * x[0], 2e4f * x[1]); }
    void constraints(const Eigen::Vector2f& x, Eigen::VectorXf& c) const { c = Eigen::VectorXf::Constant(1, x.sum() - 1.0f); }
    void constraint_jacobian(const Eigen::Vector2f&, Eigen::MatrixXf& J) const { J = Eigen::RowVector2f(1.0f, 1.0f); }
};

}

#endif
