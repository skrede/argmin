#ifndef HPP_GUARD_ARGMIN_TESTS_DEFECTS_ACCEPTABLE_LEVEL_PROBLEMS_H
#define HPP_GUARD_ARGMIN_TESTS_DEFECTS_ACCEPTABLE_LEVEL_PROBLEMS_H

#include <Eigen/Core>

#include <cstdint>

namespace argmin::acceptable_level
{

// (1000 x0 - 2)^2 + (x1 - 1)^2 on 1000 x0 + x1 <= 1: the variables differ in scale by 1000, f* = 2.
struct badvar
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 0; }
    std::int32_t num_inequality() const { return 1; }
    float value(const Eigen::Vector2f& x) const { return (1e3f * x[0] - 2.0f) * (1e3f * x[0] - 2.0f) + (x[1] - 1.0f) * (x[1] - 1.0f); }
    void gradient(const Eigen::Vector2f& x, Eigen::Vector2f& g) const { g = Eigen::Vector2f(2e3f * (1e3f * x[0] - 2.0f), 2.0f * (x[1] - 1.0f)); }
    void constraints(const Eigen::Vector2f& x, Eigen::VectorXf& c) const { c = Eigen::VectorXf::Constant(1, 1.0f - 1e3f * x[0] - x[1]); }
    void constraint_jacobian(const Eigen::Vector2f&, Eigen::MatrixXf& J) const { J = Eigen::RowVector2f(-1e3f, -1.0f); }
};

// The Rosenbrock function on the disk |x|^2 <= 1.5, f* = 0.0086157.
struct rosen_disk
{
    static constexpr std::int32_t problem_dimension = 2;
    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 0; }
    std::int32_t num_inequality() const { return 1; }
    float value(const Eigen::Vector2f& x) const { return 100.0f * (x[1] - x[0] * x[0]) * (x[1] - x[0] * x[0]) + (1.0f - x[0]) * (1.0f - x[0]); }
    void gradient(const Eigen::Vector2f& x, Eigen::Vector2f& g) const { g = Eigen::Vector2f(-400.0f * x[0] * (x[1] - x[0] * x[0]) - 2.0f * (1.0f - x[0]), 200.0f * (x[1] - x[0] * x[0])); }
    void constraints(const Eigen::Vector2f& x, Eigen::VectorXf& c) const { c = Eigen::VectorXf::Constant(1, 1.5f - x.squaredNorm()); }
    void constraint_jacobian(const Eigen::Vector2f& x, Eigen::MatrixXf& J) const { J = Eigen::RowVector2f(-2.0f * x[0], -2.0f * x[1]); }
};

// |x - (2, 3)|^2 on x0 + x1 = 1 and x0 + (1 + e) x1 = 1 + e / 4: two nearly dependent consistent rows meeting at
// (0.75, 0.25), f* = 9.125.
struct neardep_eq
{
    static constexpr std::int32_t problem_dimension = 2;

    explicit neardep_eq(float e)
        : m_e{e}
    {}

    std::int32_t dimension() const { return 2; }
    std::int32_t num_equality() const { return 2; }
    std::int32_t num_inequality() const { return 0; }
    float value(const Eigen::Vector2f& x) const { return (x - Eigen::Vector2f(2.0f, 3.0f)).squaredNorm(); }
    void gradient(const Eigen::Vector2f& x, Eigen::Vector2f& g) const { g = 2.0f * (x - Eigen::Vector2f(2.0f, 3.0f)); }
    void constraints(const Eigen::Vector2f& x, Eigen::VectorXf& c) const { c = Eigen::Vector2f(x[0] + x[1] - 1.0f, x[0] + (1.0f + m_e) * x[1] - 1.0f - 0.25f * m_e); }
    void constraint_jacobian(const Eigen::Vector2f&, Eigen::MatrixXf& J) const { J = (Eigen::Matrix2f() << 1.0f, 1.0f, 1.0f, 1.0f + m_e).finished(); }

private:
    float m_e;
};

}

#endif
