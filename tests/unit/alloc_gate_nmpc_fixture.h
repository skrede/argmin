#ifndef HPP_GUARD_ARGMIN_TESTS_UNIT_ALLOC_GATE_NMPC_FIXTURE_H
#define HPP_GUARD_ARGMIN_TESTS_UNIT_ALLOC_GATE_NMPC_FIXTURE_H

#include <Eigen/Core>

#include <cmath>
#include <cstdint>

namespace argmin::alloc_gate
{

// ctrlpp's NMPC decision layout z = [x_0 .. x_h, u_0 .. u_{h-1}] with two states and one input, so n = 3h + 2 and
// the initial-state and dynamics rows give 2(h + 1) equalities: h = 20 is ctrlpp's benchmark shape, n = 62.
struct nmpc_layout
{
    std::int32_t horizon;

    std::int32_t dimension() const { return 3 * horizon + 2; }

    std::int32_t equality_rows() const { return 2 * (horizon + 1); }

    std::int32_t input(std::int32_t k) const { return equality_rows() + k; }

    double state_weight(std::int32_t i) const { return i >= 2 * horizon ? 10.0 : 1.0; }
};

// A pendulum under that layout, dt 0.1, started at angle 1: the dynamics rows are nonlinear, the input is boxed to
// [-1, 1] and the states to [-1e3, 1e3].
struct nmpc_pendulum
{
    using vector_type = Eigen::VectorXd;

    static constexpr std::int32_t problem_dimension = Eigen::Dynamic;
    static constexpr double dt = 0.1;

    nmpc_layout layout;

    std::int32_t dimension() const { return layout.dimension(); }

    std::int32_t num_equality() const { return layout.equality_rows(); }

    std::int32_t num_inequality() const { return 0; }

    double value(const vector_type& z) const
    {
        double f = 0.0;
        for(std::int32_t i = 0; i < layout.equality_rows(); ++i)
            f += layout.state_weight(i) * z[i] * z[i];
        for(std::int32_t k = 0; k < layout.horizon; ++k)
            f += 0.1 * z[layout.input(k)] * z[layout.input(k)];
        return 0.5 * f;
    }

    void gradient(const vector_type& z, vector_type& g) const
    {
        for(std::int32_t i = 0; i < layout.equality_rows(); ++i)
            g[i] = layout.state_weight(i) * z[i];
        for(std::int32_t k = 0; k < layout.horizon; ++k)
            g[layout.input(k)] = 0.1 * z[layout.input(k)];
    }

    template <typename Values>
    void constraints(const vector_type& z, Values& c) const
    {
        c[0] = z[0] - 1.0;
        c[1] = z[1];
        for(std::int32_t k = 0; k < layout.horizon; ++k)
        {
            const double p = z[2 * k];
            const double v = z[2 * k + 1];
            c[2 + 2 * k] = z[2 * k + 2] - (p + dt * v);
            c[3 + 2 * k] = z[2 * k + 3] - (v + dt * (z[layout.input(k)] - std::sin(p)));
        }
    }

    template <typename Jacobian>
    void constraint_jacobian(const vector_type& z, Jacobian& J) const
    {
        J.setZero();
        J(0, 0) = 1.0;
        J(1, 1) = 1.0;
        for(std::int32_t k = 0; k < layout.horizon; ++k)
        {
            const std::int32_t r = 2 + 2 * k;
            J(r, 2 * k + 2) = 1.0;
            J(r, 2 * k) = -1.0;
            J(r, 2 * k + 1) = -dt;
            J(r + 1, 2 * k + 3) = 1.0;
            J(r + 1, 2 * k + 1) = -1.0;
            J(r + 1, 2 * k) = dt * std::cos(z[2 * k]);
            J(r + 1, layout.input(k)) = -dt;
        }
    }

    vector_type lower_bounds() const { return bounds(-1.0, -1e3); }

    vector_type upper_bounds() const { return bounds(1.0, 1e3); }

    vector_type initial_point() const { return vector_type::Zero(dimension()); }

private:
    vector_type bounds(double input, double state) const
    {
        vector_type b = vector_type::Constant(dimension(), state);
        b.tail(layout.horizon).setConstant(input);
        return b;
    }
};

}

#endif
