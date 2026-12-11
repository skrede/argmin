#ifndef HPP_GUARD_ARGMIN_TESTS_DEFECTS_QP_ALLOC_PROBLEMS_H
#define HPP_GUARD_ARGMIN_TESTS_DEFECTS_QP_ALLOC_PROBLEMS_H

#include <Eigen/Core>

#include <cmath>
#include <cstdint>

namespace argmin::defects
{

// ctrlpp's NMPC decision layout z = [x_0 .. x_h, u_0 .. u_{h-1}] with two states and one input, so n = 3h + 2 and
// the initial-state and dynamics rows give 2(h + 1) equalities: h = 10 is n = 32, h = 20 is n = 62.
struct mpc_layout
{
    std::int32_t horizon;

    std::int32_t dimension() const { return 3 * horizon + 2; }

    std::int32_t equality_rows() const { return 2 * (horizon + 1); }

    std::int32_t input(std::int32_t k) const { return equality_rows() + k; }

    double state_weight(std::int32_t i) const { return i >= 2 * horizon ? 10.0 : 1.0; }
};

// A pendulum under that layout, dt 0.1: the dynamics rows are nonlinear, the input is boxed to [-1, 1] and the
// states to [-1e3, 1e3].
struct pendulum_nmpc
{
    using vector_type = Eigen::VectorXd;

    static constexpr std::int32_t problem_dimension = Eigen::Dynamic;
    static constexpr double dt = 0.1;

    mpc_layout layout;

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

// The linearized double integrator under the same layout, in the canonical form l <= Az <= u: the dynamics rows are
// equalities and the input rows a box of half-width 0.5. Step k moves the initial state and the position reference,
// so the set of saturated inputs changes along a sequence.
struct canonical_qp
{
    Eigen::MatrixXd P;
    Eigen::VectorXd q;
    Eigen::MatrixXd A;
    Eigen::VectorXd l;
    Eigen::VectorXd u;
};

inline void set_stage_rows(canonical_qp& qp, const mpc_layout& s, std::int32_t k)
{
    const std::int32_t r = 2 + 2 * k, x = 2 * k, u = s.input(k);
    qp.A.row(r).segment(x, 3) << -1.0, -0.1, 1.0;
    qp.A(r, u) = -0.005;
    qp.A(r + 1, x + 1) = -1.0;
    qp.A(r + 1, x + 3) = 1.0;
    qp.A(r + 1, u) = -0.1;
    qp.A(s.equality_rows() + k, u) = 1.0;
    qp.P(u, u) = 0.1;
}

inline canonical_qp mpc_canonical_qp(const mpc_layout& s, std::int32_t step)
{
    const std::int32_t n = s.dimension(), m_eq = s.equality_rows(), m = m_eq + s.horizon;
    canonical_qp qp{Eigen::MatrixXd::Zero(n, n), Eigen::VectorXd::Zero(n), Eigen::MatrixXd::Zero(m, n),
                    Eigen::VectorXd::Constant(m, -0.5), Eigen::VectorXd::Constant(m, 0.5)};
    qp.A(0, 0) = 1.0;
    qp.A(1, 1) = 1.0;
    for(std::int32_t k = 0; k < s.horizon; ++k)
        set_stage_rows(qp, s, k);
    for(std::int32_t i = 0; i < m_eq; ++i)
        qp.P(i, i) = s.state_weight(i);
    for(std::int32_t t = 0; t <= s.horizon; ++t)
        qp.q[2 * t] = -s.state_weight(2 * t) * 0.05 * step;
    qp.l.head(m_eq).setZero();
    qp.u.head(m_eq).setZero();
    qp.l[0] = qp.u[0] = 1.0 + 0.25 * ((step % 3) - 1);
    qp.l[1] = qp.u[1] = (step % 2) != 0 ? 0.1 : -0.1;
    return qp;
}

// The trajectory of step's initial state under the input u0 then zero: feasible for every row of that step's QP.
inline Eigen::VectorXd mpc_rollout(const mpc_layout& s, std::int32_t step, double u0)
{
    const canonical_qp qp = mpc_canonical_qp(s, step);
    Eigen::VectorXd z = Eigen::VectorXd::Zero(s.dimension());
    z[0] = qp.l[0];
    z[1] = qp.l[1];
    z[s.input(0)] = u0;
    for(std::int32_t k = 0; k < s.horizon; ++k)
    {
        z[2 * k + 2] = z[2 * k] + 0.1 * z[2 * k + 1] + 0.005 * z[s.input(k)];
        z[2 * k + 3] = z[2 * k + 1] + 0.1 * z[s.input(k)];
    }
    return z;
}

}

#endif
