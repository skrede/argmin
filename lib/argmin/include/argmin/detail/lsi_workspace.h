#ifndef HPP_GUARD_ARGMIN_DETAIL_LSI_WORKSPACE_H
#define HPP_GUARD_ARGMIN_DETAIL_LSI_WORKSPACE_H

#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

template <typename Scalar>
struct lsi_workspace
{
    using matrix_t = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using vector_t = Eigen::Vector<Scalar, Eigen::Dynamic>;

    matrix_t G_tT;
    matrix_t G_t;
    vector_t h_t;
    vector_t x_prime;
    vector_t ldp_lambda;

    void resize(std::int32_t n, std::int32_t m_ineq)
    {
        G_tT.resize(n, m_ineq);
        G_t.resize(m_ineq, n);
        h_t.resize(m_ineq);
        x_prime.resize(n);
        ldp_lambda.resize(m_ineq);
    }
};

}

#endif
