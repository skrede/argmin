#ifndef HPP_GUARD_ARGMIN_DETAIL_LSI_WORKSPACE_H
#define HPP_GUARD_ARGMIN_DETAIL_LSI_WORKSPACE_H

#include <Eigen/QR>
#include <Eigen/Core>

#include <cstdint>

namespace argmin::detail
{

// Sized once by resize() at the largest shape; smaller shapes reuse the storage. The QR and its Householder apply
// destinations are runtime-sized with an inline MaxN x MaxN capacity: the factorization runs the same kernel as a plain
// dynamic matrix, but the apply's internal product temporary stays in the inline storage instead of the heap.
// MaxN == Eigen::Dynamic makes every bounded member heap-backed.
template <typename Scalar, int MaxN = Eigen::Dynamic>
struct lsi_workspace
{
    using matrix_t = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using vector_t = Eigen::Vector<Scalar, Eigen::Dynamic>;

    using qr_matrix_t = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, MaxN, MaxN>;
    using qr_vector_t = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Eigen::ColMajor, MaxN, 1>;

    qr_matrix_t E_dyn;
    Eigen::ColPivHouseholderQR<qr_matrix_t> qr;
    matrix_t R;
    qr_vector_t y1;
    matrix_t G_perm;
    matrix_t G_tT;
    matrix_t G_t;
    vector_t h_t;
    vector_t x_prime;
    vector_t rhs;
    vector_t y;
    vector_t ldp_lambda;
    qr_vector_t hseq_y1;

    void resize(std::int32_t n, std::int32_t m_ineq)
    {
        E_dyn.resize(n, n);
        R.resize(n, n);
        y1.resize(n);
        G_perm.resize(m_ineq, n);
        G_tT.resize(n, m_ineq);
        G_t.resize(m_ineq, n);
        h_t.resize(m_ineq);
        x_prime.resize(n);
        rhs.resize(n);
        y.resize(n);
        ldp_lambda.resize(m_ineq);
        hseq_y1.resize(1);
    }
};

}

#endif
