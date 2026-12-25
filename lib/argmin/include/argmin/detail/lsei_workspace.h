#ifndef HPP_GUARD_ARGMIN_DETAIL_LSEI_WORKSPACE_H
#define HPP_GUARD_ARGMIN_DETAIL_LSEI_WORKSPACE_H

#include "argmin/detail/lsi_workspace.h"
#include "argmin/detail/blocked_householder.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <cstdint>
#include <algorithm>

namespace argmin::detail
{

// Sized once by resize() at the largest shape. Both QR factorizations (C^T and the reduced E) and their Householder
// apply workspaces carry an inline MaxN x MaxN capacity; MaxN == Eigen::Dynamic makes every bounded member heap-backed.
// hseq_qc and hseq_g are the row workspaces of Q_c^T applied to E^T and G^T, and hseq_qc and hseq_qtf hold the scaled
// reflector of the one-column applies.
template <typename Scalar, int MaxN = Eigen::Dynamic>
struct lsei_workspace
{
    using matrix_t = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using vector_t = Eigen::Vector<Scalar, Eigen::Dynamic>;

    using qr_matrix_t = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, MaxN, MaxN>;
    using qr_vector_t = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Eigen::ColMajor, MaxN, 1>;

    matrix_t R_c_upper;
    vector_t y1;
    matrix_t E_tilde;
    vector_t f_red;
    matrix_t G_tilde;
    vector_t h_red;
    matrix_t R_e;
    qr_vector_t Qt_f;
    vector_t f_small_vec;
    matrix_t G_small;
    vector_t y2_dyn;
    vector_t y;

    blocked_householder_qr<qr_matrix_t> qr_c;
    Eigen::HouseholderQR<qr_matrix_t> qr_e;

    qr_vector_t hseq_qc;
    qr_vector_t hseq_qtf;
    vector_t hseq_g;

    vector_t lambda_eq_resid; // E x - f, then Q_c^T times the gradient
    vector_t lambda_eq_qgrad; // E^T (E x - f) - G^T lambda_ineq

    lsi_workspace<Scalar> lsi_ws;

    void resize(std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq)
    {
        const std::int32_t n2 = n - m_eq;
        R_c_upper.resize(m_eq, m_eq);
        y1.resize(m_eq);
        E_tilde.resize(n, n);
        f_red.resize(n);
        G_tilde.resize(n, m_ineq);
        h_red.resize(m_ineq);
        if(n2 > 0)
        {
            R_e.resize(n2, n2);
            Qt_f.resize(n);
            f_small_vec.resize(n2);
            G_small.resize(m_ineq, n2);
            y2_dyn.resize(n2);
        }
        y.resize(n);
        lambda_eq_resid.resize(n);
        lambda_eq_qgrad.resize(n);
        hseq_qc.resize(n);
        hseq_qtf.resize(n);
        hseq_g.resize(m_ineq);
        // The inner lsi runs at n on the pure LSI path (m_eq == 0) and at the reduced n2 otherwise.
        lsi_ws.resize(m_eq > 0 ? std::max<std::int32_t>(n2, 0) : n, m_ineq);
        size_factorizations(n, m_eq);
    }

private:
    void size_factorizations(std::int32_t n, std::int32_t m_eq)
    {
        if(m_eq > n)
            return;
        qr_c = blocked_householder_qr<qr_matrix_t>(n, m_eq);
        qr_e = Eigen::HouseholderQR<qr_matrix_t>(n, n - m_eq);
    }
};

}

#endif
