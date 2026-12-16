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

// Sized once by resize() at the largest shape; smaller shapes reuse the storage. Both QR factorizations (C^T and the
// reduced E) and their Householder apply destinations carry an inline MaxN x MaxN capacity; MaxN == Eigen::Dynamic
// makes every bounded member heap-backed. hseq_qtf holds the scaled reflector of the one-column apply to Qt_f. The
// nested lsi_workspace carries the same bound.
template <typename Scalar, int MaxN = Eigen::Dynamic>
struct lsei_workspace
{
    using matrix_t = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using vector_t = Eigen::Vector<Scalar, Eigen::Dynamic>;

    using qr_matrix_t = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, MaxN, MaxN>;
    using qr_vector_t = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Eigen::ColMajor, MaxN, 1>;

    qr_matrix_t Qc;
    matrix_t R_c_upper;
    vector_t y1;
    matrix_t E_tilde;
    vector_t f_red;
    matrix_t G_tilde;
    vector_t h_red;
    matrix_t R_e;
    qr_vector_t Qt_f;
    matrix_t E_small;
    vector_t f_small_vec;
    matrix_t G_small;
    vector_t y2_dyn;
    vector_t y;

    blocked_householder_qr<qr_matrix_t> qr_c;
    Eigen::HouseholderQR<qr_matrix_t> qr_e;

    qr_vector_t hseq_qc;
    qr_vector_t hseq_qtf;

    vector_t lambda_eq_resid; // E x - f, then Q_c^T times the gradient
    vector_t lambda_eq_qgrad; // E^T (E x - f) - G^T lambda_ineq

    lsi_workspace<Scalar, MaxN> lsi_ws;

    void resize(std::int32_t n, std::int32_t m_eq, std::int32_t m_ineq)
    {
        const std::int32_t n2 = n - m_eq;
        Qc.resize(n, n);
        R_c_upper.resize(m_eq, m_eq);
        y1.resize(m_eq);
        E_tilde.resize(n, n);
        f_red.resize(n);
        G_tilde.resize(m_ineq, n);
        h_red.resize(m_ineq);
        if(n2 > 0)
        {
            R_e.resize(n2, n2);
            Qt_f.resize(n);
            E_small.resize(n2, n2);
            f_small_vec.resize(n2);
            G_small.resize(m_ineq, n2);
            y2_dyn.resize(n2);
        }
        y.resize(n);
        lambda_eq_resid.resize(n);
        lambda_eq_qgrad.resize(n);
        hseq_qc.resize(n);
        hseq_qtf.resize(n);
        // The inner lsi runs at n on the pure LSI path (m_eq == 0) and at the reduced n2 otherwise.
        lsi_ws.resize(m_eq > 0 ? std::max(n2, 0) : n, m_ineq);
    }
};

}

#endif
