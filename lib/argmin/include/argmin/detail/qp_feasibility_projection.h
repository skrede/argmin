#ifndef HPP_GUARD_ARGMIN_DETAIL_QP_FEASIBILITY_PROJECTION_H
#define HPP_GUARD_ARGMIN_DETAIL_QP_FEASIBILITY_PROJECTION_H

#include "argmin/detail/ldp.h"
#include "argmin/detail/nnls.h"
#include "argmin/detail/householder_apply.h"
#include "argmin/detail/qp_terminal_verification.h"
#include "argmin/detail/qp_infeasibility_certificate.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <cstdint>

namespace argmin::detail
{

enum class projection_outcome { moved, unchanged, inconsistent };

// Moves a point that satisfies the equality rows A_eq x = b_eq to the nearest point that also satisfies every finite
// inequality row A_i x >= b_i: the least-distance program over the null space of the equality rows, solved through its
// dual NNLS (Lawson and Hanson, Solving Least Squares Problems, 1974, chapter 23). The equality rows enter through a
// rank-revealing factorization, so a dependent row is dropped rather than divided by. inconsistent needs a backward-error
// certificate: rows within rounding of these have no common point within verify_tol (1 + |a_i| |x| + |b_i|).
template <typename Scalar>
class qp_feasibility_projection
{
    using matrix = Eigen::MatrixX<Scalar>;
    using vector = Eigen::VectorX<Scalar>;

public:
    qp_feasibility_projection(std::int32_t n, std::int32_t max_rows)
        : G_(max_rows, n)
        , h_(max_rows)
        , pad_(n, n)
        , row_(n)
        , move_(n)
        , scaled_(n)
        , nnls_A_(n + 1, max_rows)
        , nnls_b_(n + 1)
        , nnls_x_(max_rows)
        , nnls_w_(max_rows)
        , lambda_(max_rows)
        , allowance_(max_rows)
        , cut_(max_rows)
        , nnls_ws_()
        , qr_(n, n)
    {
        nnls_ws_.ensure(n + 1, max_rows);
        nnls_ws_.r_buf.resize(n + 1);
    }

    qp_feasibility_projection() = default;

    // A row left out for its slack can bind after the move, so a move that violates one is solved again over every row.
    template <typename DerivedA, typename DerivedB, typename DerivedX>
    projection_outcome project(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b, Eigen::MatrixBase<DerivedX>& x,
                               std::int32_t m_eq, std::int32_t m_total, Scalar tol, Scalar verify_tol)
    {
        const Eigen::Index rank = factor_equalities(A, m_eq);
        projection_outcome outcome = attempt(A, b, x, m_eq, m_total, rank, verify_tol, far_slack);
        if(outcome == projection_outcome::moved && cut_row_violated(A, b, x, m_eq, tol))
            outcome = attempt(A, b, x, m_eq, m_total, rank, verify_tol, std::numeric_limits<Scalar>::infinity());
        if(outcome == projection_outcome::moved)
            x += move_;
        // The NNLS move is accurate only relative to its own length, so a landing far from the start can still violate
        // a row; iterative refinement re-projects from the landing, shrinking that violation by the same factor.
        for(std::int32_t pass = 0; outcome == projection_outcome::moved && pass < refinement_passes
                                   && violates_inequality_rows(A, b, x, m_eq, m_total, tol); ++pass)
        {
            if(attempt(A, b, x, m_eq, m_total, rank, verify_tol, far_slack) != projection_outcome::moved)
                break;
            x += move_;
        }
        return outcome;
    }

    // The Farkas certificate of the rows the last project found inconsistent, from the dual it left in nnls_x_.
    template <typename DerivedA, typename DerivedL>
    void certify(const Eigen::MatrixBase<DerivedA>& A, std::int32_t m_eq, std::int32_t m_total, Eigen::MatrixBase<DerivedL>& lambda)
    {
        certify_inequality_rows(A, qr_, m_eq > 0 ? qr_.rank() : 0, nnls_x_, m_eq, m_total, row_, scaled_, move_, lambda);
    }

private:
    matrix G_;
    vector h_;
    matrix pad_;
    vector row_;
    vector move_;
    vector scaled_;
    matrix nnls_A_;
    vector nnls_b_;
    vector nnls_x_;
    vector nnls_w_;
    vector lambda_;
    vector allowance_;
    Eigen::ArrayX<bool> cut_;
    nnls_workspace<Scalar> nnls_ws_;
    static constexpr Scalar far_slack{100};
    Eigen::ColPivHouseholderQR<matrix> qr_;
    static constexpr std::int32_t refinement_passes{2};

    // The factor of A_eq^T is padded to n x n with zero columns, which add no rank, so its storage keeps one shape;
    // the prescribed threshold is the epsilon * m_eq the unpadded factor would use.
    template <typename DerivedA>
    Eigen::Index factor_equalities(const Eigen::MatrixBase<DerivedA>& A, std::int32_t m_eq)
    {
        if(m_eq == 0)
            return 0;
        pad_.setZero();
        pad_.leftCols(m_eq) = A.topRows(m_eq).transpose();
        qr_.setThreshold(std::numeric_limits<Scalar>::epsilon() * Scalar(m_eq));
        qr_.compute(pad_);
        return qr_.rank();
    }

    template <typename DerivedA, typename DerivedB, typename DerivedX>
    projection_outcome attempt(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b, const Eigen::MatrixBase<DerivedX>& x,
                               std::int32_t m_eq, std::int32_t m_total, Eigen::Index rank, Scalar verify_tol, Scalar cut)
    {
        if(!stack_rows(A, b, x, m_eq, m_total, rank, verify_tol))
            return projection_outcome::inconsistent;
        const Scalar scale = h_.maxCoeff();
        if(!(scale > Scalar(0)))
            return projection_outcome::unchanged;
        scale_rows(scale, cut);
        if(ldp<Scalar, Eigen::Dynamic, Eigen::Dynamic>(G_, h_, move_, lambda_, nnls_A_, nnls_b_, nnls_x_, nnls_w_, nnls_ws_,
                                                         static_cast<std::int32_t>(G_.rows()), static_cast<std::int32_t>(G_.cols())) != 1)
            return dual_certifies_inconsistency(G_, h_, allowance_, nnls_x_.head(G_.rows()), row_) ? projection_outcome::inconsistent : projection_outcome::unchanged;
        move_ *= scale;
        if(rank > 0)
            apply_householder_q_on_the_left(qr_, rank, false, move_, scaled_);
        return projection_outcome::moved;
    }

    // Every inequality slot keeps its row so the program has one shape; an absent or left-out row is a zero row, 0 >= 0.
    // A fixed row out of reach leaves its unit vector in nnls_x_ as the certificate's weights.
    template <typename DerivedA, typename DerivedB, typename DerivedX>
    bool stack_rows(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b, const Eigen::MatrixBase<DerivedX>& x,
                    std::int32_t m_eq, std::int32_t m_total, Eigen::Index rank, Scalar verify_tol)
    {
        G_.setZero();
        h_.setZero();
        allowance_.setZero();
        for(std::int32_t i = m_eq; i < m_total; ++i)
            if(std::isfinite(b[i]) && !stack_row(A, b, x, i, i - m_eq, rank, verify_tol))
            {
                nnls_x_.setZero();
                nnls_x_[i - m_eq] = Scalar(1);
                return false;
            }
        return true;
    }

    // A row whose restriction to the null space vanishes is fixed by the equality rows, so it either holds within its
    // allowance or makes the rows inconsistent.
    template <typename DerivedA, typename DerivedB, typename DerivedX>
    bool stack_row(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b, const Eigen::MatrixBase<DerivedX>& x,
                   std::int32_t i, Eigen::Index k, Eigen::Index rank, Scalar verify_tol)
    {
        const bool fixed = null_space_part_vanishes(qr_, rank, A.row(i), row_, scaled_);
        const Scalar norm = row_.norm();
        const Scalar violation = b[i] - A.row(i).dot(x);
        const Scalar allowance = verify_tol * (Scalar(1) + A.row(i).cwiseAbs().dot(x.cwiseAbs()) + std::abs(b[i]));
        if(fixed)
            return violation <= allowance;
        G_.row(k) = row_.transpose() / norm;
        h_[k] = violation / norm;
        allowance_[k] = allowance / norm;
        return true;
    }

    // Dividing by the largest violation conditions the dual NNLS whatever the data scale. A row with more than cut times
    // that slack binds only on a move that long and would loosen the NNLS tolerance, the largest row sum, so it is left out.
    void scale_rows(Scalar scale, Scalar cut)
    {
        h_ /= scale;
        allowance_ /= scale;
        cut_ = h_.array() < -cut;
        G_.array() = cut_.replicate(1, G_.cols()).select(Scalar(0), G_.array());
        h_.array() = cut_.select(Scalar(0), h_.array());
    }

    template <typename DerivedA, typename DerivedB, typename DerivedX>
    bool cut_row_violated(const Eigen::MatrixBase<DerivedA>& A, const Eigen::MatrixBase<DerivedB>& b, const Eigen::MatrixBase<DerivedX>& x,
                          std::int32_t m_eq, Scalar tol) const
    {
        for(Eigen::Index k = 0; k < cut_.size(); ++k)
            if(cut_[k] && A.row(m_eq + k).dot(x + move_) - b[m_eq + k] < -tol)
                return true;
        return false;
    }
};

}

#endif
