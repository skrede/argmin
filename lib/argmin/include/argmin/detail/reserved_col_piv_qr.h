#ifndef HPP_GUARD_ARGMIN_DETAIL_RESERVED_COL_PIV_QR_H
#define HPP_GUARD_ARGMIN_DETAIL_RESERVED_COL_PIV_QR_H

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <utility>
#include <algorithm>

namespace argmin::detail
{

// Eigen 3.4 ColPivHouseholderQR (QR/ColPivHouseholderQR.h) with Eigen's operations in Eigen's order, so the factor, the
// pivots and the rank are bit-identical. Eigen resizes its storage to every new shape, which allocates; this storage only
// grows, so any shape within reserve() factorizes without heap allocation.
template <typename Scalar>
class reserved_col_piv_qr
{
    using matrix_type = Eigen::MatrixX<Scalar>;
    using index_view = Eigen::Map<const Eigen::VectorXi>;

    struct permutation_view
    {
        index_view view;

        index_view indices() const { return view; }
    };

public:
    void reserve(Eigen::Index rows, Eigen::Index cols)
    {
        if(factor_.size() < rows * cols)
            factor_.resize(rows, cols);
        if(coeffs_.size() >= cols)
            return;
        for(Eigen::VectorX<Scalar>* v : {&coeffs_, &work_, &updated_norms_, &direct_norms_})
            v->resize(cols);
        pivots_.resize(cols);
    }

    // Takes rows >= cols, the shape of the transposed active rows.
    template <typename Input>
    void compute(const Eigen::MatrixBase<Input>& matrix)
    {
        rows_ = matrix.rows();
        cols_ = matrix.cols();
        eigen_assert(rows_ >= cols_);
        reserve(rows_, cols_);
        Eigen::Map<matrix_type> qr(factor_.data(), rows_, cols_);
        qr = matrix;
        factorize(qr);
    }

    Eigen::Index cols() const { return cols_; }

    Eigen::Index nonzeroPivots() const { return nonzero_pivots_; }

    Eigen::Index rank() const
    {
        const Scalar threshold = std::abs(max_pivot_) * (std::numeric_limits<Scalar>::epsilon() * Scalar(cols_));
        return (matrixQR().diagonal().head(nonzero_pivots_).array().abs() > threshold).count();
    }

    Eigen::Map<const matrix_type> matrixQR() const { return {factor_.data(), rows_, cols_}; }

    Eigen::Map<const Eigen::VectorX<Scalar>> hCoeffs() const { return {coeffs_.data(), cols_}; }

    permutation_view colsPermutation() const { return {index_view(pivots_.data(), cols_)}; }

private:
    matrix_type factor_;
    Eigen::VectorX<Scalar> coeffs_;
    Eigen::VectorX<Scalar> work_;
    Eigen::VectorX<Scalar> updated_norms_;
    Eigen::VectorX<Scalar> direct_norms_;
    Eigen::VectorXi pivots_;
    Eigen::Index rows_{0};
    Eigen::Index cols_{0};
    Eigen::Index nonzero_pivots_{0};
    Scalar max_pivot_{0};

    void factorize(Eigen::Map<matrix_type>& qr)
    {
        for(Eigen::Index k = 0; k < cols_; ++k)
            updated_norms_[k] = direct_norms_[k] = qr.col(k).norm();
        const Scalar largest = cols_ > 0 ? updated_norms_.head(cols_).maxCoeff() : Scalar(0);
        const Scalar negligible = Eigen::numext::abs2(largest * std::numeric_limits<Scalar>::epsilon()) / Scalar(rows_);
        for(Eigen::Index k = 0; k < cols_; ++k)
            pivots_[k] = static_cast<int>(k);
        nonzero_pivots_ = cols_;
        max_pivot_ = Scalar(0);
        for(Eigen::Index k = 0; k < cols_; ++k)
        {
            const Scalar norm2 = Eigen::numext::abs2(bring_largest_forward(qr, k));
            if(nonzero_pivots_ == cols_ && norm2 < negligible * Scalar(rows_ - k))
                nonzero_pivots_ = k;
            reflect(qr, k);
            downdate_norms(qr, k);
        }
    }

    Scalar bring_largest_forward(Eigen::Map<matrix_type>& qr, Eigen::Index k)
    {
        Eigen::Index largest;
        const Scalar norm = updated_norms_.segment(k, cols_ - k).maxCoeff(&largest);
        largest += k;
        if(largest != k)
        {
            qr.col(k).swap(qr.col(largest));
            std::swap(updated_norms_[k], updated_norms_[largest]);
            std::swap(direct_norms_[k], direct_norms_[largest]);
            std::swap(pivots_[k], pivots_[largest]);
        }
        return norm;
    }

    void reflect(Eigen::Map<matrix_type>& qr, Eigen::Index k)
    {
        Scalar beta;
        qr.col(k).tail(rows_ - k).makeHouseholderInPlace(coeffs_[k], beta);
        qr(k, k) = beta;
        max_pivot_ = std::max(max_pivot_, std::abs(beta));
        if(k + 1 < cols_)
            qr.bottomRightCorner(rows_ - k, cols_ - k - 1).applyHouseholderOnTheLeft(qr.col(k).tail(rows_ - k - 1), coeffs_[k], work_.data() + k + 1);
    }

    // The stable norm downdate of LAPACK Working Note 176, recomputing a norm that lost its accuracy.
    void downdate_norms(const Eigen::Map<matrix_type>& qr, Eigen::Index k)
    {
        const Scalar limit = std::sqrt(std::numeric_limits<Scalar>::epsilon());
        for(Eigen::Index j = k + 1; j < cols_; ++j)
        {
            if(updated_norms_[j] == Scalar(0))
                continue;
            Scalar shrink = std::abs(qr(k, j)) / updated_norms_[j];
            shrink = (Scalar(1) + shrink) * (Scalar(1) - shrink);
            shrink = shrink < Scalar(0) ? Scalar(0) : shrink;
            if(shrink * Eigen::numext::abs2(updated_norms_[j] / direct_norms_[j]) <= limit)
                updated_norms_[j] = direct_norms_[j] = qr.col(j).tail(rows_ - k - 1).norm();
            else
                updated_norms_[j] *= std::sqrt(shrink);
        }
    }
};

}

#endif
