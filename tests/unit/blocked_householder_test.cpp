#include "argmin/detail/blocked_householder.h"
#include "argmin/detail/blocked_householder_sequence.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace
{

using argmin::detail::blocked_householder_qr;
using argmin::detail::block_reflector_workspace;
using argmin::detail::apply_householder_sequence_on_the_left;

// Columns from zero_from on stay zero, as in the null space's padded factorization input.
template <typename Matrix>
Matrix generated(Eigen::Index rows, Eigen::Index cols, Eigen::Index zero_from)
{
    std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ static_cast<std::uint64_t>(rows * 131 + cols);
    Matrix m(rows, cols);
    for(Eigen::Index j = 0; j < cols; ++j)
        for(Eigen::Index i = 0; i < rows; ++i)
        {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            m(i, j) = j >= zero_from ? 0.0 : static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
        }
    return m;
}

template <typename Matrix>
bool bit_identical(const Matrix& a, const Matrix& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols()
           && std::memcmp(a.data(), b.data(), sizeof(typename Matrix::Scalar) * static_cast<std::size_t>(a.size())) == 0;
}

template <typename Matrix>
struct reflector_storage
{
    Matrix factor;
    Matrix product;
    Matrix update;
};

template <typename Matrix>
void check_factor(Eigen::Index rows, Eigen::Index cols, Eigen::Index zero_from)
{
    const Matrix A = generated<Matrix>(rows, cols, zero_from);
    Eigen::HouseholderQR<Matrix> reference(rows, cols);
    reference.compute(A);
    reflector_storage<Matrix> storage{Matrix(rows, rows), Matrix(rows, rows), Matrix(rows, rows)};
    block_reflector_workspace<Matrix> ws{storage.factor, storage.product, storage.update};
    blocked_householder_qr<Matrix> qr(rows, cols);
    qr.compute(A, ws);
    INFO(rows << " x " << cols << ", zero from column " << zero_from);
    CHECK(bit_identical(reference.matrixQR(), qr.matrixQR()));
    CHECK(bit_identical(reference.hCoeffs(), qr.hCoeffs()));
}

template <typename Matrix>
void check_explicit_q(Eigen::Index n, Eigen::Index zero_from)
{
    const Matrix A = generated<Matrix>(n, n, zero_from);
    Eigen::HouseholderQR<Matrix> reference(n, n);
    reference.compute(A);
    reflector_storage<Matrix> storage{Matrix(n, n), Matrix(n, n), Matrix(n, n)};
    block_reflector_workspace<Matrix> ws{storage.factor, storage.product, storage.update};
    blocked_householder_qr<Matrix> qr(n, n);
    qr.compute(A, ws);
    Matrix Q_reference = Matrix::Identity(n, n);
    Matrix Q = Matrix::Identity(n, n);
    Eigen::VectorXd reference_workspace(n);
    Eigen::VectorXd workspace(n);
    reference.householderQ().applyThisOnTheLeft(Q_reference, reference_workspace);
    apply_householder_sequence_on_the_left(qr, Q, workspace, ws);
    INFO(n << " x " << n << ", zero from column " << zero_from);
    CHECK(bit_identical(Q_reference, Q));
}

using bounded_matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 97, 97>;

}

TEST_CASE("the blocked Householder QR packs the factor bit for bit as Eigen's", "[blocked_householder]")
{
    for(const Eigen::Index n : {8, 47, 48, 49, 62, 96, 97, 130})
        check_factor<Eigen::MatrixXd>(n, n, n);
    check_factor<Eigen::MatrixXd>(62, 62, 40);
    check_factor<Eigen::MatrixXd>(97, 97, 60);
}

TEST_CASE("the blocked Householder QR packs a tall factor bit for bit as Eigen's", "[blocked_householder]")
{
    check_factor<Eigen::MatrixXd>(62, 47, 47);
    check_factor<Eigen::MatrixXd>(62, 48, 48);
    check_factor<Eigen::MatrixXd>(101, 68, 68);
    check_factor<Eigen::MatrixXd>(124, 84, 84);
}

TEST_CASE("the blocked Householder sequence forms Q bit for bit as Eigen's", "[blocked_householder]")
{
    for(const Eigen::Index n : {8, 47, 48, 49, 62, 96, 97, 130})
        check_explicit_q<Eigen::MatrixXd>(n, n);
    check_explicit_q<Eigen::MatrixXd>(62, 40);
    check_explicit_q<Eigen::MatrixXd>(97, 60);
}

TEST_CASE("the blocked Householder path matches Eigen's on max-bounded storage", "[blocked_householder]")
{
    for(const Eigen::Index n : {49, 62, 97})
    {
        check_factor<bounded_matrix>(n, n, n);
        check_explicit_q<bounded_matrix>(n, n);
    }
    check_factor<bounded_matrix>(97, 68, 68);
}
