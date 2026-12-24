#include "argmin/detail/householder_apply.h"
#include "argmin/detail/reserved_col_piv_qr.h"

#include <Eigen/QR>
#include <Eigen/Core>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <random>
#include <cstdint>

namespace
{

Eigen::MatrixXd random_matrix(Eigen::Index rows, Eigen::Index cols, std::mt19937& generator)
{
    std::normal_distribution<double> normal;
    return Eigen::MatrixXd::NullaryExpr(rows, cols, [&] { return normal(generator); });
}

void check_matches_eigen(argmin::detail::reserved_col_piv_qr<double>& qr, const Eigen::MatrixXd& A, const Eigen::VectorXd& b)
{
    const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> reference(A);
    qr.compute(A);
    CHECK(qr.rank() == reference.rank());
    CHECK(qr.nonzeroPivots() == reference.nonzeroPivots());
    CHECK((qr.colsPermutation().indices().array() == reference.colsPermutation().indices().array()).all());
    CHECK((qr.matrixQR() - reference.matrixQR()).norm() <= 1e-12 * A.norm());
    CHECK((qr.hCoeffs() - reference.hCoeffs()).norm() <= 1e-12);
    Eigen::VectorXd rhs = b, scaled(A.rows()), x(A.cols());
    argmin::detail::col_piv_qr_solve_in_place(qr, rhs, x, scaled);
    const Eigen::VectorXd expected = reference.solve(b);
    CHECK((x - expected).norm() <= 1e-10 * expected.norm());
}

}

TEST_CASE("reserved_col_piv_qr matches Eigen's factorization at every shape its storage covers", "[detail][qr]")
{
    const std::uint32_t seed = GENERATE(1u, 2u, 3u);
    std::mt19937 generator(seed);
    argmin::detail::reserved_col_piv_qr<double> qr;
    qr.reserve(20, 20);
    for(const Eigen::Index cols : {20, 3, 11, 1, 16})
        check_matches_eigen(qr, random_matrix(20, cols, generator), random_matrix(20, 1, generator));
}

TEST_CASE("reserved_col_piv_qr finds the rank Eigen finds with an exactly zero column", "[detail][qr]")
{
    std::mt19937 generator(4);
    argmin::detail::reserved_col_piv_qr<double> qr;
    Eigen::MatrixXd A = random_matrix(12, 5, generator);
    A.col(2).setZero();
    check_matches_eigen(qr, A, random_matrix(12, 1, generator));
    CHECK(qr.rank() == 4);
}
