#ifndef HPP_GUARD_ARGMIN_TYPES_H
#define HPP_GUARD_ARGMIN_TYPES_H

#include <Eigen/Core>

#include <concepts>

// GCC and Clang define __FINITE_MATH_ONLY__ as 0 in a default build, so its value is tested rather than its presence.
// MSVC defines _M_FP_FAST under /fp:fast, which does not guarantee NaN and Inf semantics either.
#if !defined(ARGMIN_ALLOW_FINITE_MATH_ASSUMPTIONS) && (defined(__FAST_MATH__) || defined(_M_FP_FAST) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__))
    #error "argmin: -ffast-math, -ffinite-math-only and /fp:fast remove the library's NaN and Inf checks; define ARGMIN_ALLOW_FINITE_MATH_ASSUMPTIONS to build anyway"
#endif

// Force-inline attribute portable across GCC, Clang, and MSVC.
//
// Used on per-iteration helper functions where the function-call boundary
// would otherwise prevent the compiler from optimizing through the
// Eigen::Ref<> conversion at the helper signature. Even at -O3 the call
// boundary stops the optimizer from collapsing the Ref<> wrapper on
// otherwise-trivial scatter / accumulate hot paths; an explicit always-
// inline hint recovers the pre-extraction inline-arithmetic codegen.
//
// Reference: GCC manual "Function Attributes" / always_inline; Clang
//            extends the GNU attribute set; Microsoft __forceinline.
#if defined(__GNUC__) || defined(__clang__)
    #define ARGMIN_FORCE_INLINE [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    #define ARGMIN_FORCE_INLINE __forceinline
#else
    #define ARGMIN_FORCE_INLINE inline
#endif

namespace argmin
{

// Vocabulary types for argmin.
//
// All concept interfaces and solver code use these aliases. Eigen expression
// templates are lazy -- do NOT use `auto` to capture Eigen expressions as
// temporaries, because the underlying storage may be invalidated before
// evaluation. Always assign to a concrete type (vector<>, matrix<>, etc.).

inline constexpr int dynamic_dimension = Eigen::Dynamic;

template <typename S>
concept scalar = std::same_as<S, float> || std::same_as<S, double>;

template <typename Scalar = double, int N = dynamic_dimension>
using vector = Eigen::Vector<Scalar, N>;

template <typename Scalar = double, int Rows = dynamic_dimension, int Cols = dynamic_dimension>
using matrix = Eigen::Matrix<Scalar, Rows, Cols>;

template <typename Scalar = double, int N = dynamic_dimension>
using row_vector = Eigen::RowVector<Scalar, N>;

namespace detail
{

// Eigen 3.4's LDLT/LLT constructors leave m_info indeterminate and moving one is undefined behavior;
// setting the protected member defines it without instantiating a factorization at construction.
template <typename Decomposition>
class defined_decomposition : public Decomposition
{
public:
    defined_decomposition() { this->m_info = Eigen::Success; }

    explicit defined_decomposition(Eigen::Index size)
        : Decomposition(size)
    {
        this->m_info = Eigen::Success;
    }
};

}

}

#endif
