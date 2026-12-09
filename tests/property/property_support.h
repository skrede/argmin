#ifndef HPP_GUARD_ARGMIN_TESTS_PROPERTY_PROPERTY_SUPPORT_H
#define HPP_GUARD_ARGMIN_TESTS_PROPERTY_PROPERTY_SUPPORT_H

#include <catch2/catch_test_macros.hpp>

#include <rapidcheck.h>

#include <rapidcheck/detail/Configuration.h>

#include <string>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <utility>
#include <iostream>
#include <algorithm>
#include <string_view>

namespace argmin::property
{

inline bool plant_violation()
{
    const char* value = std::getenv("ARGMIN_PROPERTY_PLANT_VIOLATION");
    return value != nullptr && std::string_view(value) == "1";
}

// Unoptimized, the stochastic solvers take most of the property run; a debug build checks them on this fraction of
// the cases, which still exercises the debug assertions while the suite stays well inside its timeout.
inline constexpr std::int32_t stochastic_debug_share = 8;

inline rc::detail::TestParams shared_params([[maybe_unused]] std::int32_t debug_share)
{
    rc::detail::TestParams params = rc::detail::configuration().testParams;
#ifndef NDEBUG
    params.maxSuccess = std::max(1, params.maxSuccess / static_cast<int>(debug_share));
#endif
    return params;
}

// rc::prop from rapidcheck/catch.h checks without a test id, so RapidCheck neither prints a reproduce
// string for a failure nor honors RC_PARAMS="reproduce=..."; here the description is the id.
template <typename Testable>
void check(const std::string& description, Testable&& testable, std::int32_t debug_share = 1)
{
    rc::detail::TestMetadata metadata;
    metadata.id = description;
    metadata.description = description;
    const rc::detail::TestResult result = rc::detail::checkTestable(std::forward<Testable>(testable), metadata, shared_params(debug_share));
    std::ostringstream message;
    rc::detail::printResultMessage(result, message);
    if(result.is<rc::detail::SuccessResult>())
        std::cout << "- " << description << '\n' << message.str() << '\n';
    INFO(description << '\n' << message.str());
    CHECK(result.is<rc::detail::SuccessResult>());
}

}

#endif
