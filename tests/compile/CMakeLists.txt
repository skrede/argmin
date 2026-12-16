add_executable(concept_satisfaction_test concept_satisfaction_test.cpp)
target_link_libraries(concept_satisfaction_test PRIVATE argmin::argmin)
target_compile_options(concept_satisfaction_test PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME concept_satisfaction_test COMMAND concept_satisfaction_test)

add_executable(include_test include_test.cpp)
target_link_libraries(include_test PRIVATE argmin::argmin)
target_compile_options(include_test PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME include_test COMMAND include_test)

# Real-time umbrella header. Previously included by no translation unit, so its
# re-exports and definition-site concept boundary never compiled; this TU forces
# that and registers the header with the build.
add_executable(rt_header_test rt_header_test.cpp)
target_link_libraries(rt_header_test PRIVATE argmin::argmin)
target_compile_options(rt_header_test PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME rt_header_test COMMAND rt_header_test)

add_executable(sqp_common_compile_test sqp_common_compile_test.cpp)
target_link_libraries(sqp_common_compile_test PRIVATE argmin::argmin)
target_compile_options(sqp_common_compile_test PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME sqp_common_compile_test COMMAND sqp_common_compile_test)

add_executable(sqp_mode_racing_test sqp_mode_racing_test.cpp)
target_link_libraries(sqp_mode_racing_test PRIVATE argmin::argmin)
target_compile_options(sqp_mode_racing_test PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME sqp_mode_racing_test COMMAND sqp_mode_racing_test)

# Exceptions-off instantiation probe. Built and linked (never syntax-only)
# with -fno-exceptions -fno-rtti so that any surviving throw or dynamic_cast
# on an instantiated solver-policy or driver path fails the compile. Both
# constructs go undiagnosed in an uninstantiated template, which is why this
# is a real instantiation rather than a syntax-only check. Kept in the
# default build so local ctest exercises the exceptions-off guarantee.
add_executable(argmin_no_exceptions_probe no_exceptions_instantiation_probe.cpp)
target_link_libraries(argmin_no_exceptions_probe PRIVATE argmin::argmin)
target_compile_options(argmin_no_exceptions_probe PRIVATE
    ${ARGMIN_TEST_RELEASE_FLAGS}
    -fno-exceptions
    -fno-rtti)
add_test(NAME argmin_no_exceptions_probe COMMAND argmin_no_exceptions_probe)

# Wall-clock-freedom probe: a TU that includes only the step-budget / stepper
# surfaces. Building it confirms those headers are self-contained; the scan test
# then proves no <chrono> reaches their transitive include graph.
add_executable(runner_chrono_freedom_probe runner_chrono_freedom_test.cpp)
target_link_libraries(runner_chrono_freedom_probe PRIVATE argmin::argmin)
target_compile_options(runner_chrono_freedom_probe PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME runner_chrono_freedom_compiles COMMAND runner_chrono_freedom_probe)

# The <chrono>-freedom invariant is compiler-independent, so proving it on
# GCC/Clang suffices: the dependency-dump scan uses -M-style output that MSVC
# cl.exe does not provide, so MSVC skips the scan (never the compile probe
# above, which runs everywhere).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_test(NAME runner_chrono_freedom_scan
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DSTD=c++20
            -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/runner_chrono_freedom_test.cpp
            "-DSCOPE=step-budget / stepper"
            "-DINCS=$<TARGET_PROPERTY:argmin::argmin,INTERFACE_INCLUDE_DIRECTORIES>;${ARGMIN_EIGEN_INCLUDE_DIRS}"
            -P ${CMAKE_SOURCE_DIR}/cmake/chrono_freedom_scan.cmake)
endif()

# Wall-clock-freedom probe for the policies. The runner probe above answers for
# the two drivers only, by design, which left every policy's wall-clock claim
# resting on source reading rather than on a check. This TU includes every
# policy header so the same dependency scan answers for the policy graph too.
add_executable(policy_chrono_freedom_probe policy_chrono_freedom_test.cpp)
target_link_libraries(policy_chrono_freedom_probe PRIVATE argmin::argmin)
target_compile_options(policy_chrono_freedom_probe PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME policy_chrono_freedom_compiles COMMAND policy_chrono_freedom_probe)

# Same MSVC caveat as the runner scan: the -M dependency dump is a GCC/Clang
# facility, so the scan registers there and the compile probe runs everywhere.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_test(NAME policy_chrono_freedom_scan
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DSTD=c++20
            -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/policy_chrono_freedom_test.cpp
            "-DSCOPE=solver-policy"
            "-DINCS=$<TARGET_PROPERTY:argmin::argmin,INTERFACE_INCLUDE_DIRECTORIES>;${ARGMIN_EIGEN_INCLUDE_DIRS}"
            -P ${CMAKE_SOURCE_DIR}/cmake/chrono_freedom_scan.cmake)
endif()

# Random-number-freedom probe: a TU including every policy whose determinism
# claim rests on carrying no RNG. Building it confirms the headers are self-
# contained; the scan test then proves no <random> reaches the graph and that no
# argmin header in it names an RNG facility.
add_executable(policy_rng_freedom_probe policy_rng_freedom_test.cpp)
target_link_libraries(policy_rng_freedom_probe PRIVATE argmin::argmin)
target_compile_options(policy_rng_freedom_probe PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME policy_rng_freedom_compiles COMMAND policy_rng_freedom_probe)

# GCC/Clang for the -M dump, as above. OWNED is the argmin include root: the
# token half of the scan reads only argmin's own headers, since a third-party
# dependency's internals are not what these cells claim.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_test(NAME policy_rng_freedom_scan
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DSTD=c++20
            -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/policy_rng_freedom_test.cpp
            "-DSCOPE=solver-policy"
            -DOWNED=${CMAKE_SOURCE_DIR}/lib/argmin/include
            "-DINCS=$<TARGET_PROPERTY:argmin::argmin,INTERFACE_INCLUDE_DIRECTORIES>;${ARGMIN_EIGEN_INCLUDE_DIRS}"
            -P ${CMAKE_SOURCE_DIR}/cmake/rng_freedom_scan.cmake)
endif()

# One TU calls every QP solver's solve, resolve and warm-start paths; it is built exceptions-off, so a surviving throw
# fails the compile, and with the default flags, the configuration the two scans read.
add_executable(qp_no_exceptions_probe qp_rt_probe.cpp)
target_link_libraries(qp_no_exceptions_probe PRIVATE argmin::argmin)
target_compile_options(qp_no_exceptions_probe PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS} -fno-exceptions -fno-rtti)
add_test(NAME qp_no_exceptions_probe COMMAND qp_no_exceptions_probe)

add_executable(qp_rt_probe qp_rt_probe.cpp)
target_link_libraries(qp_rt_probe PRIVATE argmin::argmin)
target_compile_options(qp_rt_probe PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME qp_rt_probe_compiles COMMAND qp_rt_probe)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(qp_scan_incs "$<TARGET_PROPERTY:argmin::argmin,INTERFACE_INCLUDE_DIRECTORIES>;${ARGMIN_EIGEN_INCLUDE_DIRS}")
    add_test(NAME qp_chrono_freedom_scan
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DSTD=c++20
            -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/qp_rt_probe.cpp
            "-DSCOPE=QP solvers"
            "-DINCS=${qp_scan_incs}"
            -P ${CMAKE_SOURCE_DIR}/cmake/chrono_freedom_scan.cmake)
    add_test(NAME qp_rng_freedom_scan
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DSTD=c++20
            -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/qp_rt_probe.cpp
            "-DSCOPE=QP solvers"
            -DOWNED=${CMAKE_SOURCE_DIR}/lib/argmin/include
            "-DINCS=${qp_scan_incs}"
            -P ${CMAKE_SOURCE_DIR}/cmake/rng_freedom_scan.cmake)
endif()

# The oracle judges returned results, so its include graph may reach problem and result vocabulary
# but no convergence code. The probe compiles everywhere; the -M scan and its negative control, which
# plants an include of solver/convergence.h, run on GCC/Clang.
add_executable(oracle_independence_probe oracle_independence_probe.cpp)
target_include_directories(oracle_independence_probe PRIVATE ${CMAKE_SOURCE_DIR}/tests/support)
target_link_libraries(oracle_independence_probe PRIVATE argmin::argmin)
target_compile_options(oracle_independence_probe PRIVATE ${ARGMIN_TEST_RELEASE_FLAGS})
add_test(NAME oracle_independence_compiles COMMAND oracle_independence_probe)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(oracle_scan_incs "$<TARGET_PROPERTY:argmin::argmin,INTERFACE_INCLUDE_DIRECTORIES>;${ARGMIN_EIGEN_INCLUDE_DIRS};${CMAKE_SOURCE_DIR}/tests/support")
    add_test(NAME oracle_independence_scan
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DSTD=c++20
            -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/oracle_independence_probe.cpp
            "-DINCS=${oracle_scan_incs}"
            -P ${CMAKE_SOURCE_DIR}/cmake/oracle_independence_scan.cmake)
    add_test(NAME oracle_independence_scan_negative_control
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DSTD=c++20
            -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/oracle_independence_violation_probe.cpp
            "-DINCS=${oracle_scan_incs}"
            -DEXPECT_VIOLATION=solver/convergence.h
            -P ${CMAKE_SOURCE_DIR}/cmake/oracle_independence_scan.cmake)
endif()
