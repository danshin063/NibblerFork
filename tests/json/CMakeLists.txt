# json_tests: conformance, the differential test against Python's json module, robustness and speed.
add_executable(json_tests
    json_tests.cpp
    conformance.cpp
    differential.cpp
    robustness.cpp
    speed.cpp
    attack.cpp
    check.h
)
target_link_libraries(json_tests PRIVATE fp4_json)
# The differential cases (cases.bin, written by gen_cases.py) are read from the source folder.
target_compile_definitions(json_tests PRIVATE FP4_JSON_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# vec16_tests: the x86-64 stand-ins of the NEON operations against NEON (compares only on an Arm machine).
add_executable(vec16_tests vec16_tests.cpp)
