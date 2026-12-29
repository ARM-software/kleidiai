#
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
# SPDX-FileCopyrightText: Copyright 2026 Meta Platforms, Inc. and affiliates.
#
# SPDX-License-Identifier: Apache-2.0
#

if(KLEIDIAI_SEMIHOSTED)
    message(FATAL_ERROR "Unit tests do not support semihosting. Set KLEIDIAI_BUILD_TESTS=OFF.")
endif()

if(KLEIDIAI_ENABLE_TEST_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT KLEIDIAI_TEST_IPO_SUPPORTED OUTPUT KLEIDIAI_TEST_IPO_ERROR LANGUAGES CXX)
    if(NOT KLEIDIAI_TEST_IPO_SUPPORTED)
        message(FATAL_ERROR "KLEIDIAI_ENABLE_TEST_LTO requires C++ IPO support: ${KLEIDIAI_TEST_IPO_ERROR}")
    endif()
endif()

include(FetchGTest)
enable_testing()
include(GoogleTest)

add_library(kleidiai_test_framework
    # kai-keep-sorted-begin
    test/common/bfloat16.cpp
    test/common/bfloat16_asm.S
    test/common/buffer.cpp
    test/common/compare.cpp
    test/common/cpu_info.cpp
    test/common/data_format.cpp
    test/common/data_type.cpp
    test/common/float16.cpp
    test/common/float16_asm.S
    test/common/int2.cpp
    test/common/int4.cpp
    test/common/matmul_test_common.cpp
    test/common/matrix_portion.cpp
    test/common/memory.cpp
    test/common/negative_abi_check.S
    test/common/printer.cpp
    test/common/rect.cpp
    test/common/round.cpp
    test/common/round_asm.S
    test/common/seed.cpp
    test/common/sme.cpp
    test/common/sve.cpp
    test/nextgen/common/test_config.cpp
    test/nextgen/common/test_registry.cpp
    test/nextgen/format/block2d_row_format.cpp
    test/nextgen/format/block_group_row_format.cpp
    test/nextgen/format/flattened_blockwise_packed_format.cpp
    test/nextgen/format/plain_format.cpp
    test/nextgen/format/two_level_blockwise_format.cpp
    test/nextgen/harness/tensor_cache.cpp
    test/nextgen/operators/dwconv/dwconv/dwconv_depthfirst_wrapper.cpp
    test/nextgen/operators/dwconv/dwconv/dwconv_planar_wrapper.cpp
    test/nextgen/operators/dwconv/dwconv/dwconv_ukerapi_wrapper.cpp
    test/nextgen/operators/dwconv/dwconv/dwconv_wrapper_registry.cpp
    test/nextgen/operators/dwconv/dwconv_bias_mode.cpp
    test/nextgen/operators/dwconv/dwconv_operator.cpp
    test/nextgen/operators/dwconv/dwconv_tb.cpp
    test/nextgen/operators/dwconv/pack_rhs/dwconv_pack_rhs_fp_nt_wrapper.cpp
    test/nextgen/operators/dwconv/pack_rhs/dwconv_pack_rhs_ukerapi_wrapper.cpp
    test/nextgen/operators/dwconv/pack_rhs/dwconv_pack_rhs_wrapper_registry.cpp
    test/nextgen/operators/imatmul/imatmul_operator.cpp
    test/nextgen/operators/imatmul/imatmul_tb.cpp
    test/nextgen/operators/imatmul/pack_lhs/imatmul_pack_lhs_ukerapi_wrapper.cpp
    test/nextgen/operators/imatmul/pack_lhs/imatmul_pack_lhs_wrapper_registry.cpp
    test/nextgen/operators/matmul/matmul/matmul_dq_wrapper.cpp
    test/nextgen/operators/matmul/matmul/matmul_fp_wrapper.cpp
    test/nextgen/operators/matmul/matmul/matmul_ukerapi_wrapper.cpp
    test/nextgen/operators/matmul/matmul/matmul_wrapper_registry.cpp
    test/nextgen/operators/matmul/matmul_bias_mode.cpp
    test/nextgen/operators/matmul/matmul_operator.cpp
    test/nextgen/operators/matmul/matmul_tb.cpp
    test/nextgen/operators/matmul/pack_lhs/matmul_pack_lhs_dq_wrapper.cpp
    test/nextgen/operators/matmul/pack_lhs/matmul_pack_lhs_fp_wrapper.cpp
    test/nextgen/operators/matmul/pack_lhs/matmul_pack_lhs_pq_wrapper.cpp
    test/nextgen/operators/matmul/pack_lhs/matmul_pack_lhs_ukerapi_wrapper.cpp
    test/nextgen/operators/matmul/pack_lhs/matmul_pack_lhs_wrapper_registry.cpp
    test/nextgen/operators/matmul/pack_rhs/matmul_pack_rhs_blockwise_quant_trailing_scale_wrapper.cpp
    test/nextgen/operators/matmul/pack_rhs/matmul_pack_rhs_blockwise_quant_wrapper.cpp
    test/nextgen/operators/matmul/pack_rhs/matmul_pack_rhs_fp_nt_wrapper.cpp
    test/nextgen/operators/matmul/pack_rhs/matmul_pack_rhs_quant_i8_wrapper.cpp
    test/nextgen/operators/matmul/pack_rhs/matmul_pack_rhs_quant_wrapper.cpp
    test/nextgen/operators/matmul/pack_rhs/matmul_pack_rhs_wrapper_registry.cpp
    test/nextgen/operators/softmax/softmax_operator.cpp
    test/nextgen/operators/softmax/softmax_tb.cpp
    test/nextgen/operators/softmax/softmax_wrapper.cpp
    test/nextgen/quantization/asymm_linear_quantizer.cpp
    test/nextgen/quantization/symm_linear_quantizer.cpp
    test/nextgen/quantization/two_level_asym_block_quantizer.cpp
    test/nextgen/reference/binary_elementwise.cpp
    test/nextgen/reference/cast.cpp
    test/nextgen/reference/clamp.cpp
    test/nextgen/reference/compare.cpp
    test/nextgen/reference/dequantize.cpp
    test/nextgen/reference/lookup_table.cpp
    test/nextgen/reference/matmul.cpp
    test/nextgen/reference/pack.cpp
    test/nextgen/reference/print.cpp
    test/nextgen/reference/quantize.cpp
    test/nextgen/reference/reduce.cpp
    test/nextgen/reference/softmax.cpp
    test/nextgen/reference/unary_elementwise.cpp
    test/reference/binary_elementwise.cpp
    test/reference/cast.cpp
    test/reference/clamp.cpp
    test/reference/dwconv.cpp
    test/reference/fill.cpp
    test/reference/matmul.cpp
    test/reference/matmul_pack.cpp
    test/reference/pack.cpp
    test/reference/pad.cpp
    test/reference/quantize.cpp
    test/reference/reduce.cpp
    test/reference/reorder.cpp
    test/reference/transpose.cpp
    # kai-keep-sorted-end
)

target_compile_options(kleidiai_test_framework
    PUBLIC ${KLEIDIAI_WARNING_FLAGS}
    PUBLIC $<$<NOT:$<BOOL:${MSVC}>>:-march=armv8-a${KLEIDIAI_INTERNAL_EXTRA_ARCH}>
    PUBLIC $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/EHsc>
)

if(MSVC)
    set_source_files_properties(
        # kai-keep-sorted-begin
        test/common/bfloat16_asm.S
        test/common/float16_asm.S
        test/common/round_asm.S
        # kai-keep-sorted-end
        PROPERTIES LANGUAGE ASM_MARMASM)
else()
    # matmul.cpp is central to test execution time, always compile with `-O3`
    set_source_files_properties(test/nextgen/reference/matmul.cpp PROPERTIES COMPILE_OPTIONS "-O3")

    set_source_files_properties(test/common/float16_asm.S PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16${KLEIDIAI_INTERNAL_EXTRA_ARCH}")
    set_source_files_properties(test/common/bfloat16_asm.S PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16+bf16${KLEIDIAI_INTERNAL_EXTRA_ARCH}")
endif()

target_link_libraries(kleidiai_test_framework
    PUBLIC  kleidiai
    PRIVATE GTest::gtest
)

if(MSVC)
    set(KLEIDIAI_FILES_TESTS
        # kai-keep-sorted-begin
        test/nextgen/tests/reference_matmul_test.cpp
        test/tests/bfloat16_test.cpp
        test/tests/clamp_hard_test.cpp
        test/tests/float16_test.cpp
        test/tests/matmul_clamp_bf16_qai8dxp_qsi4cxp_test.cpp
        test/tests/matmul_clamp_f32_qai8dxp_qsi4cxp_test.cpp
        test/tests/matmul_clamp_f32_qai8dxp_qsi8cxp_test.cpp
        test/tests/matmul_clamp_f32_qai8dxp_qsu2cxp_test.cpp
        test/tests/matmul_clamp_f32_qsi8d32p_qai4c32p_test.cpp
        test/tests/matmul_clamp_qai8dxp_qsi4c32p_test.cpp
        test/tests/safe_math_test.cpp
        # kai-keep-sorted-end
    )
else()
    set(KLEIDIAI_FILES_TESTS
        # kai-keep-sorted-begin
        test/nextgen/tests/dwconv_test_next.cpp
        test/nextgen/tests/imatmul_test_next.cpp
        test/nextgen/tests/matmul_test_next.cpp
        test/nextgen/tests/poly_test.cpp
        test/nextgen/tests/reference_matmul_test.cpp
        test/nextgen/tests/softmax_test.cpp
        test/tests/abi_checker_test.cpp
        test/tests/bfloat16_test.cpp
        test/tests/buffer_test.cpp
        test/tests/clamp_hard_test.cpp
        test/tests/dwconv_test.cpp
        test/tests/float16_test.cpp
        test/tests/imatmul_test.cpp
        test/tests/matmul_clamp_bf16_qai8dxp_qsi4cxp_test.cpp
        test/tests/matmul_clamp_f16_bf16p_bf16p_test.cpp
        test/tests/matmul_clamp_f16_qai8dxp_qsi4cxp_test.cpp
        test/tests/matmul_clamp_f16_qai8dxp_qsi8cxp_test.cpp
        test/tests/matmul_clamp_f16_qsi8d32p_qai4c32p_test.cpp
        test/tests/matmul_clamp_f32_bf16p_bf16p_test.cpp
        test/tests/matmul_clamp_f32_f16p_qsi4c32p_test.cpp
        test/tests/matmul_clamp_f32_qai8dxp_qsi4cxp_test.cpp
        test/tests/matmul_clamp_f32_qai8dxp_qsi8cxp_test.cpp
        test/tests/matmul_clamp_f32_qai8dxp_qsu2cxp_test.cpp
        test/tests/matmul_clamp_f32_qsi8d32p_qai4c32p_test.cpp
        test/tests/matmul_clamp_f32_qsi8d32p_qsi4c32p_test.cpp
        test/tests/matmul_clamp_qai8_qai8p_qsi8cxp_test.cpp
        test/tests/matmul_clamp_qai8dxp_qsi4c32p_test.cpp
        test/tests/matmul_test.cpp
        test/tests/safe_math_test.cpp
        # kai-keep-sorted-end
    )

    set_source_files_properties(
        # kai-keep-sorted-begin
        test/tests/imatmul_test.cpp
        test/tests/matmul_clamp_f16_bf16p_bf16p_test.cpp
        test/tests/matmul_clamp_f32_bf16p_bf16p_test.cpp
        test/tests/matmul_clamp_f32_qai8dxp_qsi4cxp_test.cpp
        test/tests/matmul_clamp_qai8_qai8p_qsi8cxp_test.cpp
        test/tests/matmul_test.cpp
        # kai-keep-sorted-end
        PROPERTIES COMPILE_FLAGS "-Wpedantic")
endif()

set(KLEIDIAI_TEST_TARGETS kleidiai_test)

# Build individual test binaries one per source file
message(STATUS "Building individual test executables:")
foreach(KLEIDIAI_TEST_FILE IN LISTS KLEIDIAI_FILES_TESTS)
    get_filename_component(KLEIDIAI_TEST_NAME ${KLEIDIAI_TEST_FILE} NAME_WE)
    add_executable(${KLEIDIAI_TEST_NAME}
        ${KLEIDIAI_TEST_FILE}
        test/nextgen/main.cpp
    )
    target_link_libraries(${KLEIDIAI_TEST_NAME}
        PRIVATE kleidiai_test_framework
        PRIVATE GTest::gtest
    )
    list(APPEND KLEIDIAI_TEST_TARGETS ${KLEIDIAI_TEST_NAME})
    gtest_discover_tests(${KLEIDIAI_TEST_NAME} DISCOVERY_MODE PRE_TEST)
    message(STATUS " ${KLEIDIAI_TEST_NAME}")
endforeach()

# Build monolithic test binary containing all tests
message(STATUS "Building monolithic test executable: kleidiai_test")
add_executable(kleidiai_test
    ${KLEIDIAI_FILES_TESTS}
    test/nextgen/main.cpp
)
target_link_libraries(kleidiai_test
    PRIVATE kleidiai_test_framework
    PRIVATE GTest::gtest
)

if(KLEIDIAI_ENABLE_TEST_LTO)
    set_property(TARGET kleidiai_test_framework ${KLEIDIAI_TEST_TARGETS} PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        foreach(KLEIDIAI_TEST_TARGET IN LISTS KLEIDIAI_TEST_TARGETS)
            target_link_options(${KLEIDIAI_TEST_TARGET} PRIVATE -Wodr)
        endforeach()
    endif()
endif()

# Cross-compiling is a common use case which creates a conflict if DISCOVERY_MODE is set to POST_BUILD (by default)
# since the host platform does not match the target. Setting the mode to PRE_TEST avoids this conflict.
gtest_discover_tests(kleidiai_test DISCOVERY_MODE PRE_TEST)
