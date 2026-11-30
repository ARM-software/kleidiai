//
// SPDX-FileCopyrightText: Copyright 2025-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "test/common/data_type.hpp"
#include "test/common/matrix_portion.hpp"
#include "test/common/span.hpp"
#include "test/nextgen/operators/matmul/kernel_types.hpp"
#include "test/nextgen/operators/matmul/matmul_bias_mode.hpp"
#include "test/nextgen/quantization/quantizer.hpp"

namespace kai::test {

/// Matrix multiplication clamping support.
enum class MatMulClampMode {
    UNSUPPORTED,  ///< Clamping is not supported.
    OPTIONAL,     ///< Clamping is supported, but require explicit activation to enable.
    REQUIRED,     ///< Clamping parameters are required.
};

/// Matrix multiplication lookup-table support.
enum class MatMulLutMode {
    UNSUPPORTED,       ///< No lookup table is used.
    DEFAULT_LUT,       ///< Uses the kernel's default lookup table; no LUT argument is accepted.
    OPTIONAL_LUT_ARG,  ///< Accepts a LUT argument if supplied; otherwise uses the default.
};

/// Source of bias quantization information.
enum class MatMulBiasQuantInfoSource {
    DYNAMIC,                             ///< Bias quantization information is derived from the bias data.
    STATIC_FROM_INPUT_AND_OUTPUT_QUANT,  ///< Bias quantization information is derived from operand quantization.
};

/// Matrix multiplication operator.
struct MatMulOperator {
    std::string_view name;

    bool (*is_cpu_supported)();
    bool (*is_shape_suitable)(size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

    std::vector<MatMulBiasModeSet> supported_bias_mode_sets;
    MatMulClampMode clamp_mode;
    MatMulLutMode lut_mode = MatMulLutMode::UNSUPPORTED;

    /// Required alignment of the K dimension. Random shape generation snaps K to a multiple of
    /// this value before checking `is_shape_suitable`, so that operators requiring block-aligned
    /// K (e.g. block-quantized RHS formats) do not rely on pure rejection sampling to find one.
    size_t k_alignment = 1;

    std::optional<std::unique_ptr<Quantizer>> lhs_quant;
    std::optional<std::unique_ptr<Quantizer>> rhs_quant;
    std::optional<std::unique_ptr<Quantizer>> bias_quant;
    std::optional<std::unique_ptr<Quantizer>> dst_quant;
    MatMulBiasQuantInfoSource bias_quant_info_source = MatMulBiasQuantInfoSource::DYNAMIC;

    DataType lhs_dtype;
    std::optional<DataType> lhs_cvt_dtype;  ///< Converted LHS data type, if the micro-kernel converts its input.
    DataType rhs_dtype;
    DataType bias_dtype;
    DataType acc_dtype;
    DataType dst_dtype;
    DataType ref_dtype = DataType::FP32;         ///< Data type used by the reference implementation.
    DataType dequant_dtype = DataType::UNKNOWN;  ///< Data type used for dequantized values and scale conversions.
    DataType lut_dtype = DataType::UNKNOWN;      ///< Lookup-table element data type.
    size_t lut_size = 0;                         ///< Number of lookup-table elements.

    std::optional<MatMulPackKernelPtr> pack_lhs;
    std::optional<MatMulPackKernelPtr> pack_rhs;
    std::optional<MatMulKernelPtr> matmul;
};

[[nodiscard]] Span<const MatMulOperator> get_available_matmul_operators();

}  // namespace kai::test
