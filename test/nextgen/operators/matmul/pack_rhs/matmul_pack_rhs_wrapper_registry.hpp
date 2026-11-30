//
// SPDX-FileCopyrightText: Copyright 2025-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
// SPDX-FileCopyrightText: Copyright 2026 Meta Platforms, Inc. and affiliates.
//
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "test/common/data_type.hpp"
#include "test/common/matrix_portion.hpp"
#include "test/nextgen/operators/matmul/kernel_types.hpp"

namespace kai::test {

/// Creates a wrapper for the native legacy s4s0 QSI4C32P RHS packer.
///
/// @tparam BlockHeight The packed panel width.
///
/// @return The micro-kernel wrapper.
template <auto BlockHeight>
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi4c32ps4s0sf16_qsu4c32s16s0_neon();

/// Creates a wrapper for kai_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi4cxp4vlx4s1s0_qsu4cxs1s0_neon();

/// Creates a fixed-argument wrapper for kai_rhs_pack_nxk_qsi8cxp_qsi8cx_neon.
///
/// @tparam BlockHeight The packed block height.
/// @tparam BlockWidth The packed block width.
/// Allowed (block_height, block_width) configurations: (4, 8), (8, 4), (8, 8), and (32, 4).
template <size_t BlockHeight, size_t BlockWidth>
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi8cxp_qsi8cx_neon();

/// Creates a wrapper for kai_rhs_pack_nxk_qsi8cxp_qsi8cx_neon with 4vlx4 packing.
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi8cxp4vlx4_qsi8cx_neon();

/// Creates a fixed-argument wrapper for kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0.
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi4c32p8x8_qsu4c32s1s0();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_qsu2cxp4x8sf32bf32_qsu2cx_f32_f32_i8p_neon kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_qsu2cxp4x8sf32bf32_qsu2cx_f32_f32_i8p_neon();

/// Creates a wrapper for kai_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_kxn_x16p8vsx2bx32_x16_x32_sme micro-kernel.
/// Uses BF16 input and packed data with FP32 bias.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_kxn_bf16p8vsx2bf32_bf16_f32_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_x16p8vsx2bx32_x16_x32_sme micro-kernel.
/// Uses BF16 input and packed data with FP32 bias.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_bf16p8vsx2bf32_bf16_f32_sme();

/// Creates a wrapper for kai_rhs_pack_kxn_x16p16vsx2bx16_x16_x16_sve micro-kernel.
///
/// @tparam DType The 16-bit RHS, bias, and packed data type.
template <DataType DType>
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_kxn_x16p16vsx2bx16_x16_x16_sve();

/// Creates a wrapper for kai_matmul_pack_rhs_kxn_x16p4vsx2bx16_x16_x16_sme kernel.
///
/// @tparam DType The 16-bit RHS, bias, and packed data type.
template <DataType DType>
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_kxn_x16p4vsx2bx16_x16_x16_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_kxn_x32p4vsx1bx32_x32_x32_sme kernel.
///
/// @tparam DType The 32-bit RHS, bias, and packed data type.
template <DataType DType>
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_kxn_x32p4vsx1bx32_x32_x32_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_x32p4vsx1bx32_x32_x32_sme kernel.
///
/// @tparam DType The 32-bit RHS, bias, and packed data type.
template <DataType DType>
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_x32p4vsx1bx32_x32_x32_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_x8p4vsx4_x8_sme kernel.
///
/// @tparam DType The 8-bit RHS and packed data type.
template <DataType DType>
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_x8p4vsx4_x8_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme micro-kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_qax4c32p8x8s16s0sf16_qax4c32k256sf16s32s0_neon micro-kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_qax4c32p8x8s16s0sf16_qax4c32k256sf16s32s0_neon();

/// Creates a wrapper for kai_matmul_pack_rhs_kxn_x8p4vsx4_x8_sme kernel.
///
/// @tparam DType The 8-bit RHS and packed data type.
template <DataType DType>
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_kxn_x8p4vsx4_x8_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_kxn_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme micro-kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_kxn_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_kxn_qsi4cxp8vsx4sf32bi32_qsu4cx_f32_i32_sme micro-kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_kxn_qsi4cxp8vsx4sf32bi32_qsu4cx_f32_i32_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme micro-kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsu4cx_f32_i32_sme micro-kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsu4cx_f32_i32_sme();

[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_kxn_qsu2cxp16vsx4sf32bi32_qsu2cx_f32_i32_sme();

[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_qsu2cxp16vsx4sf32bi32_qsu2cx_f32_i32_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_kxn_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_kxn_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme();

/// Creates a wrapper for kai_rhs_pack_nxk_qsi8cxp_qsi8cx_neon kernel with NR = 16vs and KR = 4.
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi8cxp16vsx4_qsi8cx_neon();

/// Checks if the portion produces non-empty RHS packing tiles for the qai8dxp1x4/qsi8cxp8x4 matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_qai8dxp1x4_qsi8cxp8x4_1x8_sve_dot(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qai8dxp1x4/qsi8cxp32x4 matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_qai8dxp1x4_qsi8cxp32x4_1x32_sve_dot(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qai8dxp1x8/qsi8cxp8x8 matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the x16p4vsx2 KxN matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_kxn_x16p4vsx2bx16_x16_x16_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qsi4c32p16vsx4s4s0 KxN matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_kxn_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qsi4c32p16vsx4s4s0 NxK matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Creates a wrapper for kai_matmul_rhs_pack_nxk_qsi8cxp_qsi8cx_neon kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi8cxp_qsi8cx_neon();

/// Checks if the portion produces non-empty RHS packing tiles for the native s4s0 QSI4C32 NxK packer.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_qsi4c32ps4s0sf16_qsu4c32s16s0_neon(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the x32p4vsx1 KxN matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_kxn_x32p4vsx1bx32_x32_x32_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the x32p4vsx1 NxK matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_x32p4vsx1bx32_x32_x32_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the x8p4vsx4 NxK matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_x8p4vsx4_x8_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qai4c32p16vsx4s1s0sf16 NxK matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qax4c32p8x8s16s0sf16 NxK matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_qax4c32p8x8s16s0sf16_qax4c32k256sf16s32s0_neon(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the x8p4vsx4 KxN matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_kxn_x8p4vsx4_x8_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the static quantized Int8 KxN operator.
[[nodiscard]] bool is_shape_suitable_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

[[nodiscard]] bool is_shape_suitable_rhs_qsi4cxp8vsx4sf32bi32(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

[[nodiscard]] bool is_shape_suitable_rhs_qsu2cxp16vsx4sf32bi32(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qai8dxp1vlx8/qsi4cxp4vlx8 matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the per-channel INT8 operator.
[[nodiscard]] bool is_shape_suitable_rhs_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qai8dxp1vlx8/qsi4cxp4vlx8 matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_qai8dxp1vlx4_qsi4cxp4vlx4_1vlx4vl_sme_mopa(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qai8dxp1x4/qsi4cxp4vlx4 matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_qai8dxp1x4_qsi4cxp4vlx4_1x4vl_sme2_sdot(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the QSI4CXP8X8S16S0SF32BF32 format.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_qsi4cxp8x8s16s0sf32bf32_qsu4cx(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the shape and portion are supported by the qsu2cxp4x8sf32bf32 RHS packing kernel.
[[nodiscard]] bool is_shape_suitable_rhs_qsu2cxp4x8sf32bf32(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the SVE I8MM QAI8DXP/QSI4C32P operator.
[[nodiscard]] bool is_shape_suitable_rhs_qai8dxp2vsx8sf32_qsi4c32p8x8s16s0sbf16bf32_8vsx8_sve_i8mm(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the f32p2vlx1 matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the x16p8vsx2bx32 KxN matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_kxn_x16p8vsx2bx32_x16_x32_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the x16p8vsx2bx32 NxK matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_x16p8vsx2bx32_x16_x32_sme(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the x16p16vsx2bx16 KxN matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_kxn_x16p16vsx2bx16_x16_x16_sve(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the qsi8cxp_qsi8cx matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_qsi8cxp_qsi8cx_neon(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the fixed 4x8 INT8 format.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_qsi8cxp4x8_qsi8cx_neon(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Creates a wrapper for kai_matmul_pack_rhs_kxn_x16p12x4bx32_x16_x32_neon micro-kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_kxn_bf16p12x4bf32_bf16_f32_neon();

/// Creates a wrapper for kai_matmul_pack_rhs_nxk_x16p12x4bx32_x16_x32_neon micro-kernel.
[[nodiscard]] MatMulPackKernelPtr create_matmul_pack_rhs_nxk_bf16p12x4bf32_bf16_f32_neon();

/// Checks if the portion produces non-empty RHS packing tiles for the x16p12x4bx32 KxN matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_kxn_x16p12x4bx32_x16_x32_neon(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Checks if the portion produces non-empty RHS packing tiles for the x16p12x4bx32 NxK matmul operator.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_x16p12x4bx32_x16_x32_neon(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

/// Creates the per-channel INT4 RHS packer with interleaved nibbles.
MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi4cxp8x8s16s0sf32bf32_qsu4cx();

/// Creates the 4VL per-channel INT4 RHS packer with interleaved nibbles.
MatMulPackKernelPtr create_matmul_rhs_pack_nxk_qsi4cxp4vlx4s16s0sf32bf32_qsu4cx();

/// Checks if the portion produces non-empty RHS packing tiles for the qsi8cxp16vsx4 RHS packing.
[[nodiscard]] bool is_shape_suitable_rhs_nxk_qsi8cxp16vsx4_qsi8cx_neon(
    size_t shape_m, size_t shape_n, size_t shape_k, const MatrixPortion& portion);

}  // namespace kai::test
