//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
//
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kai/ukernels/matmul/kai_matmul_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/// For micro-kernel naming and associated packing micro-kernel that goes with it, see:
///   * docs/microkernel_tables.md
///   * kai/ukernels/matmul/README.md
///  This provides information such as the data type and packing format of the buffers.
///  Any information that is not present in the above files is documented here.
///
/// Documentation conventions in this file:
///   * Only required or conditionally required configuration parameters,
///     operands, activation arguments, and flags are documented.
///   * See the *_types.h file for the description of those argument types.
///   * Accumulation data type matches the output data type by default. It is
///     documented along with the API only when the data types differ.
///   * Any argument not listed for a micro-kernel is unused and does not need
///     to be populated.
///

/// Half-precision floating-point matrix multiplication using SME2 MOPA instruction.
///
/// Required operands:
///   * lhs, dst
///   * rhs - rhs with per-n accumulator bias
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa(void);

/// Single-precision floating-point matrix multiplication using SME2 MOPA instruction.
///
/// Required CPU features:
///   * FEAT_SME2
///   * FEAT_FP16
///
/// Configuration parameters:
///   * format.bl - Block length. Must be a non-zero multiple of 32.
///
/// Required operands:
///   * lhs - f16p4vsx2 packed FP16 values.
///   * rhs - qsi4c32p16vsx4s1s0sf16 packed with per-block FP16 scale.
///   * dst - FP32 output matrix.
///
/// Optional arguments:
///   * operand.lut.ptr - 16-byte-aligned buffer of 16 32-bit entries mapping packed 4-bit RHS codes to FP16 values.
///     - NULL: Use the default QSI4 mapping.
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_f16p4vsx2_qsi4c32p16vsx4s1s0sf16_f16p_4vsx16vs_sme2_mopa(void);

/// Single-precision floating-point matrix multiplication using native SME MOPA instruction.
///
/// Required CPU features:
///   * FEAT_SME
///   * FEAT_SME_F16F32
///   * FEAT_FP16
///
/// Configuration parameters:
///   * format.bl - Block length. Must be a non-zero multiple of 32.
///
/// Required operands:
///   * lhs - f16p4vsx2 packed FP16 values.
///   * rhs - qsi4c32p16vsx4s4s0sf16 packed signed 4-bit values with per-block FP16 scales.
///   * dst - FP32 output matrix.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_f16p4vsx2_qsi4c32p16vsx4s4s0sf16_4vsx16vs_sme_mopa(void);

/// Single-precision floating-point vector-matrix multiplication using SME2 DOT instruction.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Configuration parameters:
///   * format.bl - Block length. Must be a non-zero multiple of 32.
///
/// Required operands:
///   * lhs - qsi8d32p1x4sf16 packed with per-block FP16 scale.
///   * rhs - qsi4c32p16vsx4s1s0sf16 packed with per-block FP16 scale.
///   * dst - FP32 output matrix.
///
/// Optional arguments:
///   * operand.lut.ptr - 16-byte-aligned buffer of 16 32-bit entries mapping packed 4-bit RHS codes to 8-bit values.
///     - NULL: Use the default QSI4 mapping.
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qsi8d32p1x4sf16_qsi4c32p16vsx4s1s0sf16_i8p_1x16vs_sme2_dot(void);

/// Single-precision floating-point matrix multiplication using SME2 MOPA instruction.
///
/// Required operands:
///   * lhs, dst
///   * rhs - rhs with per-n accumulator bias
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2_mopa(void);

/// Single-precision floating-point matrix multiplication using SME2 outer product (MOPA)
/// and SME2.1 quarter tile outer product (MOP4A) instructions.
///
/// Required CPU features:
///   * FEAT_SME2.1
///   * FEAT_SME_MOP4
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - RHS matrix with per-n accumulator bias
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2p1_mop4_mopa(void);

/// Matrix multiplication with single-precision floating-point accumulation using SME2 MOPA instruction.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Configuration parameters:
///   * format.bl - Block length. Must be a non-zero multiple of 32.
///
/// Required operands:
///   * lhs - qsi8d32p4vsx4sf16 packed with per-block FP16 scale.
///   * rhs - qsi4c32p16vsx4s1s0sf16 packed with per-block FP16 scale.
///   * dst - FP32 output matrix.
///
/// Optional arguments:
///   * operand.lut.ptr - 16-byte-aligned buffer of 16 32-bit entries mapping packed 4-bit RHS codes to 8-bit values.
///     - NULL: Use the default QSI4 mapping.
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qsi8d32p4vsx4sf16_qsi4c32p16vsx4s1s0sf16_i8p_4vsx16vs_sme2_mopa(void);

/// Matrix multiplication with 32-bit integer accumulation using SME2 MOPA instruction.
///
/// Required operands:
///   * lhs, dst, rhs
///   * bias
///     * acc_bias_m, acc_bias_n
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa(void);

/// Matrix multiplication with 32-bit integer accumulation and FP32 output using SME2 MOPA instruction.
///
/// Required operands:
///   * lhs, dst, rhs
///   * bias
///     * acc_bias_m, acc_bias_n, scale_bias_n
///   * scale
///     * acc_scale_global
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Accumulation: I32, then converted to F32 using global scaling and per column bias
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamping output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa(void);

/// Single-precision floating-point vector-matrix multiplication using SME2 MLA instruction.
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - rhs matrix and per-n accumulator bias vector.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_f32_f32p4vsx1bf32_1x32vs_sme2_mla(void);

/// Half-precision floating-point matrix multiplication using SVE2.1 FDOT instruction.
///
/// Required CPU features:
///   * FEAT_SVE2p1
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - RHS matrix with per-N bias.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Accumulation: F32, then converted to F16.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f16_f16_f16p16vsx2bf16_6x16vs_sve2p1_dot(void);

/// Dynamically quantized INT8 vector-matrix multiplication using SVE DOT instructions.
///
/// Required CPU features:
///   * FEAT_SVE with a vector length of exactly 256 bits
///
/// Required operands:
///   * dst
///   * lhs - Packed QAI8DXP data with per-M zero point and scale.
///   * rhs - Packed QSI8CXP data with per-N row sum, scale, and bias.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp1x4_qsi8cxp8x4_1x8_sve_dot(void);

/// Dynamically quantized INT8 vector-matrix multiplication using SVE DOT instructions.
///
/// Required CPU features:
///   * FEAT_SVE with a vector length of exactly 256 bits
///
/// Required operands:
///   * dst
///   * lhs - Packed QAI8DXP data with per-M zero point and scale.
///   * rhs - Packed QSI8CXP data with per-N row sum, scale, and bias.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp1x4_qsi8cxp32x4_1x32_sve_dot(void);

/// Dynamically quantized INT8 vector-matrix multiplication using SVE DOT instructions.
///
/// Required CPU features:
///   * FEAT_SVE with a vector length of exactly 256 bits
///
/// Required operands:
///   * dst
///   * lhs - Packed QAI8DXP data with per-M zero point and scale.
///   * rhs - Packed QSI8CXP data with per-N row sum, scale, and bias.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot(void);

/// Half-precision floating-point vector-matrix multiplication using SME2 DOT instruction.
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - rhs matrix and per-n accumulator bias vector.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f16_f16_f16p4vsx2bf16_1x32vs_sme2_dot(void);

/// Statically quantized INT8 matrix multiplication with INT4 RHS using SME2 MOPA instruction.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - RHS matrix with per-N bias and per-N scale.
///   * dst_bias_global
///
/// Optional arguments:
///   * clamp - INT32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa(void);

/// Statically quantized INT8 matrix multiplication using SME2 outer product (MOPA) and SME2.1 quarter tile outer
/// product (MOP4A) instructions.
///
/// Required CPU features:
///   * FEAT_SME2.1
///   * FEAT_SME_MOP4
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - RHS matrix with per-N bias and per-N scale.
///   * dst_bias_global
///
/// Optional arguments:
///   * clamp - INT32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4sf32bi32_8vsx8vs_sme2p1_mop4_mopa(void);

/// Statically quantized INT8 matrix-vector multiplication with packed UINT2 RHS using SME2 DOT instruction.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - RHS matrix with per-N destination-domain corrected bias and scale.
///   * bias
///     * scale_bias_global - Output zero point as an I32 scalar.
///
/// Optional arguments:
///   * clamp - I32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot(void);

/// Statically quantized INT8 matrix multiplication with packed UINT2 RHS using SME2 MOPA instruction.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - RHS matrix with per-N destination-domain corrected bias and scale.
///   * bias
///     * scale_bias_global - Output zero point as an I32 scalar.
///
/// Optional arguments:
///   * clamp - I32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa(void);

/// Statically quantized INT8 matrix multiplication using SME2 MOPA instruction.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - RHS matrix with per-N bias and per-N scale.
///   * dst_bias_global
///
/// Optional arguments:
///   * clamp - INT32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4bi32sf32_8vsx8vs_sme2_mopa(void);

/// Statically quantized INT8 vector-matrix multiplication using SME2 DOT instruction.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - RHS matrix with per-N bias and per-N scale.
///   * dst_bias_global
///
/// Optional arguments:
///   * clamp - INT32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_qai8_qai8_qsi8cxp4vsx4bi32sf32_1x32vs_sme2_dot(void);

/// Statically quantized INT8 vector-matrix multiplication with packed INT4 RHS using SME2 DOT instruction.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - Packed RHS matrix with per-N bias and per-N scale.
///   * bias
///     * scale_bias_global - Output zero point as an I32 scalar.
///
/// Optional arguments:
///   * clamp - I32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot(void);

/// Matrix multiplication with FP16 packed LHS and QAI4C32P RHS with FP32 output using SME2 MOPA.
///
/// Required CPU features:
///   * FEAT_SME2
///   * FEAT_FP16
///
/// Configuration parameters:
///   * format.bl - Block length. Must be 32.
///
/// Required operands:
///   * lhs - FP16 data packed in 4vsx2 panels.
///   * rhs - qai4c32p16vsx4s1s0sf16 packed with per-block FP16 offset and scale.
///   * dst - FP32 output matrix.
///
/// Optional arguments:
///   * clamp - FP32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_f16p4vsx2_qai4c32p16vsx4s1s0sf16_4vsx16vs_sme2_mopa(void);

/// Vector-matrix multiplication with dynamically quantized INT8 packed LHS and QAI4C32P RHS packed inputs with FP32
/// output using SME2 DOT.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Configuration parameters:
///   * format.bl - Block length. Must be 32.
///
/// Required operands:
///   * lhs - qsi8d32p1x4sf16 data packed with per-block FP16 sum and scale.
///   * rhs - qai4c32p16vsx4s1s0sf16 packed with per-block FP16 offset and scale.
///   * dst - FP32 output matrix.
///
/// Optional arguments:
///   * clamp - FP32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot(void);

/// Vector-matrix multiplication with dynamically quantized INT8 packed LHS and QAU4C32P RHS packed inputs with FP32
/// output using SVE DOT.
///
/// Required CPU features:
///   * FEAT_SVE with a 256-bit vector length
///
/// Configuration parameters:
///   * format.bl - Block length. Must be 32.
///
/// Required operands:
///   * lhs - qsi8d32p1x8sf16 data packed with per-block FP16 sum and scale.
///   * rhs - qau4c32p8x8s16s0sf16 packed with per-block FP16 offset and scale.
///   * dst - FP32 output matrix.
///
/// Optional arguments:
///   * clamp - FP32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qsi8d32p1x8sf16_qau4c32p8x8s16s0sf16_1x8_sve_dot(void);

/// Single-precision floating-point matrix multiplication with statically-blockwise quantized unsigned INT4 RHS,
/// using SME MOPA instruction.
///
/// Required CPU features:
///   * FEAT_SME
///
/// Configuration parameters:
///   * bl - The block length, in number of K values per block. Must be a multiple of 32.
///
/// Required operands:
///   * dst
///   * lhs - Dynamically quantized asymmetric per-row (qai8dxp) LHS, packed with @ref
///     kai_lhs_quant_pack_qai8dxp_f32.
///   * rhs - Packed RHS matrix, obtained with @ref kai_matmul_pack_rhs_kxn_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme or
///     @ref kai_matmul_pack_rhs_nxk_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa(void);

/// Single-precision floating-point vector-matrix multiplication with statically-blockwise quantized unsigned INT4
/// RHS, using SME DOT instruction.
///
/// Required CPU features:
///   * FEAT_SME
///
/// Configuration parameters:
///   * bl - The block length, in number of K values per block. Must be a multiple of 32.
///
/// Required operands:
///   * dst
///   * lhs - Dynamically quantized asymmetric per-row (qai8dxp) LHS, packed with @ref
///     kai_lhs_quant_pack_qai8dxp_f32.
///   * rhs - Packed RHS matrix, obtained with @ref kai_matmul_pack_rhs_kxn_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme or
///     @ref kai_matmul_pack_rhs_nxk_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot(void);

/// Matrix-matrix multiplication with dynamically quantized INT8 packed LHS and INT8 packed RHS packed inputs with FP32
/// output using SVE MMLA.
///
/// Required CPU features:
///   * FEAT_SVE
///   * FEAT_I8MM
///
/// Required operands:
///   * lhs - qai8dxp4x8 data packed with per-row I32 zeropoint, and FP32 scale.
///   * rhs - qsi8cxp4vsx8 packed with per-column I32 sum,  F32 bias and FP32 scale.
///   * dst - FP32 output matrix.
///
/// Optional arguments:
///   * clamp - FP32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp4x8sf32_qsi8cxp4vsx8sf32bf32_16x4vs_sve_i8mm(void);

/// Dynamically quantized matrix multiplication with blockwise INT4 RHS using SVE I8MM instructions.
///
/// The scalable name reserves support for other vector lengths. This implementation requires vscale = 2,
/// with LHS panels of 4 rows and an output block of 16x8.
///
/// Required CPU features:
///   * FEAT_SVE with a vector length of exactly 256 bits
///   * SVE FEAT_I8MM instructions
///
/// Configuration parameters:
///   * format.bl - RHS quantization block length. It must be a non-zero multiple of 32, and K must be a non-zero
///     multiple of it.
///
/// Required operands:
///   * dst
///   * lhs - Packed QAI8DXP data with per-M zero point and scale.
///   * rhs - Packed QSI4C32P data with BF16 per-block scales, F32 per-N row sums, and F32 per-N bias.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4c32p8x8s16s0sbf16bf32_8vsx8_sve_i8mm(void);

/// Dynamically quantized INT8 matrix multiplication with packed 2-bit RHS using Advanced SIMD I8MM.
///
/// Required CPU features:
///   * FEAT_I8MM
///
/// Configuration parameters: none.
///
/// Required operands:
///   * dst - FP32 output matrix.
///   * lhs - QAI8DXP data packed in 4x8 panels with per-M FP32 scale and I32 offset. K must be a multiple of 32.
///   * rhs - QSU2CXP data packed in 4x8 panels with per-N FP32 scale, I32 reduction sum, and FP32 bias. K must be a
///     multiple of 32.
///
/// Optional arguments:
///   * operand.lut.ptr - Four-entry INT8 lookup table mapping packed 2-bit RHS codes to INT8 values.
///     NULL selects the default QSU2 mapping. The selected mapping must match the mapping used when packing
///     operand.rhs.
///   * clamp - FP32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp4x8_qsu2cxp4x8sf32bf32_i8p_4x4_neon_i8mm(void);

/// Dynamically quantized INT8 vector-matrix multiplication with packed 2-bit RHS using Advanced SIMD I8MM.
///
/// Required CPU features:
///   * FEAT_I8MM
///
/// Configuration parameters: none.
///
/// Required operands:
///   * dst - FP32 output matrix.
///   * lhs - QAI8DXP data packed in a 1x8 panel with per-M FP32 scale and I32 offset. M must be 1, and K must be a
///     multiple of 32.
///   * rhs - QSU2CXP data packed in 4x8 panels with per-N FP32 scale, I32 reduction sum, and FP32 bias. K must be a
///     multiple of 32.
///
/// Optional arguments:
///   * operand.lut.ptr - Four-entry INT8 lookup table mapping packed 2-bit RHS codes to INT8 values.
///     NULL selects the default QSU2 mapping. The selected mapping must match the mapping used when packing
///     operand.rhs.
///   * clamp - FP32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp1x8_qsu2cxp4x8sf32bf32_i8p_1x4_neon_i8mm(void);

/// Dynamically quantized matrix multiplication with channelwise INT4 RHS using SVE I8MM instructions.
///
/// Required CPU features:
///   * FEAT_SVE with a vector length of exactly 256 bits
///   * SVE FEAT_I8MM instructions
///
/// Required operands:
///   * lhs, dst
///   * rhs - rhs with per-n accumulator bias
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm(void);

/// Dynamically quantized matrix multiplication with channelwise INT4 RHS and BF16 output using SVE I8MM instructions.
///
/// This implementation requires a 256-bit vector length, with LHS panels of 4 rows and an output block of 16x8.
///
/// Required CPU features:
///   * FEAT_SVE with a vector length of exactly 256 bits
///   * SVE FEAT_I8MM instructions
///   * SVE FEAT_BF16 instructions
///
/// Required operands:
///   * dst - BF16 output matrix.
///   * lhs - Packed QAI8DXP data with per-M zero point and scale.
///   * rhs - Packed QSI4CXP data with I32 per-N row sums, F32 per-N scales, and F32 per-N bias.
///
/// Optional arguments:
///   * clamp - F32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Accumulation: I32, then converted to F32 with per-M and per-N scales and per-N bias, clamped, and converted to BF16.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_bf16_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm(void);

/// Statically quantized INT8 vector-matrix multiplication using Advanced SIMD dot-product instructions.
///
/// Required CPU features:
///   * FEAT_DotProd
///
/// Required operands:
///   * dst
///   * lhs - M must be 1
///   * rhs - RHS matrix with per-N bias and per-N scale.
///   * bias
///     * scale_bias_global - Output zero point as an I32 scalar.
///
/// Optional arguments:
///   * clamp - INT32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Accumulation: I32, scaled in FP32 and rounded to nearest with ties to even before adding the output zero point.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_1x16_neon_dotprod(void);

/// Statically quantized INT8 matrix-matrix multiplication using Advanced SIMD dot-product instructions.
///
/// Required CPU features:
///   * FEAT_DotProd
///
/// Required operands:
///   * dst
///   * lhs
///   * rhs - RHS matrix with per-N bias and per-N scale.
///   * bias
///     * scale_bias_global - Output zero point as an I32 scalar.
///
/// Optional arguments:
///   * clamp - INT32 output clamp values within INT8 range if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Accumulation: I32, scaled in FP32 and rounded to nearest with ties to even before adding the output zero point.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_4x16_neon_dotprod(void);

/// Dynamically quantized INT8 matrix multiplication with BF16 output, using SME2 signed MOPA instruction.
///
/// The LHS is packed as QAI8DXP (asymmetric signed INT8 with per-M FP32 scale and per-M I32 zero-point/correction
/// metadata), the RHS is packed as QSI8CXP (symmetric signed INT8 with per-N reduction sum, FP32 scale and FP32 bias),
/// and the output is written as dense BF16.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Required operands:
///   * dst - BF16 output buffer.
///   * lhs - Packed QAI8DXP LHS buffer.
///   * rhs - Packed QSI8CXP RHS buffer.
///
/// Optional arguments:
///   * clamp - FP32 output clamp values if KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP flag is set.
///
/// Accumulation: I32, scaled in FP32 and converted to BF16.
///
/// Supported flags:
///   * KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP - Clamp output data.
///
/// @return The micro-kernel API.
struct kai_matmul_uker_api kai_matmul_clamp_bf16_qai8dxp4vsx4_qsi8cxp16vsx4_4vsx16vs_sme2_mopa(void);

#ifdef __cplusplus
}  // extern "C"
#endif
