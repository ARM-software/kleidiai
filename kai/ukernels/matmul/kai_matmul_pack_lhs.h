//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright 2026 Meta Platforms, Inc. and affiliates.
// SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
//
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kai/ukernels/matmul/kai_matmul_pack_lhs_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Non-transposed LHS dynamic F8 quantization and packing micro-kernel for FP32 data.
///
/// Every row is quantized symmetrically to F8 using a per-row F32 scale computed from the absolute maximum
/// value of the row. The packed data is consumed by SME2 F8 matrix multiplication micro-kernels.
///
/// Required CPU features:
///   * FEAT_FP8
///   * FEAT_SME
///
/// Configuration parameters:
///   * format.f8_mode - F8 format of the packed LHS. Must match the format used by the matmul micro-kernel.
///
/// Required operands:
///   * lhs_packed - The packed LHS matrix.
///     * LHS matrix: qsf8dxp4vsx4sf32 data. Every block of 4vs rows contains F8 values in 4vsx4 blocked layout,
///       followed by one F32 scale per row.
///     * lhs_packed.stride.m must equal the packed stride computed by the packer.
///   * lhs - The LHS matrix.
///     * LHS matrix: FP32 data in MxK layout.
///
/// @return The micro-kernel API.
struct kai_matmul_pack_lhs_uker_api kai_matmul_pack_lhs_mxk_qsf8dxp4vsx4sf32_f32_sme(void);

/// Non-transposed LHS dynamic quantization and packing micro-kernel for FP32 data.
///
/// Required CPU features:
///   * FEAT_AdvSIMD
///
/// Required operands:
///   * lhs_packed - The packed LHS matrix.
///     * LHS matrix: qsi8d32p1x4sf16 data. Every 32-value block contains INT8 values followed by an FP16
///       dequantized sum and an FP16 scale.
///   * lhs - The LHS matrix.
///     * LHS matrix: FP32 data in MxK layout, where K must be a multiple of 32.
///
/// @return The micro-kernel API.
struct kai_matmul_pack_lhs_uker_api kai_matmul_pack_lhs_mxk_qsi8d32p1x4sf16_f32_neon(void);

/// Non-transposed LHS packing micro-kernel for 16-bit data.
///
/// Required CPU features:
///   * FEAT_AdvSIMD
///
/// Required operands:
///   * lhs_packed - The packed LHS matrix.
///     * LHS matrix: 16-bit data in 8x4 blocked layout.
///   * lhs - The LHS matrix.
///     * LHS matrix: 16-bit data in MxK layout.
///
/// @return The micro-kernel API.
struct kai_matmul_pack_lhs_uker_api kai_matmul_pack_lhs_mxk_x16p8x4_x16_neon(void);

/// Non-transposed LHS packing micro-kernel for 8-bit data.
///
/// Required CPU features:
///   * FEAT_SME
///
/// Required operands:
///   * lhs_packed - The packed LHS matrix.
///     * LHS matrix: 8-bit data in 4vsx4 blocked format.
///   * lhs - The LHS matrix.
///     * LHS matrix: 8-bit data in plain format.
///
/// @return The micro-kernel API.
struct kai_matmul_pack_lhs_uker_api kai_matmul_pack_lhs_mxk_x8p4vsx4_x8_sme(void);

/// Non-transposed LHS packing micro-kernel for 16-bit data.
///
/// Required CPU features:
///   * FEAT_SME
///
/// Required operands:
///   * lhs_packed - The packed LHS matrix.
///     * LHS matrix: 16-bit data in 4vsx2 blocked format.
///   * lhs - The LHS matrix.
///     * LHS matrix: 16-bit data in plain format.
///
/// @return The micro-kernel API.
struct kai_matmul_pack_lhs_uker_api kai_matmul_pack_lhs_mxk_x16p4vsx2_x16_sme(void);

/// Non-transposed LHS packing micro-kernel for 16-bit data.
///
/// Required CPU features:
///   * FEAT_SME2
///
/// Required operands:
///   * lhs_packed - The packed LHS matrix.
///     * LHS matrix: 16-bit data in 4vsx2 blocked format.
///   * lhs - The LHS matrix.
///     * LHS matrix: 16-bit data in plain format.
///
/// @return The micro-kernel API.
struct kai_matmul_pack_lhs_uker_api kai_matmul_pack_lhs_mxk_x16p4vsx2_x16_sme2(void);

/// Non-transposed LHS packing micro-kernel for 32-bit data.
///
/// Required CPU features:
///   * FEAT_SME
///
/// Required operands:
///   * lhs_packed - The packed LHS matrix.
///     * LHS matrix: 32-bit data in 4vsx1 blocked layout.
///   * lhs - The LHS matrix.
///     * LHS matrix: 32-bit data in MxK layout.
///
/// @return The micro-kernel API.
struct kai_matmul_pack_lhs_uker_api kai_matmul_pack_lhs_mxk_x32p4vsx1_x32_sme(void);

#ifdef __cplusplus
}  // extern "C"
#endif
