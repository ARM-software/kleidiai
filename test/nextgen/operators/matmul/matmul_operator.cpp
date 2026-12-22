//
// SPDX-FileCopyrightText: Copyright 2025-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
// SPDX-FileCopyrightText: Copyright 2026 Meta Platforms, Inc. and affiliates.
//
// SPDX-License-Identifier: Apache-2.0
//

#include "test/nextgen/operators/matmul/matmul_operator.hpp"

#include <array>
#include <optional>

#include "test/common/cpu_info.hpp"
#include "test/common/data_type.hpp"
#include "test/common/predicate_utils.hpp"
#include "test/common/sme.hpp"
#include "test/common/span.hpp"
#include "test/nextgen/format/formats.hpp"
#include "test/nextgen/format/two_level_blockwise_format.hpp"
#include "test/nextgen/operators/matmul/matmul/matmul_wrapper_registry.hpp"
#include "test/nextgen/operators/matmul/matmul_bias_mode.hpp"
#include "test/nextgen/operators/matmul/pack_lhs/matmul_pack_lhs_wrapper_registry.hpp"
#include "test/nextgen/operators/matmul/pack_rhs/matmul_pack_rhs_wrapper_registry.hpp"
#include "test/nextgen/quantization/quantizations.hpp"

namespace kai::test {

namespace {

bool is_shape_suitable_lhs_vector(
    size_t shape_m, [[maybe_unused]] size_t shape_n, [[maybe_unused]] size_t shape_k,
    [[maybe_unused]] const MatrixPortion& portion) {
    return shape_m == 1;
}

bool is_shape_suitable_lhs_direct(
    size_t shape_m, [[maybe_unused]] size_t shape_n, size_t shape_k, [[maybe_unused]] const MatrixPortion& portion) {
    return shape_m > 0 && shape_k > 0;
}

/// Common bias format sets.
const MatMulBiasModeSet no_bias;
const MatMulBiasModeSet acc_bias_per_n{MatMulBiasMode::ACCUMULATION_PER_N};
const MatMulBiasModeSet acc_bias_per_m_per_n{MatMulBiasMode::ACCUMULATION_PER_M, MatMulBiasMode::ACCUMULATION_PER_N};
const MatMulBiasModeSet acc_bias_per_m_per_n_scale_bias_per_n{
    MatMulBiasMode::ACCUMULATION_PER_M, MatMulBiasMode::ACCUMULATION_PER_N, MatMulBiasMode::SCALE_BIAS_PER_N};

/// Creates an operator for kai_matmul_clamp_f16_f16_f16p16vsx2bf16_6x16vs_sve2p1_dot.
MatMulOperator create_operator_matmul_clamp_f16_f16_f16p16vsx2bf16_6x16vs_sve2p1_dot() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f16_f16_f16p16vsx2bf16_6x16vs_sve2p1_dot";

    op.is_cpu_supported = cpu_check<cpu_has_sve2p1, cpu_has_fp16>;
    op.is_shape_suitable = all_true<   //
        is_shape_suitable_lhs_direct,  //
        is_shape_suitable_rhs_kxn_x16p16vsx2bx16_x16_x16_sve>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP16;
    op.rhs_dtype = DataType::FP16;
    op.bias_dtype = DataType::FP16;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP16;
    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_rhs_pack_kxn_x16p16vsx2bx16_x16_x16_sve<DataType::FP16>();
    op.matmul = create_matmul_clamp_f16_f16_f16p16vsx2bf16_6x16vs_sve2p1_dot();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f16_f16_f16p4vsx2bf16_1x32vs_sme2_dot - non-transposed RHS.
MatMulOperator create_operator_matmul_clamp_f16_f16_f16p4vsx2bf16_1x32vs_sme2_dot() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f16_f16_f16p4vsx2bf16_1x32vs_sme2_dot";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<   //
        is_shape_suitable_lhs_vector,  //
        is_shape_suitable_rhs_kxn_x16p4vsx2bx16_x16_x16_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP16;
    op.rhs_dtype = DataType::FP16;
    op.bias_dtype = DataType::FP16;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP16;

    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_kxn_x16p4vsx2bx16_x16_x16_sme<DataType::FP16>();
    op.matmul = create_matmul_clamp_f16_f16_f16p4vsx2bf16_1x32vs_sme2_dot();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa - non-transposed RHS.
MatMulOperator create_operator_matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<              //
        is_shape_suitable_lhs_x16p4vsx2_x16_sme,  //
        is_shape_suitable_rhs_kxn_x16p4vsx2bx16_x16_x16_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP16;
    op.rhs_dtype = DataType::FP16;
    op.bias_dtype = DataType::FP16;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP16;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x16p4vsx2_x16_sme<DataType::FP16>();
    op.pack_rhs = create_matmul_pack_rhs_kxn_x16p4vsx2bx16_x16_x16_sme<DataType::FP16>();
    op.matmul = create_matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an FP16 matmul operator using the SME2 x16p4vsx2 LHS packer.
MatMulOperator create_operator_matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa_lhs_x16p4vsx2_x16_sme2() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa_lhs_x16p4vsx2_x16_sme2";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<               //
        is_shape_suitable_lhs_x16p4vsx2_x16_sme2,  //
        is_shape_suitable_rhs_kxn_x16p4vsx2bx16_x16_x16_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP16;
    op.rhs_dtype = DataType::FP16;
    op.bias_dtype = DataType::FP16;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP16;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x16p4vsx2_x16_sme2<DataType::FP16>();
    op.pack_rhs = create_matmul_pack_rhs_kxn_x16p4vsx2bx16_x16_x16_sme<DataType::FP16>();
    op.matmul = create_matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa - non-transposed RHS.
MatMulOperator create_operator_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa_rhs_kxn() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa_rhs_kxn";
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<              //
        is_shape_suitable_lhs_x16p2vlx2_x16_sme,  //
        is_shape_suitable_rhs_kxn_x16p8vsx2bx32_x16_x32_sme>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::BF16;
    op.rhs_dtype = DataType::BF16;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;
    op.pack_lhs = create_matmul_lhs_pack_x16p2vlx2_x16_sme<DataType::BF16>();
    op.pack_rhs = create_matmul_pack_rhs_kxn_bf16p8vsx2bf32_bf16_f32_sme();
    op.matmul = create_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa - transposed RHS.
MatMulOperator create_operator_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa_rhs_nxk() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa_rhs_nxk";
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<              //
        is_shape_suitable_lhs_x16p2vlx2_x16_sme,  //
        is_shape_suitable_rhs_nxk_x16p8vsx2bx32_x16_x32_sme>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::BF16;
    op.rhs_dtype = DataType::BF16;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;
    op.pack_lhs = create_matmul_lhs_pack_x16p2vlx2_x16_sme<DataType::BF16>();
    op.pack_rhs = create_matmul_pack_rhs_nxk_bf16p8vsx2bf32_bf16_f32_sme();
    op.matmul = create_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_f16p4vsx2_qai4c32p16vsx4s1s0sf16_4vsx16vs_sme2_mopa.
MatMulOperator create_operator_matmul_clamp_f32_f16p4vsx2_qai4c32p16vsx4s1s0sf16_4vsx16vs_sme2_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_f16p4vsx2_qai4c32p16vsx4s1s0sf16_4vsx16vs_sme2_mopa";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;

    op.is_cpu_supported = cpu_check<cpu_has_sme2, cpu_has_fp16>;
    op.is_shape_suitable = all_true<  //
        is_shape_suitable_lhs_f16p4vsx2_qai4c32p16vsx4s1s0sf16_4vsx16vs_sme2_mopa,
        is_shape_suitable_rhs_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme>;
    op.supported_bias_mode_sets = {no_bias};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_cvt_dtype = DataType::FP16;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = quantization::qai4c32k256();
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;
    op.dequant_dtype = DataType::FP16;
    op.pack_lhs = create_matmul_lhs_pack_f16p4vsx2_f32_neon(qai4c32k256_format_config.block_length);
    op.pack_rhs = create_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme();
    op.matmul = create_matmul_clamp_f32_f16p4vsx2_qai4c32p16vsx4s1s0sf16_4vsx16vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_f16p4vsx2_qsi4c32p16vsx4s4s0sf16_4vsx16vs_sme_mopa.
MatMulOperator create_operator_matmul_clamp_f32_f16p4vsx2_qsi4c32p16vsx4s4s0sf16_4vsx16vs_sme_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_f16p4vsx2_qsi4c32p16vsx4s4s0sf16_4vsx16vs_sme_mopa";

    op.is_cpu_supported = cpu_check<cpu_has_sme, cpu_has_sme_f16f32>;
    op.is_shape_suitable = all_true<  //
        is_shape_suitable_lhs_f16p4vsx2_qsi4c32p16vsx4s4s0sf16_4vsx16vs_sme_mopa,
        is_shape_suitable_rhs_nxk_qsi4c32ps4s0sf16_qsu4c32s16s0_neon>;
    op.supported_bias_mode_sets = {no_bias};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.k_alignment = 32;

    op.lhs_cvt_dtype = DataType::FP16;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = quantization::qsu4c32sf32();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;
    op.dequant_dtype = DataType::FP16;

    op.pack_lhs = create_matmul_lhs_pack_f16p4vsx2_f32_neon(32);
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4c32ps4s0sf16_qsu4c32s16s0_neon<sme::VS<16>>();
    op.matmul = create_matmul_clamp_f32_f16p4vsx2_qsi4c32p16vsx4s4s0sf16_4vsx16vs_sme_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_f32_f32p4vsx1b_1x32vs_sme2_mla - non-transposed RHS.
MatMulOperator create_operator_matmul_clamp_f32_f32_f32p4vsx1b_1x32vs_sme2_mla() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_f32_f32p4vsx1b_1x32vs_sme2_mla";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<              //
        is_shape_suitable_lhs_vector,             //
        is_shape_suitable_lhs_x32p4vsx1_x32_sme,  //
        is_shape_suitable_rhs_kxn_x32p4vsx1bx32_x32_x32_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_kxn_x32p4vsx1bx32_x32_x32_sme<DataType::FP32>();
    op.matmul = create_matmul_clamp_f32_f32_f32p4vsx1bf32_1x32vs_sme2_mla();
    return op;
}

/// Creates an operator for matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa.
MatMulOperator create_operator_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<                                 //
        is_shape_suitable_lhs_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa,  //
        is_shape_suitable_rhs_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa>;

    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_pack_f32p2vlx1_f32_sme();
    op.pack_rhs = create_matmul_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme();
    op.matmul = create_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa -non transposed.
MatMulOperator create_operator_matmul_clamp_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<              //
        is_shape_suitable_lhs_x32p4vsx1_x32_sme,  //
        is_shape_suitable_rhs_kxn_x32p4vsx1bx32_x32_x32_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x32p4vsx1_x32_sme<DataType::FP32>();
    op.pack_rhs = create_matmul_pack_rhs_kxn_x32p4vsx1bx32_x32_x32_sme<DataType::FP32>();
    op.matmul = create_matmul_clamp_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa();
    return op;
}

/// Creates the FP32 SME2.1 MOP4 operator with the existing packing configuration.
MatMulOperator create_operator_matmul_clamp_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2p1_mop4_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2p1_mop4_mopa";

    op.is_cpu_supported = cpu_check<cpu_has_sme2p1, cpu_has_sme_mop4>;
    op.is_shape_suitable = all_true<              //
        is_shape_suitable_lhs_x32p4vsx1_x32_sme,  //
        is_shape_suitable_rhs_kxn_x32p4vsx1bx32_x32_x32_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x32p4vsx1_x32_sme<DataType::FP32>();
    op.pack_rhs = create_matmul_pack_rhs_kxn_x32p4vsx1bx32_x32_x32_sme<DataType::FP32>();
    op.matmul = create_matmul_clamp_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2p1_mop4_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1vlx4_qsi4cxp4vlx4_1vlx4vl_sme_mopa with SME LHS packing.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1vlx4_qsi4cxp4vlx4_1vlx4vl_sme_mopa_lhs_sme() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1vlx4_qsi4cxp4vlx4_1vlx4vl_sme_mopa_lhs_sme";

    op.is_cpu_supported = cpu_has_sme;
    op.is_shape_suitable = all_true<                                       //
        is_shape_suitable_lhs_qai8dxp1vlx4_qsi4cxp4vlx4_1vlx4vl_sme_mopa,  //
        is_shape_suitable_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon<sme::VL<4>>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32_sme();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4cxp4vlx4s16s0sf32bf32_qsu4cx();
    op.matmul = create_matmul_clamp_f32_qai8dxp1vlx4_qsi4cxp4vlx4_1vlx4vl_sme_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<                                        //
        is_shape_suitable_lhs_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa,  //
        is_shape_suitable_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon<sme::VL<4>>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4cxp4vlx4s1s0_qsu4cxs1s0_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa - SME LHS pack.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa_lhs_sme() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa_lhs_sme";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<                                        //
        is_shape_suitable_lhs_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa,  //
        is_shape_suitable_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon<sme::VL<4>>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32_sme();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4cxp4vlx4s1s0_qsu4cxs1s0_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa - SME2 LHS pack.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa_lhs_sme2() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa_lhs_sme2";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<                                        //
        is_shape_suitable_lhs_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa,  //
        is_shape_suitable_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon<sme::VL<4>>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32_sme2();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4cxp4vlx4s1s0_qsu4cxs1s0_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme_mopa with SME LHS packing.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme_mopa_lhs_sme() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme_mopa_lhs_sme";

    op.is_cpu_supported = cpu_has_sme;
    op.is_shape_suitable = all_true<                                       //
        is_shape_suitable_lhs_qai8dxp1vlx4_qsi4cxp4vlx4_1vlx4vl_sme_mopa,  //
        is_shape_suitable_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<sme::VL<4>>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32_sme();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp4vlx4_qsi8cx_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa - SME LHS pack.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa_lhs_sme() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa_lhs_sme";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<                                        //
        is_shape_suitable_lhs_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa,  //
        is_shape_suitable_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<sme::VL<4>>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32_sme();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp4vlx4_qsi8cx_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa - SME2 LHS pack.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa_lhs_sme2() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa_lhs_sme2";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<                                        //
        is_shape_suitable_lhs_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa,  //
        is_shape_suitable_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<sme::VL<4>>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32_sme2();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp4vlx4_qsi8cx_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot - KxN RHS pack.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot_rhs_kxn() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot_rhs_kxn";

    op.is_cpu_supported = cpu_has_sme;
    op.is_shape_suitable = all_true<                                     //
        is_shape_suitable_lhs_vector,                                    //
        is_shape_suitable_lhs_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot,  //
        is_shape_suitable_rhs_kxn_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.k_alignment = 32;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4c32sbf16();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1x4_f32();
    op.pack_rhs = create_matmul_rhs_pack_kxn_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme();
    op.matmul = create_matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot - NxK RHS pack.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot_rhs_nxk() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot_rhs_nxk";

    op.is_cpu_supported = cpu_has_sme;
    op.is_shape_suitable = all_true<                                     //
        is_shape_suitable_lhs_vector,                                    //
        is_shape_suitable_lhs_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot,  //
        is_shape_suitable_rhs_nxk_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.k_alignment = 32;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4c32sbf16();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1x4_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme();
    op.matmul = create_matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1x4_qsi4cxp4vlx4_1x4vl_sme2_sdot.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1x4_qsi4cxp4vlx4_1x4vl_sme2_sdot() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1x4_qsi4cxp4vlx4_1x4vl_sme2_sdot";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<                                    //
        is_shape_suitable_lhs_qai8dxp1x4_qsi4cxp4vlx4_1x4vl_sme2_sdot,  //
        is_shape_suitable_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon<sme::VL<4>>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1x4_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4cxp4vlx4s1s0_qsu4cxs1s0_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp1x4_qsi4cxp4vlx4_1x4vl_sme2_sdot();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1x4_qsi8cxp32x4_1x32_sve_dot.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1x4_qsi8cxp32x4_1x32_sve_dot() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1x4_qsi8cxp32x4_1x32_sve_dot";

    op.is_cpu_supported = cpu_has_sve_vl<256>;
    op.is_shape_suitable = all_true<                                //
        is_shape_suitable_lhs_qai8dxp1x4_qsi8cxp32x4_1x32_sve_dot,  //
        is_shape_suitable_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<32>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1x4_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<32, 4>();
    op.matmul = create_matmul_clamp_f32_qai8dxp1x4_qsi8cxp32x4_1x32_sve_dot();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1x4_qsi8cxp8x4_1x8_sve_dot.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1x4_qsi8cxp8x4_1x8_sve_dot() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1x4_qsi8cxp8x4_1x8_sve_dot";

    op.is_cpu_supported = cpu_has_sve_vl<256>;
    op.is_shape_suitable = all_true<                              //
        is_shape_suitable_lhs_qai8dxp1x4_qsi8cxp8x4_1x8_sve_dot,  //
        is_shape_suitable_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<8>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1x4_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<8, 4>();
    op.matmul = create_matmul_clamp_f32_qai8dxp1x4_qsi8cxp8x4_1x8_sve_dot();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot";

    op.is_cpu_supported = cpu_has_sve_vl<256>;
    op.is_shape_suitable = all_true<                              //
        is_shape_suitable_lhs_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot,  //
        is_shape_suitable_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<8>>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1x8_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<8, 8>();
    op.matmul = create_matmul_clamp_f32_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa - KxN RHS pack.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa_rhs_kxn() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa_rhs_kxn";

    op.is_cpu_supported = cpu_has_sme;
    op.is_shape_suitable = all_true<                                          //
        is_shape_suitable_lhs_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa,  //
        is_shape_suitable_rhs_kxn_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.k_alignment = 32;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4c32sbf16();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32();
    op.pack_rhs = create_matmul_rhs_pack_kxn_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme();
    op.matmul = create_matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa - NxK RHS pack.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa_rhs_nxk() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa_rhs_nxk";

    op.is_cpu_supported = cpu_has_sme;
    op.is_shape_suitable = all_true<                                          //
        is_shape_suitable_lhs_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa,  //
        is_shape_suitable_rhs_nxk_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme>;

    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.k_alignment = 32;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4c32sbf16();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4c32p16vsx4s4s0_qsu4c32_f32_bf16_sme();
    op.matmul = create_matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot.
MatMulOperator create_operator_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<   //
        is_shape_suitable_lhs_vector,  //
        is_shape_suitable_lhs_qsi8d32p1x4sf16_f32_neon,
        is_shape_suitable_rhs_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme>;
    op.supported_bias_mode_sets = {no_bias};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qsi8d32sf32();
    op.rhs_quant = quantization::qai4c32k256();
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;
    op.dequant_dtype = DataType::FP16;
    op.pack_lhs = create_matmul_matmul_pack_lhs_mxk_qsi8d32p1x4sf16_f32_neon();
    op.pack_rhs = create_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme();
    op.matmul = create_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qsi8d32p1x8sf16_qau4c32p8x8s16s0sf16_1x8_sve_dot.
MatMulOperator create_operator_matmul_clamp_f32_qsi8d32p1x8sf16_qau4c32p8x8s16s0sf16_1x8_sve_dot() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qsi8d32p1x8sf16_qau4c32p8x8s16s0sf16_1x8_sve_dot";

    op.is_cpu_supported = cpu_has_sve_vl<256>;
    op.is_shape_suitable = all_true<   //
        is_shape_suitable_lhs_vector,  //
        is_shape_suitable_lhs_qsi8d32p1x4sf16_f32_neon,
        is_shape_suitable_rhs_qax4c32p8x8s16s0sf16_qax4c32k256sf16s32s0_neon>;
    op.supported_bias_mode_sets = {no_bias};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qsi8d32sf32();
    op.rhs_quant = quantization::qai4c32k256();
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;
    op.dequant_dtype = DataType::FP16;
    op.pack_lhs = create_matmul_matmul_pack_lhs_mxk_qsi8d32p1x4sf16_f32_neon();
    op.pack_rhs = create_matmul_pack_rhs_nxk_qax4c32p8x8s16s0sf16_qax4c32k256sf16s32s0_neon();
    op.matmul = create_matmul_clamp_f32_qsi8d32p1x8sf16_qau4c32p8x8s16s0sf16_1x8_sve_dot();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa - KxN RHS pack.
MatMulOperator create_operator_matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa_rhs_kxn() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa_rhs_kxn";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<            //
        is_shape_suitable_lhs_x8p4vsx4_x8_sme,  //
        is_shape_suitable_rhs_kxn_x8p4vsx4_x8_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_m_per_n_scale_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::U8;
    op.rhs_dtype = DataType::U8;
    op.bias_dtype = DataType::I32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::FP32;
    op.ref_dtype = DataType::I32;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x8p4vsx4_x8_sme<DataType::U8>(MatMulSlot::LHS_DATA);
    op.pack_rhs = create_matmul_pack_rhs_kxn_x8p4vsx4_x8_sme<DataType::U8>();
    op.matmul = create_matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa - NxK RHS pack.
MatMulOperator create_operator_matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa_rhs_nxk() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa_rhs_nxk";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<            //
        is_shape_suitable_lhs_x8p4vsx4_x8_sme,  //
        is_shape_suitable_rhs_nxk_x8p4vsx4_x8_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_m_per_n_scale_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::U8;
    op.rhs_dtype = DataType::U8;
    op.bias_dtype = DataType::I32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::FP32;
    op.ref_dtype = DataType::I32;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x8p4vsx4_x8_sme<DataType::U8>(MatMulSlot::LHS_DATA);
    op.pack_rhs = create_matmul_pack_rhs_nxk_x8p4vsx4_x8_sme<DataType::U8>();
    op.matmul = create_matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot - KxN RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_kxn_qsi4cx() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_kxn_qsi4cx";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_vector, is_shape_suitable_rhs_qsi4cxp8vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi4cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot - KxN RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_kxn_qsu4cx() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_kxn_qsu4cx";
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_vector, is_shape_suitable_rhs_qsi4cxp8vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi4cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsi4cxp8vsx4sf32bi32_qsu4cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot - NxK RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_nxk_qsi4cx() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_nxk_qsi4cx";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_vector, is_shape_suitable_rhs_qsi4cxp8vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi4cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot - NxK RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_nxk_qsu4cx() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_nxk_qsu4cx";
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_vector, is_shape_suitable_rhs_qsi4cxp8vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi4cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsu4cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot - KxN RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot_rhs_kxn() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot_rhs_kxn";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_vector, is_shape_suitable_rhs_qsu2cxp16vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi2cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsu2cxp16vsx4sf32bi32_qsu2cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot - NxK RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot_rhs_nxk() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot_rhs_nxk";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_vector, is_shape_suitable_rhs_qsu2cxp16vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi2cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_nxk_qsu2cxp16vsx4sf32bi32_qsu2cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_1x16_neon_dotprod.
MatMulOperator create_operator_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_1x16_neon_dotprod() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_1x16_neon_dotprod";

    // The fixed 16-column Advanced SIMD panels match this SME packer only at vscale 4.
    // The GEMV kernel does not require SME, but the corresponding packing kernel does.
    op.is_cpu_supported = []() { return cpu_has_dotprod() && cpu_has_sme() && get_sme_vector_scale() == 4; };
    op.is_shape_suitable = all_true<   //
        is_shape_suitable_lhs_vector,  //
        is_shape_suitable_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;

    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_1x16_neon_dotprod();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_4x16_neon_dotprod.
MatMulOperator create_operator_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_4x16_neon_dotprod() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_4x16_neon_dotprod";

    // The fixed 16-column Advanced SIMD panels match this SME packer only at vscale 4 (512-bit).
    // The GEMM kernel does not require SME, but the corresponding packing kernel does.
    op.is_cpu_supported = []() { return cpu_has_dotprod() && cpu_has_sme() && get_sme_vector_scale() == 4; };
    op.is_shape_suitable = is_shape_suitable_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;

    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_4x16_neon_dotprod();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4bi32sf32_8vsx8vs_sme2_mopa.
MatMulOperator create_operator_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4bi32sf32_8vsx8vs_sme2_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4bi32sf32_8vsx8vs_sme2_mopa";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<            //
        is_shape_suitable_lhs_x8p4vsx4_x8_sme,  //
        is_shape_suitable_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x8p4vsx4_x8_sme<DataType::I8>(MatMulSlot::LHS_QDATA);
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4bi32sf32_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4sf32bi32_8vsx8vs_sme2p1_mop4_mopa.
MatMulOperator create_operator_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4sf32bi32_8vsx8vs_sme2p1_mop4_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4sf32bi32_8vsx8vs_sme2p1_mop4_mopa";

    op.is_cpu_supported = cpu_has_sme_mop4;
    op.is_shape_suitable = all_true<            //
        is_shape_suitable_lhs_x8p4vsx4_x8_sme,  //
        is_shape_suitable_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x8p4vsx4_x8_sme<DataType::I8>(MatMulSlot::LHS_QDATA);
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsi8cxp4vsx4bi32sf32_qsi8_i32_f32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4sf32bi32_8vsx8vs_sme2p1_mop4_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa - KxN RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_kxn_qsi4cx() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_kxn_qsi4cx";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_x8p4vsx4_x8_sme, is_shape_suitable_rhs_qsi4cxp8vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi4cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = create_matmul_lhs_pack_x8p8vsx4_x8_sme<DataType::I8>(MatMulSlot::LHS_QDATA);
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa - KxN RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_kxn_qsu4cx() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_kxn_qsu4cx";
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_x8p4vsx4_x8_sme, is_shape_suitable_rhs_qsi4cxp8vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi4cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = create_matmul_lhs_pack_x8p8vsx4_x8_sme<DataType::I8>(MatMulSlot::LHS_QDATA);
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsi4cxp8vsx4sf32bi32_qsu4cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa - NxK RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_nxk_qsi4cx() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_nxk_qsi4cx";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_x8p4vsx4_x8_sme, is_shape_suitable_rhs_qsi4cxp8vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi4cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = create_matmul_lhs_pack_x8p8vsx4_x8_sme<DataType::I8>(MatMulSlot::LHS_QDATA);
    op.pack_rhs = create_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa - NxK RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_nxk_qsu4cx() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_nxk_qsu4cx";
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_x8p4vsx4_x8_sme, is_shape_suitable_rhs_qsi4cxp8vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi4cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = create_matmul_lhs_pack_x8p8vsx4_x8_sme<DataType::I8>(MatMulSlot::LHS_QDATA);
    op.pack_rhs = create_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsu4cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa - KxN RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa_rhs_kxn() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa_rhs_kxn";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_x8p4vsx4_x8_sme, is_shape_suitable_rhs_qsu2cxp16vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi2cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = create_matmul_lhs_pack_x8p8vsx4_x8_sme<DataType::I8>(MatMulSlot::LHS_QDATA);
    op.pack_rhs = create_matmul_pack_rhs_kxn_qsu2cxp16vsx4sf32bi32_qsu2cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa - NxK RHS pack.
MatMulOperator create_operator_matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa_rhs_nxk() {
    MatMulOperator op{};
    op.name = "matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa_rhs_nxk";
    op.lut_mode = MatMulLutMode::DEFAULT_LUT;
    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<is_shape_suitable_lhs_x8p4vsx4_x8_sme, is_shape_suitable_rhs_qsu2cxp16vsx4sf32bi32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = quantization::qai8();
    op.rhs_quant = quantization::qsi2cx();
    op.bias_quant = quantization::qsi32c1sf32();
    op.dst_quant = quantization::qai8();
    op.bias_quant_info_source = MatMulBiasQuantInfoSource::STATIC_FROM_INPUT_AND_OUTPUT_QUANT;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I8;
    op.pack_lhs = create_matmul_lhs_pack_x8p8vsx4_x8_sme<DataType::I8>(MatMulSlot::LHS_QDATA);
    op.pack_rhs = create_matmul_pack_rhs_nxk_qsu2cxp16vsx4sf32bi32_qsu2cx_f32_i32_sme();
    op.matmul = create_matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_f32_f32p4vsx1b_1x32vs_sme2_mla - transposed RHS.
MatMulOperator create_operator_matmul_clamp_t_f32_f32_f32p4vsx1b_1x32vs_sme2_mla() {
    MatMulOperator op{};
    op.name = "matmul_clamp_t_f32_f32_f32p4vsx1b_1x32vs_sme2_mla";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<              //
        is_shape_suitable_lhs_vector,             //
        is_shape_suitable_lhs_x32p4vsx1_x32_sme,  //
        is_shape_suitable_rhs_kxn_x32p4vsx1bx32_x32_x32_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = std::nullopt;
    op.pack_rhs = create_matmul_pack_rhs_nxk_x32p4vsx1bx32_x32_x32_sme<DataType::FP32>();
    op.matmul = create_matmul_clamp_f32_f32_f32p4vsx1bf32_1x32vs_sme2_mla();
    return op;
}

/// Creates an operator for kai_matmul_clamp_t_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa - transposed.
MatMulOperator create_operator_matmul_clamp_t_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_t_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<              //
        is_shape_suitable_lhs_x32p4vsx1_x32_sme,  //
        is_shape_suitable_rhs_nxk_x32p4vsx1bx32_x32_x32_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x32p4vsx1_x32_sme<DataType::FP32>();
    op.pack_rhs = create_matmul_pack_rhs_nxk_x32p4vsx1bx32_x32_x32_sme<DataType::FP32>();
    op.matmul = create_matmul_clamp_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa();
    return op;
}

/// Creates the FP32 SME2.1 MOP4 operator with the existing packing configuration.
MatMulOperator create_operator_matmul_clamp_t_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2p1_mop4_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_t_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2p1_mop4_mopa";

    op.is_cpu_supported = cpu_check<cpu_has_sme2p1, cpu_has_sme_mop4>;
    op.is_shape_suitable = all_true<              //
        is_shape_suitable_lhs_x32p4vsx1_x32_sme,  //
        is_shape_suitable_rhs_nxk_x32p4vsx1bx32_x32_x32_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x32p4vsx1_x32_sme<DataType::FP32>();
    op.pack_rhs = create_matmul_pack_rhs_nxk_x32p4vsx1bx32_x32_x32_sme<DataType::FP32>();
    op.matmul = create_matmul_clamp_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2p1_mop4_mopa();
    return op;
}

/// Creates an operator for kai_matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa.
MatMulOperator create_operator_matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa() {
    MatMulOperator op{};
    op.name = "matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<            //
        is_shape_suitable_lhs_x8p4vsx4_x8_sme,  //
        is_shape_suitable_rhs_kxn_x8p4vsx4_x8_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_m_per_n};
    op.clamp_mode = MatMulClampMode::UNSUPPORTED;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::U8;
    op.rhs_dtype = DataType::U8;
    op.bias_dtype = DataType::I32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I32;
    op.ref_dtype = DataType::I32;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x8p4vsx4_x8_sme<DataType::U8>(MatMulSlot::LHS_DATA);
    op.pack_rhs = create_matmul_pack_rhs_kxn_x8p4vsx4_x8_sme<DataType::U8>();
    op.matmul = create_matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa - NxK RHS pack.
MatMulOperator create_operator_matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa_rhs_nxk() {
    MatMulOperator op{};
    op.name = "matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa_rhs_nxk";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<            //
        is_shape_suitable_lhs_x8p4vsx4_x8_sme,  //
        is_shape_suitable_rhs_nxk_x8p4vsx4_x8_sme>;
    op.supported_bias_mode_sets = {acc_bias_per_m_per_n};
    op.clamp_mode = MatMulClampMode::UNSUPPORTED;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::U8;
    op.rhs_dtype = DataType::U8;
    op.bias_dtype = DataType::I32;
    op.acc_dtype = DataType::I32;
    op.dst_dtype = DataType::I32;
    op.ref_dtype = DataType::I32;

    op.pack_lhs = create_matmul_pack_lhs_mxk_x8p4vsx4_x8_sme<DataType::U8>(MatMulSlot::LHS_DATA);
    op.pack_rhs = create_matmul_pack_rhs_nxk_x8p4vsx4_x8_sme<DataType::U8>();
    op.matmul = create_matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod()
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod";

    op.is_cpu_supported = cpu_has_dotprod;
    op.is_shape_suitable = all_true<                   //
        is_shape_suitable_lhs_qai8dxp1x8sf32_x8_neon,  //
        is_shape_suitable_rhs_nxk_qsi8cxp4x8_qsi8cx_neon>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;
    op.k_alignment = 1;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_pack_qai8dxp1x8sf32_x8_neon();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<4, 8>();
    op.matmul = create_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod();
    return op;
}

/// Creates an operator for matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm";

    op.is_cpu_supported = cpu_has_i8mm;
    op.is_shape_suitable = all_true<                   //
        is_shape_suitable_lhs_qai8dxp4x8sf32_x8_neon,  //
        is_shape_suitable_rhs_nxk_qsi8cxp4x8_qsi8cx_neon>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;
    op.k_alignment = 1;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_pack_qai8dxp4x8sf32_x8_neon();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp_qsi8cx_neon<4, 8>();
    op.matmul = create_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm();
    return op;
}

/// creates an operator for matmul_clamp_f32_qai8dxp4x8sf32_qsi8cxp4vsx8sf32bf32_16x4vs_sve_i8mm
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp4x8sf32_qsi8cxp4vsx8sf32bf32_16x4vs_sve_i8mm() {
    MatMulOperator op{};

    op.name = "matmul_clamp_f32_qai8dxp4x8sf32_qsi8cxp4vsx8sf32bf32_16x4vs_sve_i8mm";

    op.is_cpu_supported = cpu_has_svei8mm;
    op.is_shape_suitable = all_true<
        is_shape_suitable_lhs_qai8dxp4x8sf32_qsi8cxp4vsx8sf32bf32_16x4vs_sve_i8mm,
        is_shape_suitable_rhs_nxk_qsi8cxp_qsi8cx_neon>;

    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp4x8_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp_qsi8cx_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp4x8sf32_qsi8cxp4vsx8sf32bf32_16x4vs_sve_i8mm();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla - non-transposed RHS.
MatMulOperator create_operator_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla_rhs_kxn() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla_rhs_kxn";
    op.is_cpu_supported = cpu_has_bf16;
    op.is_shape_suitable = all_true<             //
        is_shape_suitable_lhs_x16p8x4_x16_neon,  //
        is_shape_suitable_rhs_kxn_x16p12x4bx32_x16_x32_neon>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::BF16;
    op.rhs_dtype = DataType::BF16;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;
    op.pack_lhs = create_matmul_pack_lhs_mxk_x16p8x4_x16_neon<DataType::BF16>();
    op.pack_rhs = create_matmul_pack_rhs_kxn_bf16p12x4bf32_bf16_f32_neon();
    op.matmul = create_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla - transposed RHS.
MatMulOperator create_operator_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla_rhs_nxk() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla_rhs_nxk";
    op.is_cpu_supported = cpu_has_bf16;
    op.is_shape_suitable = all_true<             //
        is_shape_suitable_lhs_x16p8x4_x16_neon,  //
        is_shape_suitable_rhs_nxk_x16p12x4bx32_x16_x32_neon>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::REQUIRED;
    op.lhs_quant = std::nullopt;
    op.rhs_quant = std::nullopt;
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::BF16;
    op.rhs_dtype = DataType::BF16;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;
    op.pack_lhs = create_matmul_pack_lhs_mxk_x16p8x4_x16_neon<DataType::BF16>();
    op.pack_rhs = create_matmul_pack_rhs_nxk_bf16p12x4bf32_bf16_f32_neon();
    op.matmul = create_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4c32p8x8s16s0sbf16bf32_8vsx8_sve_i8mm.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4c32p8x8s16s0sbf16bf32_8vsx8_sve_i8mm() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4c32p8x8s16s0sbf16bf32_8vsx8_sve_i8mm";

    op.is_cpu_supported = cpu_check<cpu_has_sve_vl<256>, cpu_has_svei8mm>;
    op.is_shape_suitable = all_true<  //
        is_shape_suitable_lhs_qai8dxp2vsx8sf32_qsi4c32p8x8s16s0sbf16bf32_8vsx8_sve_i8mm,
        is_shape_suitable_rhs_qai8dxp2vsx8sf32_qsi4c32p8x8s16s0sbf16bf32_8vsx8_sve_i8mm>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4c32sbf16();
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp2vsx8sf32_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4c32p8x8_qsu4c32s1s0();
    op.matmul = create_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4c32p8x8s16s0sbf16bf32_8vsx8_sve_i8mm();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm";

    op.is_cpu_supported = cpu_check<cpu_has_sve_vl<256>, cpu_has_svei8mm>;
    op.is_shape_suitable = all_true<                 //
        is_shape_suitable_lhs_qai8dxp2vsx8sf32_f32,  //
        is_shape_suitable_rhs_nxk_qsi4cxp8x8s16s0sf32bf32_qsu4cx>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4cx();
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp2vsx8sf32_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4cxp8x8s16s0sf32bf32_qsu4cx();
    op.matmul = create_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm();
    return op;
}

/// Creates an operator for kai_matmul_clamp_bf16_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm.
MatMulOperator create_operator_matmul_clamp_bf16_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm() {
    MatMulOperator op{};
    op.name = "matmul_clamp_bf16_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm";

    op.is_cpu_supported = cpu_check<cpu_has_sve_vl<256>, cpu_has_svei8mm, cpu_has_svebf16>;
    op.is_shape_suitable = all_true<                 //
        is_shape_suitable_lhs_qai8dxp2vsx8sf32_f32,  //
        is_shape_suitable_rhs_nxk_qsi4cxp8x8s16s0sf32bf32_qsu4cx>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsu4cx();
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::BF16;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp2vsx8sf32_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi4cxp8x8s16s0sf32bf32_qsu4cx();
    op.matmul = create_matmul_clamp_bf16_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm();
    return op;
}

/// Creates an operator for kai_matmul_clamp_bf16_qai8dxp4vsx4_qsi8cxp16vsx4_4vsx16vs_sme2_mopa.
MatMulOperator create_operator_matmul_clamp_bf16_qai8dxp4vsx4_qsi8cxp16vsx4_4vsx16vs_sme2_mopa() {
    MatMulOperator op{};
    op.name = "matmul_clamp_bf16_qai8dxp4vsx4_qsi8cxp16vsx4_4vsx16vs_sme2_mopa";

    op.is_cpu_supported = cpu_has_sme2;
    op.is_shape_suitable = all_true<             //
        is_shape_suitable_lhs_qai8dxp4vsx4_f32,  //
        is_shape_suitable_rhs_nxk_qsi8cxp16vsx4_qsi8cx_neon>;
    op.supported_bias_mode_sets = {no_bias, acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi8cx();
    op.bias_quant = std::nullopt;
    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::BF16;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1vlx4_f32();
    op.pack_rhs = create_matmul_rhs_pack_nxk_qsi8cxp16vsx4_qsi8cx_neon();
    op.matmul = create_matmul_clamp_bf16_qai8dxp4vsx4_qsi8cxp16vsx4_4vsx16vs_sme2_mopa();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_qai8dxp1x8_qsu2cxp4x8sf32bf32_i8p_1x4_neon_i8mm.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp1x8_qsu2cxp4x8sf32bf32_i8p_1x4_neon_i8mm() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp1x8_qsu2cxp4x8sf32bf32_i8p_1x4_neon_i8mm";

    op.is_cpu_supported = cpu_has_i8mm;
    op.is_shape_suitable = all_true<   //
        is_shape_suitable_lhs_vector,  //
        is_shape_suitable_rhs_qsu2cxp4x8sf32bf32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi2cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.lut_dtype = DataType::I8;
    op.lut_size = size_t{1} << data_type_size_in_bits(DataType::U2);
    op.lut_mode = MatMulLutMode::OPTIONAL_LUT_ARG;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp1x8_f32();
    op.pack_rhs = create_matmul_pack_rhs_nxk_qsu2cxp4x8sf32bf32_qsu2cx_f32_f32_i8p_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp1x8_qsu2cxp4x8sf32bf32_i8p_1x4_neon_i8mm();
    return op;
}

/// Creates an operator for kai_matmul_clamp_f32_qai8dxp4x8_qsu2cxp4x8sf32bf32_i8p_4x4_neon_i8mm.
MatMulOperator create_operator_matmul_clamp_f32_qai8dxp4x8_qsu2cxp4x8sf32bf32_i8p_4x4_neon_i8mm() {
    MatMulOperator op{};
    op.name = "matmul_clamp_f32_qai8dxp4x8_qsu2cxp4x8sf32bf32_i8p_4x4_neon_i8mm";

    op.is_cpu_supported = cpu_has_i8mm;
    op.is_shape_suitable = all_true<   //
        is_shape_suitable_lhs_direct,  //
        is_shape_suitable_rhs_qsu2cxp4x8sf32bf32>;
    op.supported_bias_mode_sets = {acc_bias_per_n};
    op.clamp_mode = MatMulClampMode::OPTIONAL;

    op.lhs_quant = quantization::qai8dx();
    op.rhs_quant = quantization::qsi2cx();
    op.bias_quant = std::nullopt;

    op.lhs_dtype = DataType::FP32;
    op.rhs_dtype = DataType::FP32;
    op.bias_dtype = DataType::FP32;
    op.acc_dtype = DataType::FP32;
    op.dst_dtype = DataType::FP32;

    op.lut_dtype = DataType::I8;
    op.lut_size = size_t{1} << data_type_size_in_bits(DataType::U2);
    op.lut_mode = MatMulLutMode::OPTIONAL_LUT_ARG;

    op.pack_lhs = create_matmul_lhs_quant_pack_qai8dxp4x8_f32();
    op.pack_rhs = create_matmul_pack_rhs_nxk_qsu2cxp4x8sf32bf32_qsu2cx_f32_f32_i8p_neon();
    op.matmul = create_matmul_clamp_f32_qai8dxp4x8_qsu2cxp4x8sf32bf32_i8p_4x4_neon_i8mm();
    return op;
}

}  // namespace

Span<const MatMulOperator> get_available_matmul_operators() {
    const static std::array operators{
        // kai-keep-sorted-begin
        create_operator_matmul_clamp_bf16_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm(),
        create_operator_matmul_clamp_bf16_qai8dxp4vsx4_qsi8cxp16vsx4_4vsx16vs_sme2_mopa(),
        create_operator_matmul_clamp_f16_f16_f16p16vsx2bf16_6x16vs_sve2p1_dot(),
        create_operator_matmul_clamp_f16_f16_f16p4vsx2bf16_1x32vs_sme2_dot(),
        create_operator_matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa(),
        create_operator_matmul_clamp_f16_f16p4vsx2_f16p4vsx2bf16_8vsx8vs_sme2_mopa_lhs_x16p4vsx2_x16_sme2(),
        create_operator_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa_rhs_kxn(),
        create_operator_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa_rhs_nxk(),
        create_operator_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla_rhs_kxn(),
        create_operator_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla_rhs_nxk(),
        create_operator_matmul_clamp_f32_f16p4vsx2_qai4c32p16vsx4s1s0sf16_4vsx16vs_sme2_mopa(),
        create_operator_matmul_clamp_f32_f16p4vsx2_qsi4c32p16vsx4s4s0sf16_4vsx16vs_sme_mopa(),
        create_operator_matmul_clamp_f32_f32_f32p4vsx1b_1x32vs_sme2_mla(),
        create_operator_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa(),
        create_operator_matmul_clamp_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa(),
        create_operator_matmul_clamp_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2p1_mop4_mopa(),
        create_operator_matmul_clamp_f32_qai8dxp1vlx4_qsi4cxp4vlx4_1vlx4vl_sme_mopa_lhs_sme(),
        create_operator_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa_lhs_sme(),
        create_operator_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa_lhs_sme2(),
        create_operator_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme_mopa_lhs_sme(),
        create_operator_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa(),
        create_operator_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa_lhs_sme(),
        create_operator_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa_lhs_sme2(),
        create_operator_matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot_rhs_kxn(),
        create_operator_matmul_clamp_f32_qai8dxp1x4_qsi4c32p16vsx4_1x16vs_sme_dot_rhs_nxk(),
        create_operator_matmul_clamp_f32_qai8dxp1x4_qsi4cxp4vlx4_1x4vl_sme2_sdot(),
        create_operator_matmul_clamp_f32_qai8dxp1x4_qsi8cxp32x4_1x32_sve_dot(),
        create_operator_matmul_clamp_f32_qai8dxp1x4_qsi8cxp8x4_1x8_sve_dot(),
        create_operator_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod(),
        create_operator_matmul_clamp_f32_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot(),
        create_operator_matmul_clamp_f32_qai8dxp1x8_qsu2cxp4x8sf32bf32_i8p_1x4_neon_i8mm(),
        create_operator_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4c32p8x8s16s0sbf16bf32_8vsx8_sve_i8mm(),
        create_operator_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm(),
        create_operator_matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa_rhs_kxn(),
        create_operator_matmul_clamp_f32_qai8dxp4vsx4_qsi4c32p16vsx4_4vsx16vs_sme_mopa_rhs_nxk(),
        create_operator_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm(),
        create_operator_matmul_clamp_f32_qai8dxp4x8_qsu2cxp4x8sf32bf32_i8p_4x4_neon_i8mm(),
        create_operator_matmul_clamp_f32_qai8dxp4x8sf32_qsi8cxp4vsx8sf32bf32_16x4vs_sve_i8mm(),
        create_operator_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot(),
        create_operator_matmul_clamp_f32_qsi8d32p1x8sf16_qau4c32p8x8s16s0sf16_1x8_sve_dot(),
        create_operator_matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa_rhs_kxn(),
        create_operator_matmul_clamp_f32_u8p4vsx4_u8p4vsx4_i32_i32_f32_f32_8vsx8vs_sme2_mopa_rhs_nxk(),
        create_operator_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_kxn_qsi4cx(),
        create_operator_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_kxn_qsu4cx(),
        create_operator_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_nxk_qsi4cx(),
        create_operator_matmul_clamp_qai8_qai8_qsi4cxp8vsx4sf32bi32_1x64vs_sme2_dot_rhs_nxk_qsu4cx(),
        create_operator_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_1x16_neon_dotprod(),
        create_operator_matmul_clamp_qai8_qai8_qsi8cxp16x4sf32bi32_4x16_neon_dotprod(),
        create_operator_matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot_rhs_kxn(),
        create_operator_matmul_clamp_qai8_qai8_qsu2cxp16vsx4sf32bi32_1x64vs_sme2_dot_rhs_nxk(),
        create_operator_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4bi32sf32_8vsx8vs_sme2_mopa(),
        create_operator_matmul_clamp_qai8_qai8p4vsx4_qsi8cxp4vsx4sf32bi32_8vsx8vs_sme2p1_mop4_mopa(),
        create_operator_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_kxn_qsi4cx(),
        create_operator_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_kxn_qsu4cx(),
        create_operator_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_nxk_qsi4cx(),
        create_operator_matmul_clamp_qai8_qai8p8vsx4_qsi4cxp8vsx4sf32bi32_8vsx8vs_sme2_mopa_rhs_nxk_qsu4cx(),
        create_operator_matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa_rhs_kxn(),
        create_operator_matmul_clamp_qai8_qai8p8vsx4_qsu2cxp16vsx4sf32bi32_8vsx16vs_sme2_mopa_rhs_nxk(),
        create_operator_matmul_clamp_t_f32_f32_f32p4vsx1b_1x32vs_sme2_mla(),
        create_operator_matmul_clamp_t_f32_f32p4vsx1_f32p4vsx1b_8vsx8vs_elastic_sme2_mopa(),
        create_operator_matmul_clamp_t_f32_f32p4vsx1_f32p4vsx1bf32_8vsx8vs_sme2p1_mop4_mopa(),
        create_operator_matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa(),
        create_operator_matmul_i32_u8p4vsx4_u8p4vsx4_i32_i32_8vsx8vs_sme2_mopa_rhs_nxk(),
        // kai-keep-sorted-end
    };
    return operators;
}

}  // namespace kai::test
