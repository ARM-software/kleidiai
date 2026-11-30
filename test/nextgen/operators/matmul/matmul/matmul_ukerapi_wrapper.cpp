//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#include "test/nextgen/operators/matmul/matmul/matmul_ukerapi_wrapper.hpp"

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include "kai/ukernels/matmul/kai_matmul_types.h"
#include "test/common/abi_checker.hpp"
#include "test/common/assert.hpp"
#include "test/common/data_type.hpp"
#include "test/common/span.hpp"
#include "test/nextgen/harness/tensor.hpp"
#include "test/nextgen/operators/matmul/matmul_config.hpp"
#include "test/nextgen/operators/matmul/matmul_main_args.hpp"
#include "test/nextgen/operators/matmul/matmul_slots.hpp"

namespace kai::test {

std::string_view MatMulUkerApiWrapper::name() const {
    return m_name;
}

namespace {
void add_output_stage_input_requirements(
    const MatMulUkerOutputStageConfig& output_config, const MatMulConfig& config, std::vector<MatMulSlot>& inputs) {
    if (output_config.acc_scale.has(MatMulUkerStageParameterLayout::GLOBAL)) {
        inputs.emplace_back(output_config.acc_scale_global_slot);
    }

    if (output_config.acc_scale.has(MatMulUkerStageParameterLayout::PER_M)) {
        inputs.emplace_back(output_config.acc_scale_m_slot);
    }

    if (output_config.acc_scale.has(MatMulUkerStageParameterLayout::PER_N)) {
        inputs.emplace_back(output_config.acc_scale_n_slot);
    }

    if (output_config.scale_bias.has(MatMulUkerStageParameterLayout::GLOBAL)) {
        inputs.emplace_back(output_config.scale_bias_global_slot);
    }

    if (output_config.scale_bias.has(MatMulUkerStageParameterLayout::PER_M)) {
        inputs.emplace_back(output_config.scale_bias_m_slot);
    }

    if (output_config.scale_bias.has(MatMulUkerStageParameterLayout::PER_N) &&
        config.bias_modes.has(MatMulBiasMode::SCALE_BIAS_PER_N)) {
        inputs.emplace_back(output_config.scale_bias_n_slot);
    }
}
}  // namespace

std::vector<MatMulSlot> MatMulUkerApiWrapper::run_inputs(ConstTensorSet tensors) const {
    const MatMulConfig& config = tensors.at(MatMulSlot::CONFIG).value<MatMulConfig>();

    std::vector<MatMulSlot> inputs = {MatMulSlot::CONFIG, m_lhs_input_slot, MatMulSlot::RHS_PACKED};

    if (config.lut_mode == MatMulLutMode::OPTIONAL_LUT_ARG) {
        inputs.emplace_back(MatMulSlot::RHS_LUT_DATA);
    }

    if (config.lut_mode == MatMulLutMode::OPTIONAL_LUT_ARG) {
        inputs.emplace_back(MatMulSlot::RHS_LUT_DATA);
    }

    if (m_clamp_config.support() != ClampConfig::Support::UNSUPPORTED) {
        inputs.emplace_back(MatMulSlot::MATMUL_ARGS);
    }

    if (m_bias_delivery_stage == MatMulUkerApiBiasDeliveryStage::MATMUL &&
        config.bias_modes.has(MatMulBiasMode::ACCUMULATION_PER_M)) {
        inputs.emplace_back(MatMulSlot::ACC_BIAS_M_DATA);
    }

    if (m_bias_delivery_stage == MatMulUkerApiBiasDeliveryStage::MATMUL &&
        config.bias_modes.has(MatMulBiasMode::ACCUMULATION_PER_N)) {
        inputs.emplace_back(MatMulSlot::ACC_BIAS_N_DATA);
    }

    add_output_stage_input_requirements(m_output_stage_config, config, inputs);

    return inputs;
}

std::vector<MatMulSlot> MatMulUkerApiWrapper::ref_inputs(ConstTensorSet tensors) const {
    const MatMulConfig& config = tensors.at(MatMulSlot::CONFIG).value<MatMulConfig>();

    std::vector<MatMulSlot> inputs;
    add_output_stage_input_requirements(m_output_stage_config, config, inputs);

    for (const MatMulSlot input : m_output_stage_config.extra_ref_inputs) {
        inputs.emplace_back(input);
    }

    return inputs;
}

std::vector<size_t> MatMulUkerApiWrapper::steps(MatMulShape shape, [[maybe_unused]] ConstTensorSet tensors) const {
    const kai_matmul_uker_dim_args step = m_ukernel.get_step(&m_uker_config);

    const size_t shape_m = shape.at(MatMulDim::M);
    const size_t shape_n = shape.at(MatMulDim::N);
    const size_t shape_k = shape.at(MatMulDim::K);

    const size_t step_m = step.m != 0 ? step.m : shape_m;
    const size_t step_n = step.n != 0 ? step.n : shape_n;
    const size_t step_k = step.k != 0 ? step.k : shape_k;

    return {step_m, step_n, step_k};
}

void MatMulUkerApiWrapper::populate_constant_info(TensorSet tensors) const {
    // The new kernels don't have packing arguments anymore. The new API doesn't expose MR, NR, KR, SR.
    // However, some kernel pairings still use a legacy-API LHS packing kernel that reads these arguments
    // from the shared PACK_ARGS slot, so populate it here when required.
    if (m_lhs_pack_args.has_value()) {
        Tensor& pack_args_tensor = tensors.at(MatMulSlot::PACK_ARGS);
        pack_args_tensor.set_shape({sizeof(MatMulPackArgs)}).allocate();
        pack_args_tensor.value<MatMulPackArgs>() = m_lhs_pack_args.value();
    }
}

void MatMulUkerApiWrapper::run(
    MatMulShape full_shape, Span<const size_t> tile_coords, MatMulShape tile_shape, TensorSet tensors) const {
    KAI_TEST_ASSERT(tile_coords.size() == full_shape.size());
    KAI_TEST_ASSERT(tile_shape.size() == full_shape.size());

    KAI_TEST_ASSERT_MSG(full_shape.size() == 3, "Only M, N and K dimensions are expected.");

    const size_t full_m = full_shape.at(MatMulDim::M);
    const size_t full_n = full_shape.at(MatMulDim::N);
    const size_t full_k = full_shape.at(MatMulDim::K);

    const size_t start_m = tile_coords.at(as_idx(MatMulDim::M));
    const size_t start_n = tile_coords.at(as_idx(MatMulDim::N));
    const size_t start_k = tile_coords.at(as_idx(MatMulDim::K));

    const size_t size_m = tile_shape.at(MatMulDim::M);
    const size_t size_n = tile_shape.at(MatMulDim::N);
    const size_t size_k = tile_shape.at(MatMulDim::K);

    KAI_TEST_ASSERT_MSG(start_k == 0, "Only full K is supported.");
    KAI_TEST_ASSERT_MSG(size_k == full_k, "Only full K is supported.");

    const Tensor& ref_packed_lhs = tensors.at(m_lhs_input_slot);
    const Tensor& ref_packed_rhs = tensors.at(MatMulSlot::RHS_PACKED);
    const MatMulConfig& config = tensors.at(MatMulSlot::CONFIG).value<MatMulConfig>();
    Tensor& imp_dst_data = tensors.at(MatMulSlot::DST_DATA_IMP);

    const size_t ref_packed_lhs_offset = m_lhs_format->compute_offset({full_m, full_k}, {start_m, start_k});
    const kai_matmul_uker_lhs_dim_args imp_lhs_shape = {full_m, full_k};
    const kai_matmul_uker_lhs_dim_args imp_lhs_index = {start_m, start_k};
    const kai_matmul_uker_lhs_stride_args imp_lhs_stride = m_ukernel.get_lhs_stride(&m_uker_config, &imp_lhs_shape);
    const size_t imp_packed_lhs_offset = m_ukernel.get_lhs_offset(&m_uker_config, &imp_lhs_index, &imp_lhs_stride);
    KAI_TEST_ASSERT_MSG(
        imp_packed_lhs_offset == ref_packed_lhs_offset, "Matmul: Reference and inference LHS offset mismatch.");

    const size_t ref_packed_rhs_offset = m_rhs_format->compute_offset({full_n, full_k}, {start_n, start_k});
    const kai_matmul_uker_rhs_dim_args imp_rhs_shape = {full_n, full_k};
    const kai_matmul_uker_rhs_dim_args imp_rhs_index = {start_n, start_k};
    const kai_matmul_uker_rhs_stride_args imp_rhs_stride = m_ukernel.get_rhs_stride(&m_uker_config, &imp_rhs_shape);
    const size_t imp_packed_rhs_offset = m_ukernel.get_rhs_offset(&m_uker_config, &imp_rhs_index, &imp_rhs_stride);
    KAI_TEST_ASSERT_MSG(
        imp_packed_rhs_offset == ref_packed_rhs_offset, "Matmul: Reference and inference RHS offset mismatch.");

    imp_dst_data.set_shape({full_m, full_n}).set_format(m_dst_format).allocate();
    const kai_matmul_uker_dst_dim_args imp_dst_shape = {full_m, full_n};
    const kai_matmul_uker_dst_stride_args imp_dst_stride = m_ukernel.get_dst_stride(&m_uker_config, &imp_dst_shape);
    const size_t imp_dst_size = m_ukernel.get_dst_size(&m_uker_config, &imp_dst_shape, &imp_dst_stride);
    KAI_TEST_ASSERT_MSG(
        imp_dst_size == imp_dst_data.data().size(), "Matmul: Calculated destination kernel data size mismatch.");

    const size_t ref_dst_offset = m_dst_format->compute_offset({full_m, full_n}, {start_m, start_n});

    const Span<const std::byte> packed_lhs_tile = ref_packed_lhs.data().subspan(ref_packed_lhs_offset);
    const Span<const std::byte> packed_rhs_tile = ref_packed_rhs.data().subspan(ref_packed_rhs_offset);
    const Span<std::byte> dst_tile = imp_dst_data.data().subspan(ref_dst_offset);

    kai_matmul_uker_args args = {};

    args.flags = 0;

    args.shape.m = size_m;
    args.shape.n = size_n;
    args.shape.k = size_k;

    args.operand.lhs.ptr = packed_lhs_tile.data();
    args.operand.lhs.stride = imp_lhs_stride;

    args.operand.rhs.ptr = packed_rhs_tile.data();
    args.operand.rhs.stride = imp_rhs_stride;

    args.operand.dst.ptr = dst_tile.data();
    args.operand.dst.stride = imp_dst_stride;

    if (config.lut_mode == MatMulLutMode::OPTIONAL_LUT_ARG) {
        const Tensor& lut = tensors.at(MatMulSlot::RHS_LUT_DATA);
        KAI_TEST_ASSERT(!lut.data().empty());
        args.operand.lut.ptr = lut.data().data();
    }

    if (config.lut_mode == MatMulLutMode::OPTIONAL_LUT_ARG) {
        const Tensor& lut = tensors.at(MatMulSlot::RHS_LUT_DATA);
        KAI_TEST_ASSERT(!lut.data().empty());
        args.operand.lut.ptr = lut.data().data();
    }

    if (m_clamp_config.support() != ClampConfig::Support::UNSUPPORTED) {
        const std::optional<DataType> clamp_data_type = m_clamp_config.data_type();
        KAI_TEST_ASSERT_MSG(clamp_data_type.has_value(), "Clamping argument data type is required.");

        const Tensor& kernel_args = tensors.at(MatMulSlot::MATMUL_ARGS);

        if (clamp_data_type.value() == DataType::FP32) {
            const auto& clamp_args = kernel_args.value<std::optional<MatMulClampArgsF32>>();
            KAI_TEST_ASSERT_MSG(
                m_clamp_config.support() != ClampConfig::Support::REQUIRED || clamp_args.has_value(),
                "Clamping arguments are required.");

            if (clamp_args.has_value()) {
                args.flags |= KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP;
                args.activation.clamp.min_ptr = &clamp_args.value().clamp_min;
                args.activation.clamp.max_ptr = &clamp_args.value().clamp_max;
            }
        } else if (clamp_data_type.value() == DataType::I32) {
            const auto& clamp_args = kernel_args.value<std::optional<MatMulClampArgsI32>>();
            KAI_TEST_ASSERT_MSG(
                m_clamp_config.support() != ClampConfig::Support::REQUIRED || clamp_args.has_value(),
                "Clamping arguments are required.");

            if (clamp_args.has_value()) {
                args.flags |= KAI_MATMUL_UKER_FLAGS_ARGS_CLAMP;
                args.activation.clamp.min_ptr = &clamp_args.value().clamp_min;
                args.activation.clamp.max_ptr = &clamp_args.value().clamp_max;
            }
        } else {
            KAI_TEST_ERROR("Unsupported clamping argument data type.");
        }
    }

    if (m_bias_delivery_stage == MatMulUkerApiBiasDeliveryStage::MATMUL &&
        config.bias_modes.has(MatMulBiasMode::ACCUMULATION_PER_M)) {
        const Tensor& acc_bias_m = tensors.at(MatMulSlot::ACC_BIAS_M_DATA);
        const size_t start_m_size = data_type_array_size_in_bytes(m_acc_dtype, start_m);

        args.operand.bias.acc_bias_m.ptr = acc_bias_m.data().subspan(start_m_size).data();
    }

    if (m_bias_delivery_stage == MatMulUkerApiBiasDeliveryStage::MATMUL &&
        config.bias_modes.has(MatMulBiasMode::ACCUMULATION_PER_N)) {
        const Tensor& acc_bias_n = tensors.at(MatMulSlot::ACC_BIAS_N_DATA);
        const size_t start_n_size = data_type_array_size_in_bytes(m_acc_dtype, start_n);

        args.operand.bias.acc_bias_n.ptr = acc_bias_n.data().subspan(start_n_size).data();
    }

    if (m_output_stage_config.acc_scale.has(MatMulUkerStageParameterLayout::GLOBAL)) {
        const Tensor& acc_scale_global = tensors.at(m_output_stage_config.acc_scale_global_slot);
        args.operand.scale.acc_scale_global.ptr = acc_scale_global.data().data();
    }

    if (m_output_stage_config.acc_scale.has(MatMulUkerStageParameterLayout::PER_M)) {
        const Tensor& acc_scale_m = tensors.at(m_output_stage_config.acc_scale_m_slot);
        const size_t start_m_size = data_type_array_size_in_bytes(m_dst_format->dtype(), start_m);
        args.operand.scale.acc_scale_m.ptr = acc_scale_m.data().subspan(start_m_size).data();
    }

    if (m_output_stage_config.acc_scale.has(MatMulUkerStageParameterLayout::PER_N)) {
        const Tensor& acc_scale_n = tensors.at(m_output_stage_config.acc_scale_n_slot);
        const size_t start_n_size = data_type_array_size_in_bytes(m_dst_format->dtype(), start_n);
        args.operand.scale.acc_scale_n.ptr = acc_scale_n.data().subspan(start_n_size).data();
    }

    if (m_output_stage_config.scale_bias.has(MatMulUkerStageParameterLayout::GLOBAL)) {
        const Tensor& scale_bias_global = tensors.at(m_output_stage_config.scale_bias_global_slot);
        args.operand.bias.scale_bias_global.ptr = scale_bias_global.data().data();
    }

    if (m_output_stage_config.scale_bias.has(MatMulUkerStageParameterLayout::PER_M)) {
        const Tensor& scale_bias_m = tensors.at(m_output_stage_config.scale_bias_m_slot);
        const size_t start_m_size = data_type_array_size_in_bytes(m_dst_format->dtype(), start_m);
        args.operand.bias.scale_bias_m.ptr = scale_bias_m.data().subspan(start_m_size).data();
    }

    if (m_output_stage_config.scale_bias.has(MatMulUkerStageParameterLayout::PER_N) &&
        config.bias_modes.has(MatMulBiasMode::SCALE_BIAS_PER_N)) {
        const Tensor& scale_bias_n = tensors.at(m_output_stage_config.scale_bias_n_slot);
        const size_t start_n_size = data_type_array_size_in_bytes(m_dst_format->dtype(), start_n);
        args.operand.bias.scale_bias_n.ptr = scale_bias_n.data().subspan(start_n_size).data();
    }

    abi_check([&] { m_ukernel.run(&m_uker_config, &args); });
}

void MatMulUkerApiWrapper::compute_reference(
    [[maybe_unused]] MatMulShape shape, [[maybe_unused]] TensorSet tensors) const {
}

}  // namespace kai::test
