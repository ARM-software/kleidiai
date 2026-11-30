//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kai/ukernels/matmul/kai_matmul_pack_rhs_types.h"
#include "test/common/abi_checker.hpp"
#include "test/common/assert.hpp"
#include "test/common/buffer.hpp"
#include "test/common/span.hpp"
#include "test/nextgen/common/poly.hpp"
#include "test/nextgen/format/format.hpp"
#include "test/nextgen/harness/tensor.hpp"
#include "test/nextgen/operators/matmul/kernel_types.hpp"
#include "test/nextgen/operators/matmul/matmul_bias_mode.hpp"
#include "test/nextgen/operators/matmul/matmul_config.hpp"
#include "test/nextgen/operators/matmul/matmul_dims.hpp"
#include "test/nextgen/operators/matmul/matmul_slots.hpp"

namespace kai::test {

enum class RhsLayout {
    KxN,
    NxK,
};

struct MatMulPackRhsOperandSlots {
    std::optional<MatMulSlot> bias_n;
    std::optional<MatMulSlot> k_sum_scale_global;
    std::optional<MatMulSlot> lut;
    std::optional<MatMulSlot> scale_n;
    std::optional<MatMulSlot> scale_nk;
    std::optional<MatMulSlot> scale_global;
};

class MatMulPackRhsUkerApiCommon : public MatMulPackKernel {
public:
    MatMulPackRhsUkerApiCommon(
        std::string_view name, MatMulSlot run_rhs_slot, RhsLayout layout, kai_matmul_pack_rhs_uker_api api,
        const Poly<Format>& src_data_format, const Poly<Format>&, const Poly<Format>& dst_format,
        MatMulUkerApiBiasDeliveryStage, MatMulPackRhsOperandSlots operand_slots = {},
        std::vector<MatMulSlot> reference_component_slots = {MatMulSlot::RHS_T_DATA},
        kai_matmul_pack_rhs_uker_format_config format = {}) :
        m_name(name),
        m_run_rhs_slot(run_rhs_slot),
        m_layout(layout),
        m_uker_config{format},
        m_api(api),
        m_src_data_format(src_data_format),
        m_dst_format(dst_format),
        m_operand_slots(operand_slots),
        m_reference_component_slots(std::move(reference_component_slots)) {
    }

    [[nodiscard]] std::string_view name() const override {
        return m_name;
    }

    [[nodiscard]] std::vector<MatMulSlot> run_inputs(ConstTensorSet tensors) const override {
        const MatMulConfig& config = tensors.at(MatMulSlot::CONFIG).value<MatMulConfig>();
        std::vector<MatMulSlot> inputs = {m_run_rhs_slot};

        if (m_operand_slots.bias_n.has_value() && config.bias_modes.has(MatMulBiasMode::ACCUMULATION_PER_N)) {
            inputs.emplace_back(m_operand_slots.bias_n.value());
        }
        if (m_operand_slots.k_sum_scale_global.has_value()) {
            inputs.emplace_back(m_operand_slots.k_sum_scale_global.value());
        }
        if (m_operand_slots.lut.has_value() && config.lut_mode == MatMulLutMode::OPTIONAL_LUT_ARG) {
            inputs.emplace_back(m_operand_slots.lut.value());
        }
        if (m_operand_slots.scale_n.has_value()) {
            inputs.emplace_back(m_operand_slots.scale_n.value());
        }
        if (m_operand_slots.scale_nk.has_value()) {
            inputs.emplace_back(m_operand_slots.scale_nk.value());
        }
        if (m_operand_slots.scale_global.has_value()) {
            inputs.emplace_back(m_operand_slots.scale_global.value());
        }

        return inputs;
    }

    [[nodiscard]] std::vector<MatMulSlot> ref_inputs([[maybe_unused]] ConstTensorSet tensors) const override {
        return m_reference_component_slots;
    }

    [[nodiscard]] std::vector<size_t> steps(MatShape shape, [[maybe_unused]] ConstTensorSet tensors) const override {
        KAI_TEST_ASSERT_MSG(shape.size() == 2, "Only N and K dimensions are expected.");

        const kai_matmul_pack_rhs_uker_dim_args step = m_api.get_step(&m_uker_config);
        const size_t shape_n = shape.at(MatDim::R);
        const size_t shape_k = shape.at(MatDim::C);

        const size_t n_step = step.n != 0 ? step.n : shape_n;
        const size_t k_step = step.k != 0 ? step.k : shape_k;

        return {n_step, k_step};
    }

    void populate_constant_info(TensorSet tensors) const override {
        tensors.at(m_run_rhs_slot).set_format(m_src_data_format);
        tensors.at(MatMulSlot::RHS_PACKED_IMP).set_format(m_dst_format);
    }

    void run(
        MatShape full_shape, Span<const size_t> tile_coords, MatShape tile_shape, TensorSet tensors) const override {
        KAI_TEST_ASSERT_MSG(full_shape.size() == 2, "Only N and K dimensions are expected.");
        KAI_TEST_ASSERT_MSG(tile_coords.size() == 2, "Only N and K dimensions are expected.");
        KAI_TEST_ASSERT_MSG(tile_shape.size() == 2, "Only N and K dimensions are expected.");

        const size_t full_n = full_shape.at(MatDim::R);
        const size_t full_k = full_shape.at(MatDim::C);

        const size_t start_n = tile_coords.at(as_idx(MatDim::R));
        const size_t start_k = tile_coords.at(as_idx(MatDim::C));

        const size_t size_n = tile_shape.at(MatDim::R);
        const size_t size_k = tile_shape.at(MatDim::C);

        KAI_TEST_ASSERT(start_k == 0);
        KAI_TEST_ASSERT(size_k == full_k);

        const Tensor& rhs_data = tensors.at(m_run_rhs_slot);
        Tensor& packed_rhs = tensors.at(MatMulSlot::RHS_PACKED_IMP);

        packed_rhs.set_shape({full_n, full_k}).allocate();

        const size_t rhs_offset = compute_rhs_offset(full_n, full_k, start_n, start_k);

        const kai_matmul_pack_rhs_uker_rhs_dim_args imp_rhs_shape = {full_n, full_k};
        const kai_matmul_pack_rhs_uker_rhs_dim_args imp_rhs_index = {start_n, start_k};
        const kai_matmul_pack_rhs_uker_rhs_stride_args imp_rhs_stride =
            m_api.get_rhs_stride(&m_uker_config, &imp_rhs_shape);
        const size_t imp_rhs_offset = m_api.get_rhs_offset(&m_uker_config, &imp_rhs_index, &imp_rhs_stride);
        KAI_TEST_ASSERT_MSG(imp_rhs_offset == rhs_offset, "RHS packing: Reference and inference RHS offset mismatch.");

        const size_t packed_rhs_offset = m_dst_format->compute_offset(full_shape, tile_coords);
        const kai_matmul_pack_rhs_uker_rhs_packed_dim_args imp_packed_rhs_shape = {full_n, full_k};
        const kai_matmul_pack_rhs_uker_rhs_packed_dim_args imp_packed_rhs_index = {start_n, start_k};
        const kai_matmul_pack_rhs_uker_rhs_packed_stride_args imp_packed_rhs_stride =
            m_api.get_rhs_packed_stride(&m_uker_config, &imp_packed_rhs_shape);
        const size_t imp_packed_rhs_offset =
            m_api.get_rhs_packed_offset(&m_uker_config, &imp_packed_rhs_index, &imp_packed_rhs_stride);
        KAI_TEST_ASSERT_MSG(
            imp_packed_rhs_offset == packed_rhs_offset,
            "RHS packing: Reference and inference RHS packed offset mismatch.");

        const size_t packed_rhs_size = packed_rhs.data().size();
        const size_t imp_packed_rhs_size =
            m_api.get_rhs_packed_size(&m_uker_config, &imp_packed_rhs_shape, &imp_packed_rhs_stride);
        KAI_TEST_ASSERT_MSG(
            imp_packed_rhs_size == packed_rhs_size, "RHS packing: Calculated RHS kernel data size mismatch.");

        const Span<const std::byte> rhs_tile = rhs_data.data().subspan(rhs_offset);
        const Span<std::byte> packed_rhs_tile = packed_rhs.data().subspan(packed_rhs_offset);

        kai_matmul_pack_rhs_uker_args args = {};

        args.flags = 0;

        args.shape.n = size_n;
        args.shape.k = size_k;

        args.operand.rhs.ptr = rhs_tile.data();
        args.operand.rhs.stride = imp_rhs_stride;

        args.operand.rhs_packed.ptr = packed_rhs_tile.data();
        args.operand.rhs_packed.stride = imp_packed_rhs_stride;

        const MatMulConfig& config = tensors.at(MatMulSlot::CONFIG).value<MatMulConfig>();
        if (m_operand_slots.bias_n.has_value() && config.bias_modes.has(MatMulBiasMode::ACCUMULATION_PER_N)) {
            const Tensor& bias_n = tensors.at(m_operand_slots.bias_n.value());
            const size_t bias_offset = bias_n.format()->compute_offset({full_n}, {start_n});
            args.operand.bias_n.ptr = bias_n.data().subspan(bias_offset).data();
        }
        if (m_operand_slots.k_sum_scale_global.has_value()) {
            args.operand.k_sum_scale_global.ptr = tensors.at(m_operand_slots.k_sum_scale_global.value()).data().data();
        }
        if (m_operand_slots.lut.has_value() && config.lut_mode == MatMulLutMode::OPTIONAL_LUT_ARG) {
            const Tensor& lut = tensors.at(m_operand_slots.lut.value());
            KAI_TEST_ASSERT(!lut.data().empty());
            args.operand.lut.ptr = lut.data().data();
        }
        if (m_operand_slots.scale_n.has_value()) {
            const Tensor& scale_n = tensors.at(m_operand_slots.scale_n.value());
            // scale_n is 2D (N rows x num_qblocks_per_row columns), unlike bias_n above, so the offset must be
            // computed against its real shape/coords rather than a fabricated 1D {full_n}/{start_n} pair, which
            // would silently drop the per-row block-count stride.
            const size_t scale_offset = scale_n.format()->compute_offset(scale_n.shape(), {start_n, 0});
            args.operand.scale_n.ptr = scale_n.data().subspan(scale_offset).data();
        }
        if (m_operand_slots.scale_nk.has_value()) {
            // scale_nk is a genuine 2D (N, K-block) buffer, so its offset/stride are computed through the
            // kernel's own get_scale_nk_stride/get_scale_nk_offset, the same way rhs/rhs_packed strides are
            // computed above, rather than being inferred from the tensor's shape.
            const kai_matmul_pack_rhs_uker_scale_nk_dim_args imp_scale_nk_shape = {full_n, full_k};
            const kai_matmul_pack_rhs_uker_scale_nk_dim_args imp_scale_nk_index = {start_n, start_k};
            const kai_matmul_pack_rhs_uker_scale_nk_stride_args imp_scale_nk_stride =
                m_api.get_scale_nk_stride(&m_uker_config, &imp_scale_nk_shape);
            const size_t scale_nk_offset =
                m_api.get_scale_nk_offset(&m_uker_config, &imp_scale_nk_index, &imp_scale_nk_stride);

            const Tensor& scale_nk = tensors.at(m_operand_slots.scale_nk.value());
            args.operand.scale_nk.ptr = scale_nk.data().subspan(scale_nk_offset).data();
            args.operand.scale_nk.stride = imp_scale_nk_stride;
        }
        if (m_operand_slots.scale_global.has_value()) {
            args.operand.scale_global.ptr = tensors.at(m_operand_slots.scale_global.value()).data().data();
        }

        abi_check([&] { m_api.run(&m_uker_config, &args); });
    }

    void compute_reference(MatShape shape, TensorSet tensors) const override {
        KAI_TEST_ASSERT_MSG(shape.size() == 2, "Only N and K dimensions are expected.");

        const MatMulConfig& config = tensors.at(MatMulSlot::CONFIG).value<MatMulConfig>();

        std::vector<Buffer> zeros;
        std::vector<Span<const std::byte>> components;
        components.reserve(m_reference_component_slots.size());
        for (const MatMulSlot slot : m_reference_component_slots) {
            bool is_zero = false;

            is_zero |= (slot == m_operand_slots.bias_n && !config.bias_modes.has(MatMulBiasMode::ACCUMULATION_PER_N));

            if (is_zero) {
                const size_t size = tensors.at(slot).data().size();
                const Buffer& zero = zeros.emplace_back(size);
                components.emplace_back(zero.view());
            } else {
                components.emplace_back(tensors.at(slot).data());
            }
        }

        Tensor& ref_packed_rhs = tensors.at(MatMulSlot::RHS_PACKED);
        ref_packed_rhs.set_shape(shape).set_format(m_dst_format).set_data(m_dst_format->pack(shape, components));
    }

private:
    size_t compute_rhs_offset(size_t n, size_t k, size_t start_n, size_t start_k) const {
        if (m_layout == RhsLayout::KxN) {
            return m_src_data_format->compute_offset({k, n}, {start_k, start_n});
        }
        return m_src_data_format->compute_offset({n, k}, {start_n, start_k});
    }

    std::string m_name;
    MatMulSlot m_run_rhs_slot;
    RhsLayout m_layout;
    kai_matmul_pack_rhs_uker_config m_uker_config;
    kai_matmul_pack_rhs_uker_api m_api;

    Poly<Format> m_src_data_format;
    Poly<Format> m_dst_format;

    MatMulPackRhsOperandSlots m_operand_slots;
    std::vector<MatMulSlot> m_reference_component_slots;
};

}  // namespace kai::test
