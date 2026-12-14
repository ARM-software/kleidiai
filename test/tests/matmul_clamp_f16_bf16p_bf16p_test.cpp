//
// SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "kai/kai_common.h"
#include "test/common/abi_checker.hpp"
#include "test/common/buffer.hpp"
#include "test/common/compare.hpp"
#include "test/common/cpu_info.hpp"
#include "test/common/data_format.hpp"
#include "test/common/data_type.hpp"
#include "test/common/matmul_shape_generator.hpp"
#include "test/common/matmul_test_common.hpp"
#include "test/common/matrix_portion.hpp"
#include "test/common/printer.hpp"
#include "test/common/seed.hpp"
#include "test/nextgen/common/test_config.hpp"
#include "test/nextgen/common/test_registry.hpp"
#include "test/reference/clamp.hpp"
#include "test/reference/fill.hpp"
#include "test/reference/matmul.hpp"
#include "test/reference/pack.hpp"

// matmul_clamp_f16_bf16p_bf16p
#include "kai/ukernels/matmul/matmul_clamp_f16_bf16p_bf16p/kai_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla.h"
#include "kai/ukernels/matmul/pack/kai_lhs_pack_bf16p8x4_f16_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_bf16p12x4biasf16_f16_neon.h"

namespace kai::test {

/// List of supported matrix multiplication methods.
namespace {

static const std::array<MatMulMethod, 2>& get_matmul_methods() {
    static std::array<MatMulMethod, 2> matmul_methods{};

    matmul_methods[0].name = "matmul_nt_nt_f16_bf16p_bf16p_8x12_neon_mla";
    matmul_methods[0].m0 = 8;
    matmul_methods[0].n0 = 12;
    matmul_methods[0].k0 = 4;
    matmul_methods[0].dst_format = DataFormat(DataType::FP16);
    matmul_methods[0].lhs_format = DataFormat(DataType::FP16);
    matmul_methods[0].packed_lhs_format =
        DataFormat(DataType::BF16, 8, 4, DataFormat::PackFormat::NONE, DataType::FP16, DataType::UNKNOWN, 8, 4);
    matmul_methods[0].rhs_format = DataFormat(DataType::FP16);
    matmul_methods[0].packed_rhs_format = DataFormat(
        DataType::BF16, 12, 4, DataFormat::PackFormat::BIAS_PER_ROW, DataType::FP16, DataType::UNKNOWN, 12, 4);
    matmul_methods[0].bias_format = DataFormat(DataType::FP16);
    matmul_methods[0].fn_is_supported = cpu_has_bf16;
    matmul_methods[0].fn_get_mr = kai_get_mr_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_get_nr = kai_get_nr_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_get_kr = kai_get_kr_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_get_sr = kai_get_sr_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_get_main_m_step = kai_get_m_step_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_get_pack_rhs_n_step = kai_get_n_step_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[0].fn_get_main_n_step = kai_get_n_step_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_get_lhs_offset = kai_get_lhs_offset_lhs_pack_bf16p8x4_f16_neon;
    matmul_methods[0].fn_get_packed_lhs_size = kai_get_lhs_packed_size_lhs_pack_bf16p8x4_f16_neon;
    matmul_methods[0].fn_get_packed_lhs_offset =
        kai_get_lhs_packed_offset_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_pack_lhs = kai_run_lhs_pack_bf16p8x4_f16_neon;
    matmul_methods[0].fn_get_rhs_offset = kai_get_rhs_offset_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[0].fn_get_packed_rhs_size = kai_get_rhs_packed_size_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[0].fn_get_main_packed_rhs_offset =
        kai_get_rhs_packed_offset_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_pack_rhs = kai_run_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[0].fn_get_bias_offset = kai_get_bias_offset_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[0].fn_get_dst_offset = kai_get_dst_offset_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_get_dst_size = kai_get_dst_size_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[0].fn_matmul_f16_bf16p_bf16p = kai_run_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;

    matmul_methods[1].name = "matmul_nt_nt_f16_bf16p_bf16p_8x12_neon_mla_opt_bias";
    matmul_methods[1].m0 = 8;
    matmul_methods[1].n0 = 12;
    matmul_methods[1].k0 = 4;
    matmul_methods[1].dst_format = DataFormat(DataType::FP16);
    matmul_methods[1].lhs_format = DataFormat(DataType::FP16);
    matmul_methods[1].packed_lhs_format =
        DataFormat(DataType::BF16, 8, 4, DataFormat::PackFormat::NONE, DataType::FP16, DataType::UNKNOWN, 8, 4);
    matmul_methods[1].rhs_format = DataFormat(DataType::FP16);
    matmul_methods[1].packed_rhs_format = DataFormat(
        DataType::BF16, 12, 4, DataFormat::PackFormat::BIAS_PER_ROW, DataType::FP16, DataType::UNKNOWN, 12, 4);
    matmul_methods[1].bias_format = DataFormat(DataType::UNKNOWN);
    matmul_methods[1].fn_is_supported = cpu_has_bf16;
    matmul_methods[1].fn_get_mr = kai_get_mr_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_get_nr = kai_get_nr_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_get_kr = kai_get_kr_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_get_sr = kai_get_sr_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_get_main_m_step = kai_get_m_step_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_get_pack_rhs_n_step = kai_get_n_step_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[1].fn_get_main_n_step = kai_get_n_step_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_get_lhs_offset = kai_get_lhs_offset_lhs_pack_bf16p8x4_f16_neon;
    matmul_methods[1].fn_get_packed_lhs_size = kai_get_lhs_packed_size_lhs_pack_bf16p8x4_f16_neon;
    matmul_methods[1].fn_get_packed_lhs_offset =
        kai_get_lhs_packed_offset_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_pack_lhs = kai_run_lhs_pack_bf16p8x4_f16_neon;
    matmul_methods[1].fn_get_rhs_offset = kai_get_rhs_offset_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[1].fn_get_packed_rhs_size = kai_get_rhs_packed_size_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[1].fn_get_main_packed_rhs_offset =
        kai_get_rhs_packed_offset_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_pack_rhs = kai_run_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[1].fn_get_bias_offset = kai_get_bias_offset_rhs_pack_kxn_bf16p12x4biasf16_f16_neon;
    matmul_methods[1].fn_get_dst_offset = kai_get_dst_offset_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_get_dst_size = kai_get_dst_size_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;
    matmul_methods[1].fn_matmul_f16_bf16p_bf16p = kai_run_matmul_clamp_f16_bf16p8x4_bf16p12x4b_8x12_neon_mmla;

    return matmul_methods;
}

/// Matrix multiplication test fixture.
class MatMulTestBf16OutFp16 : public testing::Test {
public:
    explicit MatMulTestBf16OutFp16(const MatMulClampTestParams& params) : m_params{params} {
    }
    void TestBody() override;

private:
    MatMulClampTestParams m_params;
    /// Unique ID: m, n, k
    using TestDataId = std::tuple<size_t, size_t, size_t, std::optional<float>, std::string_view>;

protected:
    /// Cached test data that is shared between multiple test case.
    struct TestData {
        Buffer lhs{};              ///< LHS operand.
        Buffer ref_packed_lhs{};   ///< Reference packed LHS.
        Buffer rhs{};              ///< RHS operand.
        Buffer rhs_scales{};       ///< RHS per-row quantization scales.
        Buffer bias{};             ///< Bias.
        Buffer ref_packed_rhs{};   ///< Reference packed RHS.
        Buffer ref_dst{};          ///< Reference output.
        Range<float> clamp_range;  ///< Clamp range
    };

    /// Gets the test data for the current test case.
    static const TestData& test_data(const MatMulClampTestParams& params) {
        const auto& [method, info, portion, bias_mode, clamp_keep_ratio] = params;
        const TestDataId data_id{info.m, info.n, info.k, clamp_keep_ratio, method.name};

        // If the test data is already available, returns it.
        const auto data_it = _data.find(data_id);

        if (data_it != _data.end()) {
            return data_it->second;
        }

        // Generates the test data.
        const auto has_lhs_pack = method.packed_lhs_format.data_type() != DataType::UNKNOWN;
        const auto has_rhs_pack = method.packed_rhs_format.data_type() != DataType::UNKNOWN;
        const auto has_bias = method.bias_format.data_type() != DataType::UNKNOWN;

        // Seed the random generator.
        const auto key = std::string(method.name) + "_" + std::to_string(info.m) + "x" + std::to_string(info.n) + "x" +
            std::to_string(info.k) + "_" + (bias_mode == BiasMode::INTERNAL ? "internal" : "provided") + ":" +
            (clamp_keep_ratio.has_value() ? std::to_string(clamp_keep_ratio.value()) : "noclamp");
        auto& feed = seed_stream(key);

        const auto lhs_h = info.m;
        const auto lhs_w = info.k;
        auto lhs = fill_matrix_random(lhs_h, lhs_w, method.lhs_format, feed());
        Buffer ref_packed_lhs;

        if (has_lhs_pack) {
            ref_packed_lhs =
                pack(method.packed_lhs_format, lhs.data(), nullptr, nullptr, method.lhs_format, lhs_h, lhs_w);
        }

        const auto rhs_h = info.k;
        const auto rhs_w = info.n;
        auto rhs = fill_matrix_random(rhs_h, rhs_w, method.rhs_format, feed());

        Buffer rhs_scales;
        if (data_type_is_quantized(method.rhs_format.data_type()) &&
            method.rhs_format.pack_format() == DataFormat::PackFormat::NONE) {
            rhs_scales = fill_matrix_random(rhs_h, 1, DataFormat(DataType::FP32), feed());
        }

        const auto bias_h = 1;
        const auto bias_w = info.n;
        Buffer bias;

        if (has_bias) {
            bias = fill_matrix_random(bias_h, bias_w, method.bias_format, feed());
        }

        Buffer packed_rhs(method.fn_get_packed_rhs_size(rhs_w, rhs_h));

        if (has_rhs_pack) {
            const auto ref_rhs_row_stride = method.rhs_format.default_row_stride(rhs_w);
            abi_check(
                &MatMulMethod::pack_rhs, method,  //
                info.n, info.k, rhs.data(), ref_rhs_row_stride, has_bias ? bias.data() : nullptr, nullptr,
                packed_rhs.data());
        }

        KAI_ASSUME_ALWAYS(method.lhs_format.is_raw());
        KAI_ASSUME_ALWAYS(method.rhs_format.is_raw());
        KAI_ASSUME_ALWAYS(method.dst_format.is_raw());

        auto ref_dst = matmul(
            lhs.data(), nullptr, nullptr, method.lhs_format.data_type(),                         //
            rhs.data(), rhs_scales.data(), nullptr, method.rhs_format.data_type(),               //
            has_bias ? bias.data() : nullptr, nullptr, nullptr, method.bias_format.data_type(),  //
            method.dst_format.data_type(),                                                       //
            info.m, info.n, info.k, false /* lhs_transposed */, false /* rhs_transposed */);

        const auto [min, max] =
            find_clamp_range(method.dst_format.data_type(), ref_dst.data(), info.m * info.n, clamp_keep_ratio);

        auto ref_clamped = clamp(DataType::FP16, ref_dst.data(), info.m * info.n, min, max);

        auto& data = _data[data_id] = {};
        data.lhs = std::move(lhs);
        data.ref_packed_lhs = std::move(ref_packed_lhs);
        data.rhs = std::move(rhs);
        data.rhs_scales = std::move(rhs_scales);
        data.bias = std::move(bias);
        data.ref_packed_rhs = std::move(packed_rhs);
        data.ref_dst = std::move(ref_clamped);
        data.clamp_range = {min, max};

        return data;
    }

private:
    // NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
    static std::map<TestDataId, TestData> _data;
    // NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)
};

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
std::map<MatMulTestBf16OutFp16::TestDataId, MatMulTestBf16OutFp16::TestData> MatMulTestBf16OutFp16::_data;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

/// Tests the output.
void MatMulTestBf16OutFp16::TestBody() {
    const auto& [method, info, portion, bias_mode, clamp_keep_ratio] = m_params;

    if (method.fn_is_supported && !method.fn_is_supported()) {
        GTEST_SKIP() << "Unsupported CPU feature";
    }

    if (!method.has_main_kernel()) {
        GTEST_SKIP() << "No main kernel available";
    }

    const auto& data = test_data(m_params);

    const auto m_step = method.fn_get_main_m_step();
    ASSERT_EQ(m_step, method.m0);

    const auto n_step = method.fn_get_main_n_step();
    ASSERT_EQ(n_step, method.n0);

    const auto rect = portion.compute_portion(info.m, info.n, method.m0, method.n0);

    if (rect.height() == 0 || rect.width() == 0) {
        GTEST_SKIP() << "Empty dimension of matrix(" << rect.width() << "," << rect.height() << ")";
    }

    const size_t lhs_w = info.k;
    const size_t rhs_w = rect.width();
    const size_t bias_w = info.n;
    const size_t dst_w = info.n;
    const bool has_bias = (data.bias.size() > 0);

    const auto lhs_start_row = rect.start_row();
    const auto lhs_stride = method.lhs_format.default_row_stride(lhs_w);

    const size_t lhs_packed_size = method.fn_get_packed_lhs_size(info.m, info.k, method.m0, method.k0, 1 /* sr */);
    Buffer lhs_data(lhs_packed_size);

    uintptr_t lhs_offset = method.fn_get_lhs_offset(lhs_start_row, lhs_stride);
    uintptr_t lhs_packed_offset = method.fn_get_packed_lhs_offset(lhs_start_row, info.k);

    KAI_UNUSED(lhs_offset);
    abi_check(
        method.fn_pack_lhs,  //
        rect.height(), info.k, method.m0, method.k0, 1 /* sr */, 0 /* m_idx_start */, data.lhs.data() + lhs_offset,
        lhs_stride, lhs_data.data() + lhs_packed_offset);

    const auto rhs_stride = method.rhs_format.default_row_stride(info.n);

    const size_t rhs_packed_size = method.fn_get_packed_rhs_size(info.n, info.k);
    Buffer rhs_data(rhs_packed_size);

    const auto packed_rhs_start_row = rect.start_col();
    const auto packed_rhs_start_col = 0;

    uintptr_t rhs_offset = method.fn_get_rhs_offset(rect.start_col());
    uintptr_t rhs_packed_offset = method.fn_get_main_packed_rhs_offset(packed_rhs_start_row, info.k);
    const auto ref_rhs_packed_offset =
        method.packed_rhs_format.default_offset_in_bytes(packed_rhs_start_row, packed_rhs_start_col, info.k);

    ASSERT_EQ(rhs_packed_offset, ref_rhs_packed_offset);

    uintptr_t bias_offset = sizeof(uint16_t) * rect.start_col();

    abi_check(
        method.fn_pack_rhs,  //
        1,                   // num_groups
        rhs_w, info.k, method.n0, method.k0,
        1,  // sr
        rhs_stride, data.rhs.data() + rhs_offset, has_bias ? data.bias.data() + bias_offset : nullptr,
        nullptr,  // Scale
        rhs_data.data() + rhs_packed_offset, 0, nullptr);

    if (has_bias) {
        const auto ref_bias_offset = method.bias_format.default_offset_in_bytes(0, rect.start_col(), bias_w);
        ASSERT_EQ(ref_bias_offset, bias_offset);
    }

    const auto dst_stride = method.dst_format.default_row_stride(dst_w);
    const auto dst_offset = method.fn_get_dst_offset(rect.start_row(), rect.start_col(), dst_stride);
    const auto ref_dst_offset = method.dst_format.default_offset_in_bytes(rect.start_row(), rect.start_col(), dst_w);
    ASSERT_EQ(dst_offset, ref_dst_offset);

    const auto dst_size = method.fn_get_dst_size(info.m, info.n);
    const auto ref_dst_size = method.dst_format.default_size_in_bytes(info.m, info.n);
    ASSERT_EQ(dst_size, ref_dst_size);

    Buffer dst(dst_size);
    abi_check(
        &MatMulMethod::main_kernel, method,  //
        rect.height(), rect.width(), info.k, lhs_data.data() + lhs_packed_offset, rhs_data.data() + rhs_packed_offset,
        nullptr, dst.data() + dst_offset, lhs_stride, rhs_stride, dst_stride, data.clamp_range.min,
        data.clamp_range.max);

    DefaultMismatchHandler handler(0, 0.02, 0, 0.05);
    const auto success = compare(dst.data(), data.ref_dst.data(), method.dst_format, info.m, info.n, rect, handler);
    ASSERT_TRUE(success);
}

const auto matmul_tests_setup = kai::test::TestRegistry::register_setup([]() {
    auto& feed = seed_stream("MatMulTestBf16OutFp16::shapes");
    MatMulShapeGenerator gen({1, 256}, {1, 256}, {1, 256}, feed);
    const auto shapes = gen.generate(TestConfig::Get().num_shapes());
    const std::array portions = {
        MatrixPortion(0, 0, 1, 1),              // Full matrix.
        MatrixPortion(0, 0, 0.25, 0.25),        // Top-left corner.
        MatrixPortion(0.75, 0.75, 0.25, 0.25),  // Bottom-right corner.
        MatrixPortion(0.75, 0, 0.25, 0.25),     // Bottom-left corner.
        MatrixPortion(0.4, 0.5, 0.2, 0.3),      // Middle portion.
    };
    const std::array<std::optional<float>, 4> clamp = {std::nullopt, 1.0f, 0.9f, 0.5f};
    for (const auto& method : get_matmul_methods()) {
        for (const auto& shape : shapes) {
            for (const auto& portion : portions) {
                for (const auto& clamp_keep_ratio : clamp) {
                    MatMulClampTestParams params{method, shape, portion, BiasMode::PROVIDED, clamp_keep_ratio};
                    const std::string name = test_description(method.name, shape, portion, true, clamp_keep_ratio);
                    KAI_REGISTER_TEST(MatMulTestBf16OutFp16, MatMulTestBf16OutFp16, "MatMul", name.c_str(), params);
                }
            }
        }
    }
});
}  // namespace

}  // namespace kai::test
