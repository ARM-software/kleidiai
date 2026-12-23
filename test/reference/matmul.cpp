//
// SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#include "test/reference/matmul.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "kai/kai_common.h"
#include "test/common/buffer.hpp"
#include "test/common/data_format.hpp"
#include "test/common/data_type.hpp"
#include "test/common/float16.hpp"
#include "test/common/int2.hpp"
#include "test/common/int4.hpp"
#include "test/common/memory.hpp"
#include "test/common/round.hpp"
#include "test/reference/binary_elementwise.hpp"
#include "test/reference/cast.hpp"
#include "test/reference/pack.hpp"
#include "test/reference/reduce.hpp"
#include "test/reference/transpose.hpp"

namespace kai::test {

namespace {

struct Stride {
    size_t row_stride;
    size_t col_stride;

    [[nodiscard]] size_t operator()(size_t row, size_t col) const {
        return row * row_stride + col * col_stride;
    }
};

/// Matrix multiplication.
///
/// @tparam In LHS and RHS data type.
/// @tparam Acc Accumulator data type.
/// @tparam Out Output data type.
/// @tparam Bias Bias data type.
///
/// @param[in] lhs LHS operand data buffer.
/// @param[in] rhs RHS operand data buffer.
/// @param[in] bias Bias data buffer.
/// @param[in] m Output height.
/// @param[in] n Output width.
/// @param[in] k Non-transposed LHS width and non-transposed RHS height.
/// @param[in] lhs_stride Stride for accessing the LHS matrix.
/// @param[in] rhs_stride Stride for accessing the RHS matrix.
///
/// @return The result data buffer.
template <typename In, typename Acc = In, typename Out = In, typename Bias = Acc>
Buffer matmul_any_type(
    const void* lhs, const void* rhs, const void* bias,  // Input buffers
    size_t m, size_t n, size_t k,                        // Problem shape
    const Stride& lhs_stride, const Stride& rhs_stride   // Input buffer traversal
) {
    Buffer lhs_values;
    Buffer rhs_values;
    if constexpr (!std::is_same_v<In, Acc>) {
        lhs_values = cast<Acc, In>(lhs, m * k);
        rhs_values = cast<Acc, In>(rhs, k * n);
        lhs = lhs_values.data();
        rhs = rhs_values.data();
    }

    Buffer dst(m * n * size_in_bits<Out> / 8);
    KAI_ASSUME_ALWAYS(n * size_in_bits<Out> % 8 == 0);

    for (size_t im = 0; im < m; ++im) {
        for (size_t in = 0; in < n; ++in) {
            Acc acc = bias != nullptr ? static_cast<Acc>(read_array<Bias>(bias, in)) : Acc(0);

            for (size_t ik = 0; ik < k; ++ik) {
                const auto lhs_value = read_array<Acc>(lhs, lhs_stride(im, ik));
                const auto rhs_value = read_array<Acc>(rhs, rhs_stride(in, ik));
                acc += lhs_value * rhs_value;
            }

            write_array<Out>(dst.data(), im * n + in, static_cast<Out>(acc));
        }
    }

    return dst;
}

/// Function declaration helper. Template arguments does not affect type signature
using MatMulAnyFn = decltype(&matmul_any_type<float>);

/// Mapping object that maps `DataType` to template instantiation
struct MatMulEntry {
    DataType lhs_dt;
    DataType rhs_dt;
    DataType bias_dt;
    DataType acc_dt;
    DataType dst_dt;
    MatMulAnyFn fn;
};

template <DataType DType, typename Type>
struct TypedData {
    static constexpr DataType dtype = DType;
    using type = Type;
};

using FP32 = TypedData<DataType::FP32, float>;
using FP16 = TypedData<DataType::FP16, Float16>;

template <typename Lhs, typename Rhs, typename Bias, typename Acc, typename Dst>
constexpr MatMulEntry make_matmul_entry() {
    return {
        Lhs::dtype,  Rhs::dtype,
        Bias::dtype, Acc::dtype,
        Dst::dtype,  &matmul_any_type<typename Lhs::type, typename Acc::type, typename Dst::type, typename Bias::type>,
    };
}

}  // namespace

Buffer matmul_pack_rhs(
    const void* data, const void* scales, const void* zero_points, const DataFormat& src_format,
    const DataFormat& dst_format, size_t n, size_t k, bool transposing) {
    const auto src_dt = src_format.data_type();
    const auto src_pf = src_format.pack_format();

    const auto dst_dt = dst_format.data_type();
    const auto dst_pf = dst_format.pack_format();

    Buffer tmp_data;
    Buffer tmp_scales;
    Buffer tmp_zero_points;

    if (transposing) {
        tmp_data = transpose(data, src_dt, k, n);
        data = tmp_data.data();
    }

    if (src_dt == DataType::QSU4 && src_pf == DataFormat::PackFormat::NONE &&  //
        dst_dt == DataType::QSI4 && dst_pf == DataFormat::PackFormat::QUANTIZE_PER_ROW) {
        // For this specific RHS format conversion:
        //
        //   * 4-bit data is added by 8.
        //   * Scale is divided by 16.
        //   * Zero point is accumulation of all values in the same row.

        KAI_ASSUME_ALWAYS(zero_points == nullptr);
        const int32_t zero_point = 8;
        const uint8_t zero_point_i4 = UInt4::pack_u8(UInt4(zero_point), UInt4(zero_point));
        const int32_t row_zero_point = zero_point * static_cast<int32_t>(k);

        KAI_ASSUME_ALWAYS(dst_format.subblock_width() > 0);
        const auto subblock_width_i32 = static_cast<int32_t>(dst_format.subblock_width());
        const auto subblock_width_f = static_cast<float>(dst_format.subblock_width());

        tmp_zero_points = reduce_add(data, src_format, n, k, DataFormat(DataType::I32), 0);
        tmp_zero_points = sub(tmp_zero_points.data(), DataType::I32, n, 1, &row_zero_point, DataType::I32, 1, 1);
        tmp_zero_points = mul(tmp_zero_points.data(), DataType::I32, n, 1, &subblock_width_i32, DataType::I32, 1, 1);
        zero_points = tmp_zero_points.data();

        tmp_data = add(data, DataType::QSU4, n, k, &zero_point_i4, DataType::QSU4, 1, 1);
        data = tmp_data.data();

        tmp_scales = div(scales, DataType::FP32, n, 1, &subblock_width_f, DataType::FP32, 1, 1);
        scales = tmp_scales.data();
    }

    return pack(dst_format, data, scales, zero_points, src_format, n, k);
}

Buffer matmul(
    const void* lhs, [[maybe_unused]] const void* lhs_scales, [[maybe_unused]] const void* lhs_zero_points,
    DataType lhs_dt,  //
    const void* rhs, [[maybe_unused]] const void* rhs_scales, [[maybe_unused]] const void* rhs_zero_points,
    DataType rhs_dt,                                                                            //
    const void* bias, const void* bias_scales, const void* bias_zero_points, DataType bias_dt,  //
    DataType dst_dt,                                                                            //
    size_t m, size_t n, size_t k,                                                               //
    bool lhs_transposed, bool rhs_transposed, DataType accumulator_dt) {
    KAI_ASSUME_ALWAYS(lhs_scales == nullptr);
    KAI_ASSUME_ALWAYS(lhs_zero_points == nullptr);
    KAI_ASSUME_ALWAYS(rhs_scales == nullptr);
    KAI_ASSUME_ALWAYS(rhs_zero_points == nullptr);
    KAI_ASSUME_ALWAYS(bias_scales == nullptr);
    KAI_ASSUME_ALWAYS(bias_zero_points == nullptr);
    KAI_ASSUME_ALWAYS(bias_dt == DataType::UNKNOWN || !data_type_is_quantized(bias_dt));

    const auto matmul_acc_dt = data_type_default(accumulator_dt, DataType::FP32);
    const auto matmul_bias_dt = data_type_default(bias_dt, dst_dt);

    const Stride lhs_stride{lhs_transposed ? 1 : k, lhs_transposed ? m : 1};
    const Stride rhs_stride{rhs_transposed ? k : 1, rhs_transposed ? 1 : n};

    static constexpr std::array matmul_entries = {
        make_matmul_entry<FP32, FP32, FP32, FP32, FP32>(),
        make_matmul_entry<FP16, FP16, FP16, FP32, FP16>(),
        make_matmul_entry<FP16, FP16, FP32, FP32, FP16>(),
    };

    for (const auto& [entry_lhs_dt, entry_rhs_dt, entry_bias_dt, entry_acc_dt, entry_dst_dt, matmul_fn] :
         matmul_entries) {
        if (lhs_dt == entry_lhs_dt && rhs_dt == entry_rhs_dt && matmul_bias_dt == entry_bias_dt &&
            matmul_acc_dt == entry_acc_dt && dst_dt == entry_dst_dt) {
            return matmul_fn(lhs, rhs, bias, m, n, k, lhs_stride, rhs_stride);
        }
    }

    KAI_ERROR("Matmul data type combination is not implemented!");
}

Buffer indirect_matmul(
    const void* const* lhs_idata, uintptr_t lhs_offset, const void* lhs_padding_ptr, const void* lhs_scales,
    const void* lhs_zero_points,
    DataType lhs_dt,  //
    const void* rhs, const void* rhs_scales, const void* rhs_zero_points,
    DataType rhs_dt,                                                                            //
    const void* bias, const void* bias_scales, const void* bias_zero_points, DataType bias_dt,  //
    DataType dst_dt,                                                                            //
    size_t m, size_t n, size_t k_chunk_count, size_t k_chunk_length) {
    // This is inefficient, but allows code-reuse
    const size_t chunk_bytes = k_chunk_length * round_up_division(data_type_size_in_bits(lhs_dt), 8);
    const size_t n_chunks = m * k_chunk_count;
    Buffer lhs(n_chunks * chunk_bytes);

    const uintptr_t lhs_padding_ptr_uint = reinterpret_cast<uintptr_t>(lhs_padding_ptr);

    // Copy all chunks to the created matrix
    for (size_t i = 0; i < n_chunks; i += 1) {
        uintptr_t src_pointer = reinterpret_cast<uintptr_t>(lhs_idata[i]);
        if (src_pointer != lhs_padding_ptr_uint) {
            src_pointer += lhs_offset;
        }
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        memcpy(lhs.data() + i * chunk_bytes, reinterpret_cast<const void*>(src_pointer), chunk_bytes);
    }

    return matmul(
        lhs.data(), lhs_scales, lhs_zero_points, lhs_dt,  //
        rhs, rhs_scales, rhs_zero_points, rhs_dt,         //
        bias, bias_scales, bias_zero_points, bias_dt,     //
        dst_dt, m, n, k_chunk_count * k_chunk_length, false, false);
}

template <
    typename LhsData, typename LhsScale, typename LhsZeroPoint, typename RhsData, typename RhsScale,
    typename RhsZeroPoint, typename BiasData, typename BiasScale, typename BiasZeroPoint, typename DstData>
Buffer indirect_matmul_nt_t_quantized(
    size_t m, size_t n, size_t k_chunk_count, size_t k_chunk_length,  //
    const void* const* lhs_ptrs, uintptr_t lhs_offset, const void* lhs_padding_ptr, const void* lhs_scales,
    const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width) {
    KAI_ASSUME_ALWAYS(lhs_quant_width != 0);
    KAI_ASSUME_ALWAYS(rhs_quant_width != 0);
    KAI_ASSUME_ALWAYS(lhs_quant_height != 0);
    KAI_ASSUME_ALWAYS(rhs_quant_height != 0);
    KAI_ASSUME_ALWAYS(bias_quant_width != 0);
    const auto lhs_num_quant_per_row = round_up_division(k_chunk_count * k_chunk_length, lhs_quant_width);
    const auto rhs_num_quant_per_row = round_up_division(k_chunk_count * k_chunk_length, rhs_quant_width);

    Buffer dst(m * n * sizeof(DstData));

    for (size_t i_m = 0; i_m < m; ++i_m) {
        for (size_t i_n = 0; i_n < n; ++i_n) {
            DstData acc = 0;

            for (size_t i_k_chunk = 0; i_k_chunk < k_chunk_count; ++i_k_chunk) {
                // Calculate the K chunk pointer. Apply offset if this is not padding
                const size_t k_chunk_idx = i_m * k_chunk_count + i_k_chunk;
                const void* k_chunk_ptr = lhs_ptrs[k_chunk_idx];
                if (k_chunk_ptr != lhs_padding_ptr) {
                    k_chunk_ptr = reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(k_chunk_ptr) + lhs_offset);
                }

                for (size_t i_k_chunk_len = 0; i_k_chunk_len < k_chunk_length; ++i_k_chunk_len) {
                    const size_t i = i_k_chunk * k_chunk_length + i_k_chunk_len;

                    const auto lhs_data_index = i_k_chunk_len;
                    const auto lhs_quant_index = (i_m / lhs_quant_height) * lhs_num_quant_per_row + i / lhs_quant_width;
                    const auto lhs_value = read_array<LhsData>(k_chunk_ptr, lhs_data_index);
                    const auto lhs_scale = lhs_scales != nullptr ? read_array<LhsScale>(lhs_scales, lhs_quant_index)
                                                                 : static_cast<LhsScale>(1);
                    const auto lhs_zero_point = lhs_zero_points != nullptr
                        ? read_array<LhsZeroPoint>(lhs_zero_points, lhs_quant_index)
                        : static_cast<LhsZeroPoint>(0);

                    const auto rhs_data_index = i_n * (k_chunk_count * k_chunk_length) + i;
                    const auto rhs_quant_index = (i_n / rhs_quant_height) * rhs_num_quant_per_row + i / rhs_quant_width;
                    const auto rhs_value = read_array<RhsData>(rhs_data, rhs_data_index);
                    const auto rhs_scale = rhs_scales != nullptr ? read_array<RhsScale>(rhs_scales, rhs_quant_index)
                                                                 : static_cast<RhsScale>(1);
                    const auto rhs_zero_point = rhs_zero_points != nullptr
                        ? read_array<RhsZeroPoint>(rhs_zero_points, rhs_quant_index)
                        : static_cast<RhsZeroPoint>(0);

                    acc += (static_cast<DstData>(lhs_value) - static_cast<DstData>(lhs_zero_point)) *
                        static_cast<DstData>(lhs_scale) *
                        (static_cast<DstData>(rhs_value) - static_cast<DstData>(rhs_zero_point)) *
                        static_cast<DstData>(rhs_scale);
                }
            }

            if (bias_data != nullptr) {
                const auto bias_value = read_array<BiasData>(bias_data, i_n);
                const auto bias_scale = bias_scales != nullptr
                    ? read_array<BiasScale>(bias_scales, i_n / bias_quant_width)
                    : static_cast<BiasScale>(1);
                const auto bias_zero_point = bias_zero_points != nullptr
                    ? read_array<BiasZeroPoint>(bias_zero_points, i_n / bias_quant_width)
                    : static_cast<BiasZeroPoint>(0);

                acc += (static_cast<DstData>(bias_value) - static_cast<DstData>(bias_zero_point)) *
                    static_cast<DstData>(bias_scale);
            }

            write_array<DstData>(dst.data(), i_m * n + i_n, acc);
        }
    }

    return dst;
}

template <
    typename LhsData, typename LhsScale, typename LhsZeroPoint, typename RhsData, typename RhsScale,
    typename RhsZeroPoint, typename BiasData, typename BiasScale, typename BiasZeroPoint, typename DstData>
Buffer matmul_nt_t_quantized(
    size_t m, size_t n, size_t k,                                                  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points,     //
    size_t lhs_quant_height, size_t lhs_quant_width,                               //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points,     //
    size_t rhs_quant_height, size_t rhs_quant_width,                               //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points,  //
    size_t bias_quant_width) {
    KAI_ASSUME_ALWAYS(lhs_quant_width != 0);
    KAI_ASSUME_ALWAYS(rhs_quant_width != 0);
    KAI_ASSUME_ALWAYS(lhs_quant_height != 0);
    KAI_ASSUME_ALWAYS(rhs_quant_height != 0);
    KAI_ASSUME_ALWAYS(bias_quant_width != 0);

    const auto lhs_num_quant_per_row = round_up_division(k, lhs_quant_width);
    const auto rhs_num_quant_per_row = round_up_division(k, rhs_quant_width);

    Buffer lhs_values;
    if constexpr (!std::is_same_v<LhsData, DstData>) {
        lhs_values = cast<DstData, LhsData>(lhs_data, m * k);
        lhs_data = lhs_values.data();
    }

    Buffer rhs_values;
    if constexpr (!std::is_same_v<RhsData, DstData>) {
        rhs_values = cast<DstData, RhsData>(rhs_data, k * n);
        rhs_data = rhs_values.data();
    }

    Buffer lhs_scale_values;
    if constexpr (!std::is_same_v<LhsScale, DstData>) {
        if (lhs_scales) {
            lhs_scale_values =
                cast<DstData, LhsScale>(lhs_scales, round_up_division(m, lhs_quant_height) * lhs_num_quant_per_row);
            lhs_scales = lhs_scale_values.data();
        }
    }

    Buffer rhs_scale_values;
    if constexpr (!std::is_same_v<RhsScale, DstData>) {
        if (rhs_scales) {
            rhs_scale_values =
                cast<DstData, RhsScale>(rhs_scales, round_up_division(n, rhs_quant_height) * rhs_num_quant_per_row);
            rhs_scales = rhs_scale_values.data();
        }
    }

    Buffer dst(m * n * sizeof(DstData));

    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n; ++col) {
            DstData acc = 0;

            for (size_t i = 0; i < k; ++i) {
                const auto lhs_data_index = row * k + i;
                const auto lhs_quant_index = (row / lhs_quant_height) * lhs_num_quant_per_row + i / lhs_quant_width;
                const auto lhs_value = read_array<DstData>(lhs_data, lhs_data_index);
                const auto lhs_scale =
                    lhs_scales != nullptr ? read_array<DstData>(lhs_scales, lhs_quant_index) : static_cast<DstData>(1);
                const auto lhs_zero_point = lhs_zero_points != nullptr
                    ? read_array<LhsZeroPoint>(lhs_zero_points, lhs_quant_index)
                    : static_cast<LhsZeroPoint>(0);

                const auto rhs_data_index = col * k + i;
                const auto rhs_quant_index = (col / rhs_quant_height) * rhs_num_quant_per_row + i / rhs_quant_width;
                const auto rhs_value = read_array<DstData>(rhs_data, rhs_data_index);
                const auto rhs_scale =
                    rhs_scales != nullptr ? read_array<DstData>(rhs_scales, rhs_quant_index) : static_cast<DstData>(1);
                const auto rhs_zero_point = rhs_zero_points != nullptr
                    ? read_array<RhsZeroPoint>(rhs_zero_points, rhs_quant_index)
                    : static_cast<RhsZeroPoint>(0);

                acc += (lhs_value - static_cast<DstData>(lhs_zero_point)) * lhs_scale *
                    (rhs_value - static_cast<DstData>(rhs_zero_point)) * rhs_scale;
            }

            if (bias_data != nullptr) {
                const auto bias_value = read_array<BiasData>(bias_data, col);
                const auto bias_scale = bias_scales != nullptr
                    ? read_array<BiasScale>(bias_scales, col / bias_quant_width)
                    : static_cast<BiasScale>(1);
                const auto bias_zero_point = bias_zero_points != nullptr
                    ? read_array<BiasZeroPoint>(bias_zero_points, col / bias_quant_width)
                    : static_cast<BiasZeroPoint>(0);

                acc += (static_cast<DstData>(bias_value) - static_cast<DstData>(bias_zero_point)) *
                    static_cast<DstData>(bias_scale);
            }

            write_array<DstData>(dst.data(), row * n + col, acc);
        }
    }

    return dst;
}

template Buffer matmul_nt_t_quantized<int8_t, float, int32_t, int8_t, float, int32_t, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width);

template Buffer matmul_nt_t_quantized<int8_t, float, int32_t, Int4, float, int32_t, float, float, int32_t, float>(
    size_t m, size_t n, size_t k,  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width);

template Buffer matmul_nt_t_quantized<int8_t, float, int32_t, Int2, float, int32_t, float, float, int32_t, float>(
    size_t m, size_t n, size_t k,  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width);

template Buffer matmul_nt_t_quantized<int8_t, float, int32_t, int8_t, float, int32_t, float, float, int32_t, float>(
    size_t m, size_t n, size_t k,  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width);

template Buffer
matmul_nt_t_quantized<int8_t, float, int32_t, Int4, BFloat16<false>, int32_t, float, float, int32_t, float>(
    size_t m, size_t n, size_t k,  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width);

template Buffer matmul_nt_t_quantized<Float16, float, int32_t, Int4, Float16, int32_t, float, float, int32_t, float>(
    size_t m, size_t n, size_t k,  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width);

template <
    typename LhsData, typename LhsScale, typename LhsZeroPoint, typename RhsData, typename RhsScale,
    typename RhsZeroPoint, typename BiasData, typename BiasScale, typename BiasZeroPoint, typename DstData>
Buffer matmul_nt_nt_quantized(
    size_t m, size_t n, size_t k,                                                  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points,     //
    size_t lhs_quant_height, size_t lhs_quant_width,                               //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points,     //
    size_t rhs_quant_height, size_t rhs_quant_width,                               //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points,  //
    size_t bias_quant_width) {
    KAI_ASSUME_ALWAYS(lhs_quant_width != 0);
    KAI_ASSUME_ALWAYS(rhs_quant_width != 0);
    KAI_ASSUME_ALWAYS(lhs_quant_height != 0);
    KAI_ASSUME_ALWAYS(rhs_quant_height != 0);
    KAI_ASSUME_ALWAYS(bias_quant_width != 0);

    const auto lhs_num_quant_per_row = round_up_division(k, lhs_quant_width);
    const auto rhs_num_quant_per_row = round_up_division(k, rhs_quant_width);

    Buffer lhs_values;
    if constexpr (!std::is_same_v<LhsData, DstData>) {
        lhs_values = cast<DstData, LhsData>(lhs_data, m * k);
        lhs_data = lhs_values.data();
    }

    Buffer rhs_values;
    if constexpr (!std::is_same_v<RhsData, DstData>) {
        rhs_values = cast<DstData, RhsData>(rhs_data, k * n);
        rhs_data = rhs_values.data();
    }

    Buffer lhs_scale_values;
    if constexpr (!std::is_same_v<LhsScale, DstData>) {
        if (lhs_scales) {
            lhs_scale_values =
                cast<DstData, LhsScale>(lhs_scales, round_up_division(m, lhs_quant_height) * lhs_num_quant_per_row);
            lhs_scales = lhs_scale_values.data();
        }
    }

    Buffer rhs_scale_values;
    if constexpr (!std::is_same_v<RhsScale, DstData>) {
        if (rhs_scales) {
            rhs_scale_values =
                cast<DstData, RhsScale>(rhs_scales, round_up_division(n, rhs_quant_height) * rhs_num_quant_per_row);
            rhs_scales = rhs_scale_values.data();
        }
    }

    Buffer dst(m * n * sizeof(DstData));

    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n; ++col) {
            DstData acc = 0;

            for (size_t i = 0; i < k; ++i) {
                const auto lhs_data_index = row * k + i;
                const auto lhs_quant_index = (row / lhs_quant_height) * lhs_num_quant_per_row + i / lhs_quant_width;
                const auto lhs_value = read_array<DstData>(lhs_data, lhs_data_index);
                const auto lhs_scale =
                    lhs_scales != nullptr ? read_array<DstData>(lhs_scales, lhs_quant_index) : static_cast<DstData>(1);
                const auto lhs_zero_point = lhs_zero_points != nullptr
                    ? read_array<LhsZeroPoint>(lhs_zero_points, lhs_quant_index)
                    : static_cast<LhsZeroPoint>(0);

                const auto rhs_data_index = col + i * n;
                const auto rhs_quant_index = (col / rhs_quant_height) * rhs_num_quant_per_row + i / rhs_quant_width;
                const auto rhs_value = read_array<DstData>(rhs_data, rhs_data_index);
                const auto rhs_scale =
                    rhs_scales != nullptr ? read_array<DstData>(rhs_scales, rhs_quant_index) : static_cast<DstData>(1);
                const auto rhs_zero_point = rhs_zero_points != nullptr
                    ? read_array<RhsZeroPoint>(rhs_zero_points, rhs_quant_index)
                    : static_cast<RhsZeroPoint>(0);

                acc += (lhs_value - static_cast<DstData>(lhs_zero_point)) * lhs_scale *
                    (rhs_value - static_cast<DstData>(rhs_zero_point)) * rhs_scale;
            }

            if (bias_data != nullptr) {
                const auto bias_value = read_array<BiasData>(bias_data, col);
                const auto bias_scale = bias_scales != nullptr
                    ? read_array<BiasScale>(bias_scales, col / bias_quant_width)
                    : static_cast<BiasScale>(1);
                const auto bias_zero_point = bias_zero_points != nullptr
                    ? read_array<BiasZeroPoint>(bias_zero_points, col / bias_quant_width)
                    : static_cast<BiasZeroPoint>(0);

                acc += (static_cast<DstData>(bias_value) - static_cast<DstData>(bias_zero_point)) *
                    static_cast<DstData>(bias_scale);
            }

            write_array<DstData>(dst.data(), row * n + col, acc);
        }
    }

    return dst;
}

template Buffer
matmul_nt_nt_quantized<int8_t, float, int32_t, Int4, BFloat16<false>, int32_t, float, float, int32_t, float>(
    size_t m, size_t n, size_t k,  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width);

template Buffer matmul_nt_nt_quantized<BFloat16<>, float, float, BFloat16<>, float, float, float, float, float, float>(
    size_t m, size_t n, size_t k,  //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width);

template Buffer
indirect_matmul_nt_t_quantized<int8_t, float, int32_t, int8_t, float, int32_t, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k_chunk_count, size_t k_chunk_length,  //
    const void* const* lhs_ptrs, uintptr_t lhs_offset, const void* lhs_padding, const void* lhs_scales,
    const void* lhs_zero_points, size_t lhs_quant_height,
    size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_height,
    size_t rhs_quant_width,  //
    const void* bias_data, const void* bias_scales, const void* bias_zero_points, size_t bias_quant_width);

template <
    typename LhsData, typename LhsScale, typename LhsZeroPoint, typename RhsData, typename RhsScale,
    typename RhsZeroPoint, typename Bias, typename IntAcc, typename DstData>
Buffer matmul_clamp_nt_t(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    DstData min_value, DstData max_value) {
    KAI_ASSUME_ALWAYS(lhs_quant_width != 0);
    KAI_ASSUME_ALWAYS(rhs_quant_width != 0);
    const auto lhs_num_quant_per_row = round_up_division(k, lhs_quant_width);
    const auto rhs_num_quant_per_row = round_up_division(k, rhs_quant_width);

    Buffer lhs_values;
    if constexpr (!std::is_same_v<LhsData, IntAcc>) {
        lhs_values = cast<IntAcc, LhsData>(lhs_data, m * k);
        lhs_data = lhs_values.data();
    }

    Buffer rhs_values;
    if constexpr (!std::is_same_v<RhsData, IntAcc>) {
        rhs_values = cast<IntAcc, RhsData>(rhs_data, k * n);
        rhs_data = rhs_values.data();
    }

    Buffer lhs_scale_values;
    if constexpr (!std::is_same_v<LhsScale, DstData>) {
        lhs_scale_values = cast<DstData, LhsScale>(lhs_scales, m * lhs_num_quant_per_row);
        lhs_scales = lhs_scale_values.data();
    }

    Buffer rhs_scale_values;
    if constexpr (!std::is_same_v<RhsScale, DstData>) {
        rhs_scale_values = cast<DstData, RhsScale>(rhs_scales, n * rhs_num_quant_per_row);
        rhs_scales = rhs_scale_values.data();
    }

    Buffer dst(m * n * sizeof(DstData));

    const auto* lhs_scales_ptr = reinterpret_cast<const DstData*>(lhs_scales);
    const auto* rhs_scales_ptr = reinterpret_cast<const DstData*>(rhs_scales);
    const auto* lhs_zero_points_ptr = reinterpret_cast<const LhsZeroPoint*>(lhs_zero_points);
    const auto* rhs_zero_points_ptr = reinterpret_cast<const RhsZeroPoint*>(rhs_zero_points);
    const auto* biases_ptr = reinterpret_cast<const Bias*>(biases);
    auto* dst_ptr = reinterpret_cast<DstData*>(dst.data());

    for (size_t y = 0; y < m; ++y) {
        for (size_t x = 0; x < n; ++x) {
            DstData acc = 0;

            for (size_t i = 0; i < k; ++i) {
                const auto lhs_value = read_array<IntAcc>(lhs_data, y * k + i);
                const auto lhs_scale = lhs_scales_ptr[y * lhs_num_quant_per_row + i / lhs_quant_width];
                const auto lhs_zero_point = lhs_zero_points_ptr != nullptr
                    ? lhs_zero_points_ptr[y * lhs_num_quant_per_row + i / lhs_quant_width]
                    : 0;

                const auto rhs_value = read_array<IntAcc>(rhs_data, x * k + i);
                const auto rhs_scale = rhs_scales_ptr[x * rhs_num_quant_per_row + i / rhs_quant_width];
                const auto rhs_zero_point = rhs_zero_points_ptr != nullptr
                    ? rhs_zero_points_ptr[y * rhs_num_quant_per_row + i / rhs_quant_width]
                    : 0;

                acc += static_cast<DstData>(
                           (lhs_value - static_cast<IntAcc>(lhs_zero_point)) *
                           (rhs_value - static_cast<IntAcc>(rhs_zero_point))) *
                    lhs_scale * rhs_scale;
            }

            if (biases_ptr != nullptr) {
                acc += static_cast<DstData>(biases_ptr[x]);
            }

            acc = std::clamp(acc, min_value, max_value);
            dst_ptr[y * n + x] = acc;
        }
    }

    return dst;
}

template Buffer matmul_clamp_nt_t<int8_t, float, int32_t, Int4, float, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    float min_value, float max_value);

template Buffer matmul_clamp_nt_t<int8_t, float, int32_t, Int2, float, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    float min_value, float max_value);

template Buffer matmul_clamp_nt_t<int8_t, Float16, int32_t, Int4, Float16, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    float min_value, float max_value);

template Buffer matmul_clamp_nt_t<int8_t, float, int32_t, Int4, BFloat16<false>, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    float min_value, float max_value);

template Buffer matmul_clamp_nt_t<int8_t, float, int32_t, int8_t, float, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    float min_value, float max_value);

template <
    typename LhsData, typename LhsScale, typename LhsZeroPoint, typename RhsData, typename RhsScale,
    typename RhsZeroPoint, typename Bias, typename IntAcc, typename DstData>
Buffer matmul_clamp_nt_nt(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    DstData min_value, DstData max_value) {
    KAI_ASSUME_ALWAYS(lhs_quant_width != 0);
    KAI_ASSUME_ALWAYS(rhs_quant_width != 0);
    const auto lhs_num_quant_per_row = round_up_division(k, lhs_quant_width);
    const auto rhs_num_quant_per_row = round_up_division(k, rhs_quant_width);

    Buffer lhs_values;
    if constexpr (!std::is_same_v<LhsData, IntAcc>) {
        lhs_values = cast<IntAcc, LhsData>(lhs_data, m * k);
        lhs_data = lhs_values.data();
    }

    Buffer rhs_values;
    if constexpr (!std::is_same_v<RhsData, IntAcc>) {
        rhs_values = cast<IntAcc, RhsData>(rhs_data, k * n);
        rhs_data = rhs_values.data();
    }

    Buffer lhs_scale_values;
    if constexpr (!std::is_same_v<LhsScale, DstData>) {
        lhs_scale_values = cast<DstData, LhsScale>(lhs_scales, m * lhs_num_quant_per_row);
        lhs_scales = lhs_scale_values.data();
    }

    Buffer rhs_scale_values;
    if constexpr (!std::is_same_v<RhsScale, DstData>) {
        rhs_scale_values = cast<DstData, RhsScale>(rhs_scales, n * rhs_num_quant_per_row);
        rhs_scales = rhs_scale_values.data();
    }

    Buffer dst(m * n * sizeof(DstData));

    const auto* lhs_scales_ptr = reinterpret_cast<const DstData*>(lhs_scales);
    const auto* rhs_scales_ptr = reinterpret_cast<const DstData*>(rhs_scales);
    const auto* lhs_zero_points_ptr = reinterpret_cast<const LhsZeroPoint*>(lhs_zero_points);
    const auto* rhs_zero_points_ptr = reinterpret_cast<const RhsZeroPoint*>(rhs_zero_points);
    const auto* biases_ptr = reinterpret_cast<const Bias*>(biases);
    auto* dst_ptr = reinterpret_cast<DstData*>(dst.data());

    for (size_t y = 0; y < m; ++y) {
        for (size_t x = 0; x < n; ++x) {
            DstData acc = 0;

            for (size_t i = 0; i < k; ++i) {
                const auto lhs_value = read_array<IntAcc>(lhs_data, y * k + i);
                const auto lhs_scale = lhs_scales_ptr[y * lhs_num_quant_per_row + i / lhs_quant_width];
                const auto lhs_zero_point = lhs_zero_points_ptr != nullptr
                    ? lhs_zero_points_ptr[y * lhs_num_quant_per_row + i / lhs_quant_width]
                    : 0;

                const auto rhs_value = read_array<IntAcc>(rhs_data, x + i * n);
                const auto rhs_scale = rhs_scales_ptr[x * rhs_num_quant_per_row + i / rhs_quant_width];
                const auto rhs_zero_point = rhs_zero_points_ptr != nullptr
                    ? rhs_zero_points_ptr[y * rhs_num_quant_per_row + i / rhs_quant_width]
                    : 0;

                acc += static_cast<DstData>(
                           (lhs_value - static_cast<IntAcc>(lhs_zero_point)) *
                           (rhs_value - static_cast<IntAcc>(rhs_zero_point))) *
                    lhs_scale * rhs_scale;
            }

            if (biases_ptr != nullptr) {
                acc += static_cast<DstData>(biases_ptr[x]);
            }

            acc = std::clamp(acc, min_value, max_value);
            dst_ptr[y * n + x] = acc;
        }
    }

    return dst;
}

template Buffer matmul_clamp_nt_nt<int8_t, float, int32_t, int8_t, float, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    float min_value, float max_value);
template Buffer matmul_clamp_nt_nt<int8_t, float, int32_t, Int4, float, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    float min_value, float max_value);

template Buffer matmul_clamp_nt_nt<int8_t, Float16, int32_t, Int4, Float16, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    float min_value, float max_value);

template Buffer matmul_clamp_nt_nt<int8_t, float, int32_t, Int4, BFloat16<false>, int32_t, float, int32_t, float>(
    size_t m, size_t n, size_t k,                                                                       //
    const void* lhs_data, const void* lhs_scales, const void* lhs_zero_points, size_t lhs_quant_width,  //
    const void* rhs_data, const void* rhs_scales, const void* rhs_zero_points, size_t rhs_quant_width,  //
    const void* biases,                                                                                 //
    float min_value, float max_value);

}  // namespace kai::test
