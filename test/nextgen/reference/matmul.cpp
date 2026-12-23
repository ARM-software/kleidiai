//
// SPDX-FileCopyrightText: Copyright 2025-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright 2026 Meta Platforms, Inc. and affiliates.
//
// SPDX-License-Identifier: Apache-2.0
//

#include "test/nextgen/reference/matmul.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

#include "test/common/assert.hpp"
#include "test/common/bfloat16.hpp"
#include "test/common/buffer.hpp"
#include "test/common/data_type.hpp"
#include "test/common/float16.hpp"
#include "test/common/math.hpp"
#include "test/common/memory.hpp"
#include "test/common/span.hpp"
#include "test/nextgen/reference/cast.hpp"

namespace kai::test {

namespace {

template <typename Lhs, typename Rhs, typename Acc>
[[nodiscard]] Buffer matmul_nt_t(
    size_t shape_m, size_t shape_n, size_t shape_k, Span<const std::byte> lhs, Span<const std::byte> rhs) {
    using AccType = typename Acc::type;

    Buffer lhs_values;
    Buffer rhs_values;
    if constexpr (Lhs::dtype != Acc::dtype) {
        lhs_values = make_cast(Lhs::dtype, Acc::dtype)({shape_m, shape_k}, lhs);
        lhs = lhs_values.view();
    }
    if constexpr (Rhs::dtype != Acc::dtype) {
        rhs_values = make_cast(Rhs::dtype, Acc::dtype)({shape_n, shape_k}, rhs);
        rhs = rhs_values.view();
    }

    Buffer dst(shape_m * array_size_in_bytes<AccType>(shape_n), 0);
    const size_t lhs_stride = array_size_in_bytes<AccType>(shape_k);
    const size_t rhs_stride = array_size_in_bytes<AccType>(shape_k);
    for (size_t row = 0; row < shape_m; ++row) {
        const auto lhs_row = lhs.subspan(row * lhs_stride, lhs_stride);
        for (size_t col = 0; col < shape_n; ++col) {
            const auto rhs_row = rhs.subspan(col * rhs_stride, rhs_stride);
            AccType acc = static_cast<AccType>(0);
            for (size_t depth = 0; depth < shape_k; ++depth) {
                const AccType lhs_value = read_array<AccType>(lhs_row.data(), depth);
                const AccType rhs_value = read_array<AccType>(rhs_row.data(), depth);
                acc = multiply_accumulate(lhs_value, rhs_value, acc);
            }
            write_2d<AccType>(dst.view(), shape_n, row, col, acc);
        }
    }
    return dst;
}

struct MatMulEntry {
    DataType lhs_dtype;
    DataType rhs_dtype;
    DataType acc_dtype;
    MatMulFn fn;
};

// Binds a runtime DataType value to its matching C++ storage type.
template <DataType DType, typename Type>
struct TypedData {
    static constexpr DataType dtype = DType;
    using type = Type;
};

using FP32 = TypedData<DataType::FP32, float>;
using FP16 = TypedData<DataType::FP16, Float16>;
using BF16 = TypedData<DataType::BF16, BFloat16<>>;
using U8 = TypedData<DataType::U8, uint8_t>;
using I8 = TypedData<DataType::I8, int8_t>;
using I4 = TypedData<DataType::I4, Int4>;
using U4 = TypedData<DataType::U4, UInt4>;
using I32 = TypedData<DataType::I32, int32_t>;

// Creates one dispatch table entry mapping a DataType combination to its reference implementation.
template <typename Lhs, typename Rhs, typename Acc>
[[nodiscard]] constexpr MatMulEntry make_entry() {
    return {
        Lhs::dtype,
        Rhs::dtype,
        Acc::dtype,
        &matmul_nt_t<Lhs, Rhs, Acc>,
    };
}

}  // namespace

MatMulFn make_matmul_nt_t(DataType lhs_dtype, DataType rhs_dtype, DataType acc_dtype) {
    static constexpr std::array entries = {
        make_entry<FP32, FP32, FP32>(),  //
        make_entry<FP16, FP16, FP32>(),  //
        make_entry<BF16, BF16, FP32>(),  //
        make_entry<U8, U8, I32>(),       //
        make_entry<I8, I8, I32>(),       //
        make_entry<I8, U8, I32>(),       //
        make_entry<U8, I8, I32>(),       //
        make_entry<U4, U4, I32>(),       //
        make_entry<I4, I4, I32>(),       //
        make_entry<I4, U4, I32>(),       //
        make_entry<U4, I4, I32>(),       //
    };

    for (const auto& [e_lhs, e_rhs, e_acc, fn] : entries) {
        if (lhs_dtype == e_lhs && rhs_dtype == e_rhs && acc_dtype == e_acc) {
            return fn;
        }
    }

    KAI_TEST_ERROR("Matmul data type combination is not implemented.");
}

}  // namespace kai::test
