//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#include "test/nextgen/reference/lookup_table.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <tuple>

#include "test/common/assert.hpp"
#include "test/common/int2.hpp"
#include "test/common/memory.hpp"
#include "test/common/round.hpp"
#include "test/common/type_traits.hpp"

namespace kai::test {

namespace {

template <typename IndexType, typename ValueType>
[[nodiscard]] Buffer lookup_table(Shape shape, Span<const std::byte> indices, Span<const std::byte> table) {
    static_assert(is_integral<IndexType> && is_unsigned<IndexType>);

    KAI_TEST_ASSERT(!shape.empty());

    const size_t width = shape.at(shape.size() - 1);
    const size_t num_rows = std::accumulate(shape.begin(), shape.end() - 1, size_t{1}, std::multiplies<>());
    const size_t index_row_size = round_up_division(width * size_in_bits<IndexType>, 8);
    const size_t dst_row_size = round_up_division(width * size_in_bits<ValueType>, 8);

    Buffer output(num_rows * dst_row_size, 0);
    for (size_t row = 0; row < num_rows; ++row) {
        const Span<const std::byte> index_row = indices.subspan(row * index_row_size, index_row_size);
        const Span<std::byte> output_row = output.view().subspan(row * dst_row_size, dst_row_size);

        for (size_t col = 0; col < width; ++col) {
            const size_t index = static_cast<size_t>(static_cast<int32_t>(read_array<IndexType>(index_row, col)));
            const ValueType value = read_array<ValueType>(table, index);
            write_array<ValueType>(output_row, col, value);
        }
    }

    return output;
}

}  // namespace

LookupTableFn make_table_lookup(DataType index_dtype, DataType value_dtype) {
    const auto dtypes = std::make_tuple(index_dtype, value_dtype);

    if (dtypes == std::make_tuple(DataType::U2, DataType::I8)) {
        return lookup_table<UInt2, int8_t>;
    }

    KAI_TEST_ERROR("Not supported.");
}

}  // namespace kai::test
