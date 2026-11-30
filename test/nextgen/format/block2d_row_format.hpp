//
// SPDX-FileCopyrightText: Copyright 2025-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "test/common/assert.hpp"
#include "test/common/data_type.hpp"
#include "test/nextgen/common/random.hpp"
#include "test/nextgen/common/shape.hpp"
#include "test/nextgen/format/format.hpp"

namespace kai::test {

/// 2D blocked data with optional per-row values.
///
/// By default, the per-row values occur once for each logical row. When a
/// block length is specified, the values occur once for each row and K block.
/// Each per-row component buffer is then laid out as
/// `[row][K block]`, while the data buffer remains a logical 2D array.
/// Additional outer per-row components can surround all K blocks in each block row.
/// Component input buffers follow packed order: outer prefixes, block prefixes,
/// data, block postfixes, then outer postfixes. Outer components have one value
/// per logical row; block components have one value per row and K block.
/// When trailing block components are enabled, all K blocks of data in a block
/// row are stored first, followed by the postfix components of every K block.
///
/// Example:
///   Shape: (5, 8)
///   Block size: (2, 3)
///   Prefix per-row data 0:
///     a0 a1 a2 a3 a4
///   Prefix per-row data 1:
///     b0 b1 b2 b3 b4
///   Data:
///     v00 v01 v02 v03 v04 v05 v06 v07
///     v10 v11 v12 v13 v14 v15 v16 v17
///     v20 v21 v22 v23 v24 v25 v26 v27
///     v30 v31 v32 v33 v34 v35 v36 v37
///     v40 v41 v42 v43 v44 v45 v46 v47
///   Postfix per-row data 0:
///     c0 c1 c2 c3 c4
///   Postfix per-row data 1:
///     d0 d1 d2 d3 d4
///
///   Combined blocked data with per-row data:
///     +----+----+-------------+--------------+------------+----+----+
///     | a0 | b0 | v00 v01 v02 | v03 v04 v05 | v06 v07 ___ | c0 | d0 |
///     | a1 | b1 | v10 v11 v12 | v13 v14 v15 | v16 v17 ___ | c1 | d1 |
///     +----+----+-------------+--------------+------------+----+----+
///     | a2 | b2 | v20 v21 v22 | v23 v24 v25 | v26 v27 ___ | c2 | d2 |
///     | a3 | b3 | v30 v31 v32 | v33 v34 v35 | v36 v37 ___ | c3 | d3 |
///     +----+----+-------------+--------------+------------+----+----+
///     | a4 | b4 | v40 v41 v42 | v43 v44 v45 | v46 v47 ___ | c4 | d4 |
///     | __ | __ | ___ ___ ___ | ___ ___ ___ | ___ ___ ___ | __ | __ |
///     +----+----+-------------+--------------+------------+----+----+
///
///   Packed data stream:
///     +-------+-------+-------------------------+-------------------------+-------------------------+-------+-------+
///     | a0 a1 | b0 b1 | v00 v01 v02 v10 v11 v12 | v03 v04 v05 v13 v14 v15 | v06 v07  0  v16 v17  0  | c0 c1 | d0 d1 |
///     +-------+-------+-------------------------+-------------------------+-------------------------+-------+-------+
///     | a2 a3 | b2 b3 | v20 v21 v22 v30 v31 v32 | v23 v24 v25 v33 v34 v35 | v26 v27  0  v36 v37  0  | c2 c3 | d2 d3 |
///     +-------+-------+-------------------------+-------------------------+-------------------------+-------+-------+
///     | a4  0 | b4  0 | v40 v41 v42  0   0   0  | v43 v44 v45  0   0   0  | v46 v47  0   0   0   0  | c4  0 | d4  0 |
///     +-------+-------+-------------------------+-------------------------+-------------------------+-------+-------+
///
///   The packed data stream above uses default interleave_width = 1, so columns within each block retain their
///   original order. Sub-byte data can instead be interleaved before packing into blocks. Each group contains
///   (8 / bits per value) * interleave_width values. The column order within a group is:
///     4-bit, interleave_width = 4: 0 4 | 1 5 | 2 6 | 3 7
///     2-bit, interleave_width = 8: 0 8 16 24 | 1 9 17 25 | ... | 7 15 23 31
///   Each vertical bar separates packed bytes.
class Block2dRowFormat : public Format {
public:
    /// Creates a 2D blocked data  with optional per-row values.
    ///
    /// @param[in] block_height The block height.
    /// @param[in] block_width The block width.
    /// @param[in] width_align The input data is padded so that the width is multiple of this value
    ///                        before the data is packed. This value must be divisible by block width.
    /// @param[in] pad_right_same Right padding with the last element instead of 0.
    /// @param[in] dtype The data type.
    /// @param[in] pre_dtypes The data type of each prefix per-row component.
    /// @param[in] post_dtypes The data type of each postfix per-row component.
    /// @param[in] block_length Number of K values sharing the per-row components. A value of 0 means the full row.
    /// @param[in] pad_value Value used for padding, or no value to pad with 0.
    /// @param[in] pad_bottom_first Whether bottom data padding repeats the first row of the final block.
    /// @param[in] row_pre_dtypes Types of components preceding all K blocks in a block row.
    /// @param[in] row_post_dtypes Types of components following all K blocks in a block row.
    /// @param[in] interleave_width Distance between source values packed into each byte.
    ///                             A value of 1 preserves adjacent values. Other values require 4-bit or 2-bit data.
    /// @param[in] pad_bottom_same Bottom padding repeats the last row, including all components, instead of 0.
    /// @param[in] trailing_block_components Whether the block postfix components of all K blocks follow
    ///                                      all K blocks of data in each block row.
    Block2dRowFormat(
        size_t block_height, size_t block_width, size_t width_align, bool pad_right_same, DataType dtype,
        Span<const DataType> pre_dtypes, Span<const DataType> post_dtypes, size_t block_length = 0,
        std::optional<double> pad_value = std::nullopt, bool pad_bottom_first = false,
        Span<const DataType> row_pre_dtypes = {}, Span<const DataType> row_post_dtypes = {},
        size_t interleave_width = 1, bool pad_bottom_same = false, bool trailing_block_components = false) :
        m_block_height(block_height),
        m_block_width(block_width),
        m_width_align(width_align),
        m_pad_right_same(pad_right_same),
        m_dtype(dtype),
        m_pre_dtypes(pre_dtypes.begin(), pre_dtypes.end()),
        m_post_dtypes(post_dtypes.begin(), post_dtypes.end()),
        m_block_length(block_length),
        m_pad_value(pad_value),
        m_pad_bottom_first(pad_bottom_first),
        m_row_pre_dtypes(row_pre_dtypes.begin(), row_pre_dtypes.end()),
        m_row_post_dtypes(row_post_dtypes.begin(), row_post_dtypes.end()),
        m_interleave_width(interleave_width),
        m_group_width(std::max(size_t{1}, 8 / data_type_size_in_bits(dtype)) * interleave_width),
        m_pad_bottom_same(pad_bottom_same),
        m_trailing_block_components(trailing_block_components) {
        KAI_TEST_ASSERT(width_align % block_width == 0);
        KAI_TEST_ASSERT(block_height * block_width * data_type_size_in_bits(dtype) % 8 == 0);
        KAI_TEST_ASSERT(block_length == 0 || block_length % block_width == 0);
        KAI_TEST_ASSERT(block_length == 0 || !pre_dtypes.empty() || !post_dtypes.empty());
        KAI_TEST_ASSERT(!pad_right_same || !pad_value.has_value());
        KAI_TEST_ASSERT(!pad_bottom_first || !pad_bottom_same);
        KAI_TEST_ASSERT(interleave_width > 0);
        KAI_TEST_ASSERT(interleave_width == 1 || dtype == DataType::I4 || dtype == DataType::U2);
        KAI_TEST_ASSERT(interleave_width == 1 || width_align % m_group_width == 0);
        KAI_TEST_ASSERT(interleave_width == 1 || block_length == 0 || block_length % m_group_width == 0);
        KAI_TEST_ASSERT(!trailing_block_components || (block_length != 0 && pre_dtypes.empty()));

        for (const DataType pre_dtype : pre_dtypes) {
            KAI_TEST_ASSERT(data_type_size_in_bits(pre_dtype) % 8 == 0);
        }

        for (const DataType post_dtype : post_dtypes) {
            KAI_TEST_ASSERT(data_type_size_in_bits(post_dtype) % 8 == 0);
        }
        for (const DataType row_dtype : row_pre_dtypes) {
            KAI_TEST_ASSERT(data_type_size_in_bits(row_dtype) % 8 == 0);
        }
        for (const DataType row_dtype : row_post_dtypes) {
            KAI_TEST_ASSERT(data_type_size_in_bits(row_dtype) % 8 == 0);
        }
    }

    [[nodiscard]] std::string uid() const override;
    [[nodiscard]] size_t compute_offset(Shape shape, Span<const size_t> indices) const override;
    [[nodiscard]] size_t compute_size(Shape shape) const override;
    [[nodiscard]] Buffer generate(Shape shape, const GeneratorFn& generator) const override;
    [[nodiscard]] Buffer pack(Shape shape, Span<const Span<const std::byte>> buffers) const override;
    [[nodiscard]] bool compare(
        Shape shape, Span<const size_t> tile_coords, Shape tile_shape, Span<const std::byte> imp_buffer,
        Span<const std::byte> ref_buffer, MismatchHandler& handler) const override;
    void print(std::ostream& os, Shape shape, Span<const std::byte> data) const override;
    [[nodiscard]] bool operator==(const Format& other) const override;

private:
    size_t m_block_height;
    size_t m_block_width;
    size_t m_width_align;
    bool m_pad_right_same;
    DataType m_dtype;
    std::vector<DataType> m_pre_dtypes;
    std::vector<DataType> m_post_dtypes;
    size_t m_block_length;
    std::optional<double> m_pad_value;
    bool m_pad_bottom_first;
    std::vector<DataType> m_row_pre_dtypes;
    std::vector<DataType> m_row_post_dtypes;
    size_t m_interleave_width;
    const size_t m_group_width;
    bool m_pad_bottom_same;
    bool m_trailing_block_components;
};

}  // namespace kai::test
