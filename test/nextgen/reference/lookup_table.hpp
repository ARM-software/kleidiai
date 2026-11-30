//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "test/common/buffer.hpp"
#include "test/common/data_type.hpp"
#include "test/nextgen/common/shape.hpp"

namespace kai::test {

/// Replaces each input index with the corresponding lookup-table value.
///
/// @param[in] shape The shape of the input indices.
/// @param[in] indices The input index data.
/// @param[in] table The lookup-table data.
///
/// @return The looked-up values in the lookup-table data type.
using LookupTableFn = Buffer (*)(Shape shape, Span<const std::byte> indices, Span<const std::byte> table);

/// Creates a table-lookup operator.
///
/// @param[in] index_dtype The lookup-table index data type.
/// @param[in] value_dtype The lookup-table value data type.
///
/// @return The function pointer.
[[nodiscard]] LookupTableFn make_table_lookup(DataType index_dtype, DataType value_dtype);

}  // namespace kai::test
