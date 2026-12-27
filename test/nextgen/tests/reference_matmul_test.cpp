//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstddef>

#include "test/common/buffer.hpp"
#include "test/common/data_type.hpp"
#include "test/common/memory.hpp"
#include "test/nextgen/reference/matmul.hpp"

namespace kai::test {
namespace {

/// Stores a literal matrix in the requested type, with each row starting on a byte boundary.
template <size_t Rows, size_t Cols>
Buffer make_matrix(DataType dtype, const double (&values)[Rows][Cols]) {
    const size_t stride = data_type_array_size_in_bytes(dtype, Cols);
    // Leaves nonzero padding in the unused high nibble of odd-width 4-bit rows.
    Buffer data(Rows * stride, 0xA5);
    for (size_t row = 0; row < Rows; ++row) {
        for (size_t col = 0; col < Cols; ++col) {
            write_array(dtype, data.data() + row * stride, col, values[row][col]);
        }
    }
    return data;
}

/// Compares reference matmul output with independently calculated, literal expected values.
template <size_t M, size_t N, size_t K>
void expect_matmul(
    DataType lhs_dtype, DataType rhs_dtype, DataType acc_dtype, const double (&lhs)[M][K], const double (&rhs_t)[N][K],
    const double (&expected)[M][N]) {
    const Buffer lhs_data = make_matrix(lhs_dtype, lhs);
    const Buffer rhs_data = make_matrix(rhs_dtype, rhs_t);
    const MatMulFn matmul = make_matmul_nt_t(lhs_dtype, rhs_dtype, acc_dtype);
    ASSERT_NE(matmul, nullptr);

    const Buffer actual = matmul(M, N, K, lhs_data, rhs_data);
    ASSERT_EQ(actual.size(), M * data_type_array_size_in_bytes(acc_dtype, N));
    for (size_t row = 0; row < M; ++row) {
        for (size_t col = 0; col < N; ++col) {
            // All expected values are exactly representable in the output type.
            EXPECT_EQ(read_2d(acc_dtype, actual, N, row, col), expected[row][col]) << "row=" << row << ", col=" << col;
        }
    }
}

// LHS is M x K, RHS is stored transposed as N x K, and expected output is M x N.
// The floating-point cases run with both FP32 and FP16 inputs, accumulating to FP32.
class ReferenceMatMulFloatTest : public testing::TestWithParam<DataType> {};

TEST_P(ReferenceMatMulFloatTest, Shape2x2x2) {
    const double lhs[2][2] = {{1.5, -2}, {0.5, 3}};
    const double rhs_t[2][2] = {{2, -0.5}, {-1, 4}};
    const double expected[2][2] = {{4, -9.5}, {-0.5, 11.5}};

    expect_matmul(GetParam(), GetParam(), DataType::FP32, lhs, rhs_t, expected);
}

TEST_P(ReferenceMatMulFloatTest, Shape2x3x5) {
    const double lhs[2][5] = {{1.5, -2, 0.5, 4, -1}, {-0.5, 3, -4, 2, 1.5}};
    const double rhs_t[3][5] = {{2, -1, 0.5, 0, 3}, {-0.5, 2, 4, -1, 0.5}, {1, 0.5, -2, 3, -4}};
    const double expected[2][3] = {{2.25, -7.25, 15.5}, {-1.5, -11, 9}};

    expect_matmul(GetParam(), GetParam(), DataType::FP32, lhs, rhs_t, expected);
}

TEST_P(ReferenceMatMulFloatTest, Shape1x5x6) {
    const double lhs[1][6] = {{2048, 1, -2048, 0.5, -2, 4}};
    const double rhs_t[5][6] = {
        {1, 1, 1, 0, 0, 0}, {-0.5, 2, 0.5, -1, 4, -2},   {0, 0, 0, 2, 0.5, -1},
        {1, 0, 1, 0, 0, 0}, {0.5, -1, -0.5, 2, -1, 0.5},
    };
    // The first result retains 2048 + 1 - 2048, which FP16 accumulation would lose.
    const double expected[1][5] = {{1, -2062.5, -4, 0, 2052}};

    expect_matmul(GetParam(), GetParam(), DataType::FP32, lhs, rhs_t, expected);
}

INSTANTIATE_TEST_SUITE_P(
    InputTypes, ReferenceMatMulFloatTest, testing::Values(DataType::FP32, DataType::FP16),
    [](const testing::TestParamInfo<DataType>& info) { return info.param == DataType::FP32 ? "F32" : "F16"; });

TEST(ReferenceMatMulTest, I32FromI8I8Shape2x2x2) {
    const double lhs[2][2] = {{-128, 127}, {0, -1}};
    const double rhs_t[2][2] = {{127, -128}, {-3, 2}};
    const double expected[2][2] = {{-32512, 638}, {128, -2}};

    expect_matmul(DataType::I8, DataType::I8, DataType::I32, lhs, rhs_t, expected);
}

TEST(ReferenceMatMulTest, I32FromI8I8Shape2x3x5) {
    const double lhs[2][5] = {{-128, 127, 0, -3, 4}, {5, -6, 7, 8, -9}};
    const double rhs_t[3][5] = {{127, -128, 3, 4, -5}, {-2, 0, 6, -7, 8}, {9, -10, 11, 12, 13}};
    const double expected[2][3] = {{-32544, 309, -2406}, {1501, -96, 161}};

    expect_matmul(DataType::I8, DataType::I8, DataType::I32, lhs, rhs_t, expected);
}

TEST(ReferenceMatMulTest, I32FromI8I8Shape1x5x6) {
    const double lhs[1][6] = {{-128, 127, -3, 0, 5, -6}};
    const double rhs_t[5][6] = {
        {1, -1, 2, 3, -4, 5}, {-128, 127, 0, 1, -2, 3}, {0, 0, 0, 0, 0, 0}, {7, 6, 5, 4, 3, 2}, {-1, 2, -3, 4, -5, 6},
    };
    const double expected[1][5] = {{-311, 32485, 0, -146, 330}};

    expect_matmul(DataType::I8, DataType::I8, DataType::I32, lhs, rhs_t, expected);
}

TEST(ReferenceMatMulTest, I32FromI4U4Shape2x2x2) {
    const double lhs[2][2] = {{-8, 7}, {3, -4}};
    const double rhs_t[2][2] = {{15, 8}, {0, 3}};
    const double expected[2][2] = {{-64, 21}, {13, -12}};

    expect_matmul(DataType::I4, DataType::U4, DataType::I32, lhs, rhs_t, expected);
}

TEST(ReferenceMatMulTest, I32FromI4U4Shape2x3x5) {
    const double lhs[2][5] = {{-8, 7, -1, 0, 3}, {2, -3, 4, -5, 6}};
    const double rhs_t[3][5] = {{15, 8, 1, 0, 9}, {2, 15, 8, 3, 0}, {0, 1, 15, 8, 14}};
    const double expected[2][3] = {{-38, 81, 34}, {64, -24, 101}};

    expect_matmul(DataType::I4, DataType::U4, DataType::I32, lhs, rhs_t, expected);
}

TEST(ReferenceMatMulTest, I32FromI4U4Shape1x5x6) {
    const double lhs[1][6] = {{-8, 7, -1, 2, -3, 4}};
    const double rhs_t[5][6] = {
        {15, 8, 1, 2, 3, 4}, {0, 15, 8, 7, 6, 5}, {1, 1, 1, 1, 1, 1}, {8, 9, 10, 11, 12, 13}, {15, 0, 14, 1, 13, 2},
    };
    const double expected[1][5] = {{-54, 113, 1, 27, -163}};

    expect_matmul(DataType::I4, DataType::U4, DataType::I32, lhs, rhs_t, expected);
}

TEST(ReferenceMatMulTest, I32FromU4I4Shape2x2x2) {
    const double lhs[2][2] = {{15, 8}, {0, 3}};
    const double rhs_t[2][2] = {{-8, 7}, {3, -4}};
    const double expected[2][2] = {{-64, 13}, {21, -12}};

    expect_matmul(DataType::U4, DataType::I4, DataType::I32, lhs, rhs_t, expected);
}

TEST(ReferenceMatMulTest, I32FromU4I4Shape2x3x5) {
    const double lhs[2][5] = {{15, 8, 1, 0, 9}, {2, 15, 8, 3, 0}};
    const double rhs_t[3][5] = {{-8, 7, -1, 0, 3}, {2, -3, 4, -5, 6}, {7, -8, 0, 1, -2}};
    const double expected[2][3] = {{-38, 64, 23}, {81, -24, -103}};

    expect_matmul(DataType::U4, DataType::I4, DataType::I32, lhs, rhs_t, expected);
}

TEST(ReferenceMatMulTest, I32FromU4I4Shape1x5x6) {
    const double lhs[1][6] = {{15, 8, 1, 2, 3, 4}};
    const double rhs_t[5][6] = {
        {-8, 7, -1, 2, -3, 4}, {7, -8, 0, 1, -2, 3}, {0, 0, 0, 0, 0, 0}, {-1, -2, -3, -4, -5, -6}, {1, 2, 3, 4, 5, 6},
    };
    const double expected[1][5] = {{-54, 49, 0, -81, 81}};

    expect_matmul(DataType::U4, DataType::I4, DataType::I32, lhs, rhs_t, expected);
}

}  // namespace
}  // namespace kai::test
