//
// SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#include "matmul_test_common.hpp"

#include <sstream>

namespace kai::test {

std::ostream& operator<<(std::ostream& os, const LegacyMatMulShape& shape) {
    return os << "[m=" << shape.m << ", n=" << shape.n << ", k=" << shape.k << "]";
}

void PrintTo(const MatMulClampTestParams& param, std::ostream* os) {
    const auto& [method, shape, portion, bias_mode, clamp_keep_ratio] = param;

    *os << method.name << "__";
    PrintTo(shape, os);
    *os << "__";
    PrintTo(portion, os);
    if (bias_mode == BiasMode::INTERNAL) {
        *os << "__";
        PrintTo(bias_mode, os);
    }
    *os << "__";
    PrintToClamp(clamp_keep_ratio, os);
}

void PrintTo(const LegacyMatMulShape& shape, std::ostream* os) {
    *os << "M_" << shape.m << "__N_" << shape.n << "__K_" << shape.k;
}

void PrintTo(const BiasMode& bias_mode, std::ostream* os) {
    // Preserve legacy test names
    if (bias_mode == BiasMode::INTERNAL) {
        *os << "NullBias";
    }
}

void PrintTo(const MatrixPortion& portion, std::ostream* os) {
    *os << "Portion__R_" << static_cast<int>(portion.start_row() * 1000)  //
        << "__C_" << static_cast<int>(portion.start_col() * 1000)         //
        << "__H_" << static_cast<int>(portion.height() * 1000)            //
        << "__W_" << static_cast<int>(portion.width() * 1000);
}

void PrintToClamp(const std::optional<float>& clamp_keep_ratio, std::ostream* os) {
    *os << "clamp_keep_ratio_"
        << (clamp_keep_ratio.has_value() ? std::to_string(static_cast<int>(clamp_keep_ratio.value() * 100))
                                         : "noclamp");
}

std::string test_description(
    const std::string_view& name, const LegacyMatMulShape& shape, const MatrixPortion& portion, bool bias,
    std::optional<float> clamp_keep_ratio) {
    std::ostringstream os;

    os << name << "__";
    PrintTo(shape, &os);
    os << "__";
    PrintTo(portion, &os);
    if (bias) {
        os << "__Bias";
    }
    os << "__";
    PrintToClamp(clamp_keep_ratio, &os);

    return os.str();
}

}  // namespace kai::test
