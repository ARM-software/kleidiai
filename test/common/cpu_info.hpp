//
// SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
//
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "test/common/predicate_utils.hpp"

namespace kai::test {

/// Returns a value indicating whether the current CPU supports FEAT_AdvSIMD.
bool cpu_has_advsimd();

/// Returns a value indicating whether the current CPU supports FEAT_DotProd.
bool cpu_has_dotprod();

/// Returns a value indicating whether the current CPU supports FEAT_DotProd and FEAT_FP16.
bool cpu_has_dotprod_and_fp16();

/// Returns a value indicating whether the current CPU supports FEAT_I8MM.
bool cpu_has_i8mm();

/// Returns a value indicating whether the current CPU supports FEAT_I8MM and FEAT_FP16.
bool cpu_has_i8mm_and_fp16();

/// Returns a value indicating whether the current CPU supports FEAT_FP16.
bool cpu_has_fp16();

/// Returns a value indicating whether the current CPU supports FEAT_BF16.
bool cpu_has_bf16();

/// Returns a value indicating whether the current CPU supports FEAT_SVE.
bool cpu_has_sve();

/// Returns a value indicating whether the current CPU supports FEAT_SVE and FEAT_I8MM.
bool cpu_has_svei8mm();

/// Returns a value indicating whether the current CPU supports FEAT_SVE and FEAT_BF16.
bool cpu_has_svebf16();

/// Returns whether SVE is available and the current vector length equals VlBits.
template <size_t VlBits>
bool cpu_has_sve_vl();

/// Returns a value indicating whether the current CPU supports FEAT_SVE2.
bool cpu_has_sve2();

/// Returns a value indicating whether the current CPU supports FEAT_SVE2.1.
bool cpu_has_sve2p1();

/// Returns a value indicating whether the current CPU supports FEAT_SME.
bool cpu_has_sme();

/// Returns whether SME is available and the current streaming vector length equals VlBits.
template <size_t VlBits>
bool cpu_has_sme_vl();

/// Returns whether SME is available and the current streaming vector length is at least VlBits.
template <size_t VlBits>
bool cpu_has_sme_vl_minimum();

/// Returns a value indicating whether the current CPU supports FEAT_SME2.
bool cpu_has_sme2();

/// Returns a value indicating whether the current CPU supports FEAT_SME2.1.
bool cpu_has_sme2p1();

/// Returns a value indicating whether the current CPU supports FEAT_SME_FA64.
bool cpu_has_sme_fa64();

/// Returns a value indicating whether the current CPU supports FEAT_SSVE_FEXPA.
bool cpu_has_ssve_fexpa();

/// Returns a value indicating whether the current CPU supports the SME FP16-to-FP32 MOPA extension.
bool cpu_has_sme_f16f32();

/// Returns a value indicating whether the current CPU supports FEAT_SME_MOP4.
bool cpu_has_sme_mop4();

/// Returns a value indicating whether the current CPU supports FEAT_BF16 and FEAT_DotProd
bool cpu_has_dotprod_and_bf16();

/// Returns a value indicating whether the current CPU supports FEAT_BF16 and FEAT_I8MM
bool cpu_has_i8mm_and_bf16();

/// Returns a value indicating whether the current CPU supports a set of features
template <bool (*... Pred)()>
bool cpu_check() {
    return all_true<Pred...>();
}

/// Returns a value indicating whether the current CPU supports atleast one of a set of features.
template <bool (*... Pred)()>
bool cpu_check_has_one_of() {
    return (Pred() || ...);
}

}  // namespace kai::test
