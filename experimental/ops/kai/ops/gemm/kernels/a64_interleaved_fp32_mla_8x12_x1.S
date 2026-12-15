//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#if defined(_MSC_VER)
    #define KAI_ASM_GLOBAL(name) GLOBAL name
    #define KAI_ASM_FUNCTION_TYPE(name)
    #define KAI_ASM_FUNCTION_LABEL(name) name PROC
    #define KAI_ASM_FUNCTION_END(name) ENDP

    #define KAI_ASM_CODE(name) AREA name, CODE, READONLY
    #define KAI_ASM_ALIGN
    #define KAI_ASM_LABEL(name) name
    #define KAI_ASM_INST(hex) DCD hex
    #define KAI_ASM_END END
#else
    #if defined(__APPLE__)
        #define KAI_ASM_GLOBAL(name) .globl _##name
        #define KAI_ASM_FUNCTION_TYPE(name)
        #define KAI_ASM_FUNCTION_LABEL(name) _##name:
        #define KAI_ASM_FUNCTION_END(name)
    #else
        #define KAI_ASM_GLOBAL(name) .global name
        #define KAI_ASM_FUNCTION_TYPE(name) .type name, %function
        #define KAI_ASM_FUNCTION_LABEL(name) name:
        #define KAI_ASM_FUNCTION_END(name) .size name, .-name
    #endif

    #define KAI_ASM_CODE(name) .text
    #define KAI_ASM_ALIGN .p2align 4,,11
    #define KAI_ASM_LABEL(name) name:
    #define KAI_ASM_INST(hex) .inst hex
    #define KAI_ASM_END
#endif

    KAI_ASM_CODE(a64_interleaved_fp32_mla_8x12_x1)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_interleaved_fp32_mla_8x12_x1)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_interleaved_fp32_mla_8x12_x1)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_interleaved_fp32_mla_8x12_x1)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    ldr x8, [x0, #0]
    ldr x7, [x0, #0x20]
    ldr x6, [x0, #0x68]
    cbz x8, label_9
    ldr x1, [x0, #0x60]
    cmp x1, #0
    cset x5, NE
KAI_ASM_LABEL(label_1)  // Height loop
    ldr x4, [x0, #0x8]
    ldr x3, [x0, #0x30]
    mov x2, x7
KAI_ASM_LABEL(label_2)  // Width loop
    ldr q2, [x3, #0]
    ldr q3, [x3, #0x10]
    mov x7, x2
    ldr q4, [x3, #0x20]
    ldr x1, [x0, #0x10]
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    ldr q0, [x7, #0]
    ldr q1, [x7, #0x10]
    movi v11.16b, #0
    sub x1, x1, #0x1
    movi v12.16b, #0
    movi v13.16b, #0
    cmp x1, #0x4
    movi v14.16b, #0
    movi v15.16b, #0
    prfm pldl1keep, [x7, #0]
    movi v16.16b, #0
    movi v17.16b, #0
    prfm pldl1keep, [x3, #0]
    movi v18.16b, #0
    movi v19.16b, #0
    prfm pldl1keep, [x3, #0x40]
    movi v20.16b, #0
    movi v21.16b, #0
    prfm pldl1keep, [x7, #0x40]
    movi v22.16b, #0
    movi v23.16b, #0
    prfm pldl1keep, [x3, #0x80]
    movi v24.16b, #0
    movi v25.16b, #0
    prfm pldl1keep, [x7, #0x80]
    movi v26.16b, #0
    movi v27.16b, #0
    prfm pldl1keep, [x3, #0xc0]
    movi v28.16b, #0
    movi v29.16b, #0
    prfm pldl1keep, [x3, #0x100]
    movi v30.16b, #0
    movi v31.16b, #0
    prfm pldl1keep, [x7, #0xc0]
    prfm pldl1keep, [x3, #0x140]
    blt label_4
KAI_ASM_LABEL(label_3)  // main loop head
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    sub x1, x1, #0x4
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    cmp x1, #0x4
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    prfm pldl1keep, [x7, #0x100]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    ldr q2, [x3, #0x30]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    prfm pldl1keep, [x3, #0x180]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    prfm pldl1keep, [x3, #0x1c0]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    prfm pldl1keep, [x7, #0x140]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    ldr q3, [x3, #0x40]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    prfm pldl1keep, [x3, #0x200]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr q0, [x7, #0x20]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    ldr q1, [x7, #0x30]
    ldr q4, [x3, #0x50]
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    ldr q2, [x3, #0x60]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    ldr q3, [x3, #0x70]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr q0, [x7, #0x40]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    ldr q1, [x7, #0x50]
    ldr q4, [x3, #0x80]
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    ldr q2, [x3, #0x90]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    ldr q3, [x3, #0xa0]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr q0, [x7, #0x60]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    ldr q1, [x7, #0x70]
    ldr q4, [x3, #0xb0]
    add x7, x7, #0x80
    add x3, x3, #0xc0
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    ldr q2, [x3, #0]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    ldr q3, [x3, #0x10]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr q0, [x7, #0]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    ldr q1, [x7, #0x10]
    ldr q4, [x3, #0x20]
    bge label_3
KAI_ASM_LABEL(label_4)  // main loop skip
    add x7, x7, #0x20
    add x3, x3, #0x30
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    cbz x1, label_6
KAI_ASM_LABEL(label_5)  // odd loop
    ldr q0, [x7, #0]
    ldr q1, [x7, #0x10]
    subs x1, x1, #0x1
    ldr q5, [x3, #0]
    ldr q6, [x3, #0x10]
    add x7, x7, #0x20
    ldr q7, [x3, #0x20]
    add x3, x3, #0x30
    fmla v8.4s, v5.4s, v0.s[0]
    fmla v11.4s, v5.4s, v0.s[1]
    fmla v14.4s, v5.4s, v0.s[2]
    fmla v17.4s, v5.4s, v0.s[3]
    fmla v20.4s, v5.4s, v1.s[0]
    fmla v23.4s, v5.4s, v1.s[1]
    fmla v26.4s, v5.4s, v1.s[2]
    fmla v29.4s, v5.4s, v1.s[3]
    fmla v9.4s, v6.4s, v0.s[0]
    fmla v12.4s, v6.4s, v0.s[1]
    fmla v15.4s, v6.4s, v0.s[2]
    fmla v18.4s, v6.4s, v0.s[3]
    fmla v21.4s, v6.4s, v1.s[0]
    fmla v24.4s, v6.4s, v1.s[1]
    fmla v27.4s, v6.4s, v1.s[2]
    fmla v30.4s, v6.4s, v1.s[3]
    fmla v10.4s, v7.4s, v0.s[0]
    fmla v13.4s, v7.4s, v0.s[1]
    fmla v16.4s, v7.4s, v0.s[2]
    fmla v19.4s, v7.4s, v0.s[3]
    fmla v22.4s, v7.4s, v1.s[0]
    fmla v25.4s, v7.4s, v1.s[1]
    fmla v28.4s, v7.4s, v1.s[2]
    fmla v31.4s, v7.4s, v1.s[3]
    bne label_5
KAI_ASM_LABEL(label_6)  // multiply loop done
    tbz x5, #0, label_7
    ldr q7, [x6, #0]
    ldr q3, [x6, #0x10]
    ldr q2, [x6, #0x20]
    ldr q1, [x6, #0x30]
    ldr q4, [x6, #0x40]
    ldr q6, [x6, #0x50]
    ldr q0, [x6, #0x60]
    ldr q5, [x6, #0x70]
    fadd v8.4s, v8.4s, v7.4s
    ldr q7, [x6, #0x80]
    fadd v9.4s, v9.4s, v3.4s
    ldr q3, [x6, #0x90]
    fadd v10.4s, v10.4s, v2.4s
    ldr q2, [x6, #0xa0]
    fadd v11.4s, v11.4s, v1.4s
    ldr q1, [x6, #0xb0]
    str q8, [x6, #0]
    ldr q8, [x6, #0xc0]
    str q9, [x6, #0x10]
    ldr q9, [x6, #0xd0]
    fadd v12.4s, v12.4s, v4.4s
    ldr q4, [x6, #0xe0]
    str q10, [x6, #0x20]
    ldr q10, [x6, #0xf0]
    str q11, [x6, #0x30]
    ldr q11, [x6, #0x100]
    fadd v13.4s, v13.4s, v6.4s
    ldr q6, [x6, #0x110]
    str q12, [x6, #0x40]
    ldr q12, [x6, #0x120]
    fadd v14.4s, v14.4s, v0.4s
    ldr q0, [x6, #0x130]
    fadd v15.4s, v15.4s, v5.4s
    ldr q5, [x6, #0x140]
    str q13, [x6, #0x50]
    ldr q13, [x6, #0x150]
    fadd v16.4s, v16.4s, v7.4s
    ldr q7, [x6, #0x160]
    fadd v17.4s, v17.4s, v3.4s
    ldr q3, [x6, #0x170]
    str q14, [x6, #0x60]
    fadd v18.4s, v18.4s, v2.4s
    str q15, [x6, #0x70]
    fadd v19.4s, v19.4s, v1.4s
    fadd v20.4s, v20.4s, v8.4s
    str q16, [x6, #0x80]
    fadd v21.4s, v21.4s, v9.4s
    fadd v22.4s, v22.4s, v4.4s
    str q17, [x6, #0x90]
    fadd v23.4s, v23.4s, v10.4s
    fadd v24.4s, v24.4s, v11.4s
    str q18, [x6, #0xa0]
    fadd v25.4s, v25.4s, v6.4s
    fadd v26.4s, v26.4s, v12.4s
    str q19, [x6, #0xb0]
    fadd v27.4s, v27.4s, v0.4s
    fadd v28.4s, v28.4s, v5.4s
    str q20, [x6, #0xc0]
    fadd v29.4s, v29.4s, v13.4s
    fadd v30.4s, v30.4s, v7.4s
    str q21, [x6, #0xd0]
    fadd v31.4s, v31.4s, v3.4s
    str q22, [x6, #0xe0]
    str q23, [x6, #0xf0]
    str q24, [x6, #0x100]
    str q25, [x6, #0x110]
    str q26, [x6, #0x120]
    str q27, [x6, #0x130]
    str q28, [x6, #0x140]
    str q29, [x6, #0x150]
    str q30, [x6, #0x160]
    str q31, [x6, #0x170]
    add x6, x6, #0x180
    b label_8
KAI_ASM_LABEL(label_7)  // No accumulation
    str q8, [x6, #0]
    str q9, [x6, #0x10]
    str q10, [x6, #0x20]
    str q11, [x6, #0x30]
    str q12, [x6, #0x40]
    str q13, [x6, #0x50]
    str q14, [x6, #0x60]
    str q15, [x6, #0x70]
    str q16, [x6, #0x80]
    str q17, [x6, #0x90]
    str q18, [x6, #0xa0]
    str q19, [x6, #0xb0]
    str q20, [x6, #0xc0]
    str q21, [x6, #0xd0]
    str q22, [x6, #0xe0]
    str q23, [x6, #0xf0]
    str q24, [x6, #0x100]
    str q25, [x6, #0x110]
    str q26, [x6, #0x120]
    str q27, [x6, #0x130]
    str q28, [x6, #0x140]
    str q29, [x6, #0x150]
    str q30, [x6, #0x160]
    str q31, [x6, #0x170]
    add x6, x6, #0x180
KAI_ASM_LABEL(label_8)  // Store done
    subs x4, x4, #0xc
    bgt label_2
    subs x8, x8, #0x8
    bgt label_1
KAI_ASM_LABEL(label_9)  // Exit
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_interleaved_fp32_mla_8x12_x1)

    KAI_ASM_END
