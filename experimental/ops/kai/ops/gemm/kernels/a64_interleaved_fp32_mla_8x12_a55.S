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

    KAI_ASM_CODE(a64_interleaved_fp32_mla_8x12_a55)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_interleaved_fp32_mla_8x12_a55)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_interleaved_fp32_mla_8x12_a55)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_interleaved_fp32_mla_8x12_a55)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    ldr x14, [x0, #0]
    ldr x13, [x0, #0x20]
    ldr x12, [x0, #0x68]
    cbz x14, label_9
    ldr x1, [x0, #0x60]
    cmp x1, #0
    cset x11, NE
KAI_ASM_LABEL(label_1)  // Height loop
    ldr x10, [x0, #0x8]
    mov x9, x13
    ldr x8, [x0, #0x30]
KAI_ASM_LABEL(label_2)  // Width loop
    ldr q4, [x8, #0]
    mov x13, x9
    ldr q5, [x8, #0x10]
    movi v8.16b, #0
    ldr q6, [x8, #0x20]
    movi v9.16b, #0
    ldr q0, [x13, #0]
    movi v10.16b, #0
    ldr q1, [x13, #0x10]
    movi v11.16b, #0
    ldr x7, [x0, #0x10]
    movi v12.16b, #0
    prfm pldl1keep, [x13, #0]
    movi v13.16b, #0
    prfm pldl1keep, [x8, #0]
    movi v14.16b, #0
    sub x7, x7, #0x1
    prfm pldl1keep, [x8, #0x40]
    cmp x7, #0x4
    prfm pldl1keep, [x13, #0x40]
    prfm pldl1keep, [x8, #0x80]
    movi v15.16b, #0
    prfm pldl1keep, [x13, #0x80]
    movi v16.16b, #0
    prfm pldl1keep, [x8, #0xc0]
    movi v17.16b, #0
    prfm pldl1keep, [x8, #0x100]
    movi v18.16b, #0
    prfm pldl1keep, [x13, #0xc0]
    movi v19.16b, #0
    prfm pldl1keep, [x8, #0x140]
    movi v20.16b, #0
    movi v21.16b, #0
    movi v22.16b, #0
    movi v23.16b, #0
    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    movi v28.16b, #0
    movi v29.16b, #0
    movi v30.16b, #0
    movi v31.16b, #0
    blt label_4
KAI_ASM_LABEL(label_3)  // main loop head
    ldr d2, [x13, #0x20]
    fmla v8.4s, v4.4s, v0.s[0]
    ldr d3, [x13, #0x30]
    fmla v11.4s, v4.4s, v0.s[1]
    ldr d7, [x8, #0x30]
    fmla v14.4s, v4.4s, v0.s[2]
    ldr x4, [x13, #0x28]
    fmla v17.4s, v4.4s, v0.s[3]
    ldr x3, [x13, #0x38]
    fmla v20.4s, v4.4s, v1.s[0]
    ldr x2, [x8, #0x38]
    fmla v23.4s, v4.4s, v1.s[1]
    fmla v26.4s, v4.4s, v1.s[2]
    ldr x1, [x8, #0x48]
    fmla v29.4s, v4.4s, v1.s[3]
    ldr d4, [x8, #0x40]
    fmla v9.4s, v5.4s, v0.s[0]
    mov v2.d[1], x4
    fmla v12.4s, v5.4s, v0.s[1]
    mov v3.d[1], x3
    fmla v15.4s, v5.4s, v0.s[2]
    mov v7.d[1], x2
    fmla v18.4s, v5.4s, v0.s[3]
    mov v4.d[1], x1
    fmla v21.4s, v5.4s, v1.s[0]
    ldr x4, [x8, #0x58]
    fmla v24.4s, v5.4s, v1.s[1]
    ldr x3, [x13, #0x48]
    fmla v27.4s, v5.4s, v1.s[2]
    ldr x2, [x13, #0x58]
    fmla v30.4s, v5.4s, v1.s[3]
    ldr d5, [x8, #0x50]
    fmla v10.4s, v6.4s, v0.s[0]
    ldr x1, [x8, #0x68]
    fmla v13.4s, v6.4s, v0.s[1]
    ldr x6, [x8, #0x78]
    fmla v16.4s, v6.4s, v0.s[2]
    mov v5.d[1], x4
    fmla v19.4s, v6.4s, v0.s[3]
    ldr d0, [x13, #0x40]
    fmla v22.4s, v6.4s, v1.s[0]
    ldr x5, [x8, #0x88]
    fmla v25.4s, v6.4s, v1.s[1]
    ldr x4, [x13, #0x68]
    fmla v28.4s, v6.4s, v1.s[2]
    mov v0.d[1], x3
    fmla v31.4s, v6.4s, v1.s[3]
    ldr d1, [x13, #0x50]
    ldr d6, [x8, #0x60]
    fmla v8.4s, v7.4s, v2.s[0]
    fmla v11.4s, v7.4s, v2.s[1]
    ldr x3, [x13, #0x78]
    fmla v14.4s, v7.4s, v2.s[2]
    mov v1.d[1], x2
    fmla v17.4s, v7.4s, v2.s[3]
    mov v6.d[1], x1
    fmla v20.4s, v7.4s, v3.s[0]
    ldr x2, [x8, #0x98]
    fmla v23.4s, v7.4s, v3.s[1]
    ldr x1, [x8, #0xa8]
    fmla v26.4s, v7.4s, v3.s[2]
    prfm pldl1keep, [x13, #0x100]
    fmla v29.4s, v7.4s, v3.s[3]
    ldr d7, [x8, #0x70]
    fmla v9.4s, v4.4s, v2.s[0]
    prfm pldl1keep, [x8, #0x180]
    fmla v12.4s, v4.4s, v2.s[1]
    prfm pldl1keep, [x8, #0x1c0]
    fmla v15.4s, v4.4s, v2.s[2]
    mov v7.d[1], x6
    fmla v18.4s, v4.4s, v2.s[3]
    ldr x6, [x8, #0xb8]
    fmla v21.4s, v4.4s, v3.s[0]
    prfm pldl1keep, [x13, #0x140]
    fmla v24.4s, v4.4s, v3.s[1]
    prfm pldl1keep, [x8, #0x200]
    fmla v27.4s, v4.4s, v3.s[2]
    sub x7, x7, #0x4
    fmla v30.4s, v4.4s, v3.s[3]
    ldr d4, [x8, #0x80]
    fmla v10.4s, v5.4s, v2.s[0]
    cmp x7, #0x4
    fmla v13.4s, v5.4s, v2.s[1]
    fmla v16.4s, v5.4s, v2.s[2]
    mov v4.d[1], x5
    fmla v19.4s, v5.4s, v2.s[3]
    ldr d2, [x13, #0x60]
    fmla v22.4s, v5.4s, v3.s[0]
    fmla v25.4s, v5.4s, v3.s[1]
    fmla v28.4s, v5.4s, v3.s[2]
    mov v2.d[1], x4
    fmla v31.4s, v5.4s, v3.s[3]
    ldr d3, [x13, #0x70]
    ldr d5, [x8, #0x90]
    fmla v8.4s, v6.4s, v0.s[0]
    fmla v11.4s, v6.4s, v0.s[1]
    add x13, x13, #0x80
    fmla v14.4s, v6.4s, v0.s[2]
    mov v3.d[1], x3
    fmla v17.4s, v6.4s, v0.s[3]
    mov v5.d[1], x2
    fmla v20.4s, v6.4s, v1.s[0]
    ldr x5, [x13, #0x8]
    fmla v23.4s, v6.4s, v1.s[1]
    ldr x4, [x13, #0x18]
    fmla v26.4s, v6.4s, v1.s[2]
    fmla v29.4s, v6.4s, v1.s[3]
    ldr d6, [x8, #0xa0]
    fmla v9.4s, v7.4s, v0.s[0]
    fmla v12.4s, v7.4s, v0.s[1]
    fmla v15.4s, v7.4s, v0.s[2]
    mov v6.d[1], x1
    fmla v18.4s, v7.4s, v0.s[3]
    fmla v21.4s, v7.4s, v1.s[0]
    fmla v24.4s, v7.4s, v1.s[1]
    fmla v27.4s, v7.4s, v1.s[2]
    fmla v30.4s, v7.4s, v1.s[3]
    ldr d7, [x8, #0xb0]
    fmla v10.4s, v4.4s, v0.s[0]
    add x8, x8, #0xc0
    fmla v13.4s, v4.4s, v0.s[1]
    ldr x3, [x8, #0x8]
    fmla v16.4s, v4.4s, v0.s[2]
    ldr x2, [x8, #0x18]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr d0, [x13, #0]
    fmla v22.4s, v4.4s, v1.s[0]
    ldr x1, [x8, #0x28]
    fmla v25.4s, v4.4s, v1.s[1]
    mov v7.d[1], x6
    fmla v28.4s, v4.4s, v1.s[2]
    mov v0.d[1], x5
    fmla v31.4s, v4.4s, v1.s[3]
    ldr d1, [x13, #0x10]
    ldr d4, [x8, #0]
    fmla v8.4s, v5.4s, v2.s[0]
    fmla v11.4s, v5.4s, v2.s[1]
    fmla v14.4s, v5.4s, v2.s[2]
    mov v1.d[1], x4
    fmla v17.4s, v5.4s, v2.s[3]
    mov v4.d[1], x3
    fmla v20.4s, v5.4s, v3.s[0]
    fmla v23.4s, v5.4s, v3.s[1]
    fmla v26.4s, v5.4s, v3.s[2]
    fmla v29.4s, v5.4s, v3.s[3]
    ldr d5, [x8, #0x10]
    fmla v9.4s, v6.4s, v2.s[0]
    fmla v12.4s, v6.4s, v2.s[1]
    fmla v15.4s, v6.4s, v2.s[2]
    mov v5.d[1], x2
    fmla v18.4s, v6.4s, v2.s[3]
    fmla v21.4s, v6.4s, v3.s[0]
    fmla v24.4s, v6.4s, v3.s[1]
    fmla v27.4s, v6.4s, v3.s[2]
    fmla v30.4s, v6.4s, v3.s[3]
    ldr d6, [x8, #0x20]
    fmla v10.4s, v7.4s, v2.s[0]
    fmla v13.4s, v7.4s, v2.s[1]
    mov v6.d[1], x1
    fmla v16.4s, v7.4s, v2.s[2]
    fmla v19.4s, v7.4s, v2.s[3]
    fmla v22.4s, v7.4s, v3.s[0]
    fmla v25.4s, v7.4s, v3.s[1]
    fmla v28.4s, v7.4s, v3.s[2]
    fmla v31.4s, v7.4s, v3.s[3]
    bge label_3
KAI_ASM_LABEL(label_4)  // main loop skip
    add x13, x13, #0x20
    add x8, x8, #0x30
    fmla v8.4s, v4.4s, v0.s[0]
    fmla v11.4s, v4.4s, v0.s[1]
    fmla v14.4s, v4.4s, v0.s[2]
    fmla v17.4s, v4.4s, v0.s[3]
    fmla v20.4s, v4.4s, v1.s[0]
    fmla v23.4s, v4.4s, v1.s[1]
    fmla v26.4s, v4.4s, v1.s[2]
    fmla v29.4s, v4.4s, v1.s[3]
    fmla v9.4s, v5.4s, v0.s[0]
    fmla v12.4s, v5.4s, v0.s[1]
    fmla v15.4s, v5.4s, v0.s[2]
    fmla v18.4s, v5.4s, v0.s[3]
    fmla v21.4s, v5.4s, v1.s[0]
    fmla v24.4s, v5.4s, v1.s[1]
    fmla v27.4s, v5.4s, v1.s[2]
    fmla v30.4s, v5.4s, v1.s[3]
    fmla v10.4s, v6.4s, v0.s[0]
    fmla v13.4s, v6.4s, v0.s[1]
    fmla v16.4s, v6.4s, v0.s[2]
    fmla v19.4s, v6.4s, v0.s[3]
    fmla v22.4s, v6.4s, v1.s[0]
    fmla v25.4s, v6.4s, v1.s[1]
    fmla v28.4s, v6.4s, v1.s[2]
    fmla v31.4s, v6.4s, v1.s[3]
    cbz x7, label_6
KAI_ASM_LABEL(label_5)  // odd loop
    ldr q0, [x13, #0]
    subs x7, x7, #0x1
    ldr q1, [x13, #0x10]
    add x13, x13, #0x20
    ldr q7, [x8, #0]
    ldr q4, [x8, #0x10]
    ldr q5, [x8, #0x20]
    add x8, x8, #0x30
    fmla v8.4s, v7.4s, v0.s[0]
    fmla v11.4s, v7.4s, v0.s[1]
    fmla v14.4s, v7.4s, v0.s[2]
    fmla v17.4s, v7.4s, v0.s[3]
    fmla v20.4s, v7.4s, v1.s[0]
    fmla v23.4s, v7.4s, v1.s[1]
    fmla v26.4s, v7.4s, v1.s[2]
    fmla v29.4s, v7.4s, v1.s[3]
    fmla v9.4s, v4.4s, v0.s[0]
    fmla v12.4s, v4.4s, v0.s[1]
    fmla v15.4s, v4.4s, v0.s[2]
    fmla v18.4s, v4.4s, v0.s[3]
    fmla v21.4s, v4.4s, v1.s[0]
    fmla v24.4s, v4.4s, v1.s[1]
    fmla v27.4s, v4.4s, v1.s[2]
    fmla v30.4s, v4.4s, v1.s[3]
    fmla v10.4s, v5.4s, v0.s[0]
    fmla v13.4s, v5.4s, v0.s[1]
    fmla v16.4s, v5.4s, v0.s[2]
    fmla v19.4s, v5.4s, v0.s[3]
    fmla v22.4s, v5.4s, v1.s[0]
    fmla v25.4s, v5.4s, v1.s[1]
    fmla v28.4s, v5.4s, v1.s[2]
    fmla v31.4s, v5.4s, v1.s[3]
    bne label_5
KAI_ASM_LABEL(label_6)  // multiply loop done
    tbz x11, #0, label_7
    ldr q3, [x12, #0]
    ldr q2, [x12, #0x10]
    ldr q1, [x12, #0x20]
    ldr q0, [x12, #0x30]
    fadd v8.4s, v8.4s, v3.4s
    ldr q3, [x12, #0x40]
    fadd v9.4s, v9.4s, v2.4s
    ldr q2, [x12, #0x50]
    fadd v10.4s, v10.4s, v1.4s
    ldr q1, [x12, #0x60]
    fadd v11.4s, v11.4s, v0.4s
    ldr q0, [x12, #0x70]
    fadd v12.4s, v12.4s, v3.4s
    ldr q3, [x12, #0x80]
    fadd v13.4s, v13.4s, v2.4s
    ldr q2, [x12, #0x90]
    fadd v14.4s, v14.4s, v1.4s
    ldr q1, [x12, #0xa0]
    fadd v15.4s, v15.4s, v0.4s
    ldr q0, [x12, #0xb0]
    fadd v16.4s, v16.4s, v3.4s
    ldr q3, [x12, #0xc0]
    fadd v17.4s, v17.4s, v2.4s
    ldr q2, [x12, #0xd0]
    fadd v18.4s, v18.4s, v1.4s
    ldr q1, [x12, #0xe0]
    fadd v19.4s, v19.4s, v0.4s
    ldr q0, [x12, #0xf0]
    fadd v20.4s, v20.4s, v3.4s
    ldr q3, [x12, #0x100]
    fadd v21.4s, v21.4s, v2.4s
    ldr q2, [x12, #0x110]
    fadd v22.4s, v22.4s, v1.4s
    ldr q1, [x12, #0x120]
    fadd v23.4s, v23.4s, v0.4s
    ldr q0, [x12, #0x130]
    fadd v24.4s, v24.4s, v3.4s
    ldr q3, [x12, #0x140]
    fadd v25.4s, v25.4s, v2.4s
    ldr q2, [x12, #0x150]
    fadd v26.4s, v26.4s, v1.4s
    ldr q1, [x12, #0x160]
    fadd v27.4s, v27.4s, v0.4s
    ldr q0, [x12, #0x170]
    fadd v28.4s, v28.4s, v3.4s
    fadd v29.4s, v29.4s, v2.4s
    str q8, [x12, #0]
    fadd v30.4s, v30.4s, v1.4s
    str q9, [x12, #0x10]
    fadd v31.4s, v31.4s, v0.4s
    str q10, [x12, #0x20]
    str q11, [x12, #0x30]
    str q12, [x12, #0x40]
    str q13, [x12, #0x50]
    str q14, [x12, #0x60]
    str q15, [x12, #0x70]
    str q16, [x12, #0x80]
    str q17, [x12, #0x90]
    str q18, [x12, #0xa0]
    str q19, [x12, #0xb0]
    str q20, [x12, #0xc0]
    str q21, [x12, #0xd0]
    str q22, [x12, #0xe0]
    str q23, [x12, #0xf0]
    str q24, [x12, #0x100]
    str q25, [x12, #0x110]
    str q26, [x12, #0x120]
    str q27, [x12, #0x130]
    str q28, [x12, #0x140]
    str q29, [x12, #0x150]
    str q30, [x12, #0x160]
    str q31, [x12, #0x170]
    add x12, x12, #0x180
    b label_8
KAI_ASM_LABEL(label_7)  // No accumulation
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    str q10, [x12, #0x20]
    str q11, [x12, #0x30]
    str q12, [x12, #0x40]
    str q13, [x12, #0x50]
    str q14, [x12, #0x60]
    str q15, [x12, #0x70]
    str q16, [x12, #0x80]
    str q17, [x12, #0x90]
    str q18, [x12, #0xa0]
    str q19, [x12, #0xb0]
    str q20, [x12, #0xc0]
    str q21, [x12, #0xd0]
    str q22, [x12, #0xe0]
    str q23, [x12, #0xf0]
    str q24, [x12, #0x100]
    str q25, [x12, #0x110]
    str q26, [x12, #0x120]
    str q27, [x12, #0x130]
    str q28, [x12, #0x140]
    str q29, [x12, #0x150]
    str q30, [x12, #0x160]
    str q31, [x12, #0x170]
    add x12, x12, #0x180
KAI_ASM_LABEL(label_8)  // Store done
    subs x10, x10, #0xc
    bgt label_2
    subs x14, x14, #0x8
    bgt label_1
KAI_ASM_LABEL(label_9)  // Exit
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_interleaved_fp32_mla_8x12_a55)

    KAI_ASM_END
