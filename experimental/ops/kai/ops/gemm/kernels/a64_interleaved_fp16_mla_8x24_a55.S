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

    KAI_ASM_CODE(a64_interleaved_fp16_mla_8x24_a55)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_interleaved_fp16_mla_8x24_a55)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_interleaved_fp16_mla_8x24_a55)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_interleaved_fp16_mla_8x24_a55)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    ldr x16, [x0, #0]
    ldr x15, [x0, #0x20]
    ldr x14, [x0, #0x68]
    cbz x16, label_8
    ldr x1, [x0, #0x60]
    cmp x1, #0
    cset x13, NE
KAI_ASM_LABEL(label_1)  // Height loop
    ldr x12, [x0, #0x8]
    mov x11, x15
    ldr x10, [x0, #0x30]
KAI_ASM_LABEL(label_2)  // Width loop
    ldr q2, [x10, #0]
    mov x15, x11
    ldr q3, [x10, #0x10]
    movi v8.16b, #0
    ldr q4, [x10, #0x20]
    movi v9.16b, #0
    ldr q0, [x15, #0]
    movi v10.16b, #0
    ldr x9, [x0, #0x10]
    movi v11.16b, #0
    prfm pldl1keep, [x15, #0]
    movi v12.16b, #0
    prfm pldl1keep, [x10, #0]
    movi v13.16b, #0
    sub x9, x9, #0x1
    prfm pldl1keep, [x10, #0x40]
    cmp x9, #0x2
    movi v14.16b, #0
    prfm pldl1keep, [x10, #0x80]
    movi v15.16b, #0
    movi v16.16b, #0
    movi v17.16b, #0
    movi v18.16b, #0
    movi v19.16b, #0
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
    ldr d1, [x15, #0x10]
    fmla v8.8h, v2.8h, v0.h[0]
    ldr d5, [x10, #0x30]
    fmla v11.8h, v2.8h, v0.h[1]
    ldr d6, [x10, #0x40]
    fmla v14.8h, v2.8h, v0.h[2]
    ldr d7, [x10, #0x50]
    fmla v17.8h, v2.8h, v0.h[3]
    ldr x8, [x15, #0x18]
    fmla v20.8h, v2.8h, v0.h[4]
    ldr x7, [x10, #0x38]
    fmla v23.8h, v2.8h, v0.h[5]
    ldr x6, [x10, #0x48]
    fmla v26.8h, v2.8h, v0.h[6]
    ldr x5, [x10, #0x58]
    fmla v29.8h, v2.8h, v0.h[7]
    prfm pldl1keep, [x15, #0x80]
    add x15, x15, #0x20
    fmla v9.8h, v3.8h, v0.h[0]
    prfm pldl1keep, [x10, #0x100]
    fmla v12.8h, v3.8h, v0.h[1]
    prfm pldl1keep, [x10, #0x140]
    fmla v15.8h, v3.8h, v0.h[2]
    add x10, x10, #0x60
    ldr d2, [x10, #0]
    fmla v18.8h, v3.8h, v0.h[3]
    fmla v21.8h, v3.8h, v0.h[4]
    ldr x4, [x10, #0x8]
    fmla v24.8h, v3.8h, v0.h[5]
    ldr x3, [x10, #0x18]
    fmla v27.8h, v3.8h, v0.h[6]
    ldr x2, [x15, #0x8]
    fmla v30.8h, v3.8h, v0.h[7]
    ldr d3, [x10, #0x10]
    fmla v10.8h, v4.8h, v0.h[0]
    ldr x1, [x10, #0x28]
    fmla v13.8h, v4.8h, v0.h[1]
    mov v1.d[1], x8
    fmla v16.8h, v4.8h, v0.h[2]
    mov v5.d[1], x7
    fmla v19.8h, v4.8h, v0.h[3]
    mov v6.d[1], x6
    fmla v22.8h, v4.8h, v0.h[4]
    mov v7.d[1], x5
    fmla v25.8h, v4.8h, v0.h[5]
    sub x9, x9, #0x2
    fmla v28.8h, v4.8h, v0.h[6]
    cmp x9, #0x2
    fmla v31.8h, v4.8h, v0.h[7]
    ldr d0, [x15, #0]
    ldr d4, [x10, #0x20]
    mov v2.d[1], x4
    mov v3.d[1], x3
    fmla v8.8h, v5.8h, v1.h[0]
    mov v0.d[1], x2
    fmla v11.8h, v5.8h, v1.h[1]
    mov v4.d[1], x1
    fmla v14.8h, v5.8h, v1.h[2]
    fmla v17.8h, v5.8h, v1.h[3]
    fmla v20.8h, v5.8h, v1.h[4]
    fmla v23.8h, v5.8h, v1.h[5]
    fmla v26.8h, v5.8h, v1.h[6]
    fmla v29.8h, v5.8h, v1.h[7]
    fmla v9.8h, v6.8h, v1.h[0]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v15.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v1.h[3]
    fmla v21.8h, v6.8h, v1.h[4]
    fmla v24.8h, v6.8h, v1.h[5]
    fmla v27.8h, v6.8h, v1.h[6]
    fmla v30.8h, v6.8h, v1.h[7]
    fmla v10.8h, v7.8h, v1.h[0]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v16.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v1.h[3]
    fmla v22.8h, v7.8h, v1.h[4]
    fmla v25.8h, v7.8h, v1.h[5]
    fmla v28.8h, v7.8h, v1.h[6]
    fmla v31.8h, v7.8h, v1.h[7]
    bge label_3
KAI_ASM_LABEL(label_4)  // main loop skip
    add x15, x15, #0x10
    add x10, x10, #0x30
    fmla v8.8h, v2.8h, v0.h[0]
    fmla v11.8h, v2.8h, v0.h[1]
    fmla v14.8h, v2.8h, v0.h[2]
    fmla v17.8h, v2.8h, v0.h[3]
    fmla v20.8h, v2.8h, v0.h[4]
    fmla v23.8h, v2.8h, v0.h[5]
    fmla v26.8h, v2.8h, v0.h[6]
    fmla v29.8h, v2.8h, v0.h[7]
    fmla v9.8h, v3.8h, v0.h[0]
    fmla v12.8h, v3.8h, v0.h[1]
    fmla v15.8h, v3.8h, v0.h[2]
    fmla v18.8h, v3.8h, v0.h[3]
    fmla v21.8h, v3.8h, v0.h[4]
    fmla v24.8h, v3.8h, v0.h[5]
    fmla v27.8h, v3.8h, v0.h[6]
    fmla v30.8h, v3.8h, v0.h[7]
    fmla v10.8h, v4.8h, v0.h[0]
    fmla v13.8h, v4.8h, v0.h[1]
    fmla v16.8h, v4.8h, v0.h[2]
    fmla v19.8h, v4.8h, v0.h[3]
    fmla v22.8h, v4.8h, v0.h[4]
    fmla v25.8h, v4.8h, v0.h[5]
    fmla v28.8h, v4.8h, v0.h[6]
    fmla v31.8h, v4.8h, v0.h[7]
    cbz x9, label_5
    ldr q0, [x15, #0]
    add x15, x15, #0x10
    ldr q5, [x10, #0]
    ldr q6, [x10, #0x10]
    ldr q7, [x10, #0x20]
    add x10, x10, #0x30
    fmla v8.8h, v5.8h, v0.h[0]
    fmla v11.8h, v5.8h, v0.h[1]
    fmla v14.8h, v5.8h, v0.h[2]
    fmla v17.8h, v5.8h, v0.h[3]
    fmla v20.8h, v5.8h, v0.h[4]
    fmla v23.8h, v5.8h, v0.h[5]
    fmla v26.8h, v5.8h, v0.h[6]
    fmla v29.8h, v5.8h, v0.h[7]
    fmla v9.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v0.h[1]
    fmla v15.8h, v6.8h, v0.h[2]
    fmla v18.8h, v6.8h, v0.h[3]
    fmla v21.8h, v6.8h, v0.h[4]
    fmla v24.8h, v6.8h, v0.h[5]
    fmla v27.8h, v6.8h, v0.h[6]
    fmla v30.8h, v6.8h, v0.h[7]
    fmla v10.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v0.h[1]
    fmla v16.8h, v7.8h, v0.h[2]
    fmla v19.8h, v7.8h, v0.h[3]
    fmla v22.8h, v7.8h, v0.h[4]
    fmla v25.8h, v7.8h, v0.h[5]
    fmla v28.8h, v7.8h, v0.h[6]
    fmla v31.8h, v7.8h, v0.h[7]
KAI_ASM_LABEL(label_5)  // multiply loop done
    tbz x13, #0, label_6
    ldr q3, [x14, #0]
    ldr q2, [x14, #0x10]
    ldr q1, [x14, #0x20]
    ldr q0, [x14, #0x30]
    fadd v8.8h, v8.8h, v3.8h
    ldr q3, [x14, #0x40]
    fadd v9.8h, v9.8h, v2.8h
    ldr q2, [x14, #0x50]
    fadd v10.8h, v10.8h, v1.8h
    ldr q1, [x14, #0x60]
    fadd v11.8h, v11.8h, v0.8h
    ldr q0, [x14, #0x70]
    fadd v12.8h, v12.8h, v3.8h
    ldr q3, [x14, #0x80]
    fadd v13.8h, v13.8h, v2.8h
    ldr q2, [x14, #0x90]
    fadd v14.8h, v14.8h, v1.8h
    ldr q1, [x14, #0xa0]
    fadd v15.8h, v15.8h, v0.8h
    ldr q0, [x14, #0xb0]
    fadd v16.8h, v16.8h, v3.8h
    ldr q3, [x14, #0xc0]
    fadd v17.8h, v17.8h, v2.8h
    ldr q2, [x14, #0xd0]
    fadd v18.8h, v18.8h, v1.8h
    ldr q1, [x14, #0xe0]
    fadd v19.8h, v19.8h, v0.8h
    ldr q0, [x14, #0xf0]
    fadd v20.8h, v20.8h, v3.8h
    ldr q3, [x14, #0x100]
    fadd v21.8h, v21.8h, v2.8h
    ldr q2, [x14, #0x110]
    fadd v22.8h, v22.8h, v1.8h
    ldr q1, [x14, #0x120]
    fadd v23.8h, v23.8h, v0.8h
    ldr q0, [x14, #0x130]
    fadd v24.8h, v24.8h, v3.8h
    ldr q3, [x14, #0x140]
    fadd v25.8h, v25.8h, v2.8h
    ldr q2, [x14, #0x150]
    fadd v26.8h, v26.8h, v1.8h
    ldr q1, [x14, #0x160]
    fadd v27.8h, v27.8h, v0.8h
    ldr q0, [x14, #0x170]
    fadd v28.8h, v28.8h, v3.8h
    fadd v29.8h, v29.8h, v2.8h
    str q8, [x14, #0]
    fadd v30.8h, v30.8h, v1.8h
    str q9, [x14, #0x10]
    fadd v31.8h, v31.8h, v0.8h
    str q10, [x14, #0x20]
    str q11, [x14, #0x30]
    str q12, [x14, #0x40]
    str q13, [x14, #0x50]
    str q14, [x14, #0x60]
    str q15, [x14, #0x70]
    str q16, [x14, #0x80]
    str q17, [x14, #0x90]
    str q18, [x14, #0xa0]
    str q19, [x14, #0xb0]
    str q20, [x14, #0xc0]
    str q21, [x14, #0xd0]
    str q22, [x14, #0xe0]
    str q23, [x14, #0xf0]
    str q24, [x14, #0x100]
    str q25, [x14, #0x110]
    str q26, [x14, #0x120]
    str q27, [x14, #0x130]
    str q28, [x14, #0x140]
    str q29, [x14, #0x150]
    str q30, [x14, #0x160]
    str q31, [x14, #0x170]
    add x14, x14, #0x180
    b label_7
KAI_ASM_LABEL(label_6)  // No accumulation
    str q8, [x14, #0]
    str q9, [x14, #0x10]
    str q10, [x14, #0x20]
    str q11, [x14, #0x30]
    str q12, [x14, #0x40]
    str q13, [x14, #0x50]
    str q14, [x14, #0x60]
    str q15, [x14, #0x70]
    str q16, [x14, #0x80]
    str q17, [x14, #0x90]
    str q18, [x14, #0xa0]
    str q19, [x14, #0xb0]
    str q20, [x14, #0xc0]
    str q21, [x14, #0xd0]
    str q22, [x14, #0xe0]
    str q23, [x14, #0xf0]
    str q24, [x14, #0x100]
    str q25, [x14, #0x110]
    str q26, [x14, #0x120]
    str q27, [x14, #0x130]
    str q28, [x14, #0x140]
    str q29, [x14, #0x150]
    str q30, [x14, #0x160]
    str q31, [x14, #0x170]
    add x14, x14, #0x180
KAI_ASM_LABEL(label_7)  // Store done
    subs x12, x12, #0x18
    bgt label_2
    subs x16, x16, #0x8
    bgt label_1
KAI_ASM_LABEL(label_8)  // Exit
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_interleaved_fp16_mla_8x24_a55)

    KAI_ASM_END
