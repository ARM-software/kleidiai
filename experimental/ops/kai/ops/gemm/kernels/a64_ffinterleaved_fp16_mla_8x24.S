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

    KAI_ASM_CODE(a64_ffinterleaved_fp16_mla_8x24)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_ffinterleaved_fp16_mla_8x24)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_ffinterleaved_fp16_mla_8x24)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_ffinterleaved_fp16_mla_8x24)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    ldr x11, [x0, #0]
    ldr x10, [x0, #0x20]
    ldr x9, [x0, #0x68]
    cbz x11, label_9
    ldr x1, [x0, #0x60]
    cmp x1, #0
    cset x8, NE
KAI_ASM_LABEL(label_1)  // Height loop
    ldr x1, [x0, #0x30]
    ldr x7, [x0, #0x8]
    mov x6, x10
    mov x5, x1
KAI_ASM_LABEL(label_2)  // Width loop
    mov x4, x5
    ldr x1, [x0, #0x38]
    cmp x7, #0x10
    mov x10, x6
    add x3, x4, x1
    add x2, x3, x1
    add x5, x2, x1
    bgt label_3
    cmp x7, #0x8
    mov x2, x4
    bgt label_3
    mov x3, x4
KAI_ASM_LABEL(label_3)  // B setup done
    ldr q0, [x10, #0]
    ldr q2, [x4, #0]
    movi v8.16b, #0
    ldr q3, [x3, #0]
    ldr q4, [x2, #0]
    movi v9.16b, #0
    ldr x1, [x0, #0x10]
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
    sub x1, x1, #0x1
    movi v16.16b, #0
    movi v17.16b, #0
    cmp x1, #0x2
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
    blt label_5
KAI_ASM_LABEL(label_4)  // main loop head
    ldr q1, [x10, #0x10]
    ldr q5, [x4, #0x10]
    fmla v8.8h, v2.8h, v0.h[0]
    ldr q6, [x3, #0x10]
    ldr q7, [x2, #0x10]
    fmla v11.8h, v2.8h, v0.h[1]
    fmla v14.8h, v2.8h, v0.h[2]
    fmla v17.8h, v2.8h, v0.h[3]
    sub x1, x1, #0x2
    fmla v20.8h, v2.8h, v0.h[4]
    fmla v23.8h, v2.8h, v0.h[5]
    cmp x1, #0x2
    fmla v26.8h, v2.8h, v0.h[6]
    fmla v29.8h, v2.8h, v0.h[7]
    add x10, x10, #0x20
    fmla v9.8h, v3.8h, v0.h[0]
    fmla v12.8h, v3.8h, v0.h[1]
    add x4, x4, #0x20
    ldr q2, [x4, #0]
    fmla v15.8h, v3.8h, v0.h[2]
    fmla v18.8h, v3.8h, v0.h[3]
    fmla v21.8h, v3.8h, v0.h[4]
    fmla v24.8h, v3.8h, v0.h[5]
    add x3, x3, #0x20
    fmla v27.8h, v3.8h, v0.h[6]
    fmla v30.8h, v3.8h, v0.h[7]
    ldr q3, [x3, #0]
    fmla v10.8h, v4.8h, v0.h[0]
    fmla v13.8h, v4.8h, v0.h[1]
    add x2, x2, #0x20
    fmla v16.8h, v4.8h, v0.h[2]
    fmla v19.8h, v4.8h, v0.h[3]
    fmla v22.8h, v4.8h, v0.h[4]
    fmla v25.8h, v4.8h, v0.h[5]
    fmla v28.8h, v4.8h, v0.h[6]
    fmla v31.8h, v4.8h, v0.h[7]
    ldr q0, [x10, #0]
    ldr q4, [x2, #0]
    fmla v8.8h, v5.8h, v1.h[0]
    fmla v11.8h, v5.8h, v1.h[1]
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
    bge label_4
KAI_ASM_LABEL(label_5)  // main loop skip
    add x10, x10, #0x10
    add x4, x4, #0x10
    fmla v8.8h, v2.8h, v0.h[0]
    add x3, x3, #0x10
    add x2, x2, #0x10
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
    cbz x1, label_6
    ldr q0, [x10, #0]
    ldr q5, [x4, #0]
    add x10, x10, #0x10
    ldr q6, [x3, #0]
    ldr q7, [x2, #0]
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
KAI_ASM_LABEL(label_6)  // multiply loop done
    tbz x8, #0, label_7
    ldr q7, [x9, #0]
    ldr q3, [x9, #0x10]
    ldr q2, [x9, #0x20]
    ldr q1, [x9, #0x30]
    ldr q4, [x9, #0x40]
    ldr q6, [x9, #0x50]
    ldr q0, [x9, #0x60]
    ldr q5, [x9, #0x70]
    fadd v8.8h, v8.8h, v7.8h
    ldr q7, [x9, #0x80]
    fadd v9.8h, v9.8h, v3.8h
    ldr q3, [x9, #0x90]
    fadd v10.8h, v10.8h, v2.8h
    ldr q2, [x9, #0xa0]
    fadd v11.8h, v11.8h, v1.8h
    ldr q1, [x9, #0xb0]
    str q8, [x9, #0]
    ldr q8, [x9, #0xc0]
    str q9, [x9, #0x10]
    ldr q9, [x9, #0xd0]
    fadd v12.8h, v12.8h, v4.8h
    ldr q4, [x9, #0xe0]
    str q10, [x9, #0x20]
    ldr q10, [x9, #0xf0]
    str q11, [x9, #0x30]
    ldr q11, [x9, #0x100]
    fadd v13.8h, v13.8h, v6.8h
    ldr q6, [x9, #0x110]
    str q12, [x9, #0x40]
    ldr q12, [x9, #0x120]
    fadd v14.8h, v14.8h, v0.8h
    ldr q0, [x9, #0x130]
    fadd v15.8h, v15.8h, v5.8h
    ldr q5, [x9, #0x140]
    str q13, [x9, #0x50]
    ldr q13, [x9, #0x150]
    fadd v16.8h, v16.8h, v7.8h
    ldr q7, [x9, #0x160]
    fadd v17.8h, v17.8h, v3.8h
    ldr q3, [x9, #0x170]
    str q14, [x9, #0x60]
    fadd v18.8h, v18.8h, v2.8h
    str q15, [x9, #0x70]
    fadd v19.8h, v19.8h, v1.8h
    fadd v20.8h, v20.8h, v8.8h
    str q16, [x9, #0x80]
    fadd v21.8h, v21.8h, v9.8h
    fadd v22.8h, v22.8h, v4.8h
    str q17, [x9, #0x90]
    fadd v23.8h, v23.8h, v10.8h
    fadd v24.8h, v24.8h, v11.8h
    str q18, [x9, #0xa0]
    fadd v25.8h, v25.8h, v6.8h
    fadd v26.8h, v26.8h, v12.8h
    str q19, [x9, #0xb0]
    fadd v27.8h, v27.8h, v0.8h
    fadd v28.8h, v28.8h, v5.8h
    str q20, [x9, #0xc0]
    fadd v29.8h, v29.8h, v13.8h
    fadd v30.8h, v30.8h, v7.8h
    str q21, [x9, #0xd0]
    fadd v31.8h, v31.8h, v3.8h
    str q22, [x9, #0xe0]
    str q23, [x9, #0xf0]
    str q24, [x9, #0x100]
    str q25, [x9, #0x110]
    str q26, [x9, #0x120]
    str q27, [x9, #0x130]
    str q28, [x9, #0x140]
    str q29, [x9, #0x150]
    str q30, [x9, #0x160]
    str q31, [x9, #0x170]
    add x9, x9, #0x180
    b label_8
KAI_ASM_LABEL(label_7)  // No accumulation
    str q8, [x9, #0]
    str q9, [x9, #0x10]
    str q10, [x9, #0x20]
    str q11, [x9, #0x30]
    str q12, [x9, #0x40]
    str q13, [x9, #0x50]
    str q14, [x9, #0x60]
    str q15, [x9, #0x70]
    str q16, [x9, #0x80]
    str q17, [x9, #0x90]
    str q18, [x9, #0xa0]
    str q19, [x9, #0xb0]
    str q20, [x9, #0xc0]
    str q21, [x9, #0xd0]
    str q22, [x9, #0xe0]
    str q23, [x9, #0xf0]
    str q24, [x9, #0x100]
    str q25, [x9, #0x110]
    str q26, [x9, #0x120]
    str q27, [x9, #0x130]
    str q28, [x9, #0x140]
    str q29, [x9, #0x150]
    str q30, [x9, #0x160]
    str q31, [x9, #0x170]
    add x9, x9, #0x180
KAI_ASM_LABEL(label_8)  // Store done
    subs x7, x7, #0x18
    bgt label_2
    subs x11, x11, #0x8
    bgt label_1
KAI_ASM_LABEL(label_9)  // Exit
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_ffinterleaved_fp16_mla_8x24)

    KAI_ASM_END
