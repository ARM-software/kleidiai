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

    KAI_ASM_CODE(a64_transpose_interleave_16_1x8)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_transpose_interleave_16_1x8)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_transpose_interleave_16_1x8)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_transpose_interleave_16_1x8)
    stp x19, x20, [sp, -48]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    mov x6, #0x10
    movi v16.16b, #0
    add SP, SP, #-0x20
    str q16, [SP, #0]
    str q16, [SP, #0x10]
    mov x24, SP
    mov x5, x4
    mov x23, x4
    add x5, x5, #0x7
    bfm x5, XZR, #0, #0x2  // bfc x5, #0, #0x3
    mul x22, x5, x6
    cbz x4, label_11
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x21, x1
    mov x4, #0x20
    cmp x23, #0x7
    mov x20, x2
    mov x19, x0
    add x17, x21, x3
    add x16, x17, x3
    csel x15, x4, XZR, GT
    add x14, x16, x3
    csel x13, x4, XZR, GE
    add x12, x14, x3
    add x11, x12, x3
    add x10, x11, x3
    add x9, x10, x3
    add x1, x9, x3
    csel x9, x9, x24, GT
    csel x10, x10, x24, GE
    cmp x23, #0x5
    csel x11, x11, x24, GT
    csel x8, x4, XZR, GT
    csel x12, x12, x24, GE
    csel x7, x4, XZR, GE
    cmp x23, #0x3
    csel x14, x14, x24, GT
    csel x6, x4, XZR, GT
    csel x16, x16, x24, GE
    csel x5, x4, XZR, GE
    cmp x23, #0x1
    csel x17, x17, x24, GT
    csel x4, x4, XZR, GT
    cmp x20, #0x20
    blt label_3
KAI_ASM_LABEL(label_2)  // Main row loop: Unroll column loop
    ldr q24, [x21], #0x10
    ldr q0, [x17, #0]
    sub x20, x20, #0x20
    ldr q31, [x16, #0]
    ldr q30, [x14, #0]
    cmp x20, #0x20
    ldr q23, [x12, #0]
    ldr q29, [x11, #0]
    ldr q22, [x10, #0]
    ldr q21, [x9, #0]
    ldr q28, [x21], #0x10
    ldr q4, [x17, #0x10]
    add x17, x17, x4
    ldr q27, [x16, #0x10]
    ldr q20, [x14, #0x10]
    zip1 v3.16b, v24.16b, v23.16b
    zip1 v2.16b, v0.16b, v29.16b
    ldr q19, [x12, #0x10]
    ldr q18, [x11, #0x10]
    zip1 v26.16b, v31.16b, v22.16b
    zip1 v25.16b, v30.16b, v21.16b
    ldr q17, [x10, #0x10]
    ldr q16, [x9, #0x10]
    zip2 v24.16b, v24.16b, v23.16b
    zip2 v23.16b, v31.16b, v22.16b
    zip2 v22.16b, v0.16b, v29.16b
    zip2 v21.16b, v30.16b, v21.16b
    add x16, x16, x5
    add x14, x14, x6
    zip1 v0.16b, v28.16b, v19.16b
    zip1 v31.16b, v4.16b, v18.16b
    add x12, x12, x7
    add x11, x11, x8
    zip1 v30.16b, v27.16b, v17.16b
    zip1 v29.16b, v20.16b, v16.16b
    add x10, x10, x13
    add x9, x9, x15
    zip2 v1.16b, v28.16b, v19.16b
    zip2 v28.16b, v27.16b, v17.16b
    zip2 v27.16b, v4.16b, v18.16b
    zip2 v20.16b, v20.16b, v16.16b
    zip1 v19.16b, v3.16b, v26.16b
    zip1 v18.16b, v2.16b, v25.16b
    zip2 v17.16b, v3.16b, v26.16b
    zip2 v16.16b, v2.16b, v25.16b
    zip1 v26.16b, v24.16b, v23.16b
    zip1 v25.16b, v22.16b, v21.16b
    zip2 v24.16b, v24.16b, v23.16b
    zip2 v23.16b, v22.16b, v21.16b
    zip1 v22.16b, v0.16b, v30.16b
    zip1 v21.16b, v31.16b, v29.16b
    zip2 v0.16b, v0.16b, v30.16b
    zip2 v31.16b, v31.16b, v29.16b
    zip1 v30.16b, v1.16b, v28.16b
    zip1 v29.16b, v27.16b, v20.16b
    zip2 v28.16b, v1.16b, v28.16b
    zip2 v27.16b, v27.16b, v20.16b
    zip1 v20.16b, v19.16b, v18.16b
    zip2 v19.16b, v19.16b, v18.16b
    zip1 v18.16b, v17.16b, v16.16b
    zip2 v17.16b, v17.16b, v16.16b
    zip1 v16.16b, v26.16b, v25.16b
    zip2 v26.16b, v26.16b, v25.16b
    zip1 v25.16b, v24.16b, v23.16b
    zip2 v24.16b, v24.16b, v23.16b
    str q20, [x19, #0]
    str q19, [x19, #0x10]
    zip1 v23.16b, v22.16b, v21.16b
    zip2 v22.16b, v22.16b, v21.16b
    str q18, [x19, #0x20]
    zip1 v21.16b, v0.16b, v31.16b
    zip2 v20.16b, v0.16b, v31.16b
    str q17, [x19, #0x30]
    zip1 v19.16b, v30.16b, v29.16b
    zip2 v18.16b, v30.16b, v29.16b
    str q16, [x19, #0x40]
    zip1 v17.16b, v28.16b, v27.16b
    zip2 v16.16b, v28.16b, v27.16b
    str q26, [x19, #0x50]
    str q25, [x19, #0x60]
    str q24, [x19, #0x70]
    add x19, x19, x22
    str q23, [x19, #0]
    str q22, [x19, #0x10]
    str q21, [x19, #0x20]
    str q20, [x19, #0x30]
    str q19, [x19, #0x40]
    str q18, [x19, #0x50]
    str q17, [x19, #0x60]
    str q16, [x19, #0x70]
    add x19, x19, x22
    bge label_2
KAI_ASM_LABEL(label_3)  // Main row loop: Unroll column loop skip
    cmp x20, #0x10
    blt label_5
KAI_ASM_LABEL(label_4)  // Main row loop: Column loop
    ldr q24, [x21], #0x10
    ldr q25, [x17], #0x10
    sub x20, x20, #0x10
    ldr q23, [x16], #0x10
    ldr q22, [x14], #0x10
    cmp x20, #0x10
    ldr q18, [x12], #0x10
    ldr q17, [x11], #0x10
    ldr q21, [x10], #0x10
    ldr q16, [x9], #0x10
    zip1 v20.16b, v24.16b, v18.16b
    zip1 v19.16b, v25.16b, v17.16b
    zip2 v24.16b, v24.16b, v18.16b
    zip2 v25.16b, v25.16b, v17.16b
    zip1 v18.16b, v23.16b, v21.16b
    zip1 v17.16b, v22.16b, v16.16b
    zip2 v23.16b, v23.16b, v21.16b
    zip2 v16.16b, v22.16b, v16.16b
    zip1 v22.16b, v20.16b, v18.16b
    zip1 v21.16b, v19.16b, v17.16b
    zip2 v20.16b, v20.16b, v18.16b
    zip2 v19.16b, v19.16b, v17.16b
    zip1 v18.16b, v24.16b, v23.16b
    zip1 v17.16b, v25.16b, v16.16b
    zip2 v24.16b, v24.16b, v23.16b
    zip2 v16.16b, v25.16b, v16.16b
    zip1 v23.16b, v22.16b, v21.16b
    zip2 v22.16b, v22.16b, v21.16b
    zip1 v21.16b, v20.16b, v19.16b
    zip2 v20.16b, v20.16b, v19.16b
    zip1 v19.16b, v18.16b, v17.16b
    zip2 v18.16b, v18.16b, v17.16b
    zip1 v17.16b, v24.16b, v16.16b
    zip2 v16.16b, v24.16b, v16.16b
    str q23, [x19, #0]
    str q22, [x19, #0x10]
    str q21, [x19, #0x20]
    str q20, [x19, #0x30]
    str q19, [x19, #0x40]
    str q18, [x19, #0x50]
    str q17, [x19, #0x60]
    str q16, [x19, #0x70]
    add x19, x19, x22
    bge label_4
KAI_ASM_LABEL(label_5)  // Main row loop: Column loop skip
    cbz x20, label_10
    cmp x20, #0x4
    movi v16.16b, #0
    str q16, [x19, #0]
    str q16, [x19, #0x10]
    str q16, [x19, #0x20]
    str q16, [x19, #0x30]
    str q16, [x19, #0x40]
    str q16, [x19, #0x50]
    str q16, [x19, #0x60]
    str q16, [x19, #0x70]
    blt label_7
KAI_ASM_LABEL(label_6)  // Main row loop: width 4 loop: loop
    ldr s23, [x21], #0x4
    ldr s22, [x17], #0x4
    sub x20, x20, #0x4
    ldr s21, [x16], #0x4
    ldr s20, [x14], #0x4
    cmp x20, #0x4
    ldr s18, [x12], #0x4
    ldr s19, [x11], #0x4
    ldr s17, [x10], #0x4
    ldr s16, [x9], #0x4
    zip1 v18.16b, v23.16b, v18.16b
    zip1 v19.16b, v22.16b, v19.16b
    zip1 v17.16b, v21.16b, v17.16b
    zip1 v16.16b, v20.16b, v16.16b
    zip1 v18.16b, v18.16b, v17.16b
    zip1 v16.16b, v19.16b, v16.16b
    zip1 v17.16b, v18.16b, v16.16b
    zip2 v16.16b, v18.16b, v16.16b
    str q17, [x19, #0]
    str q16, [x19, #0x10]
    add x19, x19, #0x20
    bge label_6
KAI_ASM_LABEL(label_7)  // Main row loop: width 4 loop: skip
    cmp x20, #0x1
    blt label_9
KAI_ASM_LABEL(label_8)  // Main row loop: width 1 loop: loop
    ldr b23, [x21], #0x1
    ldr b22, [x17], #0x1
    sub x20, x20, #0x1
    ldr b21, [x16], #0x1
    ldr b20, [x14], #0x1
    cmp x20, #0x1
    ldr b19, [x12], #0x1
    ldr b18, [x11], #0x1
    ldr b17, [x10], #0x1
    ldr b16, [x9], #0x1
    zip1 v19.16b, v23.16b, v19.16b
    zip1 v18.16b, v22.16b, v18.16b
    zip1 v17.16b, v21.16b, v17.16b
    zip1 v16.16b, v20.16b, v16.16b
    zip1 v17.16b, v19.16b, v17.16b
    zip1 v16.16b, v18.16b, v16.16b
    zip1 v16.16b, v17.16b, v16.16b
    str d16, [x19, #0]
    add x19, x19, #0x8
    bge label_8
KAI_ASM_LABEL(label_9)  // Main row loop: width 1 loop: skip
KAI_ASM_LABEL(label_10)  // Main row loop: odd col skip
    sub x23, x23, #0x8
    add x0, x0, #0x80
    cmp x23, #0x1
    bge label_1
KAI_ASM_LABEL(label_11)  // Done
    add SP, SP, #0x20
    ldp x21, x22, [sp, 16]
    ldp x23, x24, [sp, 32]
    ldp x19, x20, [sp], 48
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_transpose_interleave_16_1x8)

    KAI_ASM_END
