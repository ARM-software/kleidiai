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

    KAI_ASM_CODE(a64_transpose_interleave_16_1x4)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_transpose_interleave_16_1x4)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_transpose_interleave_16_1x4)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_transpose_interleave_16_1x4)
    stp x19, x20, [sp, -64]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    str x25, [sp, 48]
    mov x6, #0x10
    movi v16.16b, #0
    add SP, SP, #-0x10
    str q16, [SP, #0]
    mov x25, SP
    mov x5, x4
    mov x24, x4
    add x5, x5, #0x3
    bfm x5, XZR, #0, #0x1  // bfc x5, #0, #0x2
    cmp x24, #0x10
    mul x23, x5, x6
    blt label_9
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x22, x1
    mov x21, x2
    mov x20, x0
    add x19, x22, x3
    add x17, x19, x3
    add x16, x17, x3
    add x15, x16, x3
    cmp x21, #0x10
    add x14, x15, x3
    add x13, x14, x3
    add x12, x13, x3
    add x11, x12, x3
    add x10, x11, x3
    add x9, x10, x3
    add x8, x9, x3
    add x7, x8, x3
    add x6, x7, x3
    add x5, x6, x3
    add x4, x5, x3
    add x1, x4, x3
    blt label_3
KAI_ASM_LABEL(label_2)  // Main row loop: Column loop
    ldr q19, [x22], #0x10
    ldr q18, [x19], #0x10
    sub x21, x21, #0x10
    ldr q17, [x17], #0x10
    ldr q16, [x16], #0x10
    cmp x21, #0x10
    ldr q24, [x15], #0x10
    ldr q23, [x14], #0x10
    ldr q22, [x13], #0x10
    ldr q21, [x12], #0x10
    ldr q30, [x11], #0x10
    ldr q29, [x10], #0x10
    zip1 v3.16b, v19.16b, v17.16b
    zip1 v2.16b, v18.16b, v16.16b
    ldr q28, [x9], #0x10
    ldr q20, [x8], #0x10
    zip2 v1.16b, v19.16b, v17.16b
    zip2 v27.16b, v18.16b, v16.16b
    ldr q19, [x7], #0x10
    ldr q18, [x6], #0x10
    zip1 v26.16b, v24.16b, v22.16b
    zip1 v25.16b, v23.16b, v21.16b
    ldr q17, [x5], #0x10
    ldr q16, [x4], #0x10
    zip2 v24.16b, v24.16b, v22.16b
    zip2 v23.16b, v23.16b, v21.16b
    zip1 v22.16b, v30.16b, v28.16b
    zip1 v21.16b, v29.16b, v20.16b
    zip2 v0.16b, v30.16b, v28.16b
    zip2 v20.16b, v29.16b, v20.16b
    zip1 v31.16b, v19.16b, v17.16b
    zip1 v30.16b, v18.16b, v16.16b
    zip2 v29.16b, v19.16b, v17.16b
    zip2 v28.16b, v18.16b, v16.16b
    zip1 v19.16b, v3.16b, v2.16b
    zip2 v18.16b, v3.16b, v2.16b
    zip1 v17.16b, v1.16b, v27.16b
    zip2 v16.16b, v1.16b, v27.16b
    zip1 v27.16b, v26.16b, v25.16b
    zip2 v26.16b, v26.16b, v25.16b
    zip1 v25.16b, v24.16b, v23.16b
    zip2 v24.16b, v24.16b, v23.16b
    str q19, [x20, #0]
    zip1 v23.16b, v22.16b, v21.16b
    zip2 v22.16b, v22.16b, v21.16b
    str q18, [x20, #0x10]
    zip1 v21.16b, v0.16b, v20.16b
    zip2 v20.16b, v0.16b, v20.16b
    str q17, [x20, #0x20]
    zip1 v19.16b, v31.16b, v30.16b
    zip2 v18.16b, v31.16b, v30.16b
    str q16, [x20, #0x30]
    zip1 v17.16b, v29.16b, v28.16b
    zip2 v16.16b, v29.16b, v28.16b
    str q27, [x20, #0x40]
    str q26, [x20, #0x50]
    str q25, [x20, #0x60]
    str q24, [x20, #0x70]
    str q23, [x20, #0x80]
    str q22, [x20, #0x90]
    str q21, [x20, #0xa0]
    str q20, [x20, #0xb0]
    str q19, [x20, #0xc0]
    str q18, [x20, #0xd0]
    str q17, [x20, #0xe0]
    str q16, [x20, #0xf0]
    add x20, x20, x23
    bge label_2
KAI_ASM_LABEL(label_3)  // Main row loop: Column loop skip
    cbz x21, label_8
    cmp x21, #0x4
    movi v16.16b, #0
    str q16, [x20, #0]
    str q16, [x20, #0x10]
    str q16, [x20, #0x20]
    str q16, [x20, #0x30]
    str q16, [x20, #0x40]
    str q16, [x20, #0x50]
    str q16, [x20, #0x60]
    str q16, [x20, #0x70]
    str q16, [x20, #0x80]
    str q16, [x20, #0x90]
    str q16, [x20, #0xa0]
    str q16, [x20, #0xb0]
    str q16, [x20, #0xc0]
    str q16, [x20, #0xd0]
    str q16, [x20, #0xe0]
    str q16, [x20, #0xf0]
    blt label_5
KAI_ASM_LABEL(label_4)  // Main row loop: width 4 loop: loop
    ldr s23, [x22], #0x4
    ldr s21, [x19], #0x4
    sub x21, x21, #0x4
    ldr s20, [x17], #0x4
    ldr s19, [x16], #0x4
    cmp x21, #0x4
    ldr s22, [x15], #0x4
    ldr s18, [x14], #0x4
    ldr s17, [x13], #0x4
    ldr s16, [x12], #0x4
    ldr s27, [x11], #0x4
    ldr s26, [x10], #0x4
    zip1 v25.16b, v23.16b, v20.16b
    zip1 v21.16b, v21.16b, v19.16b
    ldr s20, [x9], #0x4
    ldr s19, [x8], #0x4
    ldr s24, [x7], #0x4
    ldr s23, [x6], #0x4
    zip1 v22.16b, v22.16b, v17.16b
    zip1 v17.16b, v18.16b, v16.16b
    ldr s18, [x5], #0x4
    ldr s16, [x4], #0x4
    zip1 v21.16b, v25.16b, v21.16b
    zip1 v20.16b, v27.16b, v20.16b
    zip1 v19.16b, v26.16b, v19.16b
    zip1 v17.16b, v22.16b, v17.16b
    zip1 v18.16b, v24.16b, v18.16b
    zip1 v16.16b, v23.16b, v16.16b
    str q21, [x20, #0]
    str q17, [x20, #0x40]
    zip1 v17.16b, v20.16b, v19.16b
    zip1 v16.16b, v18.16b, v16.16b
    str q17, [x20, #0x80]
    str q16, [x20, #0xc0]
    add x20, x20, #0x10
    bge label_4
KAI_ASM_LABEL(label_5)  // Main row loop: width 4 loop: skip
    cmp x21, #0x1
    blt label_7
KAI_ASM_LABEL(label_6)  // Main row loop: width 1 loop: loop
    ldr b23, [x22], #0x1
    ldr b21, [x19], #0x1
    sub x21, x21, #0x1
    ldr b20, [x17], #0x1
    ldr b19, [x16], #0x1
    cmp x21, #0x1
    ldr b22, [x15], #0x1
    ldr b18, [x14], #0x1
    ldr b17, [x13], #0x1
    ldr b16, [x12], #0x1
    ldr b27, [x11], #0x1
    ldr b26, [x10], #0x1
    zip1 v25.16b, v23.16b, v20.16b
    zip1 v21.16b, v21.16b, v19.16b
    ldr b20, [x9], #0x1
    ldr b19, [x8], #0x1
    ldr b24, [x7], #0x1
    ldr b23, [x6], #0x1
    zip1 v22.16b, v22.16b, v17.16b
    zip1 v17.16b, v18.16b, v16.16b
    ldr b18, [x5], #0x1
    ldr b16, [x4], #0x1
    zip1 v21.16b, v25.16b, v21.16b
    zip1 v20.16b, v27.16b, v20.16b
    zip1 v19.16b, v26.16b, v19.16b
    zip1 v17.16b, v22.16b, v17.16b
    zip1 v18.16b, v24.16b, v18.16b
    zip1 v16.16b, v23.16b, v16.16b
    str s21, [x20, #0]
    str s17, [x20, #0x40]
    zip1 v17.16b, v20.16b, v19.16b
    zip1 v16.16b, v18.16b, v16.16b
    str s17, [x20, #0x80]
    str s16, [x20, #0xc0]
    add x20, x20, #0x4
    bge label_6
KAI_ASM_LABEL(label_7)  // Main row loop: width 1 loop: skip
KAI_ASM_LABEL(label_8)  // Main row loop: odd col skip
    sub x24, x24, #0x10
    add x0, x0, #0x100
    cmp x24, #0x10
    bge label_1
    cbz x24, label_18
KAI_ASM_LABEL(label_9)  // Main loop skip
KAI_ASM_LABEL(label_10)  // Tail row loop: Head
    mov x22, x1
    mov x4, #0x10
    mov x7, x2
    cmp x24, #0x3
    mov x20, x0
    add x19, x22, x3
    add x17, x19, x3
    csel x6, x4, XZR, GT
    add x16, x17, x3
    csel x17, x17, x25, GE
    add x1, x16, x3
    csel x16, x16, x25, GT
    csel x5, x4, XZR, GE
    cmp x24, #0x1
    csel x19, x19, x25, GT
    csel x4, x4, XZR, GT
    cmp x7, #0x10
    blt label_12
KAI_ASM_LABEL(label_11)  // Tail row loop: Column loop
    ldr q20, [x22], #0x10
    ldr q21, [x19, #0]
    sub x7, x7, #0x10
    add x19, x19, x4
    ldr q19, [x17, #0]
    ldr q16, [x16, #0]
    cmp x7, #0x10
    add x17, x17, x5
    add x16, x16, x6
    zip1 v18.16b, v20.16b, v19.16b
    zip1 v17.16b, v21.16b, v16.16b
    zip2 v20.16b, v20.16b, v19.16b
    zip2 v16.16b, v21.16b, v16.16b
    zip1 v19.16b, v18.16b, v17.16b
    zip2 v18.16b, v18.16b, v17.16b
    zip1 v17.16b, v20.16b, v16.16b
    zip2 v16.16b, v20.16b, v16.16b
    str q19, [x20, #0]
    str q18, [x20, #0x10]
    str q17, [x20, #0x20]
    str q16, [x20, #0x30]
    add x20, x20, x23
    bge label_11
KAI_ASM_LABEL(label_12)  // Tail row loop: Column loop skip
    cbz x7, label_17
    cmp x7, #0x4
    movi v16.16b, #0
    str q16, [x20, #0]
    str q16, [x20, #0x10]
    str q16, [x20, #0x20]
    str q16, [x20, #0x30]
    blt label_14
KAI_ASM_LABEL(label_13)  // Tail row loop: width 4 loop: loop
    ldr s19, [x22], #0x4
    ldr s18, [x19], #0x4
    sub x7, x7, #0x4
    ldr s17, [x17], #0x4
    ldr s16, [x16], #0x4
    cmp x7, #0x4
    zip1 v17.16b, v19.16b, v17.16b
    zip1 v16.16b, v18.16b, v16.16b
    zip1 v16.16b, v17.16b, v16.16b
    str q16, [x20, #0]
    add x20, x20, #0x10
    bge label_13
KAI_ASM_LABEL(label_14)  // Tail row loop: width 4 loop: skip
    cmp x7, #0x1
    blt label_16
KAI_ASM_LABEL(label_15)  // Tail row loop: width 1 loop: loop
    ldr b19, [x22], #0x1
    ldr b18, [x19], #0x1
    sub x7, x7, #0x1
    ldr b17, [x17], #0x1
    ldr b16, [x16], #0x1
    cmp x7, #0x1
    zip1 v17.16b, v19.16b, v17.16b
    zip1 v16.16b, v18.16b, v16.16b
    zip1 v16.16b, v17.16b, v16.16b
    str s16, [x20, #0]
    add x20, x20, #0x4
    bge label_15
KAI_ASM_LABEL(label_16)  // Tail row loop: width 1 loop: skip
KAI_ASM_LABEL(label_17)  // Tail row loop: odd col skip
    sub x24, x24, #0x4
    add x0, x0, #0x40
    cmp x24, #0x1
    bge label_10
KAI_ASM_LABEL(label_18)  // Done
    add SP, SP, #0x10
    ldp x21, x22, [sp, 16]
    ldp x23, x24, [sp, 32]
    ldr x25, [sp, 48]
    ldp x19, x20, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_transpose_interleave_16_1x4)

    KAI_ASM_END
