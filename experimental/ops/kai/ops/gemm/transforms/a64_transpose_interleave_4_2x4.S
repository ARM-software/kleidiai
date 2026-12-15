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

    KAI_ASM_CODE(a64_transpose_interleave_4_2x4)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_transpose_interleave_4_2x4)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_transpose_interleave_4_2x4)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_transpose_interleave_4_2x4)

    mov x6, #0x4
    movi v16.8h, #0
    add SP, SP, #-0x10
    str q16, [SP, #0]
    mov x16, SP
    mov x5, x4
    mov x15, x4
    add x5, x5, #0x3
    bfm x5, XZR, #0, #0x1  // bfc x5, #0, #0x2
    cmp x15, #0x8
    lsl x5, x5, #0x1
    mul x14, x5, x6
    blt label_8
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x13, x1
    mov x12, x2
    mov x11, x0
    add x10, x13, x3
    add x9, x10, x3
    add x8, x9, x3
    add x7, x8, x3
    cmp x12, #0x8
    add x6, x7, x3
    add x5, x6, x3
    add x4, x5, x3
    add x1, x4, x3
    blt label_3
KAI_ASM_LABEL(label_2)  // Main row loop: Unroll column loop
    ldr q25, [x13], #0x10
    ldr q24, [x10], #0x10
    sub x12, x12, #0x8
    ldr q19, [x9], #0x10
    ldr q18, [x8], #0x10
    cmp x12, #0x8
    ldr q23, [x7], #0x10
    ldr q22, [x6], #0x10
    ldr q21, [x5], #0x10
    ldr q17, [x4], #0x10
    zip1 v20.8h, v25.8h, v19.8h
    zip1 v16.8h, v24.8h, v18.8h
    zip2 v25.8h, v25.8h, v19.8h
    zip2 v24.8h, v24.8h, v18.8h
    zip1 v19.8h, v23.8h, v21.8h
    zip1 v18.8h, v22.8h, v17.8h
    zip2 v23.8h, v23.8h, v21.8h
    zip2 v22.8h, v22.8h, v17.8h
    zip1 v17.8h, v20.8h, v16.8h
    zip2 v16.8h, v20.8h, v16.8h
    zip1 v21.8h, v19.8h, v18.8h
    zip2 v20.8h, v19.8h, v18.8h
    zip1 v19.8h, v25.8h, v24.8h
    zip2 v18.8h, v25.8h, v24.8h
    str q17, [x11, #0]
    str q16, [x11, #0x10]
    zip1 v17.8h, v23.8h, v22.8h
    zip2 v16.8h, v23.8h, v22.8h
    str q21, [x11, #0x20]
    str q20, [x11, #0x30]
    add x11, x11, x14
    str q19, [x11, #0]
    str q18, [x11, #0x10]
    str q17, [x11, #0x20]
    str q16, [x11, #0x30]
    add x11, x11, x14
    bge label_2
KAI_ASM_LABEL(label_3)  // Main row loop: Unroll column loop skip
    cmp x12, #0x4
    blt label_5
KAI_ASM_LABEL(label_4)  // Main row loop: Column loop
    ldr d23, [x13], #0x8
    ldr d22, [x10], #0x8
    sub x12, x12, #0x4
    ldr d18, [x9], #0x8
    ldr d17, [x8], #0x8
    cmp x12, #0x4
    ldr d20, [x7], #0x8
    ldr d21, [x6], #0x8
    ldr d19, [x5], #0x8
    ldr d16, [x4], #0x8
    zip1 v18.8h, v23.8h, v18.8h
    zip1 v17.8h, v22.8h, v17.8h
    zip1 v20.8h, v20.8h, v19.8h
    zip1 v16.8h, v21.8h, v16.8h
    zip1 v19.8h, v18.8h, v17.8h
    zip2 v18.8h, v18.8h, v17.8h
    zip1 v17.8h, v20.8h, v16.8h
    zip2 v16.8h, v20.8h, v16.8h
    str q19, [x11, #0]
    str q18, [x11, #0x10]
    str q17, [x11, #0x20]
    str q16, [x11, #0x30]
    add x11, x11, x14
    bge label_4
KAI_ASM_LABEL(label_5)  // Main row loop: Column loop skip
    cbz x12, label_7
    movi v16.8h, #0
    str q16, [x11, #0]
    str q16, [x11, #0x10]
    str q16, [x11, #0x20]
    str q16, [x11, #0x30]
KAI_ASM_LABEL(label_6)  // Main row loop: width 1 loop: loop
    ldr h23, [x13], #0x2
    ldr h22, [x10], #0x2
    sub x12, x12, #0x1
    ldr h19, [x9], #0x2
    ldr h17, [x8], #0x2
    cmp x12, #0x1
    ldr h21, [x7], #0x2
    ldr h20, [x6], #0x2
    ldr h18, [x5], #0x2
    ldr h16, [x4], #0x2
    zip1 v19.8h, v23.8h, v19.8h
    zip1 v17.8h, v22.8h, v17.8h
    zip1 v18.8h, v21.8h, v18.8h
    zip1 v16.8h, v20.8h, v16.8h
    zip1 v17.8h, v19.8h, v17.8h
    zip1 v16.8h, v18.8h, v16.8h
    str d17, [x11, #0]
    str d16, [x11, #0x20]
    add x11, x11, #0x8
    bge label_6
KAI_ASM_LABEL(label_7)  // Main row loop: odd col skip
    sub x15, x15, #0x8
    add x0, x0, #0x40
    cmp x15, #0x8
    bge label_1
    cbz x15, label_16
KAI_ASM_LABEL(label_8)  // Main loop skip
KAI_ASM_LABEL(label_9)  // Tail row loop: Head
    mov x13, x1
    mov x4, #0x10
    mov x7, x2
    cmp x15, #0x3
    mov x11, x0
    add x10, x13, x3
    add x9, x10, x3
    csel x6, x4, XZR, GT
    add x8, x9, x3
    csel x9, x9, x16, GE
    add x1, x8, x3
    csel x8, x8, x16, GT
    csel x5, x4, XZR, GE
    cmp x15, #0x1
    csel x10, x10, x16, GT
    csel x4, x4, XZR, GT
    cmp x7, #0x8
    blt label_11
KAI_ASM_LABEL(label_10)  // Tail row loop: Unroll column loop
    ldr q20, [x13], #0x10
    ldr q21, [x10, #0]
    sub x7, x7, #0x8
    add x10, x10, x4
    ldr q19, [x9, #0]
    ldr q16, [x8, #0]
    cmp x7, #0x8
    add x9, x9, x5
    add x8, x8, x6
    zip1 v18.8h, v20.8h, v19.8h
    zip1 v17.8h, v21.8h, v16.8h
    zip2 v20.8h, v20.8h, v19.8h
    zip2 v16.8h, v21.8h, v16.8h
    zip1 v19.8h, v18.8h, v17.8h
    zip2 v18.8h, v18.8h, v17.8h
    zip1 v17.8h, v20.8h, v16.8h
    zip2 v16.8h, v20.8h, v16.8h
    str q19, [x11, #0]
    str q18, [x11, #0x10]
    add x11, x11, x14
    str q17, [x11, #0]
    str q16, [x11, #0x10]
    add x11, x11, x14
    bge label_10
KAI_ASM_LABEL(label_11)  // Tail row loop: Unroll column loop skip
    cmp x7, #0x4
    blt label_13
KAI_ASM_LABEL(label_12)  // Tail row loop: Column loop
    ldr d18, [x13], #0x8
    ldr d19, [x10], #0x8
    sub x7, x7, #0x4
    ldr d17, [x9], #0x8
    ldr d16, [x8], #0x8
    cmp x7, #0x4
    zip1 v18.8h, v18.8h, v17.8h
    zip1 v16.8h, v19.8h, v16.8h
    zip1 v17.8h, v18.8h, v16.8h
    zip2 v16.8h, v18.8h, v16.8h
    str q17, [x11, #0]
    str q16, [x11, #0x10]
    add x11, x11, x14
    bge label_12
KAI_ASM_LABEL(label_13)  // Tail row loop: Column loop skip
    cbz x7, label_15
    movi v16.8h, #0
    str q16, [x11, #0]
    str q16, [x11, #0x10]
KAI_ASM_LABEL(label_14)  // Tail row loop: width 1 loop: loop
    ldr h19, [x13], #0x2
    ldr h18, [x10], #0x2
    sub x7, x7, #0x1
    ldr h17, [x9], #0x2
    ldr h16, [x8], #0x2
    cmp x7, #0x1
    zip1 v17.8h, v19.8h, v17.8h
    zip1 v16.8h, v18.8h, v16.8h
    zip1 v16.8h, v17.8h, v16.8h
    str d16, [x11, #0]
    add x11, x11, #0x8
    bge label_14
KAI_ASM_LABEL(label_15)  // Tail row loop: odd col skip
    sub x15, x15, #0x4
    add x0, x0, #0x20
    cmp x15, #0x1
    bge label_9
KAI_ASM_LABEL(label_16)  // Done
    add SP, SP, #0x10

    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_transpose_interleave_4_2x4)

    KAI_ASM_END
