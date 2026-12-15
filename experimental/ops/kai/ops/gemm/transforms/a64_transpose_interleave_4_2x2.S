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

    KAI_ASM_CODE(a64_transpose_interleave_4_2x2)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_transpose_interleave_4_2x2)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_transpose_interleave_4_2x2)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_transpose_interleave_4_2x2)

    mov x6, #0x4
    movi v16.8h, #0
    add SP, SP, #-0x10
    str q16, [SP, #0]
    mov x16, SP
    mov x5, x4
    mov x15, x4
    add x5, x5, #0x1
    bfm x5, XZR, #0, #0  // bfc x5, #0, #0x1
    cmp x15, #0x8
    lsl x5, x5, #0x1
    mul x14, x5, x6
    blt label_6
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x13, x1
    mov x12, x2
    mov x11, x0
    add x10, x13, x3
    add x9, x10, x3
    add x8, x9, x3
    add x7, x8, x3
    cmp x12, #0x4
    add x6, x7, x3
    add x5, x6, x3
    add x4, x5, x3
    add x1, x4, x3
    blt label_3
KAI_ASM_LABEL(label_2)  // Main row loop: Column loop
    ldr d23, [x13], #0x8
    ldr d19, [x10], #0x8
    sub x12, x12, #0x4
    ldr d22, [x9], #0x8
    ldr d18, [x8], #0x8
    cmp x12, #0x4
    ldr d21, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d16, [x4], #0x8
    zip1 v19.8h, v23.8h, v19.8h
    zip1 v18.8h, v22.8h, v18.8h
    zip1 v17.8h, v21.8h, v17.8h
    zip1 v16.8h, v20.8h, v16.8h
    str q19, [x11, #0]
    str q18, [x11, #0x10]
    str q17, [x11, #0x20]
    str q16, [x11, #0x30]
    add x11, x11, x14
    bge label_2
KAI_ASM_LABEL(label_3)  // Main row loop: Column loop skip
    cbz x12, label_5
    movi v16.8h, #0
    str q16, [x11, #0]
    str q16, [x11, #0x10]
    str q16, [x11, #0x20]
    str q16, [x11, #0x30]
KAI_ASM_LABEL(label_4)  // Main row loop: width 1 loop: loop
    ldr h23, [x13], #0x2
    ldr h18, [x10], #0x2
    sub x12, x12, #0x1
    ldr h22, [x9], #0x2
    ldr h16, [x8], #0x2
    cmp x12, #0x1
    ldr h21, [x7], #0x2
    ldr h17, [x6], #0x2
    ldr h20, [x5], #0x2
    ldr h19, [x4], #0x2
    zip1 v18.8h, v23.8h, v18.8h
    zip1 v16.8h, v22.8h, v16.8h
    zip1 v17.8h, v21.8h, v17.8h
    str s18, [x11, #0]
    str s16, [x11, #0x10]
    zip1 v16.8h, v20.8h, v19.8h
    str s17, [x11, #0x20]
    str s16, [x11, #0x30]
    add x11, x11, #0x4
    bge label_4
KAI_ASM_LABEL(label_5)  // Main row loop: odd col skip
    sub x15, x15, #0x8
    add x0, x0, #0x40
    cmp x15, #0x8
    bge label_1
    cbz x15, label_12
KAI_ASM_LABEL(label_6)  // Main loop skip
KAI_ASM_LABEL(label_7)  // Tail row loop: Head
    mov x13, x1
    mov x4, #0x8
    mov x5, x2
    cmp x15, #0x1
    mov x11, x0
    add x10, x13, x3
    add x1, x10, x3
    csel x10, x10, x16, GT
    csel x4, x4, XZR, GT
    cmp x5, #0x4
    blt label_9
KAI_ASM_LABEL(label_8)  // Tail row loop: Column loop
    ldr d17, [x13], #0x8
    ldr d16, [x10, #0]
    sub x5, x5, #0x4
    add x10, x10, x4
    cmp x5, #0x4
    zip1 v16.8h, v17.8h, v16.8h
    str q16, [x11, #0]
    add x11, x11, x14
    bge label_8
KAI_ASM_LABEL(label_9)  // Tail row loop: Column loop skip
    cbz x5, label_11
    movi v16.8h, #0
    str q16, [x11, #0]
KAI_ASM_LABEL(label_10)  // Tail row loop: width 1 loop: loop
    ldr h17, [x13], #0x2
    ldr h16, [x10], #0x2
    sub x5, x5, #0x1
    cmp x5, #0x1
    zip1 v16.8h, v17.8h, v16.8h
    str s16, [x11, #0]
    add x11, x11, #0x4
    bge label_10
KAI_ASM_LABEL(label_11)  // Tail row loop: odd col skip
    sub x15, x15, #0x2
    add x0, x0, #0x10
    cmp x15, #0x1
    bge label_7
KAI_ASM_LABEL(label_12)  // Done
    add SP, SP, #0x10

    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_transpose_interleave_4_2x2)

    KAI_ASM_END
