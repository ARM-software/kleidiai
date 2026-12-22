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

    KAI_ASM_CODE(a64_transpose_interleave_16_2x4_fp32bf16)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_transpose_interleave_16_2x4_fp32bf16)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_transpose_interleave_16_2x4_fp32bf16)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_transpose_interleave_16_2x4_fp32bf16)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    mov x6, #0x10
    movi v16.16b, #0
    add SP, SP, #-0x40
    str q16, [SP, #0]
    str q16, [SP, #0x10]
    mov x16, SP
    mov x5, x4
    mov x15, x4
    str q16, [SP, #0x20]
    str q16, [SP, #0x30]
    add x5, x5, #0x3
    bfm x5, XZR, #0, #0x1  // bfc x5, #0, #0x2
    cmp x15, #0x8
    lsl x5, x5, #0x1
    mul x14, x5, x6
    blt label_9
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x13, x1
    mov x12, x2
    mov x11, x0
    add x10, x13, x3
    add x9, x10, x3
    add x8, x9, x3
    add x7, x8, x3
    cmp x12, #0x10
    add x6, x7, x3
    add x5, x6, x3
    add x4, x5, x3
    add x1, x4, x3
    blt label_3
KAI_ASM_LABEL(label_2)  // Main row loop: Column loop
    ldr q3, [x13], #0x10
    ldr q20, [x10], #0x10
    sub x12, x12, #0x10
    ldr q25, [x9], #0x10
    ldr q0, [x8], #0x10
    cmp x12, #0x10
    ldr q31, [x7], #0x10
    ldr q2, [x6], #0x10
    ldr q23, [x5], #0x10
    ldr q8, [x4], #0x10
    ldr q17, [x13], #0x10
    ldr q9, [x10], #0x10
    zip1 v6.4s, v3.4s, v25.4s
    zip1 v26.4s, v20.4s, v0.4s
    ldr q11, [x9], #0x10
    ldr q22, [x8], #0x10
    zip2 v12.4s, v3.4s, v25.4s
    zip2 v1.4s, v20.4s, v0.4s
    ldr q14, [x7], #0x10
    ldr q20, [x6], #0x10
    zip1 v4.4s, v31.4s, v23.4s
    zip1 v28.4s, v2.4s, v8.4s
    ldr q24, [x5], #0x10
    ldr q21, [x4], #0x10
    zip2 v25.4s, v31.4s, v23.4s
    zip2 v23.4s, v2.4s, v8.4s
    ldr q19, [x13], #0x10
    ldr q5, [x10], #0x10
    zip1 v8.4s, v17.4s, v11.4s
    zip1 v16.4s, v9.4s, v22.4s
    ldr q29, [x9], #0x10
    ldr q18, [x8], #0x10
    zip2 v30.4s, v17.4s, v11.4s
    zip2 v11.4s, v9.4s, v22.4s
    ldr q22, [x7], #0x10
    ldr q7, [x6], #0x10
    zip1 v3.4s, v14.4s, v24.4s
    zip1 v27.4s, v20.4s, v21.4s
    ldr q10, [x5], #0x10
    ldr q9, [x4], #0x10
    zip2 v2.4s, v14.4s, v24.4s
    zip2 v21.4s, v20.4s, v21.4s
    ldr q17, [x13], #0x10
    ldr q13, [x10], #0x10
    zip1 v15.4s, v19.4s, v29.4s
    zip1 v0.4s, v5.4s, v18.4s
    ldr q31, [x9], #0x10
    ldr q20, [x8], #0x10
    zip2 v19.4s, v19.4s, v29.4s
    zip2 v5.4s, v5.4s, v18.4s
    ldr q18, [x7], #0x10
    ldr q29, [x6], #0x10
    zip1 v24.4s, v22.4s, v10.4s
    zip1 v14.4s, v7.4s, v9.4s
    zip2 v22.4s, v22.4s, v10.4s
    ldr q10, [x5], #0x10
    zip2 v9.4s, v7.4s, v9.4s
    zip1 v7.4s, v17.4s, v31.4s
    zip2 v17.4s, v17.4s, v31.4s
    zip1 v31.4s, v13.4s, v20.4s
    zip2 v20.4s, v13.4s, v20.4s
    zip1 v13.4s, v18.4s, v10.4s
    zip2 v18.4s, v18.4s, v10.4s
    zip1 v10.4s, v6.4s, v26.4s
    zip2 v26.4s, v6.4s, v26.4s
    ldr q6, [x4], #0x10
    KAI_ASM_INST(0x0ea1694a)  // bfcvtn v10.4h, v10.4s
    KAI_ASM_INST(0x4ea16b4a)  // bfcvtn2 v10.8h, v26.4s
    zip1 v26.4s, v12.4s, v1.4s
    zip2 v1.4s, v12.4s, v1.4s
    zip1 v12.4s, v29.4s, v6.4s
    zip2 v29.4s, v29.4s, v6.4s
    zip1 v6.4s, v8.4s, v16.4s
    zip2 v16.4s, v8.4s, v16.4s
    str q10, [x11, #0]
    zip1 v8.4s, v30.4s, v11.4s
    zip1 v10.4s, v15.4s, v0.4s
    KAI_ASM_INST(0x0ea16b5a)  // bfcvtn v26.4h, v26.4s
    zip2 v30.4s, v30.4s, v11.4s
    zip1 v11.4s, v19.4s, v5.4s
    KAI_ASM_INST(0x0ea168c6)  // bfcvtn v6.4h, v6.4s
    KAI_ASM_INST(0x0ea16908)  // bfcvtn v8.4h, v8.4s
    KAI_ASM_INST(0x0ea1694a)  // bfcvtn v10.4h, v10.4s
    zip2 v15.4s, v15.4s, v0.4s
    zip1 v0.4s, v7.4s, v31.4s
    KAI_ASM_INST(0x0ea1696b)  // bfcvtn v11.4h, v11.4s
    zip2 v5.4s, v19.4s, v5.4s
    zip1 v19.4s, v17.4s, v20.4s
    zip2 v7.4s, v7.4s, v31.4s
    zip1 v31.4s, v4.4s, v28.4s
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    zip2 v20.4s, v17.4s, v20.4s
    zip1 v17.4s, v25.4s, v23.4s
    KAI_ASM_INST(0x0ea16a73)  // bfcvtn v19.4h, v19.4s
    zip2 v4.4s, v4.4s, v28.4s
    zip1 v28.4s, v3.4s, v27.4s
    KAI_ASM_INST(0x0ea16bff)  // bfcvtn v31.4h, v31.4s
    KAI_ASM_INST(0x0ea16a31)  // bfcvtn v17.4h, v17.4s
    zip2 v23.4s, v25.4s, v23.4s
    zip1 v25.4s, v2.4s, v21.4s
    zip2 v27.4s, v3.4s, v27.4s
    zip1 v3.4s, v24.4s, v14.4s
    KAI_ASM_INST(0x0ea16b9c)  // bfcvtn v28.4h, v28.4s
    zip2 v2.4s, v2.4s, v21.4s
    zip1 v21.4s, v22.4s, v9.4s
    KAI_ASM_INST(0x0ea16b39)  // bfcvtn v25.4h, v25.4s
    zip2 v24.4s, v24.4s, v14.4s
    zip1 v14.4s, v13.4s, v12.4s
    KAI_ASM_INST(0x0ea16863)  // bfcvtn v3.4h, v3.4s
    KAI_ASM_INST(0x0ea16ab5)  // bfcvtn v21.4h, v21.4s
    zip2 v9.4s, v22.4s, v9.4s
    zip1 v22.4s, v18.4s, v29.4s
    zip2 v13.4s, v13.4s, v12.4s
    KAI_ASM_INST(0x0ea169cc)  // bfcvtn v12.4h, v14.4s
    zip2 v18.4s, v18.4s, v29.4s
    KAI_ASM_INST(0x4ea1683a)  // bfcvtn2 v26.8h, v1.4s
    KAI_ASM_INST(0x4ea16a06)  // bfcvtn2 v6.8h, v16.4s
    KAI_ASM_INST(0x0ea16ad0)  // bfcvtn v16.4h, v22.4s
    KAI_ASM_INST(0x4ea16bc8)  // bfcvtn2 v8.8h, v30.4s
    KAI_ASM_INST(0x4ea169ea)  // bfcvtn2 v10.8h, v15.4s
    KAI_ASM_INST(0x4ea168ab)  // bfcvtn2 v11.8h, v5.4s
    KAI_ASM_INST(0x4ea168e0)  // bfcvtn2 v0.8h, v7.4s
    KAI_ASM_INST(0x4ea16a93)  // bfcvtn2 v19.8h, v20.4s
    str q26, [x11, #0x10]
    KAI_ASM_INST(0x4ea1689f)  // bfcvtn2 v31.8h, v4.4s
    KAI_ASM_INST(0x4ea16af1)  // bfcvtn2 v17.8h, v23.4s
    str q6, [x11, #0x20]
    KAI_ASM_INST(0x4ea16b7c)  // bfcvtn2 v28.8h, v27.4s
    KAI_ASM_INST(0x4ea16859)  // bfcvtn2 v25.8h, v2.4s
    str q8, [x11, #0x30]
    KAI_ASM_INST(0x4ea16b03)  // bfcvtn2 v3.8h, v24.4s
    KAI_ASM_INST(0x4ea16935)  // bfcvtn2 v21.8h, v9.4s
    str q10, [x11, #0x40]
    KAI_ASM_INST(0x4ea169ac)  // bfcvtn2 v12.8h, v13.4s
    KAI_ASM_INST(0x4ea16a50)  // bfcvtn2 v16.8h, v18.4s
    str q11, [x11, #0x50]
    str q0, [x11, #0x60]
    str q19, [x11, #0x70]
    str q31, [x11, #0x80]
    str q17, [x11, #0x90]
    str q28, [x11, #0xa0]
    str q25, [x11, #0xb0]
    str q3, [x11, #0xc0]
    str q21, [x11, #0xd0]
    str q12, [x11, #0xe0]
    str q16, [x11, #0xf0]
    add x11, x11, x14
    bge label_2
KAI_ASM_LABEL(label_3)  // Main row loop: Column loop skip
    cbz x12, label_8
    cmp x12, #0x4
    movi v16.16b, #0
    str q16, [x11, #0]
    str q16, [x11, #0x10]
    str q16, [x11, #0x20]
    str q16, [x11, #0x30]
    str q16, [x11, #0x40]
    str q16, [x11, #0x50]
    str q16, [x11, #0x60]
    str q16, [x11, #0x70]
    str q16, [x11, #0x80]
    str q16, [x11, #0x90]
    str q16, [x11, #0xa0]
    str q16, [x11, #0xb0]
    str q16, [x11, #0xc0]
    str q16, [x11, #0xd0]
    str q16, [x11, #0xe0]
    str q16, [x11, #0xf0]
    blt label_5
KAI_ASM_LABEL(label_4)  // Main row loop: width 4 loop: loop
    ldr q25, [x13], #0x10
    ldr q24, [x10], #0x10
    sub x12, x12, #0x4
    ldr q21, [x9], #0x10
    ldr q20, [x8], #0x10
    cmp x12, #0x4
    ldr q23, [x7], #0x10
    ldr q19, [x6], #0x10
    ldr q18, [x5], #0x10
    ldr q17, [x4], #0x10
    zip1 v22.4s, v25.4s, v21.4s
    zip1 v16.4s, v24.4s, v20.4s
    zip2 v21.4s, v25.4s, v21.4s
    zip2 v20.4s, v24.4s, v20.4s
    zip1 v27.4s, v23.4s, v18.4s
    zip1 v26.4s, v19.4s, v17.4s
    zip2 v25.4s, v23.4s, v18.4s
    zip2 v24.4s, v19.4s, v17.4s
    zip1 v19.4s, v22.4s, v16.4s
    zip1 v18.4s, v21.4s, v20.4s
    zip1 v17.4s, v27.4s, v26.4s
    zip2 v23.4s, v22.4s, v16.4s
    zip1 v16.4s, v25.4s, v24.4s
    zip2 v22.4s, v21.4s, v20.4s
    KAI_ASM_INST(0x0ea16a75)  // bfcvtn v21.4h, v19.4s
    KAI_ASM_INST(0x0ea16a54)  // bfcvtn v20.4h, v18.4s
    KAI_ASM_INST(0x0ea16a33)  // bfcvtn v19.4h, v17.4s
    zip2 v18.4s, v27.4s, v26.4s
    KAI_ASM_INST(0x0ea16a11)  // bfcvtn v17.4h, v16.4s
    zip2 v16.4s, v25.4s, v24.4s
    KAI_ASM_INST(0x4ea16af5)  // bfcvtn2 v21.8h, v23.4s
    KAI_ASM_INST(0x4ea16ad4)  // bfcvtn2 v20.8h, v22.4s
    KAI_ASM_INST(0x4ea16a53)  // bfcvtn2 v19.8h, v18.4s
    KAI_ASM_INST(0x4ea16a11)  // bfcvtn2 v17.8h, v16.4s
    str q21, [x11, #0]
    str q20, [x11, #0x10]
    str q19, [x11, #0x80]
    str q17, [x11, #0x90]
    add x11, x11, #0x20
    bge label_4
KAI_ASM_LABEL(label_5)  // Main row loop: width 4 loop: skip
    cmp x12, #0x1
    blt label_7
KAI_ASM_LABEL(label_6)  // Main row loop: width 1 loop: loop
    ldr s23, [x13], #0x4
    ldr s22, [x10], #0x4
    sub x12, x12, #0x1
    ldr s19, [x9], #0x4
    ldr s17, [x8], #0x4
    cmp x12, #0x1
    ldr s21, [x7], #0x4
    ldr s20, [x6], #0x4
    ldr s18, [x5], #0x4
    ldr s16, [x4], #0x4
    zip1 v19.4s, v23.4s, v19.4s
    zip1 v17.4s, v22.4s, v17.4s
    zip1 v18.4s, v21.4s, v18.4s
    zip1 v16.4s, v20.4s, v16.4s
    zip1 v17.4s, v19.4s, v17.4s
    zip1 v16.4s, v18.4s, v16.4s
    KAI_ASM_INST(0x0ea16a31)  // bfcvtn v17.4h, v17.4s
    KAI_ASM_INST(0x0ea16a10)  // bfcvtn v16.4h, v16.4s
    str d17, [x11, #0]
    str d16, [x11, #0x80]
    add x11, x11, #0x8
    bge label_6
KAI_ASM_LABEL(label_7)  // Main row loop: width 1 loop: skip
KAI_ASM_LABEL(label_8)  // Main row loop: odd col skip
    sub x15, x15, #0x8
    add x0, x0, #0x100
    cmp x15, #0x8
    bge label_1
    cbz x15, label_18
KAI_ASM_LABEL(label_9)  // Main loop skip
KAI_ASM_LABEL(label_10)  // Tail row loop: Head
    mov x13, x1
    mov x4, #0x40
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
    cmp x7, #0x10
    blt label_12
KAI_ASM_LABEL(label_11)  // Tail row loop: Column loop
    ldr q27, [x13], #0x10
    ldr q26, [x10, #0]
    sub x7, x7, #0x10
    ldr q25, [x13], #0x10
    ldr q24, [x10, #0x10]
    cmp x7, #0x10
    ldr q1, [x13], #0x10
    ldr q0, [x10, #0x20]
    ldr q31, [x13], #0x10
    ldr q30, [x10, #0x30]
    add x10, x10, x4
    ldr q23, [x9, #0]
    ldr q22, [x9, #0x10]
    ldr q21, [x9, #0x20]
    ldr q20, [x9, #0x30]
    add x9, x9, x5
    ldr q19, [x8, #0]
    ldr q18, [x8, #0x10]
    ldr q17, [x8, #0x20]
    ldr q16, [x8, #0x30]
    zip1 v29.4s, v27.4s, v23.4s
    zip2 v28.4s, v27.4s, v23.4s
    zip1 v9.4s, v25.4s, v22.4s
    zip2 v8.4s, v25.4s, v22.4s
    add x8, x8, x6
    zip1 v27.4s, v26.4s, v19.4s
    zip2 v26.4s, v26.4s, v19.4s
    zip1 v25.4s, v24.4s, v18.4s
    zip2 v24.4s, v24.4s, v18.4s
    zip1 v7.4s, v1.4s, v21.4s
    zip1 v6.4s, v0.4s, v17.4s
    zip2 v5.4s, v1.4s, v21.4s
    zip2 v4.4s, v0.4s, v17.4s
    zip1 v3.4s, v31.4s, v20.4s
    zip1 v2.4s, v30.4s, v16.4s
    zip2 v1.4s, v31.4s, v20.4s
    zip2 v0.4s, v30.4s, v16.4s
    zip1 v23.4s, v29.4s, v27.4s
    zip1 v22.4s, v28.4s, v26.4s
    zip1 v21.4s, v9.4s, v25.4s
    zip1 v20.4s, v8.4s, v24.4s
    zip1 v19.4s, v7.4s, v6.4s
    zip1 v18.4s, v5.4s, v4.4s
    zip1 v17.4s, v3.4s, v2.4s
    zip1 v16.4s, v1.4s, v0.4s
    KAI_ASM_INST(0x0ea16aff)  // bfcvtn v31.4h, v23.4s
    zip2 v30.4s, v29.4s, v27.4s
    KAI_ASM_INST(0x0ea16add)  // bfcvtn v29.4h, v22.4s
    zip2 v28.4s, v28.4s, v26.4s
    KAI_ASM_INST(0x0ea16abb)  // bfcvtn v27.4h, v21.4s
    zip2 v26.4s, v9.4s, v25.4s
    KAI_ASM_INST(0x0ea16a99)  // bfcvtn v25.4h, v20.4s
    zip2 v24.4s, v8.4s, v24.4s
    KAI_ASM_INST(0x0ea16a77)  // bfcvtn v23.4h, v19.4s
    zip2 v22.4s, v7.4s, v6.4s
    KAI_ASM_INST(0x0ea16a55)  // bfcvtn v21.4h, v18.4s
    zip2 v20.4s, v5.4s, v4.4s
    KAI_ASM_INST(0x0ea16a33)  // bfcvtn v19.4h, v17.4s
    zip2 v18.4s, v3.4s, v2.4s
    KAI_ASM_INST(0x0ea16a11)  // bfcvtn v17.4h, v16.4s
    zip2 v16.4s, v1.4s, v0.4s
    KAI_ASM_INST(0x4ea16bdf)  // bfcvtn2 v31.8h, v30.4s
    KAI_ASM_INST(0x4ea16b9d)  // bfcvtn2 v29.8h, v28.4s
    KAI_ASM_INST(0x4ea16b5b)  // bfcvtn2 v27.8h, v26.4s
    KAI_ASM_INST(0x4ea16b19)  // bfcvtn2 v25.8h, v24.4s
    KAI_ASM_INST(0x4ea16ad7)  // bfcvtn2 v23.8h, v22.4s
    KAI_ASM_INST(0x4ea16a95)  // bfcvtn2 v21.8h, v20.4s
    KAI_ASM_INST(0x4ea16a53)  // bfcvtn2 v19.8h, v18.4s
    KAI_ASM_INST(0x4ea16a11)  // bfcvtn2 v17.8h, v16.4s
    str q31, [x11, #0]
    str q29, [x11, #0x10]
    str q27, [x11, #0x20]
    str q25, [x11, #0x30]
    str q23, [x11, #0x40]
    str q21, [x11, #0x50]
    str q19, [x11, #0x60]
    str q17, [x11, #0x70]
    add x11, x11, x14
    bge label_11
KAI_ASM_LABEL(label_12)  // Tail row loop: Column loop skip
    cbz x7, label_17
    cmp x7, #0x4
    movi v16.16b, #0
    str q16, [x11, #0]
    str q16, [x11, #0x10]
    str q16, [x11, #0x20]
    str q16, [x11, #0x30]
    str q16, [x11, #0x40]
    str q16, [x11, #0x50]
    str q16, [x11, #0x60]
    str q16, [x11, #0x70]
    blt label_14
KAI_ASM_LABEL(label_13)  // Tail row loop: width 4 loop: loop
    ldr q21, [x13], #0x10
    ldr q20, [x10], #0x10
    sub x7, x7, #0x4
    ldr q19, [x9], #0x10
    ldr q17, [x8], #0x10
    cmp x7, #0x4
    zip1 v18.4s, v21.4s, v19.4s
    zip1 v16.4s, v20.4s, v17.4s
    zip2 v21.4s, v21.4s, v19.4s
    zip2 v20.4s, v20.4s, v17.4s
    zip1 v17.4s, v18.4s, v16.4s
    zip2 v19.4s, v18.4s, v16.4s
    zip1 v16.4s, v21.4s, v20.4s
    KAI_ASM_INST(0x0ea16a32)  // bfcvtn v18.4h, v17.4s
    zip2 v17.4s, v21.4s, v20.4s
    KAI_ASM_INST(0x0ea16a10)  // bfcvtn v16.4h, v16.4s
    KAI_ASM_INST(0x4ea16a72)  // bfcvtn2 v18.8h, v19.4s
    KAI_ASM_INST(0x4ea16a30)  // bfcvtn2 v16.8h, v17.4s
    str q18, [x11, #0]
    str q16, [x11, #0x10]
    add x11, x11, #0x20
    bge label_13
KAI_ASM_LABEL(label_14)  // Tail row loop: width 4 loop: skip
    cmp x7, #0x1
    blt label_16
KAI_ASM_LABEL(label_15)  // Tail row loop: width 1 loop: loop
    ldr s19, [x13], #0x4
    ldr s18, [x10], #0x4
    sub x7, x7, #0x1
    ldr s17, [x9], #0x4
    ldr s16, [x8], #0x4
    cmp x7, #0x1
    zip1 v17.4s, v19.4s, v17.4s
    zip1 v16.4s, v18.4s, v16.4s
    zip1 v16.4s, v17.4s, v16.4s
    KAI_ASM_INST(0x0ea16a10)  // bfcvtn v16.4h, v16.4s
    str d16, [x11, #0]
    add x11, x11, #0x8
    bge label_15
KAI_ASM_LABEL(label_16)  // Tail row loop: width 1 loop: skip
KAI_ASM_LABEL(label_17)  // Tail row loop: odd col skip
    sub x15, x15, #0x4
    add x0, x0, #0x80
    cmp x15, #0x1
    bge label_10
KAI_ASM_LABEL(label_18)  // Done
    add SP, SP, #0x40
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_transpose_interleave_16_2x4_fp32bf16)

    KAI_ASM_END
