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

    KAI_ASM_CODE(sve_transpose_interleave_3VL_1x4)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_transpose_interleave_3VL_1x4)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_transpose_interleave_3VL_1x4)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_transpose_interleave_3VL_1x4)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    cntb x6, ALL, MUL #3
    mov z16.b, #0
    ptrue p1.b
    addvl SP, SP, #-3
    mov x5, x4
    mov x17, x4
    lsr x6, x6, #0x2
    st1b { z16.b }, p1, [SP]
    st1b { z16.b }, p1, [SP, #1, MUL VL]
    mov x16, SP
    add x5, x5, #0x3
    bfm x5, XZR, #0, #0x1  // bfc x5, #0, #0x2
    cmp x17, #0x8
    st1b { z16.b }, p1, [SP, #2, MUL VL]
    mul x15, x5, x6
    blt label_6
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x14, x1
    mov x13, x2
    cntb x8, ALL, MUL #3
    mov x12, x0
    add x11, x14, x3
    add x10, x11, x3
    add x9, x10, x3
    add x7, x9, x3
    add x6, x7, x3
    cmp x13, x8
    add x5, x6, x3
    add x4, x5, x3
    add x1, x4, x3
    blt label_3
KAI_ASM_LABEL(label_2)  // Main row loop: Unroll column loop
    ld1b { z19.b }, p1/Z, [x14]
    ld1b { z18.b }, p1/Z, [x11]
    sub x13, x13, x8
    ld1b { z17.b }, p1/Z, [x10]
    ld1b { z16.b }, p1/Z, [x9]
    cmp x13, x8
    ld1b { z27.b }, p1/Z, [x7]
    ld1b { z26.b }, p1/Z, [x6]
    ld1b { z25.b }, p1/Z, [x5]
    ld1b { z24.b }, p1/Z, [x4]
    ld1b { z23.b }, p1/Z, [x14, #1, MUL VL]
    ld1b { z22.b }, p1/Z, [x11, #1, MUL VL]
    zip1 z1.b, z19.b, z17.b
    zip1 z0.b, z18.b, z16.b
    ld1b { z21.b }, p1/Z, [x10, #1, MUL VL]
    ld1b { z20.b }, p1/Z, [x9, #1, MUL VL]
    zip2 z15.b, z19.b, z17.b
    zip2 z14.b, z18.b, z16.b
    ld1b { z19.b }, p1/Z, [x7, #1, MUL VL]
    ld1b { z18.b }, p1/Z, [x6, #1, MUL VL]
    zip1 z13.b, z27.b, z25.b
    zip1 z12.b, z26.b, z24.b
    ld1b { z17.b }, p1/Z, [x5, #1, MUL VL]
    ld1b { z16.b }, p1/Z, [x4, #1, MUL VL]
    zip2 z11.b, z27.b, z25.b
    zip2 z10.b, z26.b, z24.b
    ld1b { z9.b }, p1/Z, [x14, #2, MUL VL]
    ld1b { z8.b }, p1/Z, [x11, #2, MUL VL]
    zip1 z7.b, z23.b, z21.b
    zip1 z6.b, z22.b, z20.b
    ld1b { z31.b }, p1/Z, [x10, #2, MUL VL]
    ld1b { z30.b }, p1/Z, [x9, #2, MUL VL]
    zip2 z5.b, z23.b, z21.b
    zip2 z4.b, z22.b, z20.b
    ld1b { z29.b }, p1/Z, [x7, #2, MUL VL]
    ld1b { z28.b }, p1/Z, [x6, #2, MUL VL]
    zip1 z27.b, z19.b, z17.b
    zip1 z26.b, z18.b, z16.b
    ld1b { z25.b }, p1/Z, [x5, #2, MUL VL]
    ld1b { z24.b }, p1/Z, [x4, #2, MUL VL]
    zip2 z23.b, z19.b, z17.b
    zip2 z22.b, z18.b, z16.b
    zip1 z3.b, z9.b, z31.b
    zip1 z2.b, z8.b, z30.b
    addvl x14, x14, #3
    addvl x11, x11, #3
    zip1 z21.b, z1.b, z0.b
    zip2 z20.b, z1.b, z0.b
    addvl x10, x10, #3
    addvl x9, x9, #3
    zip1 z1.b, z29.b, z25.b
    zip1 z0.b, z28.b, z24.b
    addvl x7, x7, #3
    addvl x6, x6, #3
    zip1 z19.b, z15.b, z14.b
    zip1 z18.b, z13.b, z12.b
    addvl x5, x5, #3
    addvl x4, x4, #3
    zip2 z17.b, z13.b, z12.b
    zip1 z16.b, z11.b, z10.b
    st1b { z21.b }, p1, [x12]
    st1b { z20.b }, p1, [x12, #1, MUL VL]
    zip2 z31.b, z9.b, z31.b
    zip2 z30.b, z8.b, z30.b
    st1b { z19.b }, p1, [x12, #2, MUL VL]
    zip2 z29.b, z29.b, z25.b
    zip2 z28.b, z28.b, z24.b
    st1b { z18.b }, p1, [x12, #3, MUL VL]
    zip2 z21.b, z15.b, z14.b
    zip1 z20.b, z7.b, z6.b
    st1b { z17.b }, p1, [x12, #4, MUL VL]
    zip2 z19.b, z7.b, z6.b
    zip2 z18.b, z11.b, z10.b
    st1b { z16.b }, p1, [x12, #5, MUL VL]
    add x12, x12, x15
    zip1 z17.b, z27.b, z26.b
    zip2 z16.b, z27.b, z26.b
    st1b { z21.b }, p1, [x12]
    zip1 z27.b, z5.b, z4.b
    zip2 z26.b, z5.b, z4.b
    st1b { z20.b }, p1, [x12, #1, MUL VL]
    zip1 z25.b, z3.b, z2.b
    zip1 z24.b, z23.b, z22.b
    st1b { z19.b }, p1, [x12, #2, MUL VL]
    zip2 z23.b, z23.b, z22.b
    zip1 z22.b, z1.b, z0.b
    st1b { z18.b }, p1, [x12, #3, MUL VL]
    zip2 z21.b, z3.b, z2.b
    zip1 z20.b, z31.b, z30.b
    st1b { z17.b }, p1, [x12, #4, MUL VL]
    zip2 z19.b, z31.b, z30.b
    zip2 z18.b, z1.b, z0.b
    st1b { z16.b }, p1, [x12, #5, MUL VL]
    add x12, x12, x15
    zip1 z17.b, z29.b, z28.b
    zip2 z16.b, z29.b, z28.b
    st1b { z27.b }, p1, [x12]
    st1b { z26.b }, p1, [x12, #1, MUL VL]
    st1b { z25.b }, p1, [x12, #2, MUL VL]
    st1b { z24.b }, p1, [x12, #3, MUL VL]
    st1b { z23.b }, p1, [x12, #4, MUL VL]
    st1b { z22.b }, p1, [x12, #5, MUL VL]
    add x12, x12, x15
    st1b { z21.b }, p1, [x12]
    st1b { z20.b }, p1, [x12, #1, MUL VL]
    st1b { z19.b }, p1, [x12, #2, MUL VL]
    st1b { z18.b }, p1, [x12, #3, MUL VL]
    st1b { z17.b }, p1, [x12, #4, MUL VL]
    st1b { z16.b }, p1, [x12, #5, MUL VL]
    add x12, x12, x15
    bge label_2
KAI_ASM_LABEL(label_3)  // Main row loop: Unroll column loop skip
    cbz x13, label_5
KAI_ASM_LABEL(label_4)  // Main row loop: Column loop
    whilelt p0.b, XZR, x13
    decw x13, ALL, MUL #3
    ld1b { z24.b }, p0/Z, [x14]
    incd x14, ALL, MUL #6
    ld1b { z23.b }, p0/Z, [x11]
    incd x11, ALL, MUL #6
    ld1b { z19.b }, p0/Z, [x10]
    incd x10, ALL, MUL #6
    ld1b { z18.b }, p0/Z, [x9]
    incd x9, ALL, MUL #6
    ld1b { z22.b }, p0/Z, [x7]
    ld1b { z21.b }, p0/Z, [x6]
    ld1b { z17.b }, p0/Z, [x5]
    cmp x13, #0
    incd x7, ALL, MUL #6
    ld1b { z16.b }, p0/Z, [x4]
    zip1 z20.b, z24.b, z19.b
    zip2 z24.b, z24.b, z19.b
    incd x6, ALL, MUL #6
    zip1 z19.b, z23.b, z18.b
    zip2 z18.b, z23.b, z18.b
    incd x5, ALL, MUL #6
    incd x4, ALL, MUL #6
    zip1 z23.b, z22.b, z17.b
    zip2 z22.b, z22.b, z17.b
    zip1 z17.b, z21.b, z16.b
    zip2 z16.b, z21.b, z16.b
    zip1 z21.b, z20.b, z19.b
    zip2 z20.b, z20.b, z19.b
    zip1 z19.b, z24.b, z18.b
    zip1 z18.b, z23.b, z17.b
    zip2 z17.b, z23.b, z17.b
    zip1 z16.b, z22.b, z16.b
    st1b { z21.b }, p1, [x12]
    st1b { z20.b }, p1, [x12, #1, MUL VL]
    st1b { z19.b }, p1, [x12, #2, MUL VL]
    st1b { z18.b }, p1, [x12, #3, MUL VL]
    st1b { z17.b }, p1, [x12, #4, MUL VL]
    st1b { z16.b }, p1, [x12, #5, MUL VL]
    add x12, x12, x15
    bgt label_4
KAI_ASM_LABEL(label_5)  // Main row loop: Column loop skip
    sub x17, x17, #0x8
    addvl x0, x0, #6
    cmp x17, #0x8
    bge label_1
    cbz x17, label_12
KAI_ASM_LABEL(label_6)  // Main loop skip
KAI_ASM_LABEL(label_7)  // Tail row loop: Head
    mov x14, x1
    cntw x4, ALL, MUL #12
    mov x8, x2
    cntb x7, ALL, MUL #3
    cmp x17, #0x3
    mov x12, x0
    add x11, x14, x3
    csel x6, x4, XZR, GT
    add x10, x11, x3
    csel x5, x4, XZR, GE
    add x9, x10, x3
    csel x10, x10, x16, GE
    add x1, x9, x3
    csel x9, x9, x16, GT
    cmp x17, #0x1
    csel x11, x11, x16, GT
    csel x4, x4, XZR, GT
    cmp x8, x7
    blt label_9
KAI_ASM_LABEL(label_8)  // Tail row loop: Unroll column loop
    ld1b { z27.b }, p1/Z, [x14]
    ld1b { z22.b }, p1/Z, [x11]
    sub x8, x8, x7
    ld1b { z21.b }, p1/Z, [x10]
    ld1b { z17.b }, p1/Z, [x9]
    cmp x8, x7
    ld1b { z26.b }, p1/Z, [x14, #1, MUL VL]
    ld1b { z25.b }, p1/Z, [x11, #1, MUL VL]
    ld1b { z20.b }, p1/Z, [x10, #1, MUL VL]
    ld1b { z19.b }, p1/Z, [x9, #1, MUL VL]
    ld1b { z30.b }, p1/Z, [x14, #2, MUL VL]
    ld1b { z29.b }, p1/Z, [x11, #2, MUL VL]
    zip1 z18.b, z27.b, z21.b
    zip1 z16.b, z22.b, z17.b
    ld1b { z24.b }, p1/Z, [x10, #2, MUL VL]
    ld1b { z23.b }, p1/Z, [x9, #2, MUL VL]
    zip2 z28.b, z27.b, z21.b
    zip2 z17.b, z22.b, z17.b
    zip1 z22.b, z26.b, z20.b
    zip1 z21.b, z25.b, z19.b
    addvl x14, x14, #3
    add x11, x11, x4
    zip2 z27.b, z26.b, z20.b
    zip2 z20.b, z25.b, z19.b
    add x10, x10, x5
    add x9, x9, x6
    zip1 z26.b, z30.b, z24.b
    zip1 z25.b, z29.b, z23.b
    zip1 z19.b, z18.b, z16.b
    zip2 z16.b, z18.b, z16.b
    zip1 z18.b, z28.b, z17.b
    zip2 z24.b, z30.b, z24.b
    zip2 z23.b, z29.b, z23.b
    zip2 z17.b, z28.b, z17.b
    st1b { z19.b }, p1, [x12]
    st1b { z16.b }, p1, [x12, #1, MUL VL]
    zip1 z16.b, z22.b, z21.b
    zip2 z22.b, z22.b, z21.b
    st1b { z18.b }, p1, [x12, #2, MUL VL]
    add x12, x12, x15
    zip1 z21.b, z27.b, z20.b
    zip2 z20.b, z27.b, z20.b
    st1b { z17.b }, p1, [x12]
    zip1 z19.b, z26.b, z25.b
    zip2 z18.b, z26.b, z25.b
    st1b { z16.b }, p1, [x12, #1, MUL VL]
    zip1 z17.b, z24.b, z23.b
    zip2 z16.b, z24.b, z23.b
    st1b { z22.b }, p1, [x12, #2, MUL VL]
    add x12, x12, x15
    st1b { z21.b }, p1, [x12]
    st1b { z20.b }, p1, [x12, #1, MUL VL]
    st1b { z19.b }, p1, [x12, #2, MUL VL]
    add x12, x12, x15
    st1b { z18.b }, p1, [x12]
    st1b { z17.b }, p1, [x12, #1, MUL VL]
    st1b { z16.b }, p1, [x12, #2, MUL VL]
    add x12, x12, x15
    bge label_8
KAI_ASM_LABEL(label_9)  // Tail row loop: Unroll column loop skip
    cbz x8, label_11
KAI_ASM_LABEL(label_10)  // Tail row loop: Column loop
    whilelt p0.b, XZR, x8
    decw x8, ALL, MUL #3
    ld1b { z19.b }, p0/Z, [x14]
    incd x14, ALL, MUL #6
    ld1b { z18.b }, p0/Z, [x11]
    incd x11, ALL, MUL #6
    ld1b { z17.b }, p0/Z, [x10]
    incd x10, ALL, MUL #6
    ld1b { z16.b }, p0/Z, [x9]
    incd x9, ALL, MUL #6
    cmp x8, #0
    zip1 z20.b, z19.b, z17.b
    zip2 z19.b, z19.b, z17.b
    zip1 z17.b, z18.b, z16.b
    zip2 z16.b, z18.b, z16.b
    zip1 z18.b, z20.b, z17.b
    zip2 z17.b, z20.b, z17.b
    zip1 z16.b, z19.b, z16.b
    st1b { z18.b }, p1, [x12]
    st1b { z17.b }, p1, [x12, #1, MUL VL]
    st1b { z16.b }, p1, [x12, #2, MUL VL]
    add x12, x12, x15
    bgt label_10
KAI_ASM_LABEL(label_11)  // Tail row loop: Column loop skip
    sub x17, x17, #0x4
    addvl x0, x0, #3
    cmp x17, #0x1
    bge label_7
KAI_ASM_LABEL(label_12)  // Done
    addvl SP, SP, #3
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_transpose_interleave_3VL_1x4)

    KAI_ASM_END
