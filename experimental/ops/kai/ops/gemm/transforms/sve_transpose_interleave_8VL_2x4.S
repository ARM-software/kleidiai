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

    KAI_ASM_CODE(sve_transpose_interleave_8VL_2x4)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_transpose_interleave_8VL_2x4)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_transpose_interleave_8VL_2x4)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_transpose_interleave_8VL_2x4)
    stp x19, x20, [sp, -80]!
    stp d8, d9, [sp, 16]
    stp d10, d11, [sp, 32]
    stp d12, d13, [sp, 48]
    stp d14, d15, [sp, 64]
    cnth x6, ALL, MUL #8
    mov z2.h, #0
    ptrue p2.b
    addvl SP, SP, #-4
    mov x5, x4
    mov x20, x4
    lsr x6, x6, #0x2
    st1h { z2.h }, p2, [SP]
    st1h { z2.h }, p2, [SP, #1, MUL VL]
    mov x19, SP
    add x5, x5, #0x3
    bfm x5, XZR, #0, #0x1  // bfc x5, #0, #0x2
    cmp x20, #0x8
    st1h { z2.h }, p2, [SP, #2, MUL VL]
    st1h { z2.h }, p2, [SP, #3, MUL VL]
    lsl x5, x5, #0x1
    mul x17, x5, x6
    blt label_6
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x16, x1
    mov x15, x2
    cnth x14, ALL, MUL #4
    mov x13, x0
    add x12, x16, x3
    add x11, x12, x3
    add x10, x11, x3
    add x9, x10, x3
    add x8, x9, x3
    cmp x15, x14
    add x7, x8, x3
    add x6, x7, x3
    add x1, x6, x3
    blt label_3
KAI_ASM_LABEL(label_2)  // Main row loop: Unroll column loop
    ld1h { z0.h }, p2/Z, [x16]
    ld1h { z12.h }, p2/Z, [x16, #1, MUL VL]
    mov x5, x13
    add x13, x13, x17
    ld1h { z5.h }, p2/Z, [x12]
    ld1h { z23.h }, p2/Z, [x12, #1, MUL VL]
    mov x4, x13
    sub x15, x15, x14
    ld1h { z6.h }, p2/Z, [x11]
    ld1h { z22.h }, p2/Z, [x11, #1, MUL VL]
    cmp x15, x14
    add x13, x13, x17
    ld1h { z18.h }, p2/Z, [x10]
    ld1h { z8.h }, p2/Z, [x10, #1, MUL VL]
    ld1h { z15.h }, p2/Z, [x16, #2, MUL VL]
    ld1h { z7.h }, p2/Z, [x16, #3, MUL VL]
    addvl x16, x16, #4
    ld1h { z11.h }, p2/Z, [x12, #2, MUL VL]
    ld1h { z9.h }, p2/Z, [x12, #3, MUL VL]
    zip1 z30.h, z0.h, z6.h
    zip2 z6.h, z0.h, z6.h
    ld1h { z17.h }, p2/Z, [x11, #2, MUL VL]
    ld1h { z1.h }, p2/Z, [x11, #3, MUL VL]
    zip1 z27.h, z5.h, z18.h
    zip2 z0.h, z5.h, z18.h
    ld1h { z14.h }, p2/Z, [x10, #2, MUL VL]
    ld1h { z4.h }, p2/Z, [x10, #3, MUL VL]
    zip1 z20.h, z12.h, z22.h
    zip1 z24.h, z23.h, z8.h
    ld1h { z3.h }, p2/Z, [x9]
    ld1h { z28.h }, p2/Z, [x9, #1, MUL VL]
    zip2 z12.h, z12.h, z22.h
    zip2 z8.h, z23.h, z8.h
    ld1h { z5.h }, p2/Z, [x8]
    ld1h { z13.h }, p2/Z, [x8, #1, MUL VL]
    zip1 z21.h, z30.h, z27.h
    zip2 z16.h, z30.h, z27.h
    ld1h { z19.h }, p2/Z, [x7]
    ld1h { z23.h }, p2/Z, [x7, #1, MUL VL]
    zip1 z25.h, z6.h, z0.h
    zip2 z26.h, z6.h, z0.h
    ld1h { z10.h }, p2/Z, [x6]
    ld1h { z0.h }, p2/Z, [x6, #1, MUL VL]
    zip1 z29.h, z20.h, z24.h
    zip2 z24.h, z20.h, z24.h
    ld1h { z27.h }, p2/Z, [x9, #2, MUL VL]
    ld1h { z22.h }, p2/Z, [x9, #3, MUL VL]
    zip1 z2.h, z12.h, z8.h
    zip2 z18.h, z12.h, z8.h
    ld1h { z12.h }, p2/Z, [x8, #2, MUL VL]
    ld1h { z30.h }, p2/Z, [x8, #3, MUL VL]
    zip1 z8.h, z3.h, z19.h
    zip2 z31.h, z3.h, z19.h
    ld1h { z19.h }, p2/Z, [x7, #2, MUL VL]
    ld1h { z6.h }, p2/Z, [x7, #3, MUL VL]
    zip1 z3.h, z5.h, z10.h
    zip2 z20.h, z5.h, z10.h
    ld1h { z5.h }, p2/Z, [x6, #2, MUL VL]
    ld1h { z10.h }, p2/Z, [x6, #3, MUL VL]
    st1h { z21.h }, p2, [x5]
    zip1 z21.h, z28.h, z23.h
    zip2 z28.h, z28.h, z23.h
    zip1 z23.h, z13.h, z0.h
    st1h { z16.h }, p2, [x5, #1, MUL VL]
    addvl x12, x12, #4
    zip2 z16.h, z13.h, z0.h
    st1h { z25.h }, p2, [x5, #2, MUL VL]
    zip1 z0.h, z15.h, z17.h
    addvl x11, x11, #4
    st1h { z26.h }, p2, [x5, #3, MUL VL]
    zip1 z25.h, z11.h, z14.h
    zip2 z17.h, z15.h, z17.h
    addvl x10, x10, #4
    st1h { z29.h }, p2, [x5, #4, MUL VL]
    zip2 z11.h, z11.h, z14.h
    zip1 z13.h, z7.h, z1.h
    addvl x9, x9, #4
    st1h { z24.h }, p2, [x5, #5, MUL VL]
    zip1 z26.h, z9.h, z4.h
    zip2 z29.h, z7.h, z1.h
    addvl x8, x8, #4
    st1h { z2.h }, p2, [x5, #6, MUL VL]
    zip2 z24.h, z9.h, z4.h
    zip1 z1.h, z8.h, z3.h
    addvl x7, x7, #4
    st1h { z18.h }, p2, [x5, #7, MUL VL]
    addvl x5, x5, #16
    zip2 z3.h, z8.h, z3.h
    zip1 z2.h, z31.h, z20.h
    zip2 z31.h, z31.h, z20.h
    zip1 z9.h, z21.h, z23.h
    addvl x6, x6, #4
    zip2 z18.h, z21.h, z23.h
    zip1 z20.h, z28.h, z16.h
    zip2 z16.h, z28.h, z16.h
    st1h { z1.h }, p2, [x5, #-8, MUL VL]
    zip1 z1.h, z0.h, z25.h
    st1h { z3.h }, p2, [x5, #-7, MUL VL]
    zip2 z0.h, z0.h, z25.h
    zip1 z3.h, z17.h, z11.h
    st1h { z2.h }, p2, [x5, #-6, MUL VL]
    zip2 z2.h, z17.h, z11.h
    zip1 z28.h, z13.h, z26.h
    st1h { z31.h }, p2, [x5, #-5, MUL VL]
    zip2 z31.h, z13.h, z26.h
    zip1 z26.h, z29.h, z24.h
    st1h { z9.h }, p2, [x5, #-4, MUL VL]
    zip2 z25.h, z29.h, z24.h
    zip1 z29.h, z27.h, z19.h
    st1h { z18.h }, p2, [x5, #-3, MUL VL]
    zip1 z8.h, z12.h, z5.h
    zip2 z27.h, z27.h, z19.h
    st1h { z20.h }, p2, [x5, #-2, MUL VL]
    zip2 z18.h, z12.h, z5.h
    zip1 z4.h, z22.h, z6.h
    st1h { z16.h }, p2, [x5, #-1, MUL VL]
    zip1 z17.h, z30.h, z10.h
    zip2 z24.h, z22.h, z6.h
    zip2 z16.h, z30.h, z10.h
    st1h { z1.h }, p2, [x4]
    zip1 z23.h, z29.h, z8.h
    st1h { z0.h }, p2, [x4, #1, MUL VL]
    zip2 z22.h, z29.h, z8.h
    zip1 z21.h, z27.h, z18.h
    st1h { z3.h }, p2, [x4, #2, MUL VL]
    zip2 z20.h, z27.h, z18.h
    zip1 z19.h, z4.h, z17.h
    st1h { z2.h }, p2, [x4, #3, MUL VL]
    zip2 z18.h, z4.h, z17.h
    zip1 z17.h, z24.h, z16.h
    st1h { z28.h }, p2, [x4, #4, MUL VL]
    zip2 z16.h, z24.h, z16.h
    st1h { z31.h }, p2, [x4, #5, MUL VL]
    st1h { z26.h }, p2, [x4, #6, MUL VL]
    st1h { z25.h }, p2, [x4, #7, MUL VL]
    addvl x4, x4, #16
    st1h { z23.h }, p2, [x4, #-8, MUL VL]
    st1h { z22.h }, p2, [x4, #-7, MUL VL]
    st1h { z21.h }, p2, [x4, #-6, MUL VL]
    st1h { z20.h }, p2, [x4, #-5, MUL VL]
    st1h { z19.h }, p2, [x4, #-4, MUL VL]
    st1h { z18.h }, p2, [x4, #-3, MUL VL]
    st1h { z17.h }, p2, [x4, #-2, MUL VL]
    st1h { z16.h }, p2, [x4, #-1, MUL VL]
    bge label_2
KAI_ASM_LABEL(label_3)  // Main row loop: Unroll column loop skip
    cbz x15, label_5
KAI_ASM_LABEL(label_4)  // Main row loop: Column loop
    mov x5, x15
    mov x4, x13
    decd x15, ALL, MUL #8
    add x13, x13, x17
    whilelt p1.h, XZR, x5
    dech x5
    whilelt p0.h, XZR, x5
    cmp x15, #0
    ld1h { z24.h }, p1/Z, [x16]
    ld1h { z23.h }, p1/Z, [x12]
    ld1h { z22.h }, p1/Z, [x11]
    ld1h { z16.h }, p1/Z, [x10]
    ld1h { z2.h }, p1/Z, [x9]
    ld1h { z1.h }, p1/Z, [x8]
    ld1h { z21.h }, p0/Z, [x16, #1, MUL VL]
    ld1h { z26.h }, p0/Z, [x12, #1, MUL VL]
    addvl x16, x16, #2
    addvl x12, x12, #2
    ld1h { z20.h }, p0/Z, [x11, #1, MUL VL]
    ld1h { z19.h }, p0/Z, [x10, #1, MUL VL]
    zip1 z18.h, z24.h, z22.h
    zip1 z17.h, z23.h, z16.h
    ld1h { z0.h }, p0/Z, [x9, #1, MUL VL]
    ld1h { z31.h }, p0/Z, [x8, #1, MUL VL]
    zip2 z25.h, z24.h, z22.h
    zip2 z16.h, z23.h, z16.h
    ld1h { z30.h }, p1/Z, [x7]
    ld1h { z29.h }, p0/Z, [x7, #1, MUL VL]
    addvl x11, x11, #2
    addvl x10, x10, #2
    ld1h { z24.h }, p1/Z, [x6]
    ld1h { z28.h }, p0/Z, [x6, #1, MUL VL]
    zip1 z23.h, z21.h, z20.h
    zip1 z22.h, z26.h, z19.h
    zip2 z21.h, z21.h, z20.h
    zip2 z20.h, z26.h, z19.h
    addvl x9, x9, #2
    addvl x8, x8, #2
    zip1 z19.h, z18.h, z17.h
    zip2 z18.h, z18.h, z17.h
    addvl x7, x7, #2
    addvl x6, x6, #2
    zip1 z17.h, z25.h, z16.h
    zip2 z16.h, z25.h, z16.h
    zip1 z27.h, z23.h, z22.h
    zip2 z23.h, z23.h, z22.h
    zip1 z26.h, z21.h, z20.h
    zip2 z25.h, z21.h, z20.h
    st1h { z19.h }, p2, [x4]
    zip1 z22.h, z2.h, z30.h
    zip1 z21.h, z1.h, z24.h
    st1h { z18.h }, p2, [x4, #1, MUL VL]
    zip2 z20.h, z2.h, z30.h
    zip2 z19.h, z1.h, z24.h
    st1h { z17.h }, p2, [x4, #2, MUL VL]
    zip1 z18.h, z0.h, z29.h
    zip1 z17.h, z31.h, z28.h
    st1h { z16.h }, p2, [x4, #3, MUL VL]
    zip2 z24.h, z0.h, z29.h
    zip2 z16.h, z31.h, z28.h
    st1h { z27.h }, p2, [x4, #4, MUL VL]
    st1h { z23.h }, p2, [x4, #5, MUL VL]
    zip1 z23.h, z22.h, z21.h
    zip2 z22.h, z22.h, z21.h
    st1h { z26.h }, p2, [x4, #6, MUL VL]
    zip1 z21.h, z20.h, z19.h
    zip2 z20.h, z20.h, z19.h
    st1h { z25.h }, p2, [x4, #7, MUL VL]
    addvl x4, x4, #16
    zip1 z19.h, z18.h, z17.h
    zip2 z18.h, z18.h, z17.h
    zip1 z17.h, z24.h, z16.h
    zip2 z16.h, z24.h, z16.h
    st1h { z23.h }, p2, [x4, #-8, MUL VL]
    st1h { z22.h }, p2, [x4, #-7, MUL VL]
    st1h { z21.h }, p2, [x4, #-6, MUL VL]
    st1h { z20.h }, p2, [x4, #-5, MUL VL]
    st1h { z19.h }, p2, [x4, #-4, MUL VL]
    st1h { z18.h }, p2, [x4, #-3, MUL VL]
    st1h { z17.h }, p2, [x4, #-2, MUL VL]
    st1h { z16.h }, p2, [x4, #-1, MUL VL]
    bgt label_4
KAI_ASM_LABEL(label_5)  // Main row loop: Column loop skip
    sub x20, x20, #0x8
    addvl x0, x0, #16
    cmp x20, #0x8
    bge label_1
    cbz x20, label_12
KAI_ASM_LABEL(label_6)  // Main loop skip
KAI_ASM_LABEL(label_7)  // Tail row loop: Head
    mov x16, x1
    cntw x4, ALL, MUL #16
    mov x8, x2
    cnth x7, ALL, MUL #4
    cmp x20, #0x3
    mov x13, x0
    add x12, x16, x3
    csel x6, x4, XZR, GT
    add x11, x12, x3
    csel x5, x4, XZR, GE
    add x10, x11, x3
    csel x11, x11, x19, GE
    add x1, x10, x3
    csel x10, x10, x19, GT
    cmp x20, #0x1
    csel x12, x12, x19, GT
    csel x4, x4, XZR, GT
    cmp x8, x7
    blt label_9
KAI_ASM_LABEL(label_8)  // Tail row loop: Unroll column loop
    ld1h { z18.h }, p2/Z, [x16]
    ld1h { z30.h }, p2/Z, [x16, #1, MUL VL]
    sub x8, x8, x7
    ld1h { z24.h }, p2/Z, [x12]
    ld1h { z29.h }, p2/Z, [x12, #1, MUL VL]
    cmp x8, x7
    ld1h { z17.h }, p2/Z, [x11]
    ld1h { z23.h }, p2/Z, [x11, #1, MUL VL]
    ld1h { z16.h }, p2/Z, [x10]
    ld1h { z22.h }, p2/Z, [x10, #1, MUL VL]
    ld1h { z21.h }, p2/Z, [x16, #2, MUL VL]
    ld1h { z4.h }, p2/Z, [x16, #3, MUL VL]
    addvl x16, x16, #4
    ld1h { z28.h }, p2/Z, [x12, #2, MUL VL]
    ld1h { z27.h }, p2/Z, [x12, #3, MUL VL]
    zip1 z3.h, z18.h, z17.h
    zip2 z2.h, z18.h, z17.h
    ld1h { z20.h }, p2/Z, [x11, #2, MUL VL]
    ld1h { z19.h }, p2/Z, [x11, #3, MUL VL]
    zip1 z18.h, z24.h, z16.h
    zip2 z1.h, z24.h, z16.h
    ld1h { z17.h }, p2/Z, [x10, #2, MUL VL]
    ld1h { z16.h }, p2/Z, [x10, #3, MUL VL]
    zip1 z26.h, z30.h, z23.h
    zip1 z25.h, z29.h, z22.h
    zip2 z24.h, z30.h, z23.h
    zip2 z23.h, z29.h, z22.h
    add x12, x12, x4
    add x11, x11, x5
    zip1 z22.h, z21.h, z20.h
    zip2 z0.h, z21.h, z20.h
    add x10, x10, x6
    zip1 z21.h, z28.h, z17.h
    zip2 z31.h, z28.h, z17.h
    zip1 z30.h, z4.h, z19.h
    zip1 z29.h, z27.h, z16.h
    zip2 z28.h, z4.h, z19.h
    zip2 z27.h, z27.h, z16.h
    zip1 z20.h, z3.h, z18.h
    zip2 z19.h, z3.h, z18.h
    zip1 z18.h, z2.h, z1.h
    zip2 z17.h, z2.h, z1.h
    zip1 z16.h, z26.h, z25.h
    zip2 z26.h, z26.h, z25.h
    zip1 z25.h, z24.h, z23.h
    zip2 z24.h, z24.h, z23.h
    st1h { z20.h }, p2, [x13]
    st1h { z19.h }, p2, [x13, #1, MUL VL]
    zip1 z23.h, z22.h, z21.h
    zip2 z22.h, z22.h, z21.h
    st1h { z18.h }, p2, [x13, #2, MUL VL]
    zip1 z21.h, z0.h, z31.h
    zip2 z20.h, z0.h, z31.h
    st1h { z17.h }, p2, [x13, #3, MUL VL]
    zip1 z19.h, z30.h, z29.h
    zip2 z18.h, z30.h, z29.h
    st1h { z16.h }, p2, [x13, #4, MUL VL]
    zip1 z17.h, z28.h, z27.h
    zip2 z16.h, z28.h, z27.h
    st1h { z26.h }, p2, [x13, #5, MUL VL]
    st1h { z25.h }, p2, [x13, #6, MUL VL]
    st1h { z24.h }, p2, [x13, #7, MUL VL]
    add x13, x13, x17
    st1h { z23.h }, p2, [x13]
    st1h { z22.h }, p2, [x13, #1, MUL VL]
    st1h { z21.h }, p2, [x13, #2, MUL VL]
    st1h { z20.h }, p2, [x13, #3, MUL VL]
    st1h { z19.h }, p2, [x13, #4, MUL VL]
    st1h { z18.h }, p2, [x13, #5, MUL VL]
    st1h { z17.h }, p2, [x13, #6, MUL VL]
    st1h { z16.h }, p2, [x13, #7, MUL VL]
    add x13, x13, x17
    bge label_8
KAI_ASM_LABEL(label_9)  // Tail row loop: Unroll column loop skip
    cbz x8, label_11
KAI_ASM_LABEL(label_10)  // Tail row loop: Column loop
    mov x4, x8
    decd x8, ALL, MUL #8
    whilelt p1.h, XZR, x4
    dech x4
    whilelt p0.h, XZR, x4
    cmp x8, #0
    ld1h { z20.h }, p1/Z, [x16]
    ld1h { z19.h }, p1/Z, [x12]
    ld1h { z18.h }, p1/Z, [x11]
    ld1h { z17.h }, p1/Z, [x10]
    ld1h { z24.h }, p0/Z, [x16, #1, MUL VL]
    addvl x16, x16, #2
    ld1h { z25.h }, p0/Z, [x12, #1, MUL VL]
    addvl x12, x12, #2
    ld1h { z23.h }, p0/Z, [x11, #1, MUL VL]
    ld1h { z16.h }, p0/Z, [x10, #1, MUL VL]
    addvl x11, x11, #2
    addvl x10, x10, #2
    zip1 z22.h, z20.h, z18.h
    zip1 z21.h, z19.h, z17.h
    zip2 z20.h, z20.h, z18.h
    zip2 z19.h, z19.h, z17.h
    zip1 z18.h, z24.h, z23.h
    zip1 z17.h, z25.h, z16.h
    zip2 z24.h, z24.h, z23.h
    zip2 z16.h, z25.h, z16.h
    zip1 z23.h, z22.h, z21.h
    zip2 z22.h, z22.h, z21.h
    zip1 z21.h, z20.h, z19.h
    zip2 z20.h, z20.h, z19.h
    zip1 z19.h, z18.h, z17.h
    zip2 z18.h, z18.h, z17.h
    zip1 z17.h, z24.h, z16.h
    zip2 z16.h, z24.h, z16.h
    st1h { z23.h }, p2, [x13]
    st1h { z22.h }, p2, [x13, #1, MUL VL]
    st1h { z21.h }, p2, [x13, #2, MUL VL]
    st1h { z20.h }, p2, [x13, #3, MUL VL]
    st1h { z19.h }, p2, [x13, #4, MUL VL]
    st1h { z18.h }, p2, [x13, #5, MUL VL]
    st1h { z17.h }, p2, [x13, #6, MUL VL]
    st1h { z16.h }, p2, [x13, #7, MUL VL]
    add x13, x13, x17
    bgt label_10
KAI_ASM_LABEL(label_11)  // Tail row loop: Column loop skip
    sub x20, x20, #0x4
    addvl x0, x0, #8
    cmp x20, #0x1
    bge label_7
KAI_ASM_LABEL(label_12)  // Done
    addvl SP, SP, #4
    ldp d8, d9, [sp, 16]
    ldp d10, d11, [sp, 32]
    ldp d12, d13, [sp, 48]
    ldp d14, d15, [sp, 64]
    ldp x19, x20, [sp], 80
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_transpose_interleave_8VL_2x4)

    KAI_ASM_END
