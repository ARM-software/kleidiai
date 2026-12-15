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

    KAI_ASM_CODE(sve_transpose_interleave_8VL_1x8)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_transpose_interleave_8VL_1x8)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_transpose_interleave_8VL_1x8)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_transpose_interleave_8VL_1x8)
    stp x19, x20, [sp, -64]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    str x25, [sp, 48]
    cntb x6, ALL, MUL #8
    mov z16.b, #0
    ptrue p1.b
    addvl SP, SP, #-2
    mov x5, x4
    lsr x6, x6, #0x3
    mov x25, x4
    st1b { z16.b }, p1, [SP]
    st1b { z16.b }, p1, [SP, #1, MUL VL]
    mov x24, SP
    add x5, x5, #0x7
    bfm x5, XZR, #0, #0x2  // bfc x5, #0, #0x3
    mul x23, x5, x6
    cbz x4, label_6
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x22, x1
    cntw x4, ALL, MUL #8
    cmp x25, #0x7
    mov x21, x2
    cntb x20, ALL, MUL #2
    mov x19, x0
    add x17, x22, x3
    csel x16, x4, XZR, GT
    add x15, x17, x3
    csel x14, x4, XZR, GE
    add x13, x15, x3
    add x12, x13, x3
    add x11, x12, x3
    add x10, x11, x3
    add x9, x10, x3
    csel x10, x10, x24, GE
    add x1, x9, x3
    csel x9, x9, x24, GT
    cmp x25, #0x5
    csel x11, x11, x24, GT
    csel x8, x4, XZR, GT
    csel x12, x12, x24, GE
    csel x7, x4, XZR, GE
    cmp x25, #0x3
    csel x13, x13, x24, GT
    csel x6, x4, XZR, GT
    csel x15, x15, x24, GE
    csel x5, x4, XZR, GE
    cmp x25, #0x1
    csel x17, x17, x24, GT
    csel x4, x4, XZR, GT
    cmp x21, x20
    blt label_3
KAI_ASM_LABEL(label_2)  // Main row loop: Unroll column loop
    ld1b { z24.b }, p1/Z, [x22]
    ld1b { z0.b }, p1/Z, [x17]
    sub x21, x21, x20
    ld1b { z31.b }, p1/Z, [x15]
    ld1b { z30.b }, p1/Z, [x13]
    cmp x21, x20
    ld1b { z23.b }, p1/Z, [x12]
    ld1b { z29.b }, p1/Z, [x11]
    ld1b { z22.b }, p1/Z, [x10]
    ld1b { z21.b }, p1/Z, [x9]
    ld1b { z28.b }, p1/Z, [x22, #1, MUL VL]
    ld1b { z4.b }, p1/Z, [x17, #1, MUL VL]
    addvl x22, x22, #2
    add x17, x17, x4
    ld1b { z27.b }, p1/Z, [x15, #1, MUL VL]
    ld1b { z20.b }, p1/Z, [x13, #1, MUL VL]
    zip1 z3.b, z24.b, z23.b
    zip1 z2.b, z0.b, z29.b
    ld1b { z19.b }, p1/Z, [x12, #1, MUL VL]
    ld1b { z18.b }, p1/Z, [x11, #1, MUL VL]
    zip1 z26.b, z31.b, z22.b
    zip1 z25.b, z30.b, z21.b
    ld1b { z17.b }, p1/Z, [x10, #1, MUL VL]
    ld1b { z16.b }, p1/Z, [x9, #1, MUL VL]
    zip2 z24.b, z24.b, z23.b
    zip2 z23.b, z31.b, z22.b
    zip2 z22.b, z0.b, z29.b
    zip2 z21.b, z30.b, z21.b
    add x15, x15, x5
    add x13, x13, x6
    zip1 z0.b, z28.b, z19.b
    zip1 z31.b, z4.b, z18.b
    add x12, x12, x7
    add x11, x11, x8
    zip1 z30.b, z27.b, z17.b
    zip1 z29.b, z20.b, z16.b
    add x10, x10, x14
    add x9, x9, x16
    zip2 z1.b, z28.b, z19.b
    zip2 z28.b, z27.b, z17.b
    zip2 z27.b, z4.b, z18.b
    zip2 z20.b, z20.b, z16.b
    zip1 z19.b, z3.b, z26.b
    zip1 z18.b, z2.b, z25.b
    zip2 z17.b, z3.b, z26.b
    zip2 z16.b, z2.b, z25.b
    zip1 z26.b, z24.b, z23.b
    zip1 z25.b, z22.b, z21.b
    zip2 z24.b, z24.b, z23.b
    zip2 z23.b, z22.b, z21.b
    zip1 z22.b, z0.b, z30.b
    zip1 z21.b, z31.b, z29.b
    zip2 z0.b, z0.b, z30.b
    zip2 z31.b, z31.b, z29.b
    zip1 z30.b, z1.b, z28.b
    zip1 z29.b, z27.b, z20.b
    zip2 z28.b, z1.b, z28.b
    zip2 z27.b, z27.b, z20.b
    zip1 z20.b, z19.b, z18.b
    zip2 z19.b, z19.b, z18.b
    zip1 z18.b, z17.b, z16.b
    zip2 z17.b, z17.b, z16.b
    zip1 z16.b, z26.b, z25.b
    zip2 z26.b, z26.b, z25.b
    zip1 z25.b, z24.b, z23.b
    zip2 z24.b, z24.b, z23.b
    st1b { z20.b }, p1, [x19]
    st1b { z19.b }, p1, [x19, #1, MUL VL]
    zip1 z23.b, z22.b, z21.b
    zip2 z22.b, z22.b, z21.b
    st1b { z18.b }, p1, [x19, #2, MUL VL]
    zip1 z21.b, z0.b, z31.b
    zip2 z20.b, z0.b, z31.b
    st1b { z17.b }, p1, [x19, #3, MUL VL]
    zip1 z19.b, z30.b, z29.b
    zip2 z18.b, z30.b, z29.b
    st1b { z16.b }, p1, [x19, #4, MUL VL]
    zip1 z17.b, z28.b, z27.b
    zip2 z16.b, z28.b, z27.b
    st1b { z26.b }, p1, [x19, #5, MUL VL]
    st1b { z25.b }, p1, [x19, #6, MUL VL]
    st1b { z24.b }, p1, [x19, #7, MUL VL]
    add x19, x19, x23
    st1b { z23.b }, p1, [x19]
    st1b { z22.b }, p1, [x19, #1, MUL VL]
    st1b { z21.b }, p1, [x19, #2, MUL VL]
    st1b { z20.b }, p1, [x19, #3, MUL VL]
    st1b { z19.b }, p1, [x19, #4, MUL VL]
    st1b { z18.b }, p1, [x19, #5, MUL VL]
    st1b { z17.b }, p1, [x19, #6, MUL VL]
    st1b { z16.b }, p1, [x19, #7, MUL VL]
    add x19, x19, x23
    bge label_2
KAI_ASM_LABEL(label_3)  // Main row loop: Unroll column loop skip
    cbz x21, label_5
KAI_ASM_LABEL(label_4)  // Main row loop: Column loop
    whilelt p0.b, XZR, x21
    decd x21, ALL, MUL #8
    ld1b { z19.b }, p0/Z, [x22]
    addvl x22, x22, #1
    ld1b { z26.b }, p0/Z, [x17]
    addvl x17, x17, #1
    ld1b { z22.b }, p0/Z, [x15]
    addvl x15, x15, #1
    ld1b { z25.b }, p0/Z, [x13]
    addvl x13, x13, #1
    ld1b { z18.b }, p0/Z, [x12]
    ld1b { z21.b }, p0/Z, [x11]
    ld1b { z17.b }, p0/Z, [x10]
    cmp x21, #0
    addvl x12, x12, #1
    ld1b { z16.b }, p0/Z, [x9]
    addvl x11, x11, #1
    addvl x10, x10, #1
    zip1 z20.b, z19.b, z18.b
    zip2 z24.b, z19.b, z18.b
    addvl x9, x9, #1
    zip1 z19.b, z22.b, z17.b
    zip1 z18.b, z26.b, z21.b
    zip2 z23.b, z22.b, z17.b
    zip1 z17.b, z25.b, z16.b
    zip2 z22.b, z26.b, z21.b
    zip2 z16.b, z25.b, z16.b
    zip1 z21.b, z20.b, z19.b
    zip2 z20.b, z20.b, z19.b
    zip1 z25.b, z24.b, z23.b
    zip1 z19.b, z18.b, z17.b
    zip2 z18.b, z18.b, z17.b
    zip1 z17.b, z22.b, z16.b
    zip2 z24.b, z24.b, z23.b
    zip2 z23.b, z22.b, z16.b
    zip1 z16.b, z21.b, z19.b
    zip2 z22.b, z21.b, z19.b
    zip1 z21.b, z20.b, z18.b
    zip2 z20.b, z20.b, z18.b
    zip1 z19.b, z25.b, z17.b
    zip2 z18.b, z25.b, z17.b
    zip1 z17.b, z24.b, z23.b
    st1b { z16.b }, p1, [x19]
    zip2 z16.b, z24.b, z23.b
    st1b { z22.b }, p1, [x19, #1, MUL VL]
    st1b { z21.b }, p1, [x19, #2, MUL VL]
    st1b { z20.b }, p1, [x19, #3, MUL VL]
    st1b { z19.b }, p1, [x19, #4, MUL VL]
    st1b { z18.b }, p1, [x19, #5, MUL VL]
    st1b { z17.b }, p1, [x19, #6, MUL VL]
    st1b { z16.b }, p1, [x19, #7, MUL VL]
    add x19, x19, x23
    bgt label_4
KAI_ASM_LABEL(label_5)  // Main row loop: Column loop skip
    sub x25, x25, #0x8
    addvl x0, x0, #8
    cmp x25, #0x1
    bge label_1
KAI_ASM_LABEL(label_6)  // Done
    addvl SP, SP, #2
    ldp x21, x22, [sp, 16]
    ldp x23, x24, [sp, 32]
    ldr x25, [sp, 48]
    ldp x19, x20, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_transpose_interleave_8VL_1x8)

    KAI_ASM_END
