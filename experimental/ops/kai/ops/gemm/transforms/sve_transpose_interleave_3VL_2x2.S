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

    KAI_ASM_CODE(sve_transpose_interleave_3VL_2x2)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_transpose_interleave_3VL_2x2)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_transpose_interleave_3VL_2x2)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_transpose_interleave_3VL_2x2)
    stp x19, x20, [sp, -32]!
    str d8, [sp, 16]
    cnth x6, ALL, MUL #3
    mov z16.h, #0
    ptrue p2.b
    addvl SP, SP, #-3
    mov x5, x4
    mov x20, x4
    lsr x6, x6, #0x1
    st1h { z16.h }, p2, [SP]
    st1h { z16.h }, p2, [SP, #1, MUL VL]
    mov x19, SP
    add x5, x5, #0x1
    bfm x5, XZR, #0, #0  // bfc x5, #0, #0x1
    cmp x20, #0x8
    st1h { z16.h }, p2, [SP, #2, MUL VL]
    lsl x5, x5, #0x1
    mul x17, x5, x6
    blt label_6
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x16, x1
    mov x15, x2
    cnth x14, ALL, MUL #3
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
    ld1h { z18.h }, p2/Z, [x16]
    ld1h { z29.h }, p2/Z, [x16, #1, MUL VL]
    mov x5, x13
    add x13, x13, x17
    ld1h { z17.h }, p2/Z, [x12]
    ld1h { z16.h }, p2/Z, [x12, #1, MUL VL]
    mov x4, x13
    sub x15, x15, x14
    ld1h { z21.h }, p2/Z, [x11]
    ld1h { z28.h }, p2/Z, [x11, #1, MUL VL]
    cmp x15, x14
    add x13, x13, x17
    ld1h { z20.h }, p2/Z, [x10]
    ld1h { z27.h }, p2/Z, [x10, #1, MUL VL]
    ld1h { z26.h }, p2/Z, [x9]
    ld1h { z19.h }, p2/Z, [x8]
    zip1 z25.h, z18.h, z17.h
    zip2 z24.h, z18.h, z17.h
    ld1h { z23.h }, p2/Z, [x16, #2, MUL VL]
    ld1h { z18.h }, p2/Z, [x12, #2, MUL VL]
    zip1 z22.h, z29.h, z16.h
    zip2 z8.h, z29.h, z16.h
    ld1h { z17.h }, p2/Z, [x11, #2, MUL VL]
    ld1h { z16.h }, p2/Z, [x10, #2, MUL VL]
    zip1 z7.h, z21.h, z20.h
    zip2 z6.h, z21.h, z20.h
    ld1h { z21.h }, p2/Z, [x9, #1, MUL VL]
    ld1h { z5.h }, p2/Z, [x9, #2, MUL VL]
    zip1 z4.h, z28.h, z27.h
    zip1 z3.h, z26.h, z19.h
    ld1h { z20.h }, p2/Z, [x8, #1, MUL VL]
    ld1h { z2.h }, p2/Z, [x8, #2, MUL VL]
    zip2 z1.h, z26.h, z19.h
    zip1 z0.h, z23.h, z18.h
    ld1h { z19.h }, p2/Z, [x7]
    ld1h { z31.h }, p2/Z, [x7, #1, MUL VL]
    zip2 z30.h, z23.h, z18.h
    zip2 z29.h, z28.h, z27.h
    ld1h { z28.h }, p2/Z, [x7, #2, MUL VL]
    ld1h { z18.h }, p2/Z, [x6]
    zip1 z27.h, z17.h, z16.h
    zip2 z26.h, z17.h, z16.h
    ld1h { z17.h }, p2/Z, [x6, #1, MUL VL]
    ld1h { z16.h }, p2/Z, [x6, #2, MUL VL]
    st1h { z25.h }, p2, [x5]
    zip1 z25.h, z21.h, z20.h
    st1h { z24.h }, p2, [x5, #1, MUL VL]
    zip2 z24.h, z21.h, z20.h
    zip1 z23.h, z5.h, z2.h
    addvl x16, x16, #3
    st1h { z22.h }, p2, [x5, #2, MUL VL]
    zip1 z22.h, z19.h, z18.h
    zip2 z21.h, z19.h, z18.h
    addvl x12, x12, #3
    st1h { z7.h }, p2, [x5, #3, MUL VL]
    zip1 z20.h, z31.h, z17.h
    addvl x11, x11, #3
    addvl x10, x10, #3
    st1h { z6.h }, p2, [x5, #4, MUL VL]
    addvl x9, x9, #3
    addvl x8, x8, #3
    zip2 z19.h, z5.h, z2.h
    st1h { z4.h }, p2, [x5, #5, MUL VL]
    addvl x7, x7, #3
    addvl x6, x6, #3
    zip2 z18.h, z31.h, z17.h
    st1h { z3.h }, p2, [x5, #6, MUL VL]
    zip1 z17.h, z28.h, z16.h
    zip2 z16.h, z28.h, z16.h
    st1h { z1.h }, p2, [x5, #7, MUL VL]
    addvl x5, x5, #12
    st1h { z25.h }, p2, [x5, #-4, MUL VL]
    st1h { z22.h }, p2, [x5, #-3, MUL VL]
    st1h { z21.h }, p2, [x5, #-2, MUL VL]
    st1h { z20.h }, p2, [x5, #-1, MUL VL]
    st1h { z8.h }, p2, [x4]
    st1h { z0.h }, p2, [x4, #1, MUL VL]
    st1h { z30.h }, p2, [x4, #2, MUL VL]
    st1h { z29.h }, p2, [x4, #3, MUL VL]
    st1h { z27.h }, p2, [x4, #4, MUL VL]
    st1h { z26.h }, p2, [x4, #5, MUL VL]
    st1h { z24.h }, p2, [x4, #6, MUL VL]
    st1h { z23.h }, p2, [x4, #7, MUL VL]
    addvl x4, x4, #12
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
    decw x15, ALL, MUL #3
    add x13, x13, x17
    whilelt p1.h, XZR, x5
    dech x5
    whilelt p0.h, XZR, x5
    cmp x15, #0
    ld1h { z19.h }, p1/Z, [x16]
    ld1h { z18.h }, p1/Z, [x12]
    ld1h { z0.h }, p1/Z, [x11]
    ld1h { z31.h }, p1/Z, [x10]
    ld1h { z30.h }, p1/Z, [x9]
    ld1h { z29.h }, p1/Z, [x8]
    ld1h { z17.h }, p0/Z, [x16, #1, MUL VL]
    ld1h { z16.h }, p0/Z, [x12, #1, MUL VL]
    addvl x16, x16, #1
    addvl x12, x12, #1
    ld1h { z22.h }, p0/Z, [x11, #1, MUL VL]
    ld1h { z21.h }, p0/Z, [x10, #1, MUL VL]
    addvl x11, x11, #1
    addvl x10, x10, #1
    ld1h { z28.h }, p0/Z, [x9, #1, MUL VL]
    addvl x9, x9, #1
    ld1h { z27.h }, p0/Z, [x8, #1, MUL VL]
    addvl x8, x8, #1
    ld1h { z26.h }, p1/Z, [x7]
    ld1h { z25.h }, p0/Z, [x7, #1, MUL VL]
    addvl x7, x7, #1
    zip1 z20.h, z19.h, z18.h
    ld1h { z24.h }, p1/Z, [x6]
    ld1h { z23.h }, p0/Z, [x6, #1, MUL VL]
    addvl x6, x6, #1
    zip2 z19.h, z19.h, z18.h
    zip1 z18.h, z17.h, z16.h
    zip1 z17.h, z0.h, z31.h
    incd x16, ALL, MUL #4
    incd x12, ALL, MUL #4
    zip2 z16.h, z0.h, z31.h
    zip1 z22.h, z22.h, z21.h
    st1h { z20.h }, p2, [x4]
    incd x11, ALL, MUL #4
    zip1 z21.h, z30.h, z29.h
    zip2 z20.h, z30.h, z29.h
    st1h { z19.h }, p2, [x4, #1, MUL VL]
    incd x10, ALL, MUL #4
    st1h { z18.h }, p2, [x4, #2, MUL VL]
    incd x9, ALL, MUL #4
    incd x8, ALL, MUL #4
    zip1 z19.h, z28.h, z27.h
    st1h { z17.h }, p2, [x4, #3, MUL VL]
    incd x7, ALL, MUL #4
    incd x6, ALL, MUL #4
    zip1 z18.h, z26.h, z24.h
    st1h { z16.h }, p2, [x4, #4, MUL VL]
    zip2 z17.h, z26.h, z24.h
    zip1 z16.h, z25.h, z23.h
    st1h { z22.h }, p2, [x4, #5, MUL VL]
    st1h { z21.h }, p2, [x4, #6, MUL VL]
    st1h { z20.h }, p2, [x4, #7, MUL VL]
    addvl x4, x4, #12
    st1h { z19.h }, p2, [x4, #-4, MUL VL]
    st1h { z18.h }, p2, [x4, #-3, MUL VL]
    st1h { z17.h }, p2, [x4, #-2, MUL VL]
    st1h { z16.h }, p2, [x4, #-1, MUL VL]
    bgt label_4
KAI_ASM_LABEL(label_5)  // Main row loop: Column loop skip
    sub x20, x20, #0x8
    addvl x0, x0, #12
    cmp x20, #0x8
    bge label_1
    cbz x20, label_12
KAI_ASM_LABEL(label_6)  // Main loop skip
KAI_ASM_LABEL(label_7)  // Tail row loop: Head
    mov x16, x1
    cntw x1, ALL, MUL #12
    mov x6, x2
    cnth x5, ALL, MUL #3
    cmp x20, #0x1
    mov x13, x0
    add x12, x16, x3
    csel x4, x1, XZR, GT
    add x1, x12, x3
    csel x12, x12, x19, GT
    cmp x6, x5
    blt label_9
KAI_ASM_LABEL(label_8)  // Tail row loop: Unroll column loop
    ld1h { z19.h }, p2/Z, [x16]
    ld1h { z23.h }, p2/Z, [x16, #1, MUL VL]
    sub x6, x6, x5
    ld1h { z18.h }, p2/Z, [x12]
    ld1h { z17.h }, p2/Z, [x12, #1, MUL VL]
    cmp x6, x5
    ld1h { z22.h }, p2/Z, [x16, #2, MUL VL]
    ld1h { z16.h }, p2/Z, [x12, #2, MUL VL]
    addvl x16, x16, #3
    add x12, x12, x4
    zip1 z21.h, z19.h, z18.h
    zip2 z20.h, z19.h, z18.h
    zip1 z19.h, z23.h, z17.h
    zip2 z18.h, z23.h, z17.h
    zip1 z17.h, z22.h, z16.h
    zip2 z16.h, z22.h, z16.h
    st1h { z21.h }, p2, [x13]
    st1h { z20.h }, p2, [x13, #1, MUL VL]
    st1h { z19.h }, p2, [x13, #2, MUL VL]
    add x13, x13, x17
    st1h { z18.h }, p2, [x13]
    st1h { z17.h }, p2, [x13, #1, MUL VL]
    st1h { z16.h }, p2, [x13, #2, MUL VL]
    add x13, x13, x17
    bge label_8
KAI_ASM_LABEL(label_9)  // Tail row loop: Unroll column loop skip
    cbz x6, label_11
KAI_ASM_LABEL(label_10)  // Tail row loop: Column loop
    mov x4, x6
    decw x6, ALL, MUL #3
    whilelt p1.h, XZR, x4
    dech x4
    whilelt p0.h, XZR, x4
    cmp x6, #0
    ld1h { z20.h }, p1/Z, [x16]
    ld1h { z17.h }, p1/Z, [x12]
    ld1h { z19.h }, p0/Z, [x16, #1, MUL VL]
    addvl x16, x16, #1
    ld1h { z16.h }, p0/Z, [x12, #1, MUL VL]
    addvl x12, x12, #1
    zip1 z18.h, z20.h, z17.h
    zip2 z17.h, z20.h, z17.h
    incd x16, ALL, MUL #4
    incd x12, ALL, MUL #4
    zip1 z16.h, z19.h, z16.h
    st1h { z18.h }, p2, [x13]
    st1h { z17.h }, p2, [x13, #1, MUL VL]
    st1h { z16.h }, p2, [x13, #2, MUL VL]
    add x13, x13, x17
    bgt label_10
KAI_ASM_LABEL(label_11)  // Tail row loop: Column loop skip
    sub x20, x20, #0x2
    addvl x0, x0, #3
    cmp x20, #0x1
    bge label_7
KAI_ASM_LABEL(label_12)  // Done
    addvl SP, SP, #3
    ldr d8, [sp, 16]
    ldp x19, x20, [sp], 32
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_transpose_interleave_3VL_2x2)

    KAI_ASM_END
