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

    KAI_ASM_CODE(sve_transpose_interleave_2VL_2x4)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_transpose_interleave_2VL_2x4)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_transpose_interleave_2VL_2x4)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_transpose_interleave_2VL_2x4)

    cnth x6, ALL, MUL #2
    mov z16.h, #0
    ptrue p1.b
    addvl SP, SP, #-1
    mov x5, x4
    mov x17, x4
    lsr x6, x6, #0x2
    st1h { z16.h }, p1, [SP]
    mov x16, SP
    add x5, x5, #0x3
    bfm x5, XZR, #0, #0x1  // bfc x5, #0, #0x2
    cmp x17, #0x8
    lsl x5, x5, #0x1
    mul x15, x5, x6
    blt label_6
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x14, x1
    mov x13, x2
    cnth x8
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
    ld1h { z25.h }, p1/Z, [x14]
    ld1h { z24.h }, p1/Z, [x11]
    sub x13, x13, x8
    addvl x14, x14, #1
    ld1h { z19.h }, p1/Z, [x10]
    ld1h { z18.h }, p1/Z, [x9]
    cmp x13, x8
    addvl x11, x11, #1
    ld1h { z23.h }, p1/Z, [x7]
    ld1h { z22.h }, p1/Z, [x6]
    addvl x10, x10, #1
    addvl x9, x9, #1
    ld1h { z21.h }, p1/Z, [x5]
    ld1h { z17.h }, p1/Z, [x4]
    addvl x7, x7, #1
    addvl x6, x6, #1
    zip1 z20.h, z25.h, z19.h
    zip1 z16.h, z24.h, z18.h
    addvl x5, x5, #1
    addvl x4, x4, #1
    zip2 z25.h, z25.h, z19.h
    zip2 z24.h, z24.h, z18.h
    zip1 z19.h, z23.h, z21.h
    zip1 z18.h, z22.h, z17.h
    zip2 z23.h, z23.h, z21.h
    zip2 z22.h, z22.h, z17.h
    zip1 z17.h, z20.h, z16.h
    zip2 z16.h, z20.h, z16.h
    zip1 z21.h, z19.h, z18.h
    zip2 z20.h, z19.h, z18.h
    zip1 z19.h, z25.h, z24.h
    zip2 z18.h, z25.h, z24.h
    st1h { z17.h }, p1, [x12]
    st1h { z16.h }, p1, [x12, #1, MUL VL]
    zip1 z17.h, z23.h, z22.h
    zip2 z16.h, z23.h, z22.h
    st1h { z21.h }, p1, [x12, #2, MUL VL]
    st1h { z20.h }, p1, [x12, #3, MUL VL]
    add x12, x12, x15
    st1h { z19.h }, p1, [x12]
    st1h { z18.h }, p1, [x12, #1, MUL VL]
    st1h { z17.h }, p1, [x12, #2, MUL VL]
    st1h { z16.h }, p1, [x12, #3, MUL VL]
    add x12, x12, x15
    bge label_2
KAI_ASM_LABEL(label_3)  // Main row loop: Unroll column loop skip
    cbz x13, label_5
KAI_ASM_LABEL(label_4)  // Main row loop: Column loop
    whilelt p0.h, XZR, x13
    decd x13, ALL, MUL #2
    ld1h { z23.h }, p0/Z, [x14]
    incd x14, ALL, MUL #4
    ld1h { z22.h }, p0/Z, [x11]
    incd x11, ALL, MUL #4
    ld1h { z18.h }, p0/Z, [x10]
    incd x10, ALL, MUL #4
    ld1h { z17.h }, p0/Z, [x9]
    incd x9, ALL, MUL #4
    ld1h { z20.h }, p0/Z, [x7]
    ld1h { z21.h }, p0/Z, [x6]
    ld1h { z19.h }, p0/Z, [x5]
    cmp x13, #0
    incd x7, ALL, MUL #4
    ld1h { z16.h }, p0/Z, [x4]
    zip1 z18.h, z23.h, z18.h
    incd x6, ALL, MUL #4
    incd x5, ALL, MUL #4
    zip1 z17.h, z22.h, z17.h
    incd x4, ALL, MUL #4
    zip1 z20.h, z20.h, z19.h
    zip1 z16.h, z21.h, z16.h
    zip1 z19.h, z18.h, z17.h
    zip2 z18.h, z18.h, z17.h
    zip1 z17.h, z20.h, z16.h
    zip2 z16.h, z20.h, z16.h
    st1h { z19.h }, p1, [x12]
    st1h { z18.h }, p1, [x12, #1, MUL VL]
    st1h { z17.h }, p1, [x12, #2, MUL VL]
    st1h { z16.h }, p1, [x12, #3, MUL VL]
    add x12, x12, x15
    bgt label_4
KAI_ASM_LABEL(label_5)  // Main row loop: Column loop skip
    sub x17, x17, #0x8
    addvl x0, x0, #4
    cmp x17, #0x8
    bge label_1
    cbz x17, label_12
KAI_ASM_LABEL(label_6)  // Main loop skip
KAI_ASM_LABEL(label_7)  // Tail row loop: Head
    mov x14, x1
    cntw x4, ALL, MUL #4
    mov x8, x2
    cnth x7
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
    ld1h { z20.h }, p1/Z, [x14]
    ld1h { z21.h }, p1/Z, [x11]
    sub x8, x8, x7
    addvl x14, x14, #1
    ld1h { z19.h }, p1/Z, [x10]
    ld1h { z16.h }, p1/Z, [x9]
    cmp x8, x7
    add x11, x11, x4
    add x10, x10, x5
    add x9, x9, x6
    zip1 z18.h, z20.h, z19.h
    zip1 z17.h, z21.h, z16.h
    zip2 z20.h, z20.h, z19.h
    zip2 z16.h, z21.h, z16.h
    zip1 z19.h, z18.h, z17.h
    zip2 z18.h, z18.h, z17.h
    zip1 z17.h, z20.h, z16.h
    zip2 z16.h, z20.h, z16.h
    st1h { z19.h }, p1, [x12]
    st1h { z18.h }, p1, [x12, #1, MUL VL]
    add x12, x12, x15
    st1h { z17.h }, p1, [x12]
    st1h { z16.h }, p1, [x12, #1, MUL VL]
    add x12, x12, x15
    bge label_8
KAI_ASM_LABEL(label_9)  // Tail row loop: Unroll column loop skip
    cbz x8, label_11
KAI_ASM_LABEL(label_10)  // Tail row loop: Column loop
    whilelt p0.h, XZR, x8
    decd x8, ALL, MUL #2
    ld1h { z18.h }, p0/Z, [x14]
    incd x14, ALL, MUL #4
    ld1h { z19.h }, p0/Z, [x11]
    incd x11, ALL, MUL #4
    ld1h { z17.h }, p0/Z, [x10]
    incd x10, ALL, MUL #4
    ld1h { z16.h }, p0/Z, [x9]
    incd x9, ALL, MUL #4
    cmp x8, #0
    zip1 z18.h, z18.h, z17.h
    zip1 z16.h, z19.h, z16.h
    zip1 z17.h, z18.h, z16.h
    zip2 z16.h, z18.h, z16.h
    st1h { z17.h }, p1, [x12]
    st1h { z16.h }, p1, [x12, #1, MUL VL]
    add x12, x12, x15
    bgt label_10
KAI_ASM_LABEL(label_11)  // Tail row loop: Column loop skip
    sub x17, x17, #0x4
    addvl x0, x0, #2
    cmp x17, #0x1
    bge label_7
KAI_ASM_LABEL(label_12)  // Done
    addvl SP, SP, #1

    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_transpose_interleave_2VL_2x4)

    KAI_ASM_END
