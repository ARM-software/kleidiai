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

    KAI_ASM_CODE(sme_transpose_interleave_8VL_1x4)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_transpose_interleave_8VL_1x4)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_transpose_interleave_8VL_1x4)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_transpose_interleave_8VL_1x4)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x6, x4
    cntb x5, ALL, MUL #8
    mov z16.b, #0
    add x6, x6, #0x3
    ptrue p2.b
    lsr x5, x5, #0x2
    bfm x6, XZR, #0, #0x1  // bfc x6, #0, #0x2
    addvl SP, SP, #-2
    mul x16, x6, x5
    st1b { z16.b }, p2, [SP]
    mov x15, SP
    mov x14, x4
    st1b { z16.b }, p2, [SP, #1, MUL VL]
    cbz x4, label_4
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x13, x1
    cntw x4, ALL, MUL #8
    add x12, x13, x3
    cmp x14, #0x3
    add x11, x12, x3
    csel x10, x4, XZR, GT
    add x9, x11, x3
    csel x11, x11, x15, GE
    add x1, x9, x3
    csel x9, x9, x15, GT
    csel x8, x4, XZR, GE
    cmp x14, #0x1
    mov x7, x0
    csel x12, x12, x15, GT
    csel x6, x4, XZR, GT
    mov x5, x2
KAI_ASM_LABEL(label_2)  // Main row loop: Column loop
    mov x4, x5
    decw x5, ALL, MUL #8
    whilelt p1.b, XZR, x4
    decb x4
    whilelt p0.b, XZR, x4
    ld1b { z20.b }, p1/Z, [x13]
    cmp x5, #0
    ld1b { z24.b }, p0/Z, [x13, #1, MUL VL]
    addvl x13, x13, #2
    ld1b { z23.b }, p1/Z, [x12]
    ld1b { z22.b }, p0/Z, [x12, #1, MUL VL]
    add x12, x12, x6
    ld1b { z19.b }, p1/Z, [x11]
    ld1b { z18.b }, p0/Z, [x11, #1, MUL VL]
    add x11, x11, x8
    ld1b { z17.b }, p1/Z, [x9]
    ld1b { z16.b }, p0/Z, [x9, #1, MUL VL]
    zip1 z21.b, z20.b, z19.b
    zip2 z20.b, z20.b, z19.b
    add x9, x9, x10
    zip1 z25.b, z24.b, z18.b
    zip2 z24.b, z24.b, z18.b
    zip1 z19.b, z23.b, z17.b
    zip2 z18.b, z23.b, z17.b
    zip1 z17.b, z22.b, z16.b
    zip2 z16.b, z22.b, z16.b
    zip1 z23.b, z21.b, z19.b
    zip2 z22.b, z21.b, z19.b
    zip1 z21.b, z20.b, z18.b
    zip2 z20.b, z20.b, z18.b
    zip1 z19.b, z25.b, z17.b
    zip2 z18.b, z25.b, z17.b
    zip1 z17.b, z24.b, z16.b
    zip2 z16.b, z24.b, z16.b
    st1b { z23.b }, p2, [x7]
    st1b { z22.b }, p2, [x7, #1, MUL VL]
    st1b { z21.b }, p2, [x7, #2, MUL VL]
    st1b { z20.b }, p2, [x7, #3, MUL VL]
    st1b { z19.b }, p2, [x7, #4, MUL VL]
    st1b { z18.b }, p2, [x7, #5, MUL VL]
    st1b { z17.b }, p2, [x7, #6, MUL VL]
    st1b { z16.b }, p2, [x7, #7, MUL VL]
    add x7, x7, x16
    bgt label_2
    sub x14, x14, #0x4
    addvl x0, x0, #8
    cmp x14, #0x1
    bge label_1
KAI_ASM_LABEL(label_4)  // Done
    addvl SP, SP, #2
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sme_transpose_interleave_8VL_1x4)

    KAI_ASM_END
