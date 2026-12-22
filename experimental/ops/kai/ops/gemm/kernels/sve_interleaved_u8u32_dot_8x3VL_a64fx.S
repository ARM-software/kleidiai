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

    KAI_ASM_CODE(sve_interleaved_u8u32_dot_8x3VL_a64fx)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_interleaved_u8u32_dot_8x3VL_a64fx)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_interleaved_u8u32_dot_8x3VL_a64fx)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_interleaved_u8u32_dot_8x3VL_a64fx)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    ptrue p0.b
    ldr x8, [x0, #0]
    ldr x7, [x0, #0x20]
    ldr x6, [x0, #0x68]
    cbz x8, label_8
    ldr x1, [x0, #0x60]
    cmp x1, #0
    cset x5, NE
KAI_ASM_LABEL(label_1)  // Height loop
    ldr x4, [x0, #0x8]
    ldr x3, [x0, #0x30]
    mov x2, x7
KAI_ASM_LABEL(label_2)  // Width loop
    ldr x1, [x0, #0x10]
    mov x7, x2
    mov z8.s, #0
    mov z9.s, #0
    mov z10.s, #0
    ld1b { z0.b }, p0/Z, [x3]
    mov z11.s, #0
    mov z12.s, #0
    ld1b { z1.b }, p0/Z, [x3, #1, MUL VL]
    add x1, x1, #0x3
    mov z13.s, #0
    mov z14.s, #0
    lsr x1, x1, #0x2
    mov z15.s, #0
    mov z16.s, #0
    mov z17.s, #0
    mov z18.s, #0
    ld1b { z2.b }, p0/Z, [x3, #2, MUL VL]
    mov z19.s, #0
    mov z20.s, #0
    KAI_ASM_INST(0x8540c0e3)  // ld1rw { z3.s }, p0/Z, [x7]
    sub x1, x1, #0x1
    mov z21.s, #0
    mov z22.s, #0
    cmp x1, #0x2
    mov z23.s, #0
    mov z24.s, #0
    mov z25.s, #0
    mov z26.s, #0
    KAI_ASM_INST(0x8541c0e4)  // ld1rw { z4.s }, p0/Z, [x7, #4]
    mov z27.s, #0
    mov z28.s, #0
    KAI_ASM_INST(0x8542c0e5)  // ld1rw { z5.s }, p0/Z, [x7, #8]
    mov z29.s, #0
    mov z30.s, #0
    KAI_ASM_INST(0x8543c0e6)  // ld1rw { z6.s }, p0/Z, [x7, #12]
    mov z31.s, #0
    blt label_4
KAI_ASM_LABEL(label_3)  // main loop head
    udot z8.s, z0.b, z3.b
    udot z9.s, z1.b, z3.b
    sub x1, x1, #0x2
    udot z10.s, z2.b, z3.b
    KAI_ASM_INST(0x8544c0e3)  // ld1rw { z3.s }, p0/Z, [x7, #16]
    udot z11.s, z0.b, z4.b
    udot z12.s, z1.b, z4.b
    udot z13.s, z2.b, z4.b
    KAI_ASM_INST(0x8545c0e4)  // ld1rw { z4.s }, p0/Z, [x7, #20]
    udot z14.s, z0.b, z5.b
    udot z15.s, z1.b, z5.b
    cmp x1, #0x2
    udot z16.s, z2.b, z5.b
    KAI_ASM_INST(0x8546c0e5)  // ld1rw { z5.s }, p0/Z, [x7, #24]
    udot z17.s, z0.b, z6.b
    udot z18.s, z1.b, z6.b
    udot z19.s, z2.b, z6.b
    KAI_ASM_INST(0x8547c0e6)  // ld1rw { z6.s }, p0/Z, [x7, #28]
    udot z20.s, z0.b, z3.b
    udot z21.s, z1.b, z3.b
    udot z22.s, z2.b, z3.b
    KAI_ASM_INST(0x8548c0e3)  // ld1rw { z3.s }, p0/Z, [x7, #32]
    udot z23.s, z0.b, z4.b
    udot z24.s, z1.b, z4.b
    udot z25.s, z2.b, z4.b
    KAI_ASM_INST(0x8549c0e4)  // ld1rw { z4.s }, p0/Z, [x7, #36]
    udot z26.s, z0.b, z5.b
    udot z27.s, z1.b, z5.b
    udot z28.s, z2.b, z5.b
    KAI_ASM_INST(0x854ac0e5)  // ld1rw { z5.s }, p0/Z, [x7, #40]
    udot z29.s, z0.b, z6.b
    ld1b { z0.b }, p0/Z, [x3, #3, MUL VL]
    udot z30.s, z1.b, z6.b
    udot z31.s, z2.b, z6.b
    ld1b { z1.b }, p0/Z, [x3, #4, MUL VL]
    ld1b { z2.b }, p0/Z, [x3, #5, MUL VL]
    addvl x3, x3, #6
    KAI_ASM_INST(0x854bc0e6)  // ld1rw { z6.s }, p0/Z, [x7, #44]
    udot z8.s, z0.b, z3.b
    udot z11.s, z0.b, z4.b
    udot z9.s, z1.b, z3.b
    udot z12.s, z1.b, z4.b
    udot z10.s, z2.b, z3.b
    udot z13.s, z2.b, z4.b
    KAI_ASM_INST(0x854cc0e3)  // ld1rw { z3.s }, p0/Z, [x7, #48]
    udot z14.s, z0.b, z5.b
    udot z15.s, z1.b, z5.b
    KAI_ASM_INST(0x854dc0e4)  // ld1rw { z4.s }, p0/Z, [x7, #52]
    udot z16.s, z2.b, z5.b
    udot z17.s, z0.b, z6.b
    KAI_ASM_INST(0x854ec0e5)  // ld1rw { z5.s }, p0/Z, [x7, #56]
    udot z18.s, z1.b, z6.b
    udot z19.s, z2.b, z6.b
    KAI_ASM_INST(0x854fc0e6)  // ld1rw { z6.s }, p0/Z, [x7, #60]
    add x7, x7, #0x40
    udot z20.s, z0.b, z3.b
    udot z21.s, z1.b, z3.b
    udot z22.s, z2.b, z3.b
    udot z23.s, z0.b, z4.b
    KAI_ASM_INST(0x8540c0e3)  // ld1rw { z3.s }, p0/Z, [x7]
    udot z24.s, z1.b, z4.b
    udot z25.s, z2.b, z4.b
    KAI_ASM_INST(0x8541c0e4)  // ld1rw { z4.s }, p0/Z, [x7, #4]
    udot z26.s, z0.b, z5.b
    udot z27.s, z1.b, z5.b
    udot z28.s, z2.b, z5.b
    udot z29.s, z0.b, z6.b
    ld1b { z0.b }, p0/Z, [x3]
    udot z30.s, z1.b, z6.b
    udot z31.s, z2.b, z6.b
    ld1b { z1.b }, p0/Z, [x3, #1, MUL VL]
    ld1b { z2.b }, p0/Z, [x3, #2, MUL VL]
    KAI_ASM_INST(0x8542c0e5)  // ld1rw { z5.s }, p0/Z, [x7, #8]
    KAI_ASM_INST(0x8543c0e6)  // ld1rw { z6.s }, p0/Z, [x7, #12]
    bge label_3
KAI_ASM_LABEL(label_4)  // main loop skip
    udot z8.s, z0.b, z3.b
    udot z9.s, z1.b, z3.b
    addvl x3, x3, #3
    udot z10.s, z2.b, z3.b
    KAI_ASM_INST(0x8544c0e3)  // ld1rw { z3.s }, p0/Z, [x7, #16]
    udot z11.s, z0.b, z4.b
    udot z12.s, z1.b, z4.b
    udot z13.s, z2.b, z4.b
    KAI_ASM_INST(0x8545c0e4)  // ld1rw { z4.s }, p0/Z, [x7, #20]
    udot z14.s, z0.b, z5.b
    udot z15.s, z1.b, z5.b
    udot z16.s, z2.b, z5.b
    KAI_ASM_INST(0x8546c0e5)  // ld1rw { z5.s }, p0/Z, [x7, #24]
    udot z17.s, z0.b, z6.b
    udot z18.s, z1.b, z6.b
    udot z19.s, z2.b, z6.b
    KAI_ASM_INST(0x8547c0e6)  // ld1rw { z6.s }, p0/Z, [x7, #28]
    udot z20.s, z0.b, z3.b
    udot z21.s, z1.b, z3.b
    add x7, x7, #0x20
    udot z22.s, z2.b, z3.b
    udot z23.s, z0.b, z4.b
    udot z24.s, z1.b, z4.b
    udot z25.s, z2.b, z4.b
    udot z26.s, z0.b, z5.b
    udot z27.s, z1.b, z5.b
    udot z28.s, z2.b, z5.b
    udot z29.s, z0.b, z6.b
    udot z30.s, z1.b, z6.b
    udot z31.s, z2.b, z6.b
    cbz x1, label_5
    ld1b { z0.b }, p0/Z, [x3]
    ld1b { z1.b }, p0/Z, [x3, #1, MUL VL]
    ld1b { z2.b }, p0/Z, [x3, #2, MUL VL]
    KAI_ASM_INST(0x8540c0e3)  // ld1rw { z3.s }, p0/Z, [x7]
    addvl x3, x3, #3
    KAI_ASM_INST(0x8541c0e4)  // ld1rw { z4.s }, p0/Z, [x7, #4]
    KAI_ASM_INST(0x8542c0e5)  // ld1rw { z5.s }, p0/Z, [x7, #8]
    KAI_ASM_INST(0x8543c0e6)  // ld1rw { z6.s }, p0/Z, [x7, #12]
    udot z8.s, z0.b, z3.b
    udot z9.s, z1.b, z3.b
    udot z10.s, z2.b, z3.b
    udot z11.s, z0.b, z4.b
    KAI_ASM_INST(0x8544c0e3)  // ld1rw { z3.s }, p0/Z, [x7, #16]
    udot z12.s, z1.b, z4.b
    udot z13.s, z2.b, z4.b
    KAI_ASM_INST(0x8545c0e4)  // ld1rw { z4.s }, p0/Z, [x7, #20]
    udot z14.s, z0.b, z5.b
    udot z15.s, z1.b, z5.b
    udot z16.s, z2.b, z5.b
    udot z17.s, z0.b, z6.b
    KAI_ASM_INST(0x8546c0e5)  // ld1rw { z5.s }, p0/Z, [x7, #24]
    udot z18.s, z1.b, z6.b
    udot z19.s, z2.b, z6.b
    KAI_ASM_INST(0x8547c0e6)  // ld1rw { z6.s }, p0/Z, [x7, #28]
    udot z20.s, z0.b, z3.b
    udot z21.s, z1.b, z3.b
    add x7, x7, #0x20
    udot z22.s, z2.b, z3.b
    udot z23.s, z0.b, z4.b
    udot z24.s, z1.b, z4.b
    udot z25.s, z2.b, z4.b
    udot z26.s, z0.b, z5.b
    udot z27.s, z1.b, z5.b
    udot z28.s, z2.b, z5.b
    udot z29.s, z0.b, z6.b
    udot z30.s, z1.b, z6.b
    udot z31.s, z2.b, z6.b
KAI_ASM_LABEL(label_5)  // multiply loop done
    tbz x5, #0, label_6
    addvl x6, x6, #16
    addvl x6, x6, #8
    b label_7
KAI_ASM_LABEL(label_6)  // No accumulation
    st1w { z8.s }, p0, [x6]
    st1w { z9.s }, p0, [x6, #1, MUL VL]
    st1w { z10.s }, p0, [x6, #2, MUL VL]
    st1w { z11.s }, p0, [x6, #3, MUL VL]
    st1w { z12.s }, p0, [x6, #4, MUL VL]
    st1w { z13.s }, p0, [x6, #5, MUL VL]
    st1w { z14.s }, p0, [x6, #6, MUL VL]
    st1w { z15.s }, p0, [x6, #7, MUL VL]
    addvl x6, x6, #16
    st1w { z16.s }, p0, [x6, #-8, MUL VL]
    st1w { z17.s }, p0, [x6, #-7, MUL VL]
    st1w { z18.s }, p0, [x6, #-6, MUL VL]
    st1w { z19.s }, p0, [x6, #-5, MUL VL]
    st1w { z20.s }, p0, [x6, #-4, MUL VL]
    st1w { z21.s }, p0, [x6, #-3, MUL VL]
    st1w { z22.s }, p0, [x6, #-2, MUL VL]
    st1w { z23.s }, p0, [x6, #-1, MUL VL]
    st1w { z24.s }, p0, [x6]
    st1w { z25.s }, p0, [x6, #1, MUL VL]
    st1w { z26.s }, p0, [x6, #2, MUL VL]
    st1w { z27.s }, p0, [x6, #3, MUL VL]
    st1w { z28.s }, p0, [x6, #4, MUL VL]
    st1w { z29.s }, p0, [x6, #5, MUL VL]
    st1w { z30.s }, p0, [x6, #6, MUL VL]
    st1w { z31.s }, p0, [x6, #7, MUL VL]
    addvl x6, x6, #8
KAI_ASM_LABEL(label_7)  // Store done
    decw x4, ALL, MUL #3
    cmp x4, XZR
    bgt label_2
    subs x8, x8, #0x8
    bgt label_1
KAI_ASM_LABEL(label_8)  // Exit
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_interleaved_u8u32_dot_8x3VL_a64fx)

    KAI_ASM_END
