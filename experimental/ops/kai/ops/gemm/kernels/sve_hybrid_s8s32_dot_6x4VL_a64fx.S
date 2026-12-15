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

    KAI_ASM_CODE(sve_hybrid_s8s32_dot_6x4VL_a64fx)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_hybrid_s8s32_dot_6x4VL_a64fx)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_hybrid_s8s32_dot_6x4VL_a64fx)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_hybrid_s8s32_dot_6x4VL_a64fx)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    ptrue p5.b
    mov x16, #0
    ldr x3, [x0, #0x40]
    ldr w2, [x0, #0x94]
    ldr x1, [x0, #0x18]
    ldr x15, [x0, #0]
    cmp x3, #0
    csel x2, x2, XZR, EQ
    tst w2, #0x7fffffff
    cset x14, NE
    cmp x1, #0
    cset x1, NE
    orr x14, x14, x1, LSL #3
KAI_ASM_LABEL(label_1)  // Row loop
    sub x1, x15, x16
    cmp x1, #0x6
    bge label_66
    cmp x1, #0x4
    bgt label_53
    beq label_40
    cmp x1, #0x2
    bgt label_27
    beq label_14
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_2)  // Height 1: Column loop
    mov x1, #0
    whilelt p4.s, x1, x11
    incw x1
    whilelt p3.s, x1, x11
    incw x1
    whilelt p2.s, x1, x11
    incw x1
    whilelt p1.s, x1, x11
    cbz x9, label_3
    ld1w { z8.s }, p4/Z, [x9]
    ld1w { z9.s }, p3/Z, [x9, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x9, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x9, #3, MUL VL]
    addvl x9, x9, #4
    b label_6
KAI_ASM_LABEL(label_3)  // Height 1: no bias
    tbz x14, #0, label_5
    ld1w { z8.s }, p4/Z, [x12]
    ld1w { z9.s }, p3/Z, [x12, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x12, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x12, #3, MUL VL]
    b label_6
KAI_ASM_LABEL(label_5)  // Height 1: no accumulate
    mov z8.s, #0
    mov z9.s, #0
    mov z10.s, #0
    mov z11.s, #0
KAI_ASM_LABEL(label_6)  // Height 1: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_7
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    b label_9
KAI_ASM_LABEL(label_7)  // Height 1: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_8)  // Height 1: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    cbnz x13, label_9
    add x8, x8, x3
KAI_ASM_LABEL(label_9)  // Height 1: input setup done
    cmp x7, #0x4
    ble label_11
KAI_ASM_LABEL(label_10)  // Height 1: Multiply loop: Main loop
    KAI_ASM_INST(0x8540d500)  // ld1rw { z0.s }, p5/Z, [x8]
    ld1b { z6.b }, p5/Z, [x10]
    sub x7, x7, #0x4
    add x8, x8, #0x4
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    cmp x7, #0x4
    sdot z8.s, z6.b, z0.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z9.s, z7.b, z0.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z11.s, z7.b, z0.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // Height 1: Multiply loop: Main loop skip
    whilelt p0.b, XZR, x7
    ld1b { z6.b }, p5/Z, [x10]
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    ld1b { z0.b }, p0/Z, [x8]
    mov z0.s, z0.s[0]
    sdot z8.s, z6.b, z0.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z9.s, z7.b, z0.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z11.s, z7.b, z0.b
    tbz x14, #3, label_12
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_8
KAI_ASM_LABEL(label_12)  // Height 1: no string loop
    st1w { z8.s }, p4, [x12]
    st1w { z9.s }, p3, [x12, #1, MUL VL]
    st1w { z10.s }, p2, [x12, #2, MUL VL]
    st1w { z11.s }, p1, [x12, #3, MUL VL]
    addvl x12, x12, #4
    decw x11, ALL, MUL #4
    cmp x11, XZR
    bgt label_2
    b label_79
KAI_ASM_LABEL(label_14)  // Height 2
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_15)  // Height 2: Column loop
    mov x1, #0
    whilelt p4.s, x1, x11
    incw x1
    whilelt p3.s, x1, x11
    incw x1
    whilelt p2.s, x1, x11
    incw x1
    whilelt p1.s, x1, x11
    cbz x9, label_16
    ld1w { z8.s }, p4/Z, [x9]
    ld1w { z9.s }, p3/Z, [x9, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x9, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x9, #3, MUL VL]
    addvl x9, x9, #4
    mov z12.d, z8.d
    mov z13.d, z9.d
    mov z14.d, z10.d
    mov z15.d, z11.d
    b label_19
KAI_ASM_LABEL(label_16)  // Height 2: no bias
    tbz x14, #0, label_18
    ldr x1, [x0, #0x58]
    ld1w { z8.s }, p4/Z, [x12]
    ld1w { z9.s }, p3/Z, [x12, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x12, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x12, #3, MUL VL]
    add x1, x12, x1
    ld1w { z12.s }, p4/Z, [x1]
    ld1w { z13.s }, p3/Z, [x1, #1, MUL VL]
    ld1w { z14.s }, p2/Z, [x1, #2, MUL VL]
    ld1w { z15.s }, p1/Z, [x1, #3, MUL VL]
    b label_19
KAI_ASM_LABEL(label_18)  // Height 2: no accumulate
    mov z8.s, #0
    mov z9.s, #0
    mov z10.s, #0
    mov z11.s, #0
    mov z12.s, #0
    mov z13.s, #0
    mov z14.s, #0
    mov z15.s, #0
KAI_ASM_LABEL(label_19)  // Height 2: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_20
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    b label_22
KAI_ASM_LABEL(label_20)  // Height 2: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_21)  // Height 2: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    cbnz x13, label_22
    add x8, x8, x3
    add x6, x6, x3
KAI_ASM_LABEL(label_22)  // Height 2: input setup done
    cmp x7, #0x4
    ble label_24
KAI_ASM_LABEL(label_23)  // Height 2: Multiply loop: Main loop
    KAI_ASM_INST(0x8540d500)  // ld1rw { z0.s }, p5/Z, [x8]
    KAI_ASM_INST(0x8540d4c1)  // ld1rw { z1.s }, p5/Z, [x6]
    sub x7, x7, #0x4
    add x8, x8, #0x4
    ld1b { z6.b }, p5/Z, [x10]
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    cmp x7, #0x4
    add x6, x6, #0x4
    sdot z8.s, z6.b, z0.b
    sdot z12.s, z6.b, z1.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z9.s, z7.b, z0.b
    sdot z13.s, z7.b, z1.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    bgt label_23
KAI_ASM_LABEL(label_24)  // Height 2: Multiply loop: Main loop skip
    whilelt p0.b, XZR, x7
    ld1b { z6.b }, p5/Z, [x10]
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    ld1b { z0.b }, p0/Z, [x8]
    ld1b { z1.b }, p0/Z, [x6]
    mov z0.s, z0.s[0]
    sdot z8.s, z6.b, z0.b
    sdot z9.s, z7.b, z0.b
    mov z1.s, z1.s[0]
    sdot z12.s, z6.b, z1.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z13.s, z7.b, z1.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    tbz x14, #3, label_25
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_21
KAI_ASM_LABEL(label_25)  // Height 2: no string loop
    ldr x1, [x0, #0x58]
    st1w { z8.s }, p4, [x12]
    st1w { z9.s }, p3, [x12, #1, MUL VL]
    st1w { z10.s }, p2, [x12, #2, MUL VL]
    add x1, x12, x1
    st1w { z11.s }, p1, [x12, #3, MUL VL]
    addvl x12, x12, #4
    st1w { z12.s }, p4, [x1]
    st1w { z13.s }, p3, [x1, #1, MUL VL]
    st1w { z14.s }, p2, [x1, #2, MUL VL]
    st1w { z15.s }, p1, [x1, #3, MUL VL]
    decw x11, ALL, MUL #4
    cmp x11, XZR
    bgt label_15
    b label_79
KAI_ASM_LABEL(label_27)  // Height 3
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_28)  // Height 3: Column loop
    mov x1, #0
    whilelt p4.s, x1, x11
    incw x1
    whilelt p3.s, x1, x11
    incw x1
    whilelt p2.s, x1, x11
    incw x1
    whilelt p1.s, x1, x11
    cbz x9, label_29
    ld1w { z8.s }, p4/Z, [x9]
    ld1w { z9.s }, p3/Z, [x9, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x9, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x9, #3, MUL VL]
    addvl x9, x9, #4
    mov z12.d, z8.d
    mov z13.d, z9.d
    mov z16.d, z8.d
    mov z17.d, z9.d
    mov z14.d, z10.d
    mov z15.d, z11.d
    mov z18.d, z10.d
    mov z19.d, z11.d
    b label_32
KAI_ASM_LABEL(label_29)  // Height 3: no bias
    tbz x14, #0, label_31
    ldr x1, [x0, #0x58]
    ld1w { z8.s }, p4/Z, [x12]
    ld1w { z9.s }, p3/Z, [x12, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x12, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x12, #3, MUL VL]
    add x2, x12, x1
    add x1, x2, x1
    ld1w { z12.s }, p4/Z, [x2]
    ld1w { z13.s }, p3/Z, [x2, #1, MUL VL]
    ld1w { z14.s }, p2/Z, [x2, #2, MUL VL]
    ld1w { z15.s }, p1/Z, [x2, #3, MUL VL]
    ld1w { z16.s }, p4/Z, [x1]
    ld1w { z17.s }, p3/Z, [x1, #1, MUL VL]
    ld1w { z18.s }, p2/Z, [x1, #2, MUL VL]
    ld1w { z19.s }, p1/Z, [x1, #3, MUL VL]
    b label_32
KAI_ASM_LABEL(label_31)  // Height 3: no accumulate
    mov z8.s, #0
    mov z9.s, #0
    mov z10.s, #0
    mov z11.s, #0
    mov z12.s, #0
    mov z13.s, #0
    mov z14.s, #0
    mov z15.s, #0
    mov z16.s, #0
    mov z17.s, #0
    mov z18.s, #0
    mov z19.s, #0
KAI_ASM_LABEL(label_32)  // Height 3: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_33
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    b label_35
KAI_ASM_LABEL(label_33)  // Height 3: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_34)  // Height 3: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    cbnz x13, label_35
    add x8, x8, x3
    add x6, x6, x3
    add x5, x5, x3
KAI_ASM_LABEL(label_35)  // Height 3: input setup done
    cmp x7, #0x4
    ble label_37
KAI_ASM_LABEL(label_36)  // Height 3: Multiply loop: Main loop
    KAI_ASM_INST(0x8540d500)  // ld1rw { z0.s }, p5/Z, [x8]
    KAI_ASM_INST(0x8540d4c1)  // ld1rw { z1.s }, p5/Z, [x6]
    sub x7, x7, #0x4
    add x8, x8, #0x4
    KAI_ASM_INST(0x8540d4a2)  // ld1rw { z2.s }, p5/Z, [x5]
    ld1b { z6.b }, p5/Z, [x10]
    cmp x7, #0x4
    add x6, x6, #0x4
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    add x5, x5, #0x4
    sdot z8.s, z6.b, z0.b
    sdot z12.s, z6.b, z1.b
    sdot z16.s, z6.b, z2.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z9.s, z7.b, z0.b
    sdot z13.s, z7.b, z1.b
    sdot z17.s, z7.b, z2.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z18.s, z6.b, z2.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    sdot z19.s, z7.b, z2.b
    bgt label_36
KAI_ASM_LABEL(label_37)  // Height 3: Multiply loop: Main loop skip
    whilelt p0.b, XZR, x7
    ld1b { z6.b }, p5/Z, [x10]
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    ld1b { z0.b }, p0/Z, [x8]
    ld1b { z1.b }, p0/Z, [x6]
    ld1b { z2.b }, p0/Z, [x5]
    mov z0.s, z0.s[0]
    mov z1.s, z1.s[0]
    sdot z8.s, z6.b, z0.b
    sdot z12.s, z6.b, z1.b
    sdot z9.s, z7.b, z0.b
    sdot z13.s, z7.b, z1.b
    mov z2.s, z2.s[0]
    sdot z16.s, z6.b, z2.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z17.s, z7.b, z2.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z18.s, z6.b, z2.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    sdot z19.s, z7.b, z2.b
    tbz x14, #3, label_38
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_34
KAI_ASM_LABEL(label_38)  // Height 3: no string loop
    ldr x1, [x0, #0x58]
    st1w { z8.s }, p4, [x12]
    st1w { z9.s }, p3, [x12, #1, MUL VL]
    st1w { z10.s }, p2, [x12, #2, MUL VL]
    add x2, x12, x1
    add x1, x2, x1
    st1w { z11.s }, p1, [x12, #3, MUL VL]
    addvl x12, x12, #4
    st1w { z12.s }, p4, [x2]
    st1w { z13.s }, p3, [x2, #1, MUL VL]
    st1w { z14.s }, p2, [x2, #2, MUL VL]
    st1w { z15.s }, p1, [x2, #3, MUL VL]
    st1w { z16.s }, p4, [x1]
    st1w { z17.s }, p3, [x1, #1, MUL VL]
    st1w { z18.s }, p2, [x1, #2, MUL VL]
    st1w { z19.s }, p1, [x1, #3, MUL VL]
    decw x11, ALL, MUL #4
    cmp x11, XZR
    bgt label_28
    b label_79
KAI_ASM_LABEL(label_40)  // Height 4
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_41)  // Height 4: Column loop
    mov x1, #0
    whilelt p4.s, x1, x11
    incw x1
    whilelt p3.s, x1, x11
    incw x1
    whilelt p2.s, x1, x11
    incw x1
    whilelt p1.s, x1, x11
    cbz x9, label_42
    ld1w { z8.s }, p4/Z, [x9]
    ld1w { z9.s }, p3/Z, [x9, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x9, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x9, #3, MUL VL]
    addvl x9, x9, #4
    mov z12.d, z8.d
    mov z13.d, z9.d
    mov z16.d, z8.d
    mov z17.d, z9.d
    mov z20.d, z8.d
    mov z14.d, z10.d
    mov z15.d, z11.d
    mov z18.d, z10.d
    mov z19.d, z11.d
    mov z21.d, z9.d
    mov z22.d, z10.d
    mov z23.d, z11.d
    b label_45
KAI_ASM_LABEL(label_42)  // Height 4: no bias
    tbz x14, #0, label_44
    ldr x1, [x0, #0x58]
    ld1w { z8.s }, p4/Z, [x12]
    ld1w { z9.s }, p3/Z, [x12, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x12, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x12, #3, MUL VL]
    add x3, x12, x1
    add x2, x3, x1
    add x1, x2, x1
    ld1w { z12.s }, p4/Z, [x3]
    ld1w { z13.s }, p3/Z, [x3, #1, MUL VL]
    ld1w { z14.s }, p2/Z, [x3, #2, MUL VL]
    ld1w { z15.s }, p1/Z, [x3, #3, MUL VL]
    ld1w { z16.s }, p4/Z, [x2]
    ld1w { z17.s }, p3/Z, [x2, #1, MUL VL]
    ld1w { z18.s }, p2/Z, [x2, #2, MUL VL]
    ld1w { z19.s }, p1/Z, [x2, #3, MUL VL]
    ld1w { z20.s }, p4/Z, [x1]
    ld1w { z21.s }, p3/Z, [x1, #1, MUL VL]
    ld1w { z22.s }, p2/Z, [x1, #2, MUL VL]
    ld1w { z23.s }, p1/Z, [x1, #3, MUL VL]
    b label_45
KAI_ASM_LABEL(label_44)  // Height 4: no accumulate
    mov z8.s, #0
    mov z9.s, #0
    mov z10.s, #0
    mov z11.s, #0
    mov z12.s, #0
    mov z13.s, #0
    mov z14.s, #0
    mov z15.s, #0
    mov z16.s, #0
    mov z17.s, #0
    mov z18.s, #0
    mov z19.s, #0
    mov z20.s, #0
    mov z21.s, #0
    mov z22.s, #0
    mov z23.s, #0
KAI_ASM_LABEL(label_45)  // Height 4: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_46
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    b label_48
KAI_ASM_LABEL(label_46)  // Height 4: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_47)  // Height 4: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    cbnz x13, label_48
    add x8, x8, x3
    add x6, x6, x3
    add x5, x5, x3
    add x4, x4, x3
KAI_ASM_LABEL(label_48)  // Height 4: input setup done
    cmp x7, #0x4
    ble label_50
KAI_ASM_LABEL(label_49)  // Height 4: Multiply loop: Main loop
    KAI_ASM_INST(0x8540d500)  // ld1rw { z0.s }, p5/Z, [x8]
    KAI_ASM_INST(0x8540d4c1)  // ld1rw { z1.s }, p5/Z, [x6]
    sub x7, x7, #0x4
    add x8, x8, #0x4
    KAI_ASM_INST(0x8540d4a2)  // ld1rw { z2.s }, p5/Z, [x5]
    KAI_ASM_INST(0x8540d483)  // ld1rw { z3.s }, p5/Z, [x4]
    cmp x7, #0x4
    add x6, x6, #0x4
    ld1b { z6.b }, p5/Z, [x10]
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    add x5, x5, #0x4
    add x4, x4, #0x4
    sdot z8.s, z6.b, z0.b
    sdot z12.s, z6.b, z1.b
    sdot z16.s, z6.b, z2.b
    sdot z20.s, z6.b, z3.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z9.s, z7.b, z0.b
    sdot z13.s, z7.b, z1.b
    sdot z17.s, z7.b, z2.b
    sdot z21.s, z7.b, z3.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z18.s, z6.b, z2.b
    sdot z22.s, z6.b, z3.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    sdot z19.s, z7.b, z2.b
    sdot z23.s, z7.b, z3.b
    bgt label_49
KAI_ASM_LABEL(label_50)  // Height 4: Multiply loop: Main loop skip
    whilelt p0.b, XZR, x7
    ld1b { z6.b }, p5/Z, [x10]
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    ld1b { z0.b }, p0/Z, [x8]
    ld1b { z1.b }, p0/Z, [x6]
    ld1b { z2.b }, p0/Z, [x5]
    ld1b { z3.b }, p0/Z, [x4]
    mov z0.s, z0.s[0]
    mov z1.s, z1.s[0]
    sdot z8.s, z6.b, z0.b
    sdot z12.s, z6.b, z1.b
    sdot z9.s, z7.b, z0.b
    sdot z13.s, z7.b, z1.b
    mov z2.s, z2.s[0]
    mov z3.s, z3.s[0]
    sdot z16.s, z6.b, z2.b
    sdot z17.s, z7.b, z2.b
    sdot z20.s, z6.b, z3.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z21.s, z7.b, z3.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z18.s, z6.b, z2.b
    sdot z22.s, z6.b, z3.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    sdot z19.s, z7.b, z2.b
    sdot z23.s, z7.b, z3.b
    tbz x14, #3, label_51
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_47
KAI_ASM_LABEL(label_51)  // Height 4: no string loop
    ldr x1, [x0, #0x58]
    st1w { z8.s }, p4, [x12]
    st1w { z9.s }, p3, [x12, #1, MUL VL]
    st1w { z10.s }, p2, [x12, #2, MUL VL]
    add x3, x12, x1
    add x2, x3, x1
    add x1, x2, x1
    st1w { z11.s }, p1, [x12, #3, MUL VL]
    addvl x12, x12, #4
    st1w { z12.s }, p4, [x3]
    st1w { z13.s }, p3, [x3, #1, MUL VL]
    st1w { z14.s }, p2, [x3, #2, MUL VL]
    st1w { z15.s }, p1, [x3, #3, MUL VL]
    st1w { z16.s }, p4, [x2]
    st1w { z17.s }, p3, [x2, #1, MUL VL]
    st1w { z18.s }, p2, [x2, #2, MUL VL]
    st1w { z19.s }, p1, [x2, #3, MUL VL]
    st1w { z20.s }, p4, [x1]
    st1w { z21.s }, p3, [x1, #1, MUL VL]
    st1w { z22.s }, p2, [x1, #2, MUL VL]
    st1w { z23.s }, p1, [x1, #3, MUL VL]
    decw x11, ALL, MUL #4
    cmp x11, XZR
    bgt label_41
    b label_79
KAI_ASM_LABEL(label_53)  // Height 5
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_54)  // Height 5: Column loop
    mov x1, #0
    whilelt p4.s, x1, x11
    incw x1
    whilelt p3.s, x1, x11
    incw x1
    whilelt p2.s, x1, x11
    incw x1
    whilelt p1.s, x1, x11
    cbz x9, label_55
    ld1w { z8.s }, p4/Z, [x9]
    ld1w { z9.s }, p3/Z, [x9, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x9, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x9, #3, MUL VL]
    addvl x9, x9, #4
    mov z12.d, z8.d
    mov z13.d, z9.d
    mov z16.d, z8.d
    mov z17.d, z9.d
    mov z20.d, z8.d
    mov z14.d, z10.d
    mov z15.d, z11.d
    mov z18.d, z10.d
    mov z19.d, z11.d
    mov z21.d, z9.d
    mov z22.d, z10.d
    mov z23.d, z11.d
    mov z24.d, z8.d
    mov z25.d, z9.d
    mov z26.d, z10.d
    mov z27.d, z11.d
    b label_58
KAI_ASM_LABEL(label_55)  // Height 5: no bias
    tbz x14, #0, label_57
    ldr x1, [x0, #0x58]
    ld1w { z8.s }, p4/Z, [x12]
    ld1w { z9.s }, p3/Z, [x12, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x12, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x12, #3, MUL VL]
    add x4, x12, x1
    add x3, x4, x1
    add x2, x3, x1
    ld1w { z12.s }, p4/Z, [x4]
    ld1w { z13.s }, p3/Z, [x4, #1, MUL VL]
    add x1, x2, x1
    ld1w { z14.s }, p2/Z, [x4, #2, MUL VL]
    ld1w { z15.s }, p1/Z, [x4, #3, MUL VL]
    ld1w { z16.s }, p4/Z, [x3]
    ld1w { z17.s }, p3/Z, [x3, #1, MUL VL]
    ld1w { z18.s }, p2/Z, [x3, #2, MUL VL]
    ld1w { z19.s }, p1/Z, [x3, #3, MUL VL]
    ld1w { z20.s }, p4/Z, [x2]
    ld1w { z21.s }, p3/Z, [x2, #1, MUL VL]
    ld1w { z22.s }, p2/Z, [x2, #2, MUL VL]
    ld1w { z23.s }, p1/Z, [x2, #3, MUL VL]
    ld1w { z24.s }, p4/Z, [x1]
    ld1w { z25.s }, p3/Z, [x1, #1, MUL VL]
    ld1w { z26.s }, p2/Z, [x1, #2, MUL VL]
    ld1w { z27.s }, p1/Z, [x1, #3, MUL VL]
    b label_58
KAI_ASM_LABEL(label_57)  // Height 5: no accumulate
    mov z8.s, #0
    mov z9.s, #0
    mov z10.s, #0
    mov z11.s, #0
    mov z12.s, #0
    mov z13.s, #0
    mov z14.s, #0
    mov z15.s, #0
    mov z16.s, #0
    mov z17.s, #0
    mov z18.s, #0
    mov z19.s, #0
    mov z20.s, #0
    mov z21.s, #0
    mov z22.s, #0
    mov z23.s, #0
    mov z24.s, #0
    mov z25.s, #0
    mov z26.s, #0
    mov z27.s, #0
KAI_ASM_LABEL(label_58)  // Height 5: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_59
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    b label_61
KAI_ASM_LABEL(label_59)  // Height 5: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_60)  // Height 5: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    ldr x2, [x1, #0x20]
    cbnz x13, label_61
    add x8, x8, x3
    add x6, x6, x3
    add x5, x5, x3
    add x4, x4, x3
    add x2, x2, x3
KAI_ASM_LABEL(label_61)  // Height 5: input setup done
    cmp x7, #0x4
    ble label_63
KAI_ASM_LABEL(label_62)  // Height 5: Multiply loop: Main loop
    KAI_ASM_INST(0x8540d500)  // ld1rw { z0.s }, p5/Z, [x8]
    KAI_ASM_INST(0x8540d4c1)  // ld1rw { z1.s }, p5/Z, [x6]
    sub x7, x7, #0x4
    add x8, x8, #0x4
    KAI_ASM_INST(0x8540d4a2)  // ld1rw { z2.s }, p5/Z, [x5]
    KAI_ASM_INST(0x8540d483)  // ld1rw { z3.s }, p5/Z, [x4]
    cmp x7, #0x4
    add x6, x6, #0x4
    KAI_ASM_INST(0x8540d444)  // ld1rw { z4.s }, p5/Z, [x2]
    ld1b { z6.b }, p5/Z, [x10]
    add x5, x5, #0x4
    add x4, x4, #0x4
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    add x2, x2, #0x4
    sdot z8.s, z6.b, z0.b
    sdot z12.s, z6.b, z1.b
    sdot z16.s, z6.b, z2.b
    sdot z20.s, z6.b, z3.b
    sdot z24.s, z6.b, z4.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z9.s, z7.b, z0.b
    sdot z13.s, z7.b, z1.b
    sdot z17.s, z7.b, z2.b
    sdot z21.s, z7.b, z3.b
    sdot z25.s, z7.b, z4.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z18.s, z6.b, z2.b
    sdot z22.s, z6.b, z3.b
    sdot z26.s, z6.b, z4.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    sdot z19.s, z7.b, z2.b
    sdot z23.s, z7.b, z3.b
    sdot z27.s, z7.b, z4.b
    bgt label_62
KAI_ASM_LABEL(label_63)  // Height 5: Multiply loop: Main loop skip
    whilelt p0.b, XZR, x7
    ld1b { z6.b }, p5/Z, [x10]
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    ld1b { z0.b }, p0/Z, [x8]
    ld1b { z1.b }, p0/Z, [x6]
    ld1b { z2.b }, p0/Z, [x5]
    ld1b { z3.b }, p0/Z, [x4]
    ld1b { z4.b }, p0/Z, [x2]
    mov z0.s, z0.s[0]
    mov z1.s, z1.s[0]
    mov z2.s, z2.s[0]
    mov z3.s, z3.s[0]
    sdot z8.s, z6.b, z0.b
    sdot z12.s, z6.b, z1.b
    sdot z9.s, z7.b, z0.b
    mov z4.s, z4.s[0]
    sdot z16.s, z6.b, z2.b
    sdot z20.s, z6.b, z3.b
    sdot z24.s, z6.b, z4.b
    sdot z13.s, z7.b, z1.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z17.s, z7.b, z2.b
    sdot z21.s, z7.b, z3.b
    sdot z25.s, z7.b, z4.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z18.s, z6.b, z2.b
    sdot z22.s, z6.b, z3.b
    sdot z26.s, z6.b, z4.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    sdot z19.s, z7.b, z2.b
    sdot z23.s, z7.b, z3.b
    sdot z27.s, z7.b, z4.b
    tbz x14, #3, label_64
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_60
KAI_ASM_LABEL(label_64)  // Height 5: no string loop
    ldr x1, [x0, #0x58]
    st1w { z8.s }, p4, [x12]
    st1w { z9.s }, p3, [x12, #1, MUL VL]
    st1w { z10.s }, p2, [x12, #2, MUL VL]
    add x4, x12, x1
    add x3, x4, x1
    add x2, x3, x1
    st1w { z11.s }, p1, [x12, #3, MUL VL]
    addvl x12, x12, #4
    add x1, x2, x1
    st1w { z12.s }, p4, [x4]
    st1w { z13.s }, p3, [x4, #1, MUL VL]
    st1w { z14.s }, p2, [x4, #2, MUL VL]
    st1w { z15.s }, p1, [x4, #3, MUL VL]
    st1w { z16.s }, p4, [x3]
    st1w { z17.s }, p3, [x3, #1, MUL VL]
    st1w { z18.s }, p2, [x3, #2, MUL VL]
    st1w { z19.s }, p1, [x3, #3, MUL VL]
    st1w { z20.s }, p4, [x2]
    st1w { z21.s }, p3, [x2, #1, MUL VL]
    st1w { z22.s }, p2, [x2, #2, MUL VL]
    st1w { z23.s }, p1, [x2, #3, MUL VL]
    st1w { z24.s }, p4, [x1]
    st1w { z25.s }, p3, [x1, #1, MUL VL]
    st1w { z26.s }, p2, [x1, #2, MUL VL]
    st1w { z27.s }, p1, [x1, #3, MUL VL]
    decw x11, ALL, MUL #4
    cmp x11, XZR
    bgt label_54
    b label_79
KAI_ASM_LABEL(label_66)  // Height 6
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_67)  // Height 6: Column loop
    mov x1, #0
    whilelt p4.s, x1, x11
    incw x1
    whilelt p3.s, x1, x11
    incw x1
    whilelt p2.s, x1, x11
    incw x1
    whilelt p1.s, x1, x11
    cbz x9, label_68
    ld1w { z8.s }, p4/Z, [x9]
    ld1w { z9.s }, p3/Z, [x9, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x9, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x9, #3, MUL VL]
    addvl x9, x9, #4
    mov z12.d, z8.d
    mov z13.d, z9.d
    mov z16.d, z8.d
    mov z17.d, z9.d
    mov z20.d, z8.d
    mov z14.d, z10.d
    mov z15.d, z11.d
    mov z18.d, z10.d
    mov z19.d, z11.d
    mov z21.d, z9.d
    mov z22.d, z10.d
    mov z23.d, z11.d
    mov z24.d, z8.d
    mov z25.d, z9.d
    mov z26.d, z10.d
    mov z27.d, z11.d
    mov z28.d, z8.d
    mov z29.d, z9.d
    mov z30.d, z10.d
    mov z31.d, z11.d
    b label_71
KAI_ASM_LABEL(label_68)  // Height 6: no bias
    tbz x14, #0, label_70
    ldr x1, [x0, #0x58]
    ld1w { z8.s }, p4/Z, [x12]
    ld1w { z9.s }, p3/Z, [x12, #1, MUL VL]
    ld1w { z10.s }, p2/Z, [x12, #2, MUL VL]
    ld1w { z11.s }, p1/Z, [x12, #3, MUL VL]
    add x5, x12, x1
    add x4, x5, x1
    add x3, x4, x1
    ld1w { z12.s }, p4/Z, [x5]
    ld1w { z13.s }, p3/Z, [x5, #1, MUL VL]
    add x2, x3, x1
    add x1, x2, x1
    ld1w { z14.s }, p2/Z, [x5, #2, MUL VL]
    ld1w { z15.s }, p1/Z, [x5, #3, MUL VL]
    ld1w { z16.s }, p4/Z, [x4]
    ld1w { z17.s }, p3/Z, [x4, #1, MUL VL]
    ld1w { z18.s }, p2/Z, [x4, #2, MUL VL]
    ld1w { z19.s }, p1/Z, [x4, #3, MUL VL]
    ld1w { z20.s }, p4/Z, [x3]
    ld1w { z21.s }, p3/Z, [x3, #1, MUL VL]
    ld1w { z22.s }, p2/Z, [x3, #2, MUL VL]
    ld1w { z23.s }, p1/Z, [x3, #3, MUL VL]
    ld1w { z24.s }, p4/Z, [x2]
    ld1w { z25.s }, p3/Z, [x2, #1, MUL VL]
    ld1w { z26.s }, p2/Z, [x2, #2, MUL VL]
    ld1w { z27.s }, p1/Z, [x2, #3, MUL VL]
    ld1w { z28.s }, p4/Z, [x1]
    ld1w { z29.s }, p3/Z, [x1, #1, MUL VL]
    ld1w { z30.s }, p2/Z, [x1, #2, MUL VL]
    ld1w { z31.s }, p1/Z, [x1, #3, MUL VL]
    b label_71
KAI_ASM_LABEL(label_70)  // Height 6: no accumulate
    mov z8.s, #0
    mov z9.s, #0
    mov z10.s, #0
    mov z11.s, #0
    mov z12.s, #0
    mov z13.s, #0
    mov z14.s, #0
    mov z15.s, #0
    mov z16.s, #0
    mov z17.s, #0
    mov z18.s, #0
    mov z19.s, #0
    mov z20.s, #0
    mov z21.s, #0
    mov z22.s, #0
    mov z23.s, #0
    mov z24.s, #0
    mov z25.s, #0
    mov z26.s, #0
    mov z27.s, #0
    mov z28.s, #0
    mov z29.s, #0
    mov z30.s, #0
    mov z31.s, #0
KAI_ASM_LABEL(label_71)  // Height 6: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_72
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    add x1, x2, x3
    b label_74
KAI_ASM_LABEL(label_72)  // Height 6: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_73)  // Height 6: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    ldr x2, [x1, #0x20]
    ldr x1, [x1, #0x28]
    cbnz x13, label_74
    add x8, x8, x3
    add x6, x6, x3
    add x5, x5, x3
    add x4, x4, x3
    add x2, x2, x3
    add x1, x1, x3
KAI_ASM_LABEL(label_74)  // Height 6: input setup done
    cmp x7, #0x4
    ble label_76
KAI_ASM_LABEL(label_75)  // Height 6: Multiply loop: Main loop
    KAI_ASM_INST(0x8540d500)  // ld1rw { z0.s }, p5/Z, [x8]
    KAI_ASM_INST(0x8540d4c1)  // ld1rw { z1.s }, p5/Z, [x6]
    sub x7, x7, #0x4
    add x8, x8, #0x4
    KAI_ASM_INST(0x8540d4a2)  // ld1rw { z2.s }, p5/Z, [x5]
    KAI_ASM_INST(0x8540d483)  // ld1rw { z3.s }, p5/Z, [x4]
    cmp x7, #0x4
    add x6, x6, #0x4
    KAI_ASM_INST(0x8540d444)  // ld1rw { z4.s }, p5/Z, [x2]
    KAI_ASM_INST(0x8540d425)  // ld1rw { z5.s }, p5/Z, [x1]
    add x5, x5, #0x4
    add x4, x4, #0x4
    ld1b { z6.b }, p5/Z, [x10]
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    add x2, x2, #0x4
    add x1, x1, #0x4
    sdot z8.s, z6.b, z0.b
    sdot z12.s, z6.b, z1.b
    sdot z16.s, z6.b, z2.b
    sdot z20.s, z6.b, z3.b
    sdot z24.s, z6.b, z4.b
    sdot z28.s, z6.b, z5.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z9.s, z7.b, z0.b
    sdot z13.s, z7.b, z1.b
    sdot z17.s, z7.b, z2.b
    sdot z21.s, z7.b, z3.b
    sdot z25.s, z7.b, z4.b
    sdot z29.s, z7.b, z5.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z18.s, z6.b, z2.b
    sdot z22.s, z6.b, z3.b
    sdot z26.s, z6.b, z4.b
    sdot z30.s, z6.b, z5.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    sdot z19.s, z7.b, z2.b
    sdot z23.s, z7.b, z3.b
    sdot z27.s, z7.b, z4.b
    sdot z31.s, z7.b, z5.b
    bgt label_75
KAI_ASM_LABEL(label_76)  // Height 6: Multiply loop: Main loop skip
    whilelt p0.b, XZR, x7
    ld1b { z6.b }, p5/Z, [x10]
    ld1b { z7.b }, p5/Z, [x10, #1, MUL VL]
    ld1b { z0.b }, p0/Z, [x8]
    ld1b { z1.b }, p0/Z, [x6]
    ld1b { z2.b }, p0/Z, [x5]
    ld1b { z3.b }, p0/Z, [x4]
    ld1b { z4.b }, p0/Z, [x2]
    ld1b { z5.b }, p0/Z, [x1]
    mov z0.s, z0.s[0]
    mov z1.s, z1.s[0]
    mov z2.s, z2.s[0]
    mov z3.s, z3.s[0]
    sdot z8.s, z6.b, z0.b
    sdot z12.s, z6.b, z1.b
    sdot z9.s, z7.b, z0.b
    mov z4.s, z4.s[0]
    mov z5.s, z5.s[0]
    sdot z16.s, z6.b, z2.b
    sdot z20.s, z6.b, z3.b
    sdot z24.s, z6.b, z4.b
    sdot z13.s, z7.b, z1.b
    sdot z28.s, z6.b, z5.b
    sdot z17.s, z7.b, z2.b
    ld1b { z6.b }, p5/Z, [x10, #2, MUL VL]
    sdot z21.s, z7.b, z3.b
    sdot z25.s, z7.b, z4.b
    sdot z29.s, z7.b, z5.b
    ld1b { z7.b }, p5/Z, [x10, #3, MUL VL]
    addvl x10, x10, #4
    sdot z10.s, z6.b, z0.b
    sdot z14.s, z6.b, z1.b
    sdot z18.s, z6.b, z2.b
    sdot z22.s, z6.b, z3.b
    sdot z26.s, z6.b, z4.b
    sdot z30.s, z6.b, z5.b
    sdot z11.s, z7.b, z0.b
    sdot z15.s, z7.b, z1.b
    sdot z19.s, z7.b, z2.b
    sdot z23.s, z7.b, z3.b
    sdot z27.s, z7.b, z4.b
    sdot z31.s, z7.b, z5.b
    tbz x14, #3, label_77
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_73
KAI_ASM_LABEL(label_77)  // Height 6: no string loop
    ldr x1, [x0, #0x58]
    st1w { z8.s }, p4, [x12]
    st1w { z9.s }, p3, [x12, #1, MUL VL]
    st1w { z10.s }, p2, [x12, #2, MUL VL]
    add x5, x12, x1
    add x4, x5, x1
    add x3, x4, x1
    st1w { z11.s }, p1, [x12, #3, MUL VL]
    addvl x12, x12, #4
    add x2, x3, x1
    st1w { z12.s }, p4, [x5]
    add x1, x2, x1
    st1w { z13.s }, p3, [x5, #1, MUL VL]
    st1w { z14.s }, p2, [x5, #2, MUL VL]
    st1w { z15.s }, p1, [x5, #3, MUL VL]
    st1w { z16.s }, p4, [x4]
    st1w { z17.s }, p3, [x4, #1, MUL VL]
    st1w { z18.s }, p2, [x4, #2, MUL VL]
    st1w { z19.s }, p1, [x4, #3, MUL VL]
    st1w { z20.s }, p4, [x3]
    st1w { z21.s }, p3, [x3, #1, MUL VL]
    st1w { z22.s }, p2, [x3, #2, MUL VL]
    st1w { z23.s }, p1, [x3, #3, MUL VL]
    st1w { z24.s }, p4, [x2]
    st1w { z25.s }, p3, [x2, #1, MUL VL]
    st1w { z26.s }, p2, [x2, #2, MUL VL]
    st1w { z27.s }, p1, [x2, #3, MUL VL]
    st1w { z28.s }, p4, [x1]
    st1w { z29.s }, p3, [x1, #1, MUL VL]
    st1w { z30.s }, p2, [x1, #2, MUL VL]
    st1w { z31.s }, p1, [x1, #3, MUL VL]
    decw x11, ALL, MUL #4
    cmp x11, XZR
    bgt label_67
    add x16, x16, #0x6
    cmp x16, x15
    blt label_1
KAI_ASM_LABEL(label_79)  // Exit
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_hybrid_s8s32_dot_6x4VL_a64fx)

    KAI_ASM_END
