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

    KAI_ASM_CODE(sve_hybrid_fp32_mla_8x1VL_a64fx)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_hybrid_fp32_mla_8x1VL_a64fx)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_hybrid_fp32_mla_8x1VL_a64fx)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_hybrid_fp32_mla_8x1VL_a64fx)
    str x19, [sp, -32]!
    stp d8, d9, [sp, 8]
    mov x9, #0xff800000
    mov x8, #0x7f800000
    mov x7, #0x3f800000
    ptrue p1.b
    mov x19, #0
    ldr x6, [x0, #0x40]
    ldr w5, [x0, #0x94]
    ldr w1, [x0, #0xa8]
    ldr w3, [x0, #0xac]
    ldr w2, [x0, #0x90]
    ldr x4, [x0, #0x18]
    cmp x6, #0
    csel x5, x5, XZR, EQ
    ldr x17, [x0, #0]
    tst w5, #0x7fffffff
    cset x16, NE
    cmp x1, x9
    cset x1, NE
    cmp x3, x8
    cset x3, NE
    cmp x2, x7
    orr x16, x16, x1, LSL #1
    cset x2, NE
    cmp x4, #0
    cset x1, NE
    orr x16, x16, x3, LSL #1
    orr x16, x16, x2, LSL #1
    orr x16, x16, x1, LSL #3
KAI_ASM_LABEL(label_1)  // Row loop
    sub x1, x17, x19
    cmp x1, #0x8
    bge label_99
    cmp x1, #0x6
    bgt label_85
    beq label_71
    cmp x1, #0x4
    bgt label_57
    beq label_43
    cmp x1, #0x2
    bgt label_29
    beq label_15
    ldr x1, [x0, #0x58]
    ldr x14, [x0, #0x50]
    ldr x13, [x0, #0x8]
    ldr x12, [x0, #0x30]
    ldr x11, [x0, #0x40]
    madd x14, x19, x1, x14
KAI_ASM_LABEL(label_2)  // Height 1: Column loop
    mov x1, #0
    whilelt p0.s, x1, x13
    cbz x11, label_3
    add x1, x0, #0x94
    ld1w { z24.s }, p0/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    b label_6
KAI_ASM_LABEL(label_3)  // Height 1: no bias
    tbz x16, #0, label_5
    ld1w { z24.s }, p0/Z, [x14]
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    fmul z28.s, z28.s, z16.s
    fmul z29.s, z29.s, z16.s
    fmul z30.s, z30.s, z16.s
    fmul z31.s, z31.s, z16.s
    b label_6
KAI_ASM_LABEL(label_5)  // Height 1: no accumulate
    mov z24.b, #0
KAI_ASM_LABEL(label_6)  // Height 1: setup done
    ldr x3, [x0, #0x28]
    tbnz x16, #3, label_7
    ldr x10, [x0, #0x20]
    ldr x9, [x0, #0x10]
    madd x10, x19, x3, x10
    b label_9
KAI_ASM_LABEL(label_7)  // Height 1: setup indirect input
    mov x15, #0
KAI_ASM_LABEL(label_8)  // Height 1: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x15, LSL #0x3]
    ldr x9, [x2, x15, LSL #0x3]
    add x1, x1, x19, LSL #3
    ldr x10, [x1, #0]
    cbnz x15, label_9
    add x10, x10, x3, LSL #2
KAI_ASM_LABEL(label_9)  // Height 1: input setup done
    cmp x9, #0x1
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    ble label_11
KAI_ASM_LABEL(label_10)  // Height 1: Multiply loop: Main loop
    ld1w { z8.s }, p1/Z, [x12]
    sub x9, x9, #0x1
    add x10, x10, #0x4
    cmp x9, #0x1
    addvl x12, x12, #1
    fmla z24.s, p1/M, z8.s, z0.s
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    bgt label_10
KAI_ASM_LABEL(label_11)  // Height 1: Multiply loop: Main loop skip
    ld1w { z9.s }, p1/Z, [x12]
    addvl x12, x12, #1
    fmla z24.s, p1/M, z9.s, z0.s
    tbz x16, #3, label_12
    ldr x1, [x0, #0x10]
    add x15, x15, #0x1
    cmp x15, x1
    bne label_8
KAI_ASM_LABEL(label_12)  // Height 1: no string loop
    tbz x16, #1, label_13
    add x2, x0, #0x90
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z18.s
    fmin z24.s, p1/M, z24.s, z17.s
    fmax z24.s, p1/M, z24.s, z16.s
KAI_ASM_LABEL(label_13)  // Height 1: No activation
    st1w { z24.s }, p0, [x14]
    addvl x14, x14, #1
    decw x13
    cmp x13, XZR
    bgt label_2
    b label_113
KAI_ASM_LABEL(label_15)  // Height 2
    ldr x1, [x0, #0x58]
    ldr x14, [x0, #0x50]
    ldr x13, [x0, #0x8]
    ldr x12, [x0, #0x30]
    ldr x11, [x0, #0x40]
    madd x14, x19, x1, x14
KAI_ASM_LABEL(label_16)  // Height 2: Column loop
    mov x1, #0
    whilelt p0.s, x1, x13
    cbz x11, label_17
    add x1, x0, #0x94
    ld1w { z24.s }, p0/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    mov z25.d, z24.d
    b label_20
KAI_ASM_LABEL(label_17)  // Height 2: no bias
    tbz x16, #0, label_19
    ldr x1, [x0, #0x58]
    ld1w { z24.s }, p0/Z, [x14]
    add x1, x14, x1
    ld1w { z25.s }, p0/Z, [x1]
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    fmul z28.s, z28.s, z16.s
    fmul z29.s, z29.s, z16.s
    fmul z30.s, z30.s, z16.s
    fmul z31.s, z31.s, z16.s
    b label_20
KAI_ASM_LABEL(label_19)  // Height 2: no accumulate
    mov z24.b, #0
    mov z25.b, #0
KAI_ASM_LABEL(label_20)  // Height 2: setup done
    ldr x3, [x0, #0x28]
    tbnz x16, #3, label_21
    ldr x10, [x0, #0x20]
    ldr x9, [x0, #0x10]
    madd x10, x19, x3, x10
    add x8, x10, x3
    b label_23
KAI_ASM_LABEL(label_21)  // Height 2: setup indirect input
    mov x15, #0
KAI_ASM_LABEL(label_22)  // Height 2: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x15, LSL #0x3]
    ldr x9, [x2, x15, LSL #0x3]
    add x1, x1, x19, LSL #3
    ldr x10, [x1, #0]
    ldr x8, [x1, #0x8]
    cbnz x15, label_23
    add x10, x10, x3, LSL #2
    add x8, x8, x3, LSL #2
KAI_ASM_LABEL(label_23)  // Height 2: input setup done
    cmp x9, #0x1
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    ble label_25
KAI_ASM_LABEL(label_24)  // Height 2: Multiply loop: Main loop
    ld1w { z8.s }, p1/Z, [x12]
    sub x9, x9, #0x1
    add x10, x10, #0x4
    cmp x9, #0x1
    add x8, x8, #0x4
    addvl x12, x12, #1
    fmla z24.s, p1/M, z8.s, z0.s
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    fmla z25.s, p1/M, z8.s, z1.s
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    bgt label_24
KAI_ASM_LABEL(label_25)  // Height 2: Multiply loop: Main loop skip
    ld1w { z9.s }, p1/Z, [x12]
    addvl x12, x12, #1
    fmla z24.s, p1/M, z9.s, z0.s
    fmla z25.s, p1/M, z9.s, z1.s
    tbz x16, #3, label_26
    ldr x1, [x0, #0x10]
    add x15, x15, #0x1
    cmp x15, x1
    bne label_22
KAI_ASM_LABEL(label_26)  // Height 2: no string loop
    ldr x1, [x0, #0x58]
    add x9, x14, x1
    tbz x16, #1, label_27
    add x2, x0, #0x90
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z18.s
    fmul z25.s, z25.s, z18.s
    fmin z24.s, p1/M, z24.s, z17.s
    fmin z25.s, p1/M, z25.s, z17.s
    fmax z24.s, p1/M, z24.s, z16.s
    fmax z25.s, p1/M, z25.s, z16.s
KAI_ASM_LABEL(label_27)  // Height 2: No activation
    st1w { z24.s }, p0, [x14]
    addvl x14, x14, #1
    st1w { z25.s }, p0, [x9]
    decw x13
    cmp x13, XZR
    bgt label_16
    b label_113
KAI_ASM_LABEL(label_29)  // Height 3
    ldr x1, [x0, #0x58]
    ldr x14, [x0, #0x50]
    ldr x13, [x0, #0x8]
    ldr x12, [x0, #0x30]
    ldr x11, [x0, #0x40]
    madd x14, x19, x1, x14
KAI_ASM_LABEL(label_30)  // Height 3: Column loop
    mov x1, #0
    whilelt p0.s, x1, x13
    cbz x11, label_31
    add x1, x0, #0x94
    ld1w { z24.s }, p0/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    mov z25.d, z24.d
    mov z26.d, z24.d
    b label_34
KAI_ASM_LABEL(label_31)  // Height 3: no bias
    tbz x16, #0, label_33
    ldr x2, [x0, #0x58]
    ld1w { z24.s }, p0/Z, [x14]
    add x1, x14, x2
    ld1w { z25.s }, p0/Z, [x1]
    add x1, x1, x2
    ld1w { z26.s }, p0/Z, [x1]
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    fmul z28.s, z28.s, z16.s
    fmul z29.s, z29.s, z16.s
    fmul z30.s, z30.s, z16.s
    fmul z31.s, z31.s, z16.s
    b label_34
KAI_ASM_LABEL(label_33)  // Height 3: no accumulate
    mov z24.b, #0
    mov z25.b, #0
    mov z26.b, #0
KAI_ASM_LABEL(label_34)  // Height 3: setup done
    ldr x3, [x0, #0x28]
    tbnz x16, #3, label_35
    ldr x10, [x0, #0x20]
    ldr x9, [x0, #0x10]
    madd x10, x19, x3, x10
    add x8, x10, x3
    add x7, x8, x3
    b label_37
KAI_ASM_LABEL(label_35)  // Height 3: setup indirect input
    mov x15, #0
KAI_ASM_LABEL(label_36)  // Height 3: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x15, LSL #0x3]
    ldr x9, [x2, x15, LSL #0x3]
    add x1, x1, x19, LSL #3
    ldr x10, [x1, #0]
    ldr x8, [x1, #0x8]
    ldr x7, [x1, #0x10]
    cbnz x15, label_37
    add x10, x10, x3, LSL #2
    add x8, x8, x3, LSL #2
    add x7, x7, x3, LSL #2
KAI_ASM_LABEL(label_37)  // Height 3: input setup done
    cmp x9, #0x1
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    ble label_39
KAI_ASM_LABEL(label_38)  // Height 3: Multiply loop: Main loop
    ld1w { z8.s }, p1/Z, [x12]
    sub x9, x9, #0x1
    add x10, x10, #0x4
    cmp x9, #0x1
    add x8, x8, #0x4
    add x7, x7, #0x4
    addvl x12, x12, #1
    fmla z24.s, p1/M, z8.s, z0.s
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    fmla z25.s, p1/M, z8.s, z1.s
    fmla z26.s, p1/M, z8.s, z2.s
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    bgt label_38
KAI_ASM_LABEL(label_39)  // Height 3: Multiply loop: Main loop skip
    ld1w { z9.s }, p1/Z, [x12]
    addvl x12, x12, #1
    fmla z24.s, p1/M, z9.s, z0.s
    fmla z25.s, p1/M, z9.s, z1.s
    fmla z26.s, p1/M, z9.s, z2.s
    tbz x16, #3, label_40
    ldr x1, [x0, #0x10]
    add x15, x15, #0x1
    cmp x15, x1
    bne label_36
KAI_ASM_LABEL(label_40)  // Height 3: no string loop
    ldr x1, [x0, #0x58]
    add x9, x14, x1
    add x8, x9, x1
    tbz x16, #1, label_41
    add x2, x0, #0x90
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z18.s
    fmul z25.s, z25.s, z18.s
    fmul z26.s, z26.s, z18.s
    fmin z24.s, p1/M, z24.s, z17.s
    fmin z25.s, p1/M, z25.s, z17.s
    fmin z26.s, p1/M, z26.s, z17.s
    fmax z24.s, p1/M, z24.s, z16.s
    fmax z25.s, p1/M, z25.s, z16.s
    fmax z26.s, p1/M, z26.s, z16.s
KAI_ASM_LABEL(label_41)  // Height 3: No activation
    st1w { z24.s }, p0, [x14]
    addvl x14, x14, #1
    st1w { z25.s }, p0, [x9]
    st1w { z26.s }, p0, [x8]
    decw x13
    cmp x13, XZR
    bgt label_30
    b label_113
KAI_ASM_LABEL(label_43)  // Height 4
    ldr x1, [x0, #0x58]
    ldr x14, [x0, #0x50]
    ldr x13, [x0, #0x8]
    ldr x12, [x0, #0x30]
    ldr x11, [x0, #0x40]
    madd x14, x19, x1, x14
KAI_ASM_LABEL(label_44)  // Height 4: Column loop
    mov x1, #0
    whilelt p0.s, x1, x13
    cbz x11, label_45
    add x1, x0, #0x94
    ld1w { z24.s }, p0/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    mov z25.d, z24.d
    mov z26.d, z24.d
    mov z27.d, z24.d
    b label_48
KAI_ASM_LABEL(label_45)  // Height 4: no bias
    tbz x16, #0, label_47
    ldr x2, [x0, #0x58]
    ld1w { z24.s }, p0/Z, [x14]
    add x1, x14, x2
    ld1w { z25.s }, p0/Z, [x1]
    add x1, x1, x2
    ld1w { z26.s }, p0/Z, [x1]
    add x1, x1, x2
    ld1w { z27.s }, p0/Z, [x1]
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    fmul z28.s, z28.s, z16.s
    fmul z29.s, z29.s, z16.s
    fmul z30.s, z30.s, z16.s
    fmul z31.s, z31.s, z16.s
    b label_48
KAI_ASM_LABEL(label_47)  // Height 4: no accumulate
    mov z24.b, #0
    mov z25.b, #0
    mov z26.b, #0
    mov z27.b, #0
KAI_ASM_LABEL(label_48)  // Height 4: setup done
    ldr x3, [x0, #0x28]
    tbnz x16, #3, label_49
    ldr x10, [x0, #0x20]
    ldr x9, [x0, #0x10]
    madd x10, x19, x3, x10
    add x8, x10, x3
    add x7, x8, x3
    add x6, x7, x3
    b label_51
KAI_ASM_LABEL(label_49)  // Height 4: setup indirect input
    mov x15, #0
KAI_ASM_LABEL(label_50)  // Height 4: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x15, LSL #0x3]
    ldr x9, [x2, x15, LSL #0x3]
    add x1, x1, x19, LSL #3
    ldr x10, [x1, #0]
    ldr x8, [x1, #0x8]
    ldr x7, [x1, #0x10]
    ldr x6, [x1, #0x18]
    cbnz x15, label_51
    add x10, x10, x3, LSL #2
    add x8, x8, x3, LSL #2
    add x7, x7, x3, LSL #2
    add x6, x6, x3, LSL #2
KAI_ASM_LABEL(label_51)  // Height 4: input setup done
    cmp x9, #0x1
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    ble label_53
KAI_ASM_LABEL(label_52)  // Height 4: Multiply loop: Main loop
    ld1w { z8.s }, p1/Z, [x12]
    sub x9, x9, #0x1
    add x10, x10, #0x4
    cmp x9, #0x1
    add x8, x8, #0x4
    add x7, x7, #0x4
    add x6, x6, #0x4
    addvl x12, x12, #1
    fmla z24.s, p1/M, z8.s, z0.s
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    fmla z25.s, p1/M, z8.s, z1.s
    fmla z26.s, p1/M, z8.s, z2.s
    fmla z27.s, p1/M, z8.s, z3.s
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    bgt label_52
KAI_ASM_LABEL(label_53)  // Height 4: Multiply loop: Main loop skip
    ld1w { z9.s }, p1/Z, [x12]
    addvl x12, x12, #1
    fmla z24.s, p1/M, z9.s, z0.s
    fmla z25.s, p1/M, z9.s, z1.s
    fmla z26.s, p1/M, z9.s, z2.s
    fmla z27.s, p1/M, z9.s, z3.s
    tbz x16, #3, label_54
    ldr x1, [x0, #0x10]
    add x15, x15, #0x1
    cmp x15, x1
    bne label_50
KAI_ASM_LABEL(label_54)  // Height 4: no string loop
    ldr x1, [x0, #0x58]
    add x9, x14, x1
    add x8, x9, x1
    add x7, x8, x1
    tbz x16, #1, label_55
    add x2, x0, #0x90
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z18.s
    fmul z25.s, z25.s, z18.s
    fmul z26.s, z26.s, z18.s
    fmul z27.s, z27.s, z18.s
    fmin z24.s, p1/M, z24.s, z17.s
    fmin z25.s, p1/M, z25.s, z17.s
    fmin z26.s, p1/M, z26.s, z17.s
    fmin z27.s, p1/M, z27.s, z17.s
    fmax z24.s, p1/M, z24.s, z16.s
    fmax z25.s, p1/M, z25.s, z16.s
    fmax z26.s, p1/M, z26.s, z16.s
    fmax z27.s, p1/M, z27.s, z16.s
KAI_ASM_LABEL(label_55)  // Height 4: No activation
    st1w { z24.s }, p0, [x14]
    addvl x14, x14, #1
    st1w { z25.s }, p0, [x9]
    st1w { z26.s }, p0, [x8]
    st1w { z27.s }, p0, [x7]
    decw x13
    cmp x13, XZR
    bgt label_44
    b label_113
KAI_ASM_LABEL(label_57)  // Height 5
    ldr x1, [x0, #0x58]
    ldr x14, [x0, #0x50]
    ldr x13, [x0, #0x8]
    ldr x12, [x0, #0x30]
    ldr x11, [x0, #0x40]
    madd x14, x19, x1, x14
KAI_ASM_LABEL(label_58)  // Height 5: Column loop
    mov x1, #0
    whilelt p0.s, x1, x13
    cbz x11, label_59
    add x1, x0, #0x94
    ld1w { z24.s }, p0/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    mov z25.d, z24.d
    mov z26.d, z24.d
    mov z27.d, z24.d
    mov z28.d, z24.d
    b label_62
KAI_ASM_LABEL(label_59)  // Height 5: no bias
    tbz x16, #0, label_61
    ldr x2, [x0, #0x58]
    ld1w { z24.s }, p0/Z, [x14]
    add x1, x14, x2
    ld1w { z25.s }, p0/Z, [x1]
    add x1, x1, x2
    ld1w { z26.s }, p0/Z, [x1]
    add x1, x1, x2
    ld1w { z27.s }, p0/Z, [x1]
    add x1, x1, x2
    ld1w { z28.s }, p0/Z, [x1]
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    fmul z28.s, z28.s, z16.s
    fmul z29.s, z29.s, z16.s
    fmul z30.s, z30.s, z16.s
    fmul z31.s, z31.s, z16.s
    b label_62
KAI_ASM_LABEL(label_61)  // Height 5: no accumulate
    mov z24.b, #0
    mov z25.b, #0
    mov z26.b, #0
    mov z27.b, #0
    mov z28.b, #0
KAI_ASM_LABEL(label_62)  // Height 5: setup done
    ldr x3, [x0, #0x28]
    tbnz x16, #3, label_63
    ldr x10, [x0, #0x20]
    ldr x9, [x0, #0x10]
    madd x10, x19, x3, x10
    add x8, x10, x3
    add x7, x8, x3
    add x6, x7, x3
    add x5, x6, x3
    b label_65
KAI_ASM_LABEL(label_63)  // Height 5: setup indirect input
    mov x15, #0
KAI_ASM_LABEL(label_64)  // Height 5: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x15, LSL #0x3]
    ldr x9, [x2, x15, LSL #0x3]
    add x1, x1, x19, LSL #3
    ldr x10, [x1, #0]
    ldr x8, [x1, #0x8]
    ldr x7, [x1, #0x10]
    ldr x6, [x1, #0x18]
    ldr x5, [x1, #0x20]
    cbnz x15, label_65
    add x10, x10, x3, LSL #2
    add x8, x8, x3, LSL #2
    add x7, x7, x3, LSL #2
    add x6, x6, x3, LSL #2
    add x5, x5, x3, LSL #2
KAI_ASM_LABEL(label_65)  // Height 5: input setup done
    cmp x9, #0x1
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    KAI_ASM_INST(0x8540c4a4)  // ld1rw { z4.s }, p1/Z, [x5]
    ble label_67
KAI_ASM_LABEL(label_66)  // Height 5: Multiply loop: Main loop
    ld1w { z8.s }, p1/Z, [x12]
    sub x9, x9, #0x1
    add x10, x10, #0x4
    cmp x9, #0x1
    add x8, x8, #0x4
    add x7, x7, #0x4
    add x6, x6, #0x4
    add x5, x5, #0x4
    addvl x12, x12, #1
    fmla z24.s, p1/M, z8.s, z0.s
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    fmla z25.s, p1/M, z8.s, z1.s
    fmla z26.s, p1/M, z8.s, z2.s
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    fmla z27.s, p1/M, z8.s, z3.s
    fmla z28.s, p1/M, z8.s, z4.s
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    KAI_ASM_INST(0x8540c4a4)  // ld1rw { z4.s }, p1/Z, [x5]
    bgt label_66
KAI_ASM_LABEL(label_67)  // Height 5: Multiply loop: Main loop skip
    ld1w { z9.s }, p1/Z, [x12]
    addvl x12, x12, #1
    fmla z24.s, p1/M, z9.s, z0.s
    fmla z25.s, p1/M, z9.s, z1.s
    fmla z26.s, p1/M, z9.s, z2.s
    fmla z27.s, p1/M, z9.s, z3.s
    fmla z28.s, p1/M, z9.s, z4.s
    tbz x16, #3, label_68
    ldr x1, [x0, #0x10]
    add x15, x15, #0x1
    cmp x15, x1
    bne label_64
KAI_ASM_LABEL(label_68)  // Height 5: no string loop
    ldr x1, [x0, #0x58]
    add x9, x14, x1
    add x8, x9, x1
    add x7, x8, x1
    add x6, x7, x1
    tbz x16, #1, label_69
    add x2, x0, #0x90
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z18.s
    fmul z25.s, z25.s, z18.s
    fmul z26.s, z26.s, z18.s
    fmul z27.s, z27.s, z18.s
    fmul z28.s, z28.s, z18.s
    fmin z24.s, p1/M, z24.s, z17.s
    fmin z25.s, p1/M, z25.s, z17.s
    fmin z26.s, p1/M, z26.s, z17.s
    fmin z27.s, p1/M, z27.s, z17.s
    fmin z28.s, p1/M, z28.s, z17.s
    fmax z24.s, p1/M, z24.s, z16.s
    fmax z25.s, p1/M, z25.s, z16.s
    fmax z26.s, p1/M, z26.s, z16.s
    fmax z27.s, p1/M, z27.s, z16.s
    fmax z28.s, p1/M, z28.s, z16.s
KAI_ASM_LABEL(label_69)  // Height 5: No activation
    st1w { z24.s }, p0, [x14]
    addvl x14, x14, #1
    st1w { z25.s }, p0, [x9]
    st1w { z26.s }, p0, [x8]
    st1w { z27.s }, p0, [x7]
    st1w { z28.s }, p0, [x6]
    decw x13
    cmp x13, XZR
    bgt label_58
    b label_113
KAI_ASM_LABEL(label_71)  // Height 6
    ldr x1, [x0, #0x58]
    ldr x14, [x0, #0x50]
    ldr x13, [x0, #0x8]
    ldr x12, [x0, #0x30]
    ldr x11, [x0, #0x40]
    madd x14, x19, x1, x14
KAI_ASM_LABEL(label_72)  // Height 6: Column loop
    mov x1, #0
    whilelt p0.s, x1, x13
    cbz x11, label_73
    add x1, x0, #0x94
    ld1w { z24.s }, p0/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    mov z25.d, z24.d
    mov z26.d, z24.d
    mov z27.d, z24.d
    mov z28.d, z24.d
    mov z29.d, z24.d
    b label_76
KAI_ASM_LABEL(label_73)  // Height 6: no bias
    tbz x16, #0, label_75
    ldr x3, [x0, #0x58]
    ld1w { z24.s }, p0/Z, [x14]
    add x1, x14, x3
    ld1w { z25.s }, p0/Z, [x1]
    add x1, x1, x3
    ld1w { z26.s }, p0/Z, [x1]
    add x1, x1, x3
    ld1w { z27.s }, p0/Z, [x1]
    add x2, x1, x3
    add x1, x2, x3
    ld1w { z28.s }, p0/Z, [x2]
    ld1w { z29.s }, p0/Z, [x1]
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    fmul z28.s, z28.s, z16.s
    fmul z29.s, z29.s, z16.s
    fmul z30.s, z30.s, z16.s
    fmul z31.s, z31.s, z16.s
    b label_76
KAI_ASM_LABEL(label_75)  // Height 6: no accumulate
    mov z24.b, #0
    mov z25.b, #0
    mov z26.b, #0
    mov z27.b, #0
    mov z28.b, #0
    mov z29.b, #0
KAI_ASM_LABEL(label_76)  // Height 6: setup done
    ldr x3, [x0, #0x28]
    tbnz x16, #3, label_77
    ldr x10, [x0, #0x20]
    ldr x9, [x0, #0x10]
    madd x10, x19, x3, x10
    add x8, x10, x3
    add x7, x8, x3
    add x6, x7, x3
    add x5, x6, x3
    add x4, x5, x3
    b label_79
KAI_ASM_LABEL(label_77)  // Height 6: setup indirect input
    mov x15, #0
KAI_ASM_LABEL(label_78)  // Height 6: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x15, LSL #0x3]
    ldr x9, [x2, x15, LSL #0x3]
    add x1, x1, x19, LSL #3
    ldr x10, [x1, #0]
    ldr x8, [x1, #0x8]
    ldr x7, [x1, #0x10]
    ldr x6, [x1, #0x18]
    ldr x5, [x1, #0x20]
    ldr x4, [x1, #0x28]
    cbnz x15, label_79
    add x10, x10, x3, LSL #2
    add x8, x8, x3, LSL #2
    add x7, x7, x3, LSL #2
    add x6, x6, x3, LSL #2
    add x5, x5, x3, LSL #2
    add x4, x4, x3, LSL #2
KAI_ASM_LABEL(label_79)  // Height 6: input setup done
    cmp x9, #0x1
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    KAI_ASM_INST(0x8540c4a4)  // ld1rw { z4.s }, p1/Z, [x5]
    KAI_ASM_INST(0x8540c485)  // ld1rw { z5.s }, p1/Z, [x4]
    ble label_81
KAI_ASM_LABEL(label_80)  // Height 6: Multiply loop: Main loop
    ld1w { z8.s }, p1/Z, [x12]
    sub x9, x9, #0x1
    add x10, x10, #0x4
    cmp x9, #0x1
    add x8, x8, #0x4
    add x7, x7, #0x4
    add x6, x6, #0x4
    add x5, x5, #0x4
    add x4, x4, #0x4
    fmla z24.s, p1/M, z8.s, z0.s
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    addvl x12, x12, #1
    fmla z25.s, p1/M, z8.s, z1.s
    fmla z26.s, p1/M, z8.s, z2.s
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    fmla z27.s, p1/M, z8.s, z3.s
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    fmla z28.s, p1/M, z8.s, z4.s
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    fmla z29.s, p1/M, z8.s, z5.s
    KAI_ASM_INST(0x8540c4a4)  // ld1rw { z4.s }, p1/Z, [x5]
    KAI_ASM_INST(0x8540c485)  // ld1rw { z5.s }, p1/Z, [x4]
    bgt label_80
KAI_ASM_LABEL(label_81)  // Height 6: Multiply loop: Main loop skip
    ld1w { z9.s }, p1/Z, [x12]
    addvl x12, x12, #1
    fmla z24.s, p1/M, z9.s, z0.s
    fmla z25.s, p1/M, z9.s, z1.s
    fmla z26.s, p1/M, z9.s, z2.s
    fmla z27.s, p1/M, z9.s, z3.s
    fmla z28.s, p1/M, z9.s, z4.s
    fmla z29.s, p1/M, z9.s, z5.s
    tbz x16, #3, label_82
    ldr x1, [x0, #0x10]
    add x15, x15, #0x1
    cmp x15, x1
    bne label_78
KAI_ASM_LABEL(label_82)  // Height 6: no string loop
    ldr x1, [x0, #0x58]
    add x9, x14, x1
    add x8, x9, x1
    add x7, x8, x1
    add x6, x7, x1
    add x5, x6, x1
    tbz x16, #1, label_83
    add x2, x0, #0x90
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z18.s
    fmul z25.s, z25.s, z18.s
    fmul z26.s, z26.s, z18.s
    fmul z27.s, z27.s, z18.s
    fmul z28.s, z28.s, z18.s
    fmul z29.s, z29.s, z18.s
    fmin z24.s, p1/M, z24.s, z17.s
    fmin z25.s, p1/M, z25.s, z17.s
    fmin z26.s, p1/M, z26.s, z17.s
    fmin z27.s, p1/M, z27.s, z17.s
    fmin z28.s, p1/M, z28.s, z17.s
    fmin z29.s, p1/M, z29.s, z17.s
    fmax z24.s, p1/M, z24.s, z16.s
    fmax z25.s, p1/M, z25.s, z16.s
    fmax z26.s, p1/M, z26.s, z16.s
    fmax z27.s, p1/M, z27.s, z16.s
    fmax z28.s, p1/M, z28.s, z16.s
    fmax z29.s, p1/M, z29.s, z16.s
KAI_ASM_LABEL(label_83)  // Height 6: No activation
    st1w { z24.s }, p0, [x14]
    addvl x14, x14, #1
    st1w { z25.s }, p0, [x9]
    st1w { z26.s }, p0, [x8]
    st1w { z27.s }, p0, [x7]
    st1w { z28.s }, p0, [x6]
    st1w { z29.s }, p0, [x5]
    decw x13
    cmp x13, XZR
    bgt label_72
    b label_113
KAI_ASM_LABEL(label_85)  // Height 7
    ldr x1, [x0, #0x58]
    ldr x14, [x0, #0x50]
    ldr x13, [x0, #0x8]
    ldr x12, [x0, #0x30]
    ldr x11, [x0, #0x40]
    madd x14, x19, x1, x14
KAI_ASM_LABEL(label_86)  // Height 7: Column loop
    mov x1, #0
    whilelt p0.s, x1, x13
    cbz x11, label_87
    add x1, x0, #0x94
    ld1w { z24.s }, p0/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    mov z25.d, z24.d
    mov z26.d, z24.d
    mov z27.d, z24.d
    mov z28.d, z24.d
    mov z29.d, z24.d
    mov z30.d, z24.d
    b label_90
KAI_ASM_LABEL(label_87)  // Height 7: no bias
    tbz x16, #0, label_89
    ldr x4, [x0, #0x58]
    ld1w { z24.s }, p0/Z, [x14]
    add x1, x14, x4
    ld1w { z25.s }, p0/Z, [x1]
    add x1, x1, x4
    ld1w { z26.s }, p0/Z, [x1]
    add x1, x1, x4
    ld1w { z27.s }, p0/Z, [x1]
    add x3, x1, x4
    add x2, x3, x4
    add x1, x2, x4
    ld1w { z28.s }, p0/Z, [x3]
    ld1w { z29.s }, p0/Z, [x2]
    ld1w { z30.s }, p0/Z, [x1]
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    fmul z28.s, z28.s, z16.s
    fmul z29.s, z29.s, z16.s
    fmul z30.s, z30.s, z16.s
    fmul z31.s, z31.s, z16.s
    b label_90
KAI_ASM_LABEL(label_89)  // Height 7: no accumulate
    mov z24.b, #0
    mov z25.b, #0
    mov z26.b, #0
    mov z27.b, #0
    mov z28.b, #0
    mov z29.b, #0
    mov z30.b, #0
KAI_ASM_LABEL(label_90)  // Height 7: setup done
    ldr x3, [x0, #0x28]
    tbnz x16, #3, label_91
    ldr x10, [x0, #0x20]
    ldr x9, [x0, #0x10]
    madd x10, x19, x3, x10
    add x8, x10, x3
    add x7, x8, x3
    add x6, x7, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    b label_93
KAI_ASM_LABEL(label_91)  // Height 7: setup indirect input
    mov x15, #0
KAI_ASM_LABEL(label_92)  // Height 7: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x15, LSL #0x3]
    ldr x9, [x2, x15, LSL #0x3]
    add x1, x1, x19, LSL #3
    ldr x10, [x1, #0]
    ldr x8, [x1, #0x8]
    ldr x7, [x1, #0x10]
    ldr x6, [x1, #0x18]
    ldr x5, [x1, #0x20]
    ldr x4, [x1, #0x28]
    ldr x2, [x1, #0x30]
    cbnz x15, label_93
    add x10, x10, x3, LSL #2
    add x8, x8, x3, LSL #2
    add x7, x7, x3, LSL #2
    add x6, x6, x3, LSL #2
    add x5, x5, x3, LSL #2
    add x4, x4, x3, LSL #2
    add x2, x2, x3, LSL #2
KAI_ASM_LABEL(label_93)  // Height 7: input setup done
    cmp x9, #0x1
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    KAI_ASM_INST(0x8540c4a4)  // ld1rw { z4.s }, p1/Z, [x5]
    KAI_ASM_INST(0x8540c485)  // ld1rw { z5.s }, p1/Z, [x4]
    KAI_ASM_INST(0x8540c446)  // ld1rw { z6.s }, p1/Z, [x2]
    ble label_95
KAI_ASM_LABEL(label_94)  // Height 7: Multiply loop: Main loop
    ld1w { z8.s }, p1/Z, [x12]
    sub x9, x9, #0x1
    add x10, x10, #0x4
    cmp x9, #0x1
    add x8, x8, #0x4
    add x7, x7, #0x4
    add x6, x6, #0x4
    add x5, x5, #0x4
    add x4, x4, #0x4
    fmla z24.s, p1/M, z8.s, z0.s
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    add x2, x2, #0x4
    addvl x12, x12, #1
    fmla z25.s, p1/M, z8.s, z1.s
    fmla z26.s, p1/M, z8.s, z2.s
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    fmla z27.s, p1/M, z8.s, z3.s
    fmla z28.s, p1/M, z8.s, z4.s
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    KAI_ASM_INST(0x8540c4a4)  // ld1rw { z4.s }, p1/Z, [x5]
    fmla z29.s, p1/M, z8.s, z5.s
    fmla z30.s, p1/M, z8.s, z6.s
    KAI_ASM_INST(0x8540c485)  // ld1rw { z5.s }, p1/Z, [x4]
    KAI_ASM_INST(0x8540c446)  // ld1rw { z6.s }, p1/Z, [x2]
    bgt label_94
KAI_ASM_LABEL(label_95)  // Height 7: Multiply loop: Main loop skip
    ld1w { z9.s }, p1/Z, [x12]
    addvl x12, x12, #1
    fmla z24.s, p1/M, z9.s, z0.s
    fmla z25.s, p1/M, z9.s, z1.s
    fmla z26.s, p1/M, z9.s, z2.s
    fmla z27.s, p1/M, z9.s, z3.s
    fmla z28.s, p1/M, z9.s, z4.s
    fmla z29.s, p1/M, z9.s, z5.s
    fmla z30.s, p1/M, z9.s, z6.s
    tbz x16, #3, label_96
    ldr x1, [x0, #0x10]
    add x15, x15, #0x1
    cmp x15, x1
    bne label_92
KAI_ASM_LABEL(label_96)  // Height 7: no string loop
    ldr x1, [x0, #0x58]
    add x9, x14, x1
    add x8, x9, x1
    add x7, x8, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    tbz x16, #1, label_97
    add x2, x0, #0x90
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z18.s
    fmul z25.s, z25.s, z18.s
    fmul z26.s, z26.s, z18.s
    fmul z27.s, z27.s, z18.s
    fmul z28.s, z28.s, z18.s
    fmul z29.s, z29.s, z18.s
    fmul z30.s, z30.s, z18.s
    fmin z24.s, p1/M, z24.s, z17.s
    fmin z25.s, p1/M, z25.s, z17.s
    fmin z26.s, p1/M, z26.s, z17.s
    fmin z27.s, p1/M, z27.s, z17.s
    fmin z28.s, p1/M, z28.s, z17.s
    fmin z29.s, p1/M, z29.s, z17.s
    fmin z30.s, p1/M, z30.s, z17.s
    fmax z24.s, p1/M, z24.s, z16.s
    fmax z25.s, p1/M, z25.s, z16.s
    fmax z26.s, p1/M, z26.s, z16.s
    fmax z27.s, p1/M, z27.s, z16.s
    fmax z28.s, p1/M, z28.s, z16.s
    fmax z29.s, p1/M, z29.s, z16.s
    fmax z30.s, p1/M, z30.s, z16.s
KAI_ASM_LABEL(label_97)  // Height 7: No activation
    st1w { z24.s }, p0, [x14]
    addvl x14, x14, #1
    st1w { z25.s }, p0, [x9]
    st1w { z26.s }, p0, [x8]
    st1w { z27.s }, p0, [x7]
    st1w { z28.s }, p0, [x6]
    st1w { z29.s }, p0, [x5]
    st1w { z30.s }, p0, [x4]
    decw x13
    cmp x13, XZR
    bgt label_86
    b label_113
KAI_ASM_LABEL(label_99)  // Height 8
    ldr x1, [x0, #0x58]
    ldr x14, [x0, #0x50]
    ldr x13, [x0, #0x8]
    ldr x12, [x0, #0x30]
    ldr x11, [x0, #0x40]
    madd x14, x19, x1, x14
KAI_ASM_LABEL(label_100)  // Height 8: Column loop
    mov x1, #0
    whilelt p0.s, x1, x13
    cbz x11, label_101
    add x1, x0, #0x94
    ld1w { z24.s }, p0/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    mov z25.d, z24.d
    mov z26.d, z24.d
    mov z27.d, z24.d
    mov z28.d, z24.d
    mov z29.d, z24.d
    mov z30.d, z24.d
    mov z31.d, z24.d
    b label_104
KAI_ASM_LABEL(label_101)  // Height 8: no bias
    tbz x16, #0, label_103
    ldr x4, [x0, #0x58]
    ld1w { z24.s }, p0/Z, [x14]
    add x1, x14, x4
    ld1w { z25.s }, p0/Z, [x1]
    add x1, x1, x4
    ld1w { z26.s }, p0/Z, [x1]
    add x1, x1, x4
    ld1w { z27.s }, p0/Z, [x1]
    add x3, x1, x4
    add x1, x3, x4
    add x2, x1, x4
    ld1w { z28.s }, p0/Z, [x3]
    ld1w { z29.s }, p0/Z, [x1]
    add x1, x2, x4
    ld1w { z30.s }, p0/Z, [x2]
    ld1w { z31.s }, p0/Z, [x1]
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    fmul z28.s, z28.s, z16.s
    fmul z29.s, z29.s, z16.s
    fmul z30.s, z30.s, z16.s
    fmul z31.s, z31.s, z16.s
    b label_104
KAI_ASM_LABEL(label_103)  // Height 8: no accumulate
    mov z24.b, #0
    mov z25.b, #0
    mov z26.b, #0
    mov z27.b, #0
    mov z28.b, #0
    mov z29.b, #0
    mov z30.b, #0
    mov z31.b, #0
KAI_ASM_LABEL(label_104)  // Height 8: setup done
    ldr x3, [x0, #0x28]
    tbnz x16, #3, label_105
    ldr x10, [x0, #0x20]
    ldr x9, [x0, #0x10]
    madd x10, x19, x3, x10
    add x8, x10, x3
    add x7, x8, x3
    add x6, x7, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    add x1, x2, x3
    b label_107
KAI_ASM_LABEL(label_105)  // Height 8: setup indirect input
    mov x15, #0
KAI_ASM_LABEL(label_106)  // Height 8: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x15, LSL #0x3]
    ldr x9, [x2, x15, LSL #0x3]
    add x1, x1, x19, LSL #3
    ldr x10, [x1, #0]
    ldr x8, [x1, #0x8]
    ldr x7, [x1, #0x10]
    ldr x6, [x1, #0x18]
    ldr x5, [x1, #0x20]
    ldr x4, [x1, #0x28]
    ldr x2, [x1, #0x30]
    ldr x1, [x1, #0x38]
    cbnz x15, label_107
    add x10, x10, x3, LSL #2
    add x8, x8, x3, LSL #2
    add x7, x7, x3, LSL #2
    add x6, x6, x3, LSL #2
    add x5, x5, x3, LSL #2
    add x4, x4, x3, LSL #2
    add x2, x2, x3, LSL #2
    add x1, x1, x3, LSL #2
KAI_ASM_LABEL(label_107)  // Height 8: input setup done
    cmp x9, #0x1
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    KAI_ASM_INST(0x8540c4a4)  // ld1rw { z4.s }, p1/Z, [x5]
    KAI_ASM_INST(0x8540c485)  // ld1rw { z5.s }, p1/Z, [x4]
    KAI_ASM_INST(0x8540c446)  // ld1rw { z6.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c427)  // ld1rw { z7.s }, p1/Z, [x1]
    ble label_109
KAI_ASM_LABEL(label_108)  // Height 8: Multiply loop: Main loop
    ld1w { z8.s }, p1/Z, [x12]
    sub x9, x9, #0x1
    add x10, x10, #0x4
    cmp x9, #0x1
    add x8, x8, #0x4
    add x7, x7, #0x4
    add x6, x6, #0x4
    add x5, x5, #0x4
    add x4, x4, #0x4
    fmla z24.s, p1/M, z8.s, z0.s
    KAI_ASM_INST(0x8540c540)  // ld1rw { z0.s }, p1/Z, [x10]
    add x2, x2, #0x4
    add x1, x1, #0x4
    fmla z25.s, p1/M, z8.s, z1.s
    fmla z26.s, p1/M, z8.s, z2.s
    addvl x12, x12, #1
    KAI_ASM_INST(0x8540c501)  // ld1rw { z1.s }, p1/Z, [x8]
    fmla z27.s, p1/M, z8.s, z3.s
    KAI_ASM_INST(0x8540c4e2)  // ld1rw { z2.s }, p1/Z, [x7]
    fmla z28.s, p1/M, z8.s, z4.s
    KAI_ASM_INST(0x8540c4c3)  // ld1rw { z3.s }, p1/Z, [x6]
    fmla z29.s, p1/M, z8.s, z5.s
    KAI_ASM_INST(0x8540c4a4)  // ld1rw { z4.s }, p1/Z, [x5]
    fmla z30.s, p1/M, z8.s, z6.s
    KAI_ASM_INST(0x8540c485)  // ld1rw { z5.s }, p1/Z, [x4]
    fmla z31.s, p1/M, z8.s, z7.s
    KAI_ASM_INST(0x8540c446)  // ld1rw { z6.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c427)  // ld1rw { z7.s }, p1/Z, [x1]
    bgt label_108
KAI_ASM_LABEL(label_109)  // Height 8: Multiply loop: Main loop skip
    ld1w { z9.s }, p1/Z, [x12]
    addvl x12, x12, #1
    fmla z24.s, p1/M, z9.s, z0.s
    fmla z25.s, p1/M, z9.s, z1.s
    fmla z26.s, p1/M, z9.s, z2.s
    fmla z27.s, p1/M, z9.s, z3.s
    fmla z28.s, p1/M, z9.s, z4.s
    fmla z29.s, p1/M, z9.s, z5.s
    fmla z30.s, p1/M, z9.s, z6.s
    fmla z31.s, p1/M, z9.s, z7.s
    tbz x16, #3, label_110
    ldr x1, [x0, #0x10]
    add x15, x15, #0x1
    cmp x15, x1
    bne label_106
KAI_ASM_LABEL(label_110)  // Height 8: no string loop
    ldr x1, [x0, #0x58]
    add x9, x14, x1
    add x8, x9, x1
    add x7, x8, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    tbz x16, #1, label_111
    add x2, x0, #0x90
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z24.s, z24.s, z18.s
    fmul z25.s, z25.s, z18.s
    fmul z26.s, z26.s, z18.s
    fmul z27.s, z27.s, z18.s
    fmul z28.s, z28.s, z18.s
    fmul z29.s, z29.s, z18.s
    fmul z30.s, z30.s, z18.s
    fmul z31.s, z31.s, z18.s
    fmin z24.s, p1/M, z24.s, z17.s
    fmin z25.s, p1/M, z25.s, z17.s
    fmin z26.s, p1/M, z26.s, z17.s
    fmin z27.s, p1/M, z27.s, z17.s
    fmin z28.s, p1/M, z28.s, z17.s
    fmin z29.s, p1/M, z29.s, z17.s
    fmin z30.s, p1/M, z30.s, z17.s
    fmin z31.s, p1/M, z31.s, z17.s
    fmax z24.s, p1/M, z24.s, z16.s
    fmax z25.s, p1/M, z25.s, z16.s
    fmax z26.s, p1/M, z26.s, z16.s
    fmax z27.s, p1/M, z27.s, z16.s
    fmax z28.s, p1/M, z28.s, z16.s
    fmax z29.s, p1/M, z29.s, z16.s
    fmax z30.s, p1/M, z30.s, z16.s
    fmax z31.s, p1/M, z31.s, z16.s
KAI_ASM_LABEL(label_111)  // Height 8: No activation
    st1w { z24.s }, p0, [x14]
    addvl x14, x14, #1
    st1w { z25.s }, p0, [x9]
    st1w { z26.s }, p0, [x8]
    st1w { z27.s }, p0, [x7]
    st1w { z28.s }, p0, [x6]
    st1w { z29.s }, p0, [x5]
    st1w { z30.s }, p0, [x4]
    st1w { z31.s }, p0, [x3]
    decw x13
    cmp x13, XZR
    bgt label_100
    add x19, x19, #0x8
    cmp x19, x17
    blt label_1
KAI_ASM_LABEL(label_113)  // Exit
    ldp d8, d9, [sp, 8]
    ldr x19, [sp], 32
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_hybrid_fp32_mla_8x1VL_a64fx)

    KAI_ASM_END
