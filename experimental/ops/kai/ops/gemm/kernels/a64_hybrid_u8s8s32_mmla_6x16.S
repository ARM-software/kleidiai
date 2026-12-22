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

    KAI_ASM_CODE(a64_hybrid_u8s8s32_mmla_6x16)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_hybrid_u8s8s32_mmla_6x16)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_hybrid_u8s8s32_mmla_6x16)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_hybrid_u8s8s32_mmla_6x16)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    sub SP, SP, #0x40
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
    bge label_236
    cmp x1, #0x4
    bgt label_189
    beq label_142
    cmp x1, #0x2
    bgt label_95
    beq label_48
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_2)  // Height 1: Column loop
    cbz x9, label_10
    cmp x11, #0x10
    bge label_8
    cbnz x16, label_7
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_4
KAI_ASM_LABEL(label_3)  // Height 1: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_3
KAI_ASM_LABEL(label_4)  // Height 1: Partial bias load: vector loop skip
    cbz x2, label_6
KAI_ASM_LABEL(label_5)  // Height 1: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_5
KAI_ASM_LABEL(label_6)  // Height 1: Partial bias load: element loop skip
KAI_ASM_LABEL(label_7)  // Height 1: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_9
KAI_ASM_LABEL(label_8)  // Height 1: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_9)  // Height 1: bias load done
    zip2 v12.2d, v8.2d, v8.2d
    zip1 v8.2d, v8.2d, v8.2d
    zip2 v13.2d, v9.2d, v9.2d
    zip1 v9.2d, v9.2d, v9.2d
    zip2 v14.2d, v10.2d, v10.2d
    zip1 v10.2d, v10.2d, v10.2d
    zip2 v15.2d, v11.2d, v11.2d
    zip1 v11.2d, v11.2d, v11.2d
    b label_23
KAI_ASM_LABEL(label_10)  // Height 1: no bias
    tbz x14, #0, label_22
    cmp x11, #0x10
    bge label_19
    tbz x11, #3, label_14
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v10.4s }, [x12], #0x10
    tbz x11, #2, label_12
    ld1 { v11.4s }, [x12], #0x10
    tbz x11, #1, label_11
    ldr d16, [x12], #0x8
    mov x1, #0x38
    tbz x11, #0, label_18
    ld1 { v16.s }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_11)  // Height 1: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_18
    ldr s16, [x12, #0]
    b label_18
KAI_ASM_LABEL(label_12)  // Height 1: Partial accumulate: partial_1_8
    tbz x11, #1, label_13
    ldr d11, [x12], #0x8
    mov x1, #0x28
    tbz x11, #0, label_18
    ld1 { v11.s }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_13)  // Height 1: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_18
    ldr s11, [x12, #0]
    b label_18
KAI_ASM_LABEL(label_14)  // Height 1: Partial accumulate: partial_2_0
    tbz x11, #2, label_16
    ld1 { v9.4s }, [x12], #0x10
    tbz x11, #1, label_15
    ldr d10, [x12], #0x8
    mov x1, #0x18
    tbz x11, #0, label_18
    ld1 { v10.s }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_15)  // Height 1: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_18
    ldr s10, [x12, #0]
    b label_18
KAI_ASM_LABEL(label_16)  // Height 1: Partial accumulate: partial_1_0
    tbz x11, #1, label_17
    ldr d9, [x12], #0x8
    mov x1, #0x8
    tbz x11, #0, label_18
    ld1 { v9.s }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_17)  // Height 1: Partial accumulate: partial_0_0
    ldr s9, [x12, #0]
    mov x1, #0
KAI_ASM_LABEL(label_18)  // Height 1: Partial accumulate: Done
    sub x12, x12, x1
    b label_20
KAI_ASM_LABEL(label_19)  // Height 1: full accumulate
    ldr q9, [x12, #0]
    ldr q10, [x12, #0x10]
    ldr q11, [x12, #0x20]
    ldr q16, [x12, #0x30]
KAI_ASM_LABEL(label_20)  // Height 1: Apply scale
    zip1 v8.2d, v9.2d, v12.2d
    zip2 v12.2d, v9.2d, v12.2d
    zip1 v9.2d, v10.2d, v13.2d
    zip2 v13.2d, v10.2d, v13.2d
    zip1 v10.2d, v11.2d, v14.2d
    zip2 v14.2d, v11.2d, v14.2d
    zip1 v11.2d, v16.2d, v15.2d
    zip2 v15.2d, v16.2d, v15.2d
    b label_23
KAI_ASM_LABEL(label_22)  // Height 1: no accumulate
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
KAI_ASM_LABEL(label_23)  // Height 1: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_24
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    b label_26
KAI_ASM_LABEL(label_24)  // Height 1: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_25)  // Height 1: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    cbnz x13, label_26
    add x8, x8, x3
KAI_ASM_LABEL(label_26)  // Height 1: input setup done
    cmp x7, #0x10
    blt label_29
    ldr q1, [x8, #0]
    ldr q7, [x10, #0]
    cmp x7, #0x20
    ldr q6, [x10, #0x10]
    blt label_28
KAI_ASM_LABEL(label_27)  // Height 1: Multiply loop: Main loop head
    sub x7, x7, #0x10
    add x8, x8, #0x10
    cmp x7, #0x20
    prfm pldl1keep, [x8, #0x80]
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x90]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    ldr q7, [x10, #0]
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    ldr q1, [x8, #0]
    ldr q6, [x10, #0x10]
    bge label_27
KAI_ASM_LABEL(label_28)  // Height 1: Multiply loop: Single iteration only
    add x8, x8, #0x10
    sub x7, x7, #0x10
    prfm pldl1keep, [x8, #0x80]
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x90]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
KAI_ASM_LABEL(label_29)  // Height 1: Multiply loop: Main loop skip
    cbz x7, label_36
    cmp x7, #0x8
    blt label_31
KAI_ASM_LABEL(label_30)  // Height 1: Multiply loop: Odd block loop
    ldr d1, [x8], #0x8
    ldr q6, [x10, #0]
    sub x7, x7, #0x8
    ldr q7, [x10, #0x10]
    cmp x7, #0x8
    trn1 v0.2d, v1.2d, v2.2d
    KAI_ASM_INST(0x4e86ac08)  // usmmla v8.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4e87ac0c)  // usmmla v12.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4e86ac09)  // usmmla v9.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4e87ac0d)  // usmmla v13.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4e86ac0a)  // usmmla v10.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4e87ac0e)  // usmmla v14.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e86ac0b)  // usmmla v11.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e87ac0f)  // usmmla v15.4s, v0.16b, v7.16b
    bge label_30
KAI_ASM_LABEL(label_31)  // Height 1: Multiply loop: Skip odd blocks
    cbz x7, label_36
    tbz x7, #2, label_33
    ldr s1, [x8], #0x4
    tbz x7, #1, label_32
    ld1 { v1.h }[2], [x8], #0x2
    tbz x7, #0, label_35
    ld1 { v1.b }[6], [x8]
    b label_35
KAI_ASM_LABEL(label_32)  // Height 1: Multiply loop: Ragged operand read: partial_0_4
    tbz x7, #0, label_35
    ld1 { v1.b }[4], [x8]
    b label_35
KAI_ASM_LABEL(label_33)  // Height 1: Multiply loop: Ragged operand read: partial_1_0
    tbz x7, #1, label_34
    ldr h1, [x8], #0x2
    tbz x7, #0, label_35
    ld1 { v1.b }[2], [x8]
    b label_35
KAI_ASM_LABEL(label_34)  // Height 1: Multiply loop: Ragged operand read: partial_0_0
    ldr b1, [x8, #0]
KAI_ASM_LABEL(label_35)  // Height 1: Multiply loop: Ragged operand read: Done
    ldr q7, [x10, #0]
    ldr q6, [x10, #0x10]
    trn1 v0.2d, v1.2d, v2.2d
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
KAI_ASM_LABEL(label_36)  // Height 1: Multiply loop: No odd multiplies
    tbz x14, #3, label_37
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_25
KAI_ASM_LABEL(label_37)  // Height 1: no string loop
    cmp x11, #0x10
    uzp1 v8.2d, v8.2d, v12.2d
    uzp1 v9.2d, v9.2d, v13.2d
    prfm pstl1keep, [x12, #0]
    uzp1 v10.2d, v10.2d, v14.2d
    uzp1 v11.2d, v11.2d, v15.2d
    bge label_46
    tbz x11, #3, label_41
    st1 { v8.4s }, [x12], #0x10
    st1 { v9.4s }, [x12], #0x10
    tbz x11, #2, label_39
    st1 { v10.4s }, [x12], #0x10
    tbz x11, #1, label_38
    str d11, [x12], #0x8
    tbz x11, #0, label_45
    st1 { v11.s }[2], [x12]
    b label_45
KAI_ASM_LABEL(label_38)  // Height 1: Partial direct writeback: partial_0_12
    tbz x11, #0, label_45
    str s11, [x12, #0]
    b label_45
KAI_ASM_LABEL(label_39)  // Height 1: Partial direct writeback: partial_1_8
    tbz x11, #1, label_40
    str d10, [x12], #0x8
    tbz x11, #0, label_45
    st1 { v10.s }[2], [x12]
    b label_45
KAI_ASM_LABEL(label_40)  // Height 1: Partial direct writeback: partial_0_8
    tbz x11, #0, label_45
    str s10, [x12, #0]
    b label_45
KAI_ASM_LABEL(label_41)  // Height 1: Partial direct writeback: partial_2_0
    tbz x11, #2, label_43
    st1 { v8.4s }, [x12], #0x10
    tbz x11, #1, label_42
    str d9, [x12], #0x8
    tbz x11, #0, label_45
    st1 { v9.s }[2], [x12]
    b label_45
KAI_ASM_LABEL(label_42)  // Height 1: Partial direct writeback: partial_0_4
    tbz x11, #0, label_45
    str s9, [x12, #0]
    b label_45
KAI_ASM_LABEL(label_43)  // Height 1: Partial direct writeback: partial_1_0
    tbz x11, #1, label_44
    str d8, [x12], #0x8
    tbz x11, #0, label_45
    st1 { v8.s }[2], [x12]
    b label_45
KAI_ASM_LABEL(label_44)  // Height 1: Partial direct writeback: partial_0_0
    str s8, [x12, #0]
KAI_ASM_LABEL(label_45)  // Height 1: Partial direct writeback: Done
    b label_47
KAI_ASM_LABEL(label_46)  // Height 1: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    str q10, [x12, #0x20]
    str q11, [x12, #0x30]
    add x12, x12, #0x40
KAI_ASM_LABEL(label_47)  // Height 1: Writeback done
    subs x11, x11, #0x10
    bgt label_2
    b label_283
KAI_ASM_LABEL(label_48)  // Height 2
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_49)  // Height 2: Column loop
    cbz x9, label_57
    cmp x11, #0x10
    bge label_55
    cbnz x16, label_54
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_51
KAI_ASM_LABEL(label_50)  // Height 2: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_50
KAI_ASM_LABEL(label_51)  // Height 2: Partial bias load: vector loop skip
    cbz x2, label_53
KAI_ASM_LABEL(label_52)  // Height 2: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_52
KAI_ASM_LABEL(label_53)  // Height 2: Partial bias load: element loop skip
KAI_ASM_LABEL(label_54)  // Height 2: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_56
KAI_ASM_LABEL(label_55)  // Height 2: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_56)  // Height 2: bias load done
    zip2 v12.2d, v8.2d, v8.2d
    zip1 v8.2d, v8.2d, v8.2d
    zip2 v13.2d, v9.2d, v9.2d
    zip1 v9.2d, v9.2d, v9.2d
    zip2 v14.2d, v10.2d, v10.2d
    zip1 v10.2d, v10.2d, v10.2d
    zip2 v15.2d, v11.2d, v11.2d
    zip1 v11.2d, v11.2d, v11.2d
    b label_70
KAI_ASM_LABEL(label_57)  // Height 2: no bias
    tbz x14, #0, label_69
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x6, x12, x1
    bge label_66
    tbz x11, #3, label_61
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v13.4s }, [x6], #0x10
    tbz x11, #2, label_59
    ld1 { v11.4s }, [x12], #0x10
    ld1 { v14.4s }, [x6], #0x10
    tbz x11, #1, label_58
    ldr d16, [x12], #0x8
    ldr d15, [x6], #0x8
    mov x1, #0x38
    tbz x11, #0, label_65
    ld1 { v16.s }[2], [x12]
    ld1 { v15.s }[2], [x6]
    b label_65
KAI_ASM_LABEL(label_58)  // Height 2: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_65
    ldr s16, [x12, #0]
    ldr s15, [x6, #0]
    b label_65
KAI_ASM_LABEL(label_59)  // Height 2: Partial accumulate: partial_1_8
    tbz x11, #1, label_60
    ldr d11, [x12], #0x8
    ldr d14, [x6], #0x8
    mov x1, #0x28
    tbz x11, #0, label_65
    ld1 { v11.s }[2], [x12]
    ld1 { v14.s }[2], [x6]
    b label_65
KAI_ASM_LABEL(label_60)  // Height 2: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_65
    ldr s11, [x12, #0]
    ldr s14, [x6, #0]
    b label_65
KAI_ASM_LABEL(label_61)  // Height 2: Partial accumulate: partial_2_0
    tbz x11, #2, label_63
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    tbz x11, #1, label_62
    ldr d10, [x12], #0x8
    ldr d13, [x6], #0x8
    mov x1, #0x18
    tbz x11, #0, label_65
    ld1 { v10.s }[2], [x12]
    ld1 { v13.s }[2], [x6]
    b label_65
KAI_ASM_LABEL(label_62)  // Height 2: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_65
    ldr s10, [x12, #0]
    ldr s13, [x6, #0]
    b label_65
KAI_ASM_LABEL(label_63)  // Height 2: Partial accumulate: partial_1_0
    tbz x11, #1, label_64
    ldr d9, [x12], #0x8
    ldr d12, [x6], #0x8
    mov x1, #0x8
    tbz x11, #0, label_65
    ld1 { v9.s }[2], [x12]
    ld1 { v12.s }[2], [x6]
    b label_65
KAI_ASM_LABEL(label_64)  // Height 2: Partial accumulate: partial_0_0
    ldr s9, [x12, #0]
    ldr s12, [x6, #0]
    mov x1, #0
KAI_ASM_LABEL(label_65)  // Height 2: Partial accumulate: Done
    sub x12, x12, x1
    b label_67
KAI_ASM_LABEL(label_66)  // Height 2: full accumulate
    ldr q9, [x12, #0]
    ldr q10, [x12, #0x10]
    ldr q11, [x12, #0x20]
    ldr q16, [x12, #0x30]
    ldr q12, [x6, #0]
    ldr q13, [x6, #0x10]
    ldr q14, [x6, #0x20]
    ldr q15, [x6, #0x30]
KAI_ASM_LABEL(label_67)  // Height 2: Apply scale
    zip1 v8.2d, v9.2d, v12.2d
    zip2 v12.2d, v9.2d, v12.2d
    zip1 v9.2d, v10.2d, v13.2d
    zip2 v13.2d, v10.2d, v13.2d
    zip1 v10.2d, v11.2d, v14.2d
    zip2 v14.2d, v11.2d, v14.2d
    zip1 v11.2d, v16.2d, v15.2d
    zip2 v15.2d, v16.2d, v15.2d
    b label_70
KAI_ASM_LABEL(label_69)  // Height 2: no accumulate
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
KAI_ASM_LABEL(label_70)  // Height 2: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_71
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    b label_73
KAI_ASM_LABEL(label_71)  // Height 2: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_72)  // Height 2: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    cbnz x13, label_73
    add x8, x8, x3
    add x6, x6, x3
KAI_ASM_LABEL(label_73)  // Height 2: input setup done
    cmp x7, #0x10
    blt label_76
    ldr q1, [x8, #0]
    ldr q2, [x6, #0]
    cmp x7, #0x20
    ldr q7, [x10, #0]
    ldr q6, [x10, #0x10]
    blt label_75
KAI_ASM_LABEL(label_74)  // Height 2: Multiply loop: Main loop head
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    sub x7, x7, #0x10
    add x8, x8, #0x10
    add x6, x6, #0x10
    cmp x7, #0x20
    prfm pldl1keep, [x8, #0x80]
    ldr q2, [x6, #0]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x90]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    ldr q7, [x10, #0]
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    ldr q1, [x8, #0]
    ldr q6, [x10, #0x10]
    bge label_74
KAI_ASM_LABEL(label_75)  // Height 2: Multiply loop: Single iteration only
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    add x8, x8, #0x10
    add x6, x6, #0x10
    sub x7, x7, #0x10
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x90]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
KAI_ASM_LABEL(label_76)  // Height 2: Multiply loop: Main loop skip
    cbz x7, label_83
    cmp x7, #0x8
    blt label_78
KAI_ASM_LABEL(label_77)  // Height 2: Multiply loop: Odd block loop
    ldr d1, [x8], #0x8
    ldr d2, [x6], #0x8
    sub x7, x7, #0x8
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    cmp x7, #0x8
    trn1 v0.2d, v1.2d, v2.2d
    KAI_ASM_INST(0x4e86ac08)  // usmmla v8.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4e87ac0c)  // usmmla v12.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4e86ac09)  // usmmla v9.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4e87ac0d)  // usmmla v13.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4e86ac0a)  // usmmla v10.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4e87ac0e)  // usmmla v14.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e86ac0b)  // usmmla v11.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e87ac0f)  // usmmla v15.4s, v0.16b, v7.16b
    bge label_77
KAI_ASM_LABEL(label_78)  // Height 2: Multiply loop: Skip odd blocks
    cbz x7, label_83
    tbz x7, #2, label_80
    ldr s1, [x8], #0x4
    ldr s2, [x6], #0x4
    tbz x7, #1, label_79
    ld1 { v1.h }[2], [x8], #0x2
    ld1 { v2.h }[2], [x6], #0x2
    tbz x7, #0, label_82
    ld1 { v1.b }[6], [x8]
    ld1 { v2.b }[6], [x6]
    b label_82
KAI_ASM_LABEL(label_79)  // Height 2: Multiply loop: Ragged operand read: partial_0_4
    tbz x7, #0, label_82
    ld1 { v1.b }[4], [x8]
    ld1 { v2.b }[4], [x6]
    b label_82
KAI_ASM_LABEL(label_80)  // Height 2: Multiply loop: Ragged operand read: partial_1_0
    tbz x7, #1, label_81
    ldr h1, [x8], #0x2
    ldr h2, [x6], #0x2
    tbz x7, #0, label_82
    ld1 { v1.b }[2], [x8]
    ld1 { v2.b }[2], [x6]
    b label_82
KAI_ASM_LABEL(label_81)  // Height 2: Multiply loop: Ragged operand read: partial_0_0
    ldr b1, [x8, #0]
    ldr b2, [x6, #0]
KAI_ASM_LABEL(label_82)  // Height 2: Multiply loop: Ragged operand read: Done
    ldr q7, [x10, #0]
    ldr q6, [x10, #0x10]
    trn1 v0.2d, v1.2d, v2.2d
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
KAI_ASM_LABEL(label_83)  // Height 2: Multiply loop: No odd multiplies
    tbz x14, #3, label_84
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_72
KAI_ASM_LABEL(label_84)  // Height 2: no string loop
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    uzp1 v7.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    prfm pstl1keep, [x12, #0]
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    add x6, x12, x1
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    prfm pstl1keep, [x6, #0]
    bge label_93
    tbz x11, #3, label_88
    st1 { v7.4s }, [x12], #0x10
    st1 { v12.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    st1 { v9.4s }, [x6], #0x10
    tbz x11, #2, label_86
    st1 { v13.4s }, [x12], #0x10
    st1 { v10.4s }, [x6], #0x10
    tbz x11, #1, label_85
    str d14, [x12], #0x8
    str d11, [x6], #0x8
    tbz x11, #0, label_92
    st1 { v14.s }[2], [x12]
    st1 { v11.s }[2], [x6]
    b label_92
KAI_ASM_LABEL(label_85)  // Height 2: Partial direct writeback: partial_0_12
    tbz x11, #0, label_92
    str s14, [x12, #0]
    str s11, [x6, #0]
    b label_92
KAI_ASM_LABEL(label_86)  // Height 2: Partial direct writeback: partial_1_8
    tbz x11, #1, label_87
    str d13, [x12], #0x8
    str d10, [x6], #0x8
    tbz x11, #0, label_92
    st1 { v13.s }[2], [x12]
    st1 { v10.s }[2], [x6]
    b label_92
KAI_ASM_LABEL(label_87)  // Height 2: Partial direct writeback: partial_0_8
    tbz x11, #0, label_92
    str s13, [x12, #0]
    str s10, [x6, #0]
    b label_92
KAI_ASM_LABEL(label_88)  // Height 2: Partial direct writeback: partial_2_0
    tbz x11, #2, label_90
    st1 { v7.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    tbz x11, #1, label_89
    str d12, [x12], #0x8
    str d9, [x6], #0x8
    tbz x11, #0, label_92
    st1 { v12.s }[2], [x12]
    st1 { v9.s }[2], [x6]
    b label_92
KAI_ASM_LABEL(label_89)  // Height 2: Partial direct writeback: partial_0_4
    tbz x11, #0, label_92
    str s12, [x12, #0]
    str s9, [x6, #0]
    b label_92
KAI_ASM_LABEL(label_90)  // Height 2: Partial direct writeback: partial_1_0
    tbz x11, #1, label_91
    str d7, [x12], #0x8
    str d8, [x6], #0x8
    tbz x11, #0, label_92
    st1 { v7.s }[2], [x12]
    st1 { v8.s }[2], [x6]
    b label_92
KAI_ASM_LABEL(label_91)  // Height 2: Partial direct writeback: partial_0_0
    str s7, [x12, #0]
    str s8, [x6, #0]
KAI_ASM_LABEL(label_92)  // Height 2: Partial direct writeback: Done
    b label_94
KAI_ASM_LABEL(label_93)  // Height 2: Full writeback
    str q7, [x12, #0]
    str q12, [x12, #0x10]
    str q13, [x12, #0x20]
    str q14, [x12, #0x30]
    add x12, x12, #0x40
    str q8, [x6, #0]
    str q9, [x6, #0x10]
    str q10, [x6, #0x20]
    str q11, [x6, #0x30]
KAI_ASM_LABEL(label_94)  // Height 2: Writeback done
    subs x11, x11, #0x10
    bgt label_49
    b label_283
KAI_ASM_LABEL(label_95)  // Height 3
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_96)  // Height 3: Column loop
    cbz x9, label_104
    cmp x11, #0x10
    bge label_102
    cbnz x16, label_101
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_98
KAI_ASM_LABEL(label_97)  // Height 3: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_97
KAI_ASM_LABEL(label_98)  // Height 3: Partial bias load: vector loop skip
    cbz x2, label_100
KAI_ASM_LABEL(label_99)  // Height 3: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_99
KAI_ASM_LABEL(label_100)  // Height 3: Partial bias load: element loop skip
KAI_ASM_LABEL(label_101)  // Height 3: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_103
KAI_ASM_LABEL(label_102)  // Height 3: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_103)  // Height 3: bias load done
    zip2 v12.2d, v8.2d, v8.2d
    zip1 v8.2d, v8.2d, v8.2d
    zip2 v13.2d, v9.2d, v9.2d
    zip1 v9.2d, v9.2d, v9.2d
    zip2 v14.2d, v10.2d, v10.2d
    zip1 v10.2d, v10.2d, v10.2d
    zip2 v15.2d, v11.2d, v11.2d
    zip1 v11.2d, v11.2d, v11.2d
    mov v16.16b, v8.16b
    mov v20.16b, v12.16b
    mov v17.16b, v9.16b
    mov v21.16b, v13.16b
    mov v18.16b, v10.16b
    mov v22.16b, v14.16b
    mov v19.16b, v11.16b
    mov v23.16b, v15.16b
    b label_117
KAI_ASM_LABEL(label_104)  // Height 3: no bias
    tbz x14, #0, label_116
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x6, x12, x1
    add x5, x6, x1
    bge label_113
    tbz x11, #3, label_108
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    ld1 { v17.4s }, [x5], #0x10
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v13.4s }, [x6], #0x10
    ld1 { v18.4s }, [x5], #0x10
    tbz x11, #2, label_106
    ld1 { v11.4s }, [x12], #0x10
    ld1 { v14.4s }, [x6], #0x10
    ld1 { v19.4s }, [x5], #0x10
    tbz x11, #1, label_105
    ldr d16, [x12], #0x8
    ldr d15, [x6], #0x8
    mov x1, #0x38
    ldr d24, [x5], #0x8
    tbz x11, #0, label_112
    ld1 { v16.s }[2], [x12]
    ld1 { v15.s }[2], [x6]
    ld1 { v24.s }[2], [x5]
    b label_112
KAI_ASM_LABEL(label_105)  // Height 3: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_112
    ldr s16, [x12, #0]
    ldr s15, [x6, #0]
    ldr s24, [x5, #0]
    b label_112
KAI_ASM_LABEL(label_106)  // Height 3: Partial accumulate: partial_1_8
    tbz x11, #1, label_107
    ldr d11, [x12], #0x8
    ldr d14, [x6], #0x8
    mov x1, #0x28
    ldr d19, [x5], #0x8
    tbz x11, #0, label_112
    ld1 { v11.s }[2], [x12]
    ld1 { v14.s }[2], [x6]
    ld1 { v19.s }[2], [x5]
    b label_112
KAI_ASM_LABEL(label_107)  // Height 3: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_112
    ldr s11, [x12, #0]
    ldr s14, [x6, #0]
    ldr s19, [x5, #0]
    b label_112
KAI_ASM_LABEL(label_108)  // Height 3: Partial accumulate: partial_2_0
    tbz x11, #2, label_110
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    ld1 { v17.4s }, [x5], #0x10
    tbz x11, #1, label_109
    ldr d10, [x12], #0x8
    ldr d13, [x6], #0x8
    mov x1, #0x18
    ldr d18, [x5], #0x8
    tbz x11, #0, label_112
    ld1 { v10.s }[2], [x12]
    ld1 { v13.s }[2], [x6]
    ld1 { v18.s }[2], [x5]
    b label_112
KAI_ASM_LABEL(label_109)  // Height 3: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_112
    ldr s10, [x12, #0]
    ldr s13, [x6, #0]
    ldr s18, [x5, #0]
    b label_112
KAI_ASM_LABEL(label_110)  // Height 3: Partial accumulate: partial_1_0
    tbz x11, #1, label_111
    ldr d9, [x12], #0x8
    ldr d12, [x6], #0x8
    mov x1, #0x8
    ldr d17, [x5], #0x8
    tbz x11, #0, label_112
    ld1 { v9.s }[2], [x12]
    ld1 { v12.s }[2], [x6]
    ld1 { v17.s }[2], [x5]
    b label_112
KAI_ASM_LABEL(label_111)  // Height 3: Partial accumulate: partial_0_0
    ldr s9, [x12, #0]
    ldr s12, [x6, #0]
    mov x1, #0
    ldr s17, [x5, #0]
KAI_ASM_LABEL(label_112)  // Height 3: Partial accumulate: Done
    sub x12, x12, x1
    b label_114
KAI_ASM_LABEL(label_113)  // Height 3: full accumulate
    ldr q9, [x12, #0]
    ldr q10, [x12, #0x10]
    ldr q11, [x12, #0x20]
    ldr q16, [x12, #0x30]
    ldr q12, [x6, #0]
    ldr q13, [x6, #0x10]
    ldr q14, [x6, #0x20]
    ldr q15, [x6, #0x30]
    ldr q17, [x5, #0]
    ldr q18, [x5, #0x10]
    ldr q19, [x5, #0x20]
    ldr q24, [x5, #0x30]
KAI_ASM_LABEL(label_114)  // Height 3: Apply scale
    zip1 v8.2d, v9.2d, v12.2d
    zip2 v12.2d, v9.2d, v12.2d
    zip1 v9.2d, v10.2d, v13.2d
    zip2 v13.2d, v10.2d, v13.2d
    zip1 v10.2d, v11.2d, v14.2d
    zip2 v14.2d, v11.2d, v14.2d
    zip1 v11.2d, v16.2d, v15.2d
    zip2 v15.2d, v16.2d, v15.2d
    zip1 v16.2d, v17.2d, v20.2d
    zip2 v20.2d, v17.2d, v20.2d
    zip1 v17.2d, v18.2d, v21.2d
    zip2 v21.2d, v18.2d, v21.2d
    zip1 v18.2d, v19.2d, v22.2d
    zip2 v22.2d, v19.2d, v22.2d
    zip1 v19.2d, v24.2d, v23.2d
    zip2 v23.2d, v24.2d, v23.2d
    b label_117
KAI_ASM_LABEL(label_116)  // Height 3: no accumulate
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
KAI_ASM_LABEL(label_117)  // Height 3: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_118
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    b label_120
KAI_ASM_LABEL(label_118)  // Height 3: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_119)  // Height 3: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    cbnz x13, label_120
    add x8, x8, x3
    add x6, x6, x3
    add x5, x5, x3
KAI_ASM_LABEL(label_120)  // Height 3: input setup done
    cmp x7, #0x10
    blt label_123
    ldr q1, [x8, #0]
    ldr q2, [x6, #0]
    cmp x7, #0x20
    ldr q3, [x5, #0]
    ldr q7, [x10, #0]
    ldr q6, [x10, #0x10]
    blt label_122
KAI_ASM_LABEL(label_121)  // Height 3: Multiply loop: Main loop head
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    sub x7, x7, #0x10
    add x8, x8, #0x10
    add x6, x6, #0x10
    add x5, x5, #0x10
    cmp x7, #0x20
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    trn1 v2.2d, v3.2d, v4.2d
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    prfm pldl1keep, [x5, #0x80]
    trn2 v3.2d, v3.2d, v4.2d
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x90]
    ldr q2, [x6, #0]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac70)  // usmmla v16.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac74)  // usmmla v20.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac71)  // usmmla v17.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac75)  // usmmla v21.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac72)  // usmmla v18.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac76)  // usmmla v22.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac73)  // usmmla v19.4s, v3.16b, v7.16b
    ldr q7, [x10, #0]
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    ldr q1, [x8, #0]
    KAI_ASM_INST(0x4e86ac77)  // usmmla v23.4s, v3.16b, v6.16b
    ldr q3, [x5, #0]
    ldr q6, [x10, #0x10]
    bge label_121
KAI_ASM_LABEL(label_122)  // Height 3: Multiply loop: Single iteration only
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    add x8, x8, #0x10
    add x6, x6, #0x10
    add x5, x5, #0x10
    prfm pldl1keep, [x8, #0x80]
    sub x7, x7, #0x10
    prfm pldl1keep, [x6, #0x80]
    prfm pldl1keep, [x5, #0x80]
    trn1 v2.2d, v3.2d, v4.2d
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    trn2 v3.2d, v3.2d, v4.2d
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x90]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac70)  // usmmla v16.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac74)  // usmmla v20.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac71)  // usmmla v17.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac75)  // usmmla v21.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac72)  // usmmla v18.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac76)  // usmmla v22.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac73)  // usmmla v19.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac77)  // usmmla v23.4s, v3.16b, v6.16b
KAI_ASM_LABEL(label_123)  // Height 3: Multiply loop: Main loop skip
    cbz x7, label_130
    cmp x7, #0x8
    blt label_125
KAI_ASM_LABEL(label_124)  // Height 3: Multiply loop: Odd block loop
    ldr d1, [x8], #0x8
    ldr d2, [x6], #0x8
    sub x7, x7, #0x8
    ldr d3, [x5], #0x8
    ldr q6, [x10, #0]
    cmp x7, #0x8
    ldr q7, [x10, #0x10]
    trn1 v0.2d, v1.2d, v2.2d
    trn1 v2.2d, v3.2d, v4.2d
    KAI_ASM_INST(0x4e86ac08)  // usmmla v8.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac50)  // usmmla v16.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4e87ac0c)  // usmmla v12.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac54)  // usmmla v20.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4e86ac09)  // usmmla v9.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac51)  // usmmla v17.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4e87ac0d)  // usmmla v13.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac55)  // usmmla v21.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4e86ac0a)  // usmmla v10.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac52)  // usmmla v18.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4e87ac0e)  // usmmla v14.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac56)  // usmmla v22.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e86ac0b)  // usmmla v11.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac53)  // usmmla v19.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e87ac0f)  // usmmla v15.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac57)  // usmmla v23.4s, v2.16b, v7.16b
    bge label_124
KAI_ASM_LABEL(label_125)  // Height 3: Multiply loop: Skip odd blocks
    cbz x7, label_130
    tbz x7, #2, label_127
    ldr s1, [x8], #0x4
    ldr s2, [x6], #0x4
    ldr s3, [x5], #0x4
    tbz x7, #1, label_126
    ld1 { v1.h }[2], [x8], #0x2
    ld1 { v2.h }[2], [x6], #0x2
    ld1 { v3.h }[2], [x5], #0x2
    tbz x7, #0, label_129
    ld1 { v1.b }[6], [x8]
    ld1 { v2.b }[6], [x6]
    ld1 { v3.b }[6], [x5]
    b label_129
KAI_ASM_LABEL(label_126)  // Height 3: Multiply loop: Ragged operand read: partial_0_4
    tbz x7, #0, label_129
    ld1 { v1.b }[4], [x8]
    ld1 { v2.b }[4], [x6]
    ld1 { v3.b }[4], [x5]
    b label_129
KAI_ASM_LABEL(label_127)  // Height 3: Multiply loop: Ragged operand read: partial_1_0
    tbz x7, #1, label_128
    ldr h1, [x8], #0x2
    ldr h2, [x6], #0x2
    ldr h3, [x5], #0x2
    tbz x7, #0, label_129
    ld1 { v1.b }[2], [x8]
    ld1 { v2.b }[2], [x6]
    ld1 { v3.b }[2], [x5]
    b label_129
KAI_ASM_LABEL(label_128)  // Height 3: Multiply loop: Ragged operand read: partial_0_0
    ldr b1, [x8, #0]
    ldr b2, [x6, #0]
    ldr b3, [x5, #0]
KAI_ASM_LABEL(label_129)  // Height 3: Multiply loop: Ragged operand read: Done
    ldr q7, [x10, #0]
    ldr q6, [x10, #0x10]
    trn1 v0.2d, v1.2d, v2.2d
    trn1 v2.2d, v3.2d, v4.2d
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
KAI_ASM_LABEL(label_130)  // Height 3: Multiply loop: No odd multiplies
    tbz x14, #3, label_131
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_119
KAI_ASM_LABEL(label_131)  // Height 3: no string loop
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    uzp1 v7.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    prfm pstl1keep, [x12, #0]
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    add x6, x12, x1
    add x5, x6, x1
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    prfm pstl1keep, [x6, #0]
    prfm pstl1keep, [x5, #0]
    uzp1 v16.2d, v16.2d, v20.2d
    uzp1 v17.2d, v17.2d, v21.2d
    uzp1 v18.2d, v18.2d, v22.2d
    uzp1 v19.2d, v19.2d, v23.2d
    bge label_140
    tbz x11, #3, label_135
    st1 { v7.4s }, [x12], #0x10
    st1 { v12.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    st1 { v9.4s }, [x6], #0x10
    st1 { v16.4s }, [x5], #0x10
    st1 { v17.4s }, [x5], #0x10
    tbz x11, #2, label_133
    st1 { v13.4s }, [x12], #0x10
    st1 { v10.4s }, [x6], #0x10
    st1 { v18.4s }, [x5], #0x10
    tbz x11, #1, label_132
    str d14, [x12], #0x8
    str d11, [x6], #0x8
    str d19, [x5], #0x8
    tbz x11, #0, label_139
    st1 { v14.s }[2], [x12]
    st1 { v11.s }[2], [x6]
    st1 { v19.s }[2], [x5]
    b label_139
KAI_ASM_LABEL(label_132)  // Height 3: Partial direct writeback: partial_0_12
    tbz x11, #0, label_139
    str s14, [x12, #0]
    str s11, [x6, #0]
    str s19, [x5, #0]
    b label_139
KAI_ASM_LABEL(label_133)  // Height 3: Partial direct writeback: partial_1_8
    tbz x11, #1, label_134
    str d13, [x12], #0x8
    str d10, [x6], #0x8
    str d18, [x5], #0x8
    tbz x11, #0, label_139
    st1 { v13.s }[2], [x12]
    st1 { v10.s }[2], [x6]
    st1 { v18.s }[2], [x5]
    b label_139
KAI_ASM_LABEL(label_134)  // Height 3: Partial direct writeback: partial_0_8
    tbz x11, #0, label_139
    str s13, [x12, #0]
    str s10, [x6, #0]
    str s18, [x5, #0]
    b label_139
KAI_ASM_LABEL(label_135)  // Height 3: Partial direct writeback: partial_2_0
    tbz x11, #2, label_137
    st1 { v7.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    st1 { v16.4s }, [x5], #0x10
    tbz x11, #1, label_136
    str d12, [x12], #0x8
    str d9, [x6], #0x8
    str d17, [x5], #0x8
    tbz x11, #0, label_139
    st1 { v12.s }[2], [x12]
    st1 { v9.s }[2], [x6]
    st1 { v17.s }[2], [x5]
    b label_139
KAI_ASM_LABEL(label_136)  // Height 3: Partial direct writeback: partial_0_4
    tbz x11, #0, label_139
    str s12, [x12, #0]
    str s9, [x6, #0]
    str s17, [x5, #0]
    b label_139
KAI_ASM_LABEL(label_137)  // Height 3: Partial direct writeback: partial_1_0
    tbz x11, #1, label_138
    str d7, [x12], #0x8
    str d8, [x6], #0x8
    str d16, [x5], #0x8
    tbz x11, #0, label_139
    st1 { v7.s }[2], [x12]
    st1 { v8.s }[2], [x6]
    st1 { v16.s }[2], [x5]
    b label_139
KAI_ASM_LABEL(label_138)  // Height 3: Partial direct writeback: partial_0_0
    str s7, [x12, #0]
    str s8, [x6, #0]
    str s16, [x5, #0]
KAI_ASM_LABEL(label_139)  // Height 3: Partial direct writeback: Done
    b label_141
KAI_ASM_LABEL(label_140)  // Height 3: Full writeback
    str q7, [x12, #0]
    str q12, [x12, #0x10]
    str q13, [x12, #0x20]
    str q14, [x12, #0x30]
    add x12, x12, #0x40
    str q8, [x6, #0]
    str q9, [x6, #0x10]
    str q10, [x6, #0x20]
    str q11, [x6, #0x30]
    str q16, [x5, #0]
    str q17, [x5, #0x10]
    str q18, [x5, #0x20]
    str q19, [x5, #0x30]
KAI_ASM_LABEL(label_141)  // Height 3: Writeback done
    subs x11, x11, #0x10
    bgt label_96
    b label_283
KAI_ASM_LABEL(label_142)  // Height 4
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_143)  // Height 4: Column loop
    cbz x9, label_151
    cmp x11, #0x10
    bge label_149
    cbnz x16, label_148
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_145
KAI_ASM_LABEL(label_144)  // Height 4: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_144
KAI_ASM_LABEL(label_145)  // Height 4: Partial bias load: vector loop skip
    cbz x2, label_147
KAI_ASM_LABEL(label_146)  // Height 4: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_146
KAI_ASM_LABEL(label_147)  // Height 4: Partial bias load: element loop skip
KAI_ASM_LABEL(label_148)  // Height 4: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_150
KAI_ASM_LABEL(label_149)  // Height 4: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_150)  // Height 4: bias load done
    zip2 v12.2d, v8.2d, v8.2d
    zip1 v8.2d, v8.2d, v8.2d
    zip2 v13.2d, v9.2d, v9.2d
    zip1 v9.2d, v9.2d, v9.2d
    zip2 v14.2d, v10.2d, v10.2d
    zip1 v10.2d, v10.2d, v10.2d
    zip2 v15.2d, v11.2d, v11.2d
    zip1 v11.2d, v11.2d, v11.2d
    mov v16.16b, v8.16b
    mov v20.16b, v12.16b
    mov v17.16b, v9.16b
    mov v21.16b, v13.16b
    mov v18.16b, v10.16b
    mov v22.16b, v14.16b
    mov v19.16b, v11.16b
    mov v23.16b, v15.16b
    b label_164
KAI_ASM_LABEL(label_151)  // Height 4: no bias
    tbz x14, #0, label_163
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x6, x12, x1
    add x5, x6, x1
    add x4, x5, x1
    bge label_160
    tbz x11, #3, label_155
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    ld1 { v17.4s }, [x5], #0x10
    ld1 { v20.4s }, [x4], #0x10
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v13.4s }, [x6], #0x10
    ld1 { v18.4s }, [x5], #0x10
    ld1 { v21.4s }, [x4], #0x10
    tbz x11, #2, label_153
    ld1 { v11.4s }, [x12], #0x10
    ld1 { v14.4s }, [x6], #0x10
    ld1 { v19.4s }, [x5], #0x10
    ld1 { v22.4s }, [x4], #0x10
    tbz x11, #1, label_152
    ldr d16, [x12], #0x8
    ldr d15, [x6], #0x8
    mov x1, #0x38
    ldr d24, [x5], #0x8
    ldr d23, [x4], #0x8
    tbz x11, #0, label_159
    ld1 { v16.s }[2], [x12]
    ld1 { v15.s }[2], [x6]
    ld1 { v24.s }[2], [x5]
    ld1 { v23.s }[2], [x4]
    b label_159
KAI_ASM_LABEL(label_152)  // Height 4: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_159
    ldr s16, [x12, #0]
    ldr s15, [x6, #0]
    ldr s24, [x5, #0]
    ldr s23, [x4, #0]
    b label_159
KAI_ASM_LABEL(label_153)  // Height 4: Partial accumulate: partial_1_8
    tbz x11, #1, label_154
    ldr d11, [x12], #0x8
    ldr d14, [x6], #0x8
    mov x1, #0x28
    ldr d19, [x5], #0x8
    ldr d22, [x4], #0x8
    tbz x11, #0, label_159
    ld1 { v11.s }[2], [x12]
    ld1 { v14.s }[2], [x6]
    ld1 { v19.s }[2], [x5]
    ld1 { v22.s }[2], [x4]
    b label_159
KAI_ASM_LABEL(label_154)  // Height 4: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_159
    ldr s11, [x12, #0]
    ldr s14, [x6, #0]
    ldr s19, [x5, #0]
    ldr s22, [x4, #0]
    b label_159
KAI_ASM_LABEL(label_155)  // Height 4: Partial accumulate: partial_2_0
    tbz x11, #2, label_157
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    ld1 { v17.4s }, [x5], #0x10
    ld1 { v20.4s }, [x4], #0x10
    tbz x11, #1, label_156
    ldr d10, [x12], #0x8
    ldr d13, [x6], #0x8
    mov x1, #0x18
    ldr d18, [x5], #0x8
    ldr d21, [x4], #0x8
    tbz x11, #0, label_159
    ld1 { v10.s }[2], [x12]
    ld1 { v13.s }[2], [x6]
    ld1 { v18.s }[2], [x5]
    ld1 { v21.s }[2], [x4]
    b label_159
KAI_ASM_LABEL(label_156)  // Height 4: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_159
    ldr s10, [x12, #0]
    ldr s13, [x6, #0]
    ldr s18, [x5, #0]
    ldr s21, [x4, #0]
    b label_159
KAI_ASM_LABEL(label_157)  // Height 4: Partial accumulate: partial_1_0
    tbz x11, #1, label_158
    ldr d9, [x12], #0x8
    ldr d12, [x6], #0x8
    mov x1, #0x8
    ldr d17, [x5], #0x8
    ldr d20, [x4], #0x8
    tbz x11, #0, label_159
    ld1 { v9.s }[2], [x12]
    ld1 { v12.s }[2], [x6]
    ld1 { v17.s }[2], [x5]
    ld1 { v20.s }[2], [x4]
    b label_159
KAI_ASM_LABEL(label_158)  // Height 4: Partial accumulate: partial_0_0
    ldr s9, [x12, #0]
    ldr s12, [x6, #0]
    mov x1, #0
    ldr s17, [x5, #0]
    ldr s20, [x4, #0]
KAI_ASM_LABEL(label_159)  // Height 4: Partial accumulate: Done
    sub x12, x12, x1
    b label_161
KAI_ASM_LABEL(label_160)  // Height 4: full accumulate
    ldr q9, [x12, #0]
    ldr q10, [x12, #0x10]
    ldr q11, [x12, #0x20]
    ldr q16, [x12, #0x30]
    ldr q12, [x6, #0]
    ldr q13, [x6, #0x10]
    ldr q14, [x6, #0x20]
    ldr q15, [x6, #0x30]
    ldr q17, [x5, #0]
    ldr q18, [x5, #0x10]
    ldr q19, [x5, #0x20]
    ldr q24, [x5, #0x30]
    ldr q20, [x4, #0]
    ldr q21, [x4, #0x10]
    ldr q22, [x4, #0x20]
    ldr q23, [x4, #0x30]
KAI_ASM_LABEL(label_161)  // Height 4: Apply scale
    zip1 v8.2d, v9.2d, v12.2d
    zip2 v12.2d, v9.2d, v12.2d
    zip1 v9.2d, v10.2d, v13.2d
    zip2 v13.2d, v10.2d, v13.2d
    zip1 v10.2d, v11.2d, v14.2d
    zip2 v14.2d, v11.2d, v14.2d
    zip1 v11.2d, v16.2d, v15.2d
    zip2 v15.2d, v16.2d, v15.2d
    zip1 v16.2d, v17.2d, v20.2d
    zip2 v20.2d, v17.2d, v20.2d
    zip1 v17.2d, v18.2d, v21.2d
    zip2 v21.2d, v18.2d, v21.2d
    zip1 v18.2d, v19.2d, v22.2d
    zip2 v22.2d, v19.2d, v22.2d
    zip1 v19.2d, v24.2d, v23.2d
    zip2 v23.2d, v24.2d, v23.2d
    b label_164
KAI_ASM_LABEL(label_163)  // Height 4: no accumulate
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
KAI_ASM_LABEL(label_164)  // Height 4: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_165
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    b label_167
KAI_ASM_LABEL(label_165)  // Height 4: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_166)  // Height 4: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    cbnz x13, label_167
    add x8, x8, x3
    add x6, x6, x3
    add x5, x5, x3
    add x4, x4, x3
KAI_ASM_LABEL(label_167)  // Height 4: input setup done
    cmp x7, #0x10
    blt label_170
    ldr q1, [x8, #0]
    ldr q2, [x6, #0]
    cmp x7, #0x20
    ldr q3, [x5, #0]
    ldr q4, [x4, #0]
    ldr q7, [x10, #0]
    ldr q6, [x10, #0x10]
    blt label_169
KAI_ASM_LABEL(label_168)  // Height 4: Multiply loop: Main loop head
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    sub x7, x7, #0x10
    add x8, x8, #0x10
    trn1 v2.2d, v3.2d, v4.2d
    trn2 v3.2d, v3.2d, v4.2d
    add x6, x6, #0x10
    add x5, x5, #0x10
    add x4, x4, #0x10
    cmp x7, #0x20
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    ldr q4, [x4, #0]
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x30]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x90]
    ldr q2, [x6, #0]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac70)  // usmmla v16.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac74)  // usmmla v20.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac71)  // usmmla v17.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac75)  // usmmla v21.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac72)  // usmmla v18.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac76)  // usmmla v22.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac73)  // usmmla v19.4s, v3.16b, v7.16b
    ldr q7, [x10, #0]
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    ldr q1, [x8, #0]
    KAI_ASM_INST(0x4e86ac77)  // usmmla v23.4s, v3.16b, v6.16b
    ldr q3, [x5, #0]
    ldr q6, [x10, #0x10]
    bge label_168
KAI_ASM_LABEL(label_169)  // Height 4: Multiply loop: Single iteration only
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    add x8, x8, #0x10
    add x6, x6, #0x10
    trn1 v2.2d, v3.2d, v4.2d
    trn2 v3.2d, v3.2d, v4.2d
    add x5, x5, #0x10
    add x4, x4, #0x10
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    sub x7, x7, #0x10
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    prfm pldl1keep, [x5, #0x80]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x90]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac70)  // usmmla v16.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac74)  // usmmla v20.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac71)  // usmmla v17.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac75)  // usmmla v21.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac72)  // usmmla v18.4s, v3.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac76)  // usmmla v22.4s, v3.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac73)  // usmmla v19.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac77)  // usmmla v23.4s, v3.16b, v6.16b
KAI_ASM_LABEL(label_170)  // Height 4: Multiply loop: Main loop skip
    cbz x7, label_177
    cmp x7, #0x8
    blt label_172
KAI_ASM_LABEL(label_171)  // Height 4: Multiply loop: Odd block loop
    ldr d1, [x8], #0x8
    ldr d2, [x6], #0x8
    sub x7, x7, #0x8
    ldr d3, [x5], #0x8
    ldr d4, [x4], #0x8
    cmp x7, #0x8
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    trn1 v0.2d, v1.2d, v2.2d
    trn1 v2.2d, v3.2d, v4.2d
    KAI_ASM_INST(0x4e86ac08)  // usmmla v8.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac50)  // usmmla v16.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4e87ac0c)  // usmmla v12.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac54)  // usmmla v20.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4e86ac09)  // usmmla v9.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac51)  // usmmla v17.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4e87ac0d)  // usmmla v13.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac55)  // usmmla v21.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4e86ac0a)  // usmmla v10.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac52)  // usmmla v18.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4e87ac0e)  // usmmla v14.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac56)  // usmmla v22.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e86ac0b)  // usmmla v11.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac53)  // usmmla v19.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e87ac0f)  // usmmla v15.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac57)  // usmmla v23.4s, v2.16b, v7.16b
    bge label_171
KAI_ASM_LABEL(label_172)  // Height 4: Multiply loop: Skip odd blocks
    cbz x7, label_177
    tbz x7, #2, label_174
    ldr s1, [x8], #0x4
    ldr s2, [x6], #0x4
    ldr s3, [x5], #0x4
    ldr s4, [x4], #0x4
    tbz x7, #1, label_173
    ld1 { v1.h }[2], [x8], #0x2
    ld1 { v2.h }[2], [x6], #0x2
    ld1 { v3.h }[2], [x5], #0x2
    ld1 { v4.h }[2], [x4], #0x2
    tbz x7, #0, label_176
    ld1 { v1.b }[6], [x8]
    ld1 { v2.b }[6], [x6]
    ld1 { v3.b }[6], [x5]
    ld1 { v4.b }[6], [x4]
    b label_176
KAI_ASM_LABEL(label_173)  // Height 4: Multiply loop: Ragged operand read: partial_0_4
    tbz x7, #0, label_176
    ld1 { v1.b }[4], [x8]
    ld1 { v2.b }[4], [x6]
    ld1 { v3.b }[4], [x5]
    ld1 { v4.b }[4], [x4]
    b label_176
KAI_ASM_LABEL(label_174)  // Height 4: Multiply loop: Ragged operand read: partial_1_0
    tbz x7, #1, label_175
    ldr h1, [x8], #0x2
    ldr h2, [x6], #0x2
    ldr h3, [x5], #0x2
    ldr h4, [x4], #0x2
    tbz x7, #0, label_176
    ld1 { v1.b }[2], [x8]
    ld1 { v2.b }[2], [x6]
    ld1 { v3.b }[2], [x5]
    ld1 { v4.b }[2], [x4]
    b label_176
KAI_ASM_LABEL(label_175)  // Height 4: Multiply loop: Ragged operand read: partial_0_0
    ldr b1, [x8, #0]
    ldr b2, [x6, #0]
    ldr b3, [x5, #0]
    ldr b4, [x4, #0]
KAI_ASM_LABEL(label_176)  // Height 4: Multiply loop: Ragged operand read: Done
    ldr q7, [x10, #0]
    ldr q6, [x10, #0x10]
    trn1 v0.2d, v1.2d, v2.2d
    trn1 v2.2d, v3.2d, v4.2d
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
KAI_ASM_LABEL(label_177)  // Height 4: Multiply loop: No odd multiplies
    tbz x14, #3, label_178
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_166
KAI_ASM_LABEL(label_178)  // Height 4: no string loop
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    uzp1 v7.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    prfm pstl1keep, [x12, #0]
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    add x6, x12, x1
    add x5, x6, x1
    add x4, x5, x1
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    prfm pstl1keep, [x6, #0]
    uzp1 v15.2d, v16.2d, v20.2d
    uzp2 v16.2d, v16.2d, v20.2d
    prfm pstl1keep, [x5, #0]
    prfm pstl1keep, [x4, #0]
    uzp1 v20.2d, v17.2d, v21.2d
    uzp2 v17.2d, v17.2d, v21.2d
    uzp1 v21.2d, v18.2d, v22.2d
    uzp2 v18.2d, v18.2d, v22.2d
    uzp1 v22.2d, v19.2d, v23.2d
    uzp2 v19.2d, v19.2d, v23.2d
    bge label_187
    tbz x11, #3, label_182
    st1 { v7.4s }, [x12], #0x10
    st1 { v12.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    st1 { v9.4s }, [x6], #0x10
    st1 { v15.4s }, [x5], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v16.4s }, [x4], #0x10
    st1 { v17.4s }, [x4], #0x10
    tbz x11, #2, label_180
    st1 { v13.4s }, [x12], #0x10
    st1 { v10.4s }, [x6], #0x10
    st1 { v21.4s }, [x5], #0x10
    st1 { v18.4s }, [x4], #0x10
    tbz x11, #1, label_179
    str d14, [x12], #0x8
    str d11, [x6], #0x8
    str d22, [x5], #0x8
    str d19, [x4], #0x8
    tbz x11, #0, label_186
    st1 { v14.s }[2], [x12]
    st1 { v11.s }[2], [x6]
    st1 { v22.s }[2], [x5]
    st1 { v19.s }[2], [x4]
    b label_186
KAI_ASM_LABEL(label_179)  // Height 4: Partial direct writeback: partial_0_12
    tbz x11, #0, label_186
    str s14, [x12, #0]
    str s11, [x6, #0]
    str s22, [x5, #0]
    str s19, [x4, #0]
    b label_186
KAI_ASM_LABEL(label_180)  // Height 4: Partial direct writeback: partial_1_8
    tbz x11, #1, label_181
    str d13, [x12], #0x8
    str d10, [x6], #0x8
    str d21, [x5], #0x8
    str d18, [x4], #0x8
    tbz x11, #0, label_186
    st1 { v13.s }[2], [x12]
    st1 { v10.s }[2], [x6]
    st1 { v21.s }[2], [x5]
    st1 { v18.s }[2], [x4]
    b label_186
KAI_ASM_LABEL(label_181)  // Height 4: Partial direct writeback: partial_0_8
    tbz x11, #0, label_186
    str s13, [x12, #0]
    str s10, [x6, #0]
    str s21, [x5, #0]
    str s18, [x4, #0]
    b label_186
KAI_ASM_LABEL(label_182)  // Height 4: Partial direct writeback: partial_2_0
    tbz x11, #2, label_184
    st1 { v7.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    st1 { v15.4s }, [x5], #0x10
    st1 { v16.4s }, [x4], #0x10
    tbz x11, #1, label_183
    str d12, [x12], #0x8
    str d9, [x6], #0x8
    str d20, [x5], #0x8
    str d17, [x4], #0x8
    tbz x11, #0, label_186
    st1 { v12.s }[2], [x12]
    st1 { v9.s }[2], [x6]
    st1 { v20.s }[2], [x5]
    st1 { v17.s }[2], [x4]
    b label_186
KAI_ASM_LABEL(label_183)  // Height 4: Partial direct writeback: partial_0_4
    tbz x11, #0, label_186
    str s12, [x12, #0]
    str s9, [x6, #0]
    str s20, [x5, #0]
    str s17, [x4, #0]
    b label_186
KAI_ASM_LABEL(label_184)  // Height 4: Partial direct writeback: partial_1_0
    tbz x11, #1, label_185
    str d7, [x12], #0x8
    str d8, [x6], #0x8
    str d15, [x5], #0x8
    str d16, [x4], #0x8
    tbz x11, #0, label_186
    st1 { v7.s }[2], [x12]
    st1 { v8.s }[2], [x6]
    st1 { v15.s }[2], [x5]
    st1 { v16.s }[2], [x4]
    b label_186
KAI_ASM_LABEL(label_185)  // Height 4: Partial direct writeback: partial_0_0
    str s7, [x12, #0]
    str s8, [x6, #0]
    str s15, [x5, #0]
    str s16, [x4, #0]
KAI_ASM_LABEL(label_186)  // Height 4: Partial direct writeback: Done
    b label_188
KAI_ASM_LABEL(label_187)  // Height 4: Full writeback
    str q7, [x12, #0]
    str q12, [x12, #0x10]
    str q13, [x12, #0x20]
    str q14, [x12, #0x30]
    add x12, x12, #0x40
    str q8, [x6, #0]
    str q9, [x6, #0x10]
    str q10, [x6, #0x20]
    str q11, [x6, #0x30]
    str q15, [x5, #0]
    str q20, [x5, #0x10]
    str q21, [x5, #0x20]
    str q22, [x5, #0x30]
    str q16, [x4, #0]
    str q17, [x4, #0x10]
    str q18, [x4, #0x20]
    str q19, [x4, #0x30]
KAI_ASM_LABEL(label_188)  // Height 4: Writeback done
    subs x11, x11, #0x10
    bgt label_143
    b label_283
KAI_ASM_LABEL(label_189)  // Height 5
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_190)  // Height 5: Column loop
    cbz x9, label_198
    cmp x11, #0x10
    bge label_196
    cbnz x16, label_195
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_192
KAI_ASM_LABEL(label_191)  // Height 5: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_191
KAI_ASM_LABEL(label_192)  // Height 5: Partial bias load: vector loop skip
    cbz x2, label_194
KAI_ASM_LABEL(label_193)  // Height 5: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_193
KAI_ASM_LABEL(label_194)  // Height 5: Partial bias load: element loop skip
KAI_ASM_LABEL(label_195)  // Height 5: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_197
KAI_ASM_LABEL(label_196)  // Height 5: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_197)  // Height 5: bias load done
    zip2 v12.2d, v8.2d, v8.2d
    zip1 v8.2d, v8.2d, v8.2d
    zip2 v13.2d, v9.2d, v9.2d
    zip1 v9.2d, v9.2d, v9.2d
    zip2 v14.2d, v10.2d, v10.2d
    zip1 v10.2d, v10.2d, v10.2d
    zip2 v15.2d, v11.2d, v11.2d
    zip1 v11.2d, v11.2d, v11.2d
    mov v16.16b, v8.16b
    mov v20.16b, v12.16b
    mov v17.16b, v9.16b
    mov v21.16b, v13.16b
    mov v18.16b, v10.16b
    mov v22.16b, v14.16b
    mov v19.16b, v11.16b
    mov v23.16b, v15.16b
    mov v24.16b, v8.16b
    mov v28.16b, v12.16b
    mov v25.16b, v9.16b
    mov v29.16b, v13.16b
    mov v26.16b, v10.16b
    mov v30.16b, v14.16b
    mov v27.16b, v11.16b
    mov v31.16b, v15.16b
    b label_211
KAI_ASM_LABEL(label_198)  // Height 5: no bias
    tbz x14, #0, label_210
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x6, x12, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    bge label_207
    tbz x11, #3, label_202
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    ld1 { v17.4s }, [x5], #0x10
    ld1 { v20.4s }, [x4], #0x10
    ld1 { v25.4s }, [x3], #0x10
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v13.4s }, [x6], #0x10
    ld1 { v18.4s }, [x5], #0x10
    ld1 { v21.4s }, [x4], #0x10
    ld1 { v26.4s }, [x3], #0x10
    tbz x11, #2, label_200
    ld1 { v11.4s }, [x12], #0x10
    ld1 { v14.4s }, [x6], #0x10
    ld1 { v19.4s }, [x5], #0x10
    ld1 { v22.4s }, [x4], #0x10
    ld1 { v27.4s }, [x3], #0x10
    tbz x11, #1, label_199
    ldr d16, [x12], #0x8
    ldr d15, [x6], #0x8
    mov x1, #0x38
    ldr d24, [x5], #0x8
    ldr d23, [x4], #0x8
    ldr d6, [x3], #0x8
    tbz x11, #0, label_206
    ld1 { v16.s }[2], [x12]
    ld1 { v15.s }[2], [x6]
    ld1 { v24.s }[2], [x5]
    ld1 { v23.s }[2], [x4]
    ld1 { v6.s }[2], [x3]
    b label_206
KAI_ASM_LABEL(label_199)  // Height 5: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_206
    ldr s16, [x12, #0]
    ldr s15, [x6, #0]
    ldr s24, [x5, #0]
    ldr s23, [x4, #0]
    ldr s6, [x3, #0]
    b label_206
KAI_ASM_LABEL(label_200)  // Height 5: Partial accumulate: partial_1_8
    tbz x11, #1, label_201
    ldr d11, [x12], #0x8
    ldr d14, [x6], #0x8
    mov x1, #0x28
    ldr d19, [x5], #0x8
    ldr d22, [x4], #0x8
    ldr d27, [x3], #0x8
    tbz x11, #0, label_206
    ld1 { v11.s }[2], [x12]
    ld1 { v14.s }[2], [x6]
    ld1 { v19.s }[2], [x5]
    ld1 { v22.s }[2], [x4]
    ld1 { v27.s }[2], [x3]
    b label_206
KAI_ASM_LABEL(label_201)  // Height 5: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_206
    ldr s11, [x12, #0]
    ldr s14, [x6, #0]
    ldr s19, [x5, #0]
    ldr s22, [x4, #0]
    ldr s27, [x3, #0]
    b label_206
KAI_ASM_LABEL(label_202)  // Height 5: Partial accumulate: partial_2_0
    tbz x11, #2, label_204
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    ld1 { v17.4s }, [x5], #0x10
    ld1 { v20.4s }, [x4], #0x10
    ld1 { v25.4s }, [x3], #0x10
    tbz x11, #1, label_203
    ldr d10, [x12], #0x8
    ldr d13, [x6], #0x8
    mov x1, #0x18
    ldr d18, [x5], #0x8
    ldr d21, [x4], #0x8
    ldr d26, [x3], #0x8
    tbz x11, #0, label_206
    ld1 { v10.s }[2], [x12]
    ld1 { v13.s }[2], [x6]
    ld1 { v18.s }[2], [x5]
    ld1 { v21.s }[2], [x4]
    ld1 { v26.s }[2], [x3]
    b label_206
KAI_ASM_LABEL(label_203)  // Height 5: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_206
    ldr s10, [x12, #0]
    ldr s13, [x6, #0]
    ldr s18, [x5, #0]
    ldr s21, [x4, #0]
    ldr s26, [x3, #0]
    b label_206
KAI_ASM_LABEL(label_204)  // Height 5: Partial accumulate: partial_1_0
    tbz x11, #1, label_205
    ldr d9, [x12], #0x8
    ldr d12, [x6], #0x8
    mov x1, #0x8
    ldr d17, [x5], #0x8
    ldr d20, [x4], #0x8
    ldr d25, [x3], #0x8
    tbz x11, #0, label_206
    ld1 { v9.s }[2], [x12]
    ld1 { v12.s }[2], [x6]
    ld1 { v17.s }[2], [x5]
    ld1 { v20.s }[2], [x4]
    ld1 { v25.s }[2], [x3]
    b label_206
KAI_ASM_LABEL(label_205)  // Height 5: Partial accumulate: partial_0_0
    ldr s9, [x12, #0]
    ldr s12, [x6, #0]
    mov x1, #0
    ldr s17, [x5, #0]
    ldr s20, [x4, #0]
    ldr s25, [x3, #0]
KAI_ASM_LABEL(label_206)  // Height 5: Partial accumulate: Done
    sub x12, x12, x1
    b label_208
KAI_ASM_LABEL(label_207)  // Height 5: full accumulate
    ldr q9, [x12, #0]
    ldr q10, [x12, #0x10]
    ldr q11, [x12, #0x20]
    ldr q16, [x12, #0x30]
    ldr q12, [x6, #0]
    ldr q13, [x6, #0x10]
    ldr q14, [x6, #0x20]
    ldr q15, [x6, #0x30]
    ldr q17, [x5, #0]
    ldr q18, [x5, #0x10]
    ldr q19, [x5, #0x20]
    ldr q24, [x5, #0x30]
    ldr q20, [x4, #0]
    ldr q21, [x4, #0x10]
    ldr q22, [x4, #0x20]
    ldr q23, [x4, #0x30]
    ldr q25, [x3, #0]
    ldr q26, [x3, #0x10]
    ldr q27, [x3, #0x20]
    ldr q6, [x3, #0x30]
KAI_ASM_LABEL(label_208)  // Height 5: Apply scale
    zip1 v8.2d, v9.2d, v12.2d
    zip2 v12.2d, v9.2d, v12.2d
    zip1 v9.2d, v10.2d, v13.2d
    zip2 v13.2d, v10.2d, v13.2d
    zip1 v10.2d, v11.2d, v14.2d
    zip2 v14.2d, v11.2d, v14.2d
    zip1 v11.2d, v16.2d, v15.2d
    zip2 v15.2d, v16.2d, v15.2d
    zip1 v16.2d, v17.2d, v20.2d
    zip2 v20.2d, v17.2d, v20.2d
    zip1 v17.2d, v18.2d, v21.2d
    zip2 v21.2d, v18.2d, v21.2d
    zip1 v18.2d, v19.2d, v22.2d
    zip2 v22.2d, v19.2d, v22.2d
    zip1 v19.2d, v24.2d, v23.2d
    zip2 v23.2d, v24.2d, v23.2d
    zip1 v24.2d, v25.2d, v28.2d
    zip2 v28.2d, v25.2d, v28.2d
    zip1 v25.2d, v26.2d, v29.2d
    zip2 v29.2d, v26.2d, v29.2d
    zip1 v26.2d, v27.2d, v30.2d
    zip2 v30.2d, v27.2d, v30.2d
    zip1 v27.2d, v6.2d, v31.2d
    zip2 v31.2d, v6.2d, v31.2d
    b label_211
KAI_ASM_LABEL(label_210)  // Height 5: no accumulate
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0
KAI_ASM_LABEL(label_211)  // Height 5: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_212
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    b label_214
KAI_ASM_LABEL(label_212)  // Height 5: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_213)  // Height 5: String loop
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
    cbnz x13, label_214
    add x8, x8, x3
    add x6, x6, x3
    add x5, x5, x3
    add x4, x4, x3
    add x2, x2, x3
KAI_ASM_LABEL(label_214)  // Height 5: input setup done
    cmp x7, #0x10
    blt label_217
    ldr q1, [x8, #0]
    ldr q2, [x6, #0]
    cmp x7, #0x20
    ldr q3, [x5, #0]
    ldr q4, [x4, #0]
    ldr q5, [x2, #0]
    ldr q7, [x10, #0]
    blt label_216
KAI_ASM_LABEL(label_215)  // Height 5: Multiply loop: Main loop head
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    sub x7, x7, #0x10
    trn1 v2.2d, v3.2d, v4.2d
    trn2 v3.2d, v3.2d, v4.2d
    add x8, x8, #0x10
    add x6, x6, #0x10
    add x5, x5, #0x10
    add x4, x4, #0x10
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    trn1 v4.2d, v5.2d, v6.2d
    trn2 v5.2d, v5.2d, v6.2d
    ldr q6, [x10, #0x10]
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    add x2, x2, #0x10
    cmp x7, #0x20
    prfm pldl1keep, [x5, #0x80]
    prfm pldl1keep, [x4, #0x80]
    prfm pldl1keep, [x2, #0x80]
    KAI_ASM_INST(0x4e87ac98)  // usmmla v24.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9c)  // usmmla v28.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac99)  // usmmla v25.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9d)  // usmmla v29.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9a)  // usmmla v26.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9e)  // usmmla v30.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9b)  // usmmla v27.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    ldr q2, [x6, #0]
    KAI_ASM_INST(0x4e86ac9f)  // usmmla v31.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x90]
    ldr q4, [x4, #0]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac70)  // usmmla v16.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acb8)  // usmmla v24.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac74)  // usmmla v20.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbc)  // usmmla v28.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac71)  // usmmla v17.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acb9)  // usmmla v25.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac75)  // usmmla v21.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbd)  // usmmla v29.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac72)  // usmmla v18.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acba)  // usmmla v26.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac76)  // usmmla v22.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbe)  // usmmla v30.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac73)  // usmmla v19.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acbb)  // usmmla v27.4s, v5.16b, v7.16b
    ldr q7, [x10, #0]
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    ldr q1, [x8, #0]
    KAI_ASM_INST(0x4e86ac77)  // usmmla v23.4s, v3.16b, v6.16b
    ldr q3, [x5, #0]
    KAI_ASM_INST(0x4e86acbf)  // usmmla v31.4s, v5.16b, v6.16b
    ldr q5, [x2, #0]
    bge label_215
KAI_ASM_LABEL(label_216)  // Height 5: Multiply loop: Single iteration only
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    add x8, x8, #0x10
    trn1 v2.2d, v3.2d, v4.2d
    trn2 v3.2d, v3.2d, v4.2d
    add x6, x6, #0x10
    add x5, x5, #0x10
    add x4, x4, #0x10
    add x2, x2, #0x10
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    trn1 v4.2d, v5.2d, v6.2d
    trn2 v5.2d, v5.2d, v6.2d
    ldr q6, [x10, #0x10]
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    sub x7, x7, #0x10
    prfm pldl1keep, [x5, #0x80]
    prfm pldl1keep, [x4, #0x80]
    prfm pldl1keep, [x2, #0x80]
    KAI_ASM_INST(0x4e87ac98)  // usmmla v24.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9c)  // usmmla v28.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac99)  // usmmla v25.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9d)  // usmmla v29.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9a)  // usmmla v26.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9e)  // usmmla v30.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9b)  // usmmla v27.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9f)  // usmmla v31.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x90]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac70)  // usmmla v16.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acb8)  // usmmla v24.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac74)  // usmmla v20.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbc)  // usmmla v28.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac71)  // usmmla v17.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acb9)  // usmmla v25.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac75)  // usmmla v21.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbd)  // usmmla v29.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac72)  // usmmla v18.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acba)  // usmmla v26.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac76)  // usmmla v22.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbe)  // usmmla v30.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac73)  // usmmla v19.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acbb)  // usmmla v27.4s, v5.16b, v7.16b
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac77)  // usmmla v23.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbf)  // usmmla v31.4s, v5.16b, v6.16b
KAI_ASM_LABEL(label_217)  // Height 5: Multiply loop: Main loop skip
    cbz x7, label_224
    cmp x7, #0x8
    blt label_219
KAI_ASM_LABEL(label_218)  // Height 5: Multiply loop: Odd block loop
    ldr d1, [x8], #0x8
    ldr d2, [x6], #0x8
    sub x7, x7, #0x8
    ldr d3, [x5], #0x8
    ldr d4, [x4], #0x8
    cmp x7, #0x8
    ldr d5, [x2], #0x8
    ldr q6, [x10, #0]
    trn1 v0.2d, v1.2d, v2.2d
    trn1 v2.2d, v3.2d, v4.2d
    trn1 v4.2d, v5.2d, v7.2d
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4e86ac08)  // usmmla v8.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac50)  // usmmla v16.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac98)  // usmmla v24.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4e87ac0c)  // usmmla v12.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac54)  // usmmla v20.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9c)  // usmmla v28.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4e86ac09)  // usmmla v9.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac51)  // usmmla v17.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac99)  // usmmla v25.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4e87ac0d)  // usmmla v13.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac55)  // usmmla v21.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9d)  // usmmla v29.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4e86ac0a)  // usmmla v10.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac52)  // usmmla v18.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9a)  // usmmla v26.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4e87ac0e)  // usmmla v14.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac56)  // usmmla v22.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9e)  // usmmla v30.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e86ac0b)  // usmmla v11.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac53)  // usmmla v19.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9b)  // usmmla v27.4s, v4.16b, v6.16b
    KAI_ASM_INST(0x4e87ac0f)  // usmmla v15.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac57)  // usmmla v23.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9f)  // usmmla v31.4s, v4.16b, v7.16b
    bge label_218
KAI_ASM_LABEL(label_219)  // Height 5: Multiply loop: Skip odd blocks
    cbz x7, label_224
    tbz x7, #2, label_221
    ldr s1, [x8], #0x4
    ldr s2, [x6], #0x4
    ldr s3, [x5], #0x4
    ldr s4, [x4], #0x4
    ldr s5, [x2], #0x4
    tbz x7, #1, label_220
    ld1 { v1.h }[2], [x8], #0x2
    ld1 { v2.h }[2], [x6], #0x2
    ld1 { v3.h }[2], [x5], #0x2
    ld1 { v4.h }[2], [x4], #0x2
    ld1 { v5.h }[2], [x2], #0x2
    tbz x7, #0, label_223
    ld1 { v1.b }[6], [x8]
    ld1 { v2.b }[6], [x6]
    ld1 { v3.b }[6], [x5]
    ld1 { v4.b }[6], [x4]
    ld1 { v5.b }[6], [x2]
    b label_223
KAI_ASM_LABEL(label_220)  // Height 5: Multiply loop: Ragged operand read: partial_0_4
    tbz x7, #0, label_223
    ld1 { v1.b }[4], [x8]
    ld1 { v2.b }[4], [x6]
    ld1 { v3.b }[4], [x5]
    ld1 { v4.b }[4], [x4]
    ld1 { v5.b }[4], [x2]
    b label_223
KAI_ASM_LABEL(label_221)  // Height 5: Multiply loop: Ragged operand read: partial_1_0
    tbz x7, #1, label_222
    ldr h1, [x8], #0x2
    ldr h2, [x6], #0x2
    ldr h3, [x5], #0x2
    ldr h4, [x4], #0x2
    ldr h5, [x2], #0x2
    tbz x7, #0, label_223
    ld1 { v1.b }[2], [x8]
    ld1 { v2.b }[2], [x6]
    ld1 { v3.b }[2], [x5]
    ld1 { v4.b }[2], [x4]
    ld1 { v5.b }[2], [x2]
    b label_223
KAI_ASM_LABEL(label_222)  // Height 5: Multiply loop: Ragged operand read: partial_0_0
    ldr b1, [x8, #0]
    ldr b2, [x6, #0]
    ldr b3, [x5, #0]
    ldr b4, [x4, #0]
    ldr b5, [x2, #0]
KAI_ASM_LABEL(label_223)  // Height 5: Multiply loop: Ragged operand read: Done
    ldr q7, [x10, #0]
    trn1 v0.2d, v1.2d, v2.2d
    trn1 v2.2d, v3.2d, v4.2d
    trn1 v4.2d, v5.2d, v6.2d
    ldr q6, [x10, #0x10]
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac98)  // usmmla v24.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9c)  // usmmla v28.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac99)  // usmmla v25.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9d)  // usmmla v29.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9a)  // usmmla v26.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9e)  // usmmla v30.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9b)  // usmmla v27.4s, v4.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9f)  // usmmla v31.4s, v4.16b, v6.16b
KAI_ASM_LABEL(label_224)  // Height 5: Multiply loop: No odd multiplies
    tbz x14, #3, label_225
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_213
KAI_ASM_LABEL(label_225)  // Height 5: no string loop
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    uzp1 v7.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    prfm pstl1keep, [x12, #0]
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    add x6, x12, x1
    add x5, x6, x1
    add x4, x5, x1
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    prfm pstl1keep, [x6, #0]
    add x3, x4, x1
    uzp1 v15.2d, v16.2d, v20.2d
    uzp2 v16.2d, v16.2d, v20.2d
    prfm pstl1keep, [x5, #0]
    uzp1 v20.2d, v17.2d, v21.2d
    uzp2 v17.2d, v17.2d, v21.2d
    prfm pstl1keep, [x4, #0]
    prfm pstl1keep, [x3, #0]
    uzp1 v21.2d, v18.2d, v22.2d
    uzp2 v18.2d, v18.2d, v22.2d
    uzp1 v22.2d, v19.2d, v23.2d
    uzp2 v19.2d, v19.2d, v23.2d
    uzp1 v24.2d, v24.2d, v28.2d
    uzp1 v25.2d, v25.2d, v29.2d
    uzp1 v26.2d, v26.2d, v30.2d
    uzp1 v27.2d, v27.2d, v31.2d
    bge label_234
    tbz x11, #3, label_229
    st1 { v7.4s }, [x12], #0x10
    st1 { v12.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    st1 { v9.4s }, [x6], #0x10
    st1 { v15.4s }, [x5], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v16.4s }, [x4], #0x10
    st1 { v17.4s }, [x4], #0x10
    st1 { v24.4s }, [x3], #0x10
    st1 { v25.4s }, [x3], #0x10
    tbz x11, #2, label_227
    st1 { v13.4s }, [x12], #0x10
    st1 { v10.4s }, [x6], #0x10
    st1 { v21.4s }, [x5], #0x10
    st1 { v18.4s }, [x4], #0x10
    st1 { v26.4s }, [x3], #0x10
    tbz x11, #1, label_226
    str d14, [x12], #0x8
    str d11, [x6], #0x8
    str d22, [x5], #0x8
    str d19, [x4], #0x8
    str d27, [x3], #0x8
    tbz x11, #0, label_233
    st1 { v14.s }[2], [x12]
    st1 { v11.s }[2], [x6]
    st1 { v22.s }[2], [x5]
    st1 { v19.s }[2], [x4]
    st1 { v27.s }[2], [x3]
    b label_233
KAI_ASM_LABEL(label_226)  // Height 5: Partial direct writeback: partial_0_12
    tbz x11, #0, label_233
    str s14, [x12, #0]
    str s11, [x6, #0]
    str s22, [x5, #0]
    str s19, [x4, #0]
    str s27, [x3, #0]
    b label_233
KAI_ASM_LABEL(label_227)  // Height 5: Partial direct writeback: partial_1_8
    tbz x11, #1, label_228
    str d13, [x12], #0x8
    str d10, [x6], #0x8
    str d21, [x5], #0x8
    str d18, [x4], #0x8
    str d26, [x3], #0x8
    tbz x11, #0, label_233
    st1 { v13.s }[2], [x12]
    st1 { v10.s }[2], [x6]
    st1 { v21.s }[2], [x5]
    st1 { v18.s }[2], [x4]
    st1 { v26.s }[2], [x3]
    b label_233
KAI_ASM_LABEL(label_228)  // Height 5: Partial direct writeback: partial_0_8
    tbz x11, #0, label_233
    str s13, [x12, #0]
    str s10, [x6, #0]
    str s21, [x5, #0]
    str s18, [x4, #0]
    str s26, [x3, #0]
    b label_233
KAI_ASM_LABEL(label_229)  // Height 5: Partial direct writeback: partial_2_0
    tbz x11, #2, label_231
    st1 { v7.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    st1 { v15.4s }, [x5], #0x10
    st1 { v16.4s }, [x4], #0x10
    st1 { v24.4s }, [x3], #0x10
    tbz x11, #1, label_230
    str d12, [x12], #0x8
    str d9, [x6], #0x8
    str d20, [x5], #0x8
    str d17, [x4], #0x8
    str d25, [x3], #0x8
    tbz x11, #0, label_233
    st1 { v12.s }[2], [x12]
    st1 { v9.s }[2], [x6]
    st1 { v20.s }[2], [x5]
    st1 { v17.s }[2], [x4]
    st1 { v25.s }[2], [x3]
    b label_233
KAI_ASM_LABEL(label_230)  // Height 5: Partial direct writeback: partial_0_4
    tbz x11, #0, label_233
    str s12, [x12, #0]
    str s9, [x6, #0]
    str s20, [x5, #0]
    str s17, [x4, #0]
    str s25, [x3, #0]
    b label_233
KAI_ASM_LABEL(label_231)  // Height 5: Partial direct writeback: partial_1_0
    tbz x11, #1, label_232
    str d7, [x12], #0x8
    str d8, [x6], #0x8
    str d15, [x5], #0x8
    str d16, [x4], #0x8
    str d24, [x3], #0x8
    tbz x11, #0, label_233
    st1 { v7.s }[2], [x12]
    st1 { v8.s }[2], [x6]
    st1 { v15.s }[2], [x5]
    st1 { v16.s }[2], [x4]
    st1 { v24.s }[2], [x3]
    b label_233
KAI_ASM_LABEL(label_232)  // Height 5: Partial direct writeback: partial_0_0
    str s7, [x12, #0]
    str s8, [x6, #0]
    str s15, [x5, #0]
    str s16, [x4, #0]
    str s24, [x3, #0]
KAI_ASM_LABEL(label_233)  // Height 5: Partial direct writeback: Done
    b label_235
KAI_ASM_LABEL(label_234)  // Height 5: Full writeback
    str q7, [x12, #0]
    str q12, [x12, #0x10]
    str q13, [x12, #0x20]
    str q14, [x12, #0x30]
    add x12, x12, #0x40
    str q8, [x6, #0]
    str q9, [x6, #0x10]
    str q10, [x6, #0x20]
    str q11, [x6, #0x30]
    str q15, [x5, #0]
    str q20, [x5, #0x10]
    str q21, [x5, #0x20]
    str q22, [x5, #0x30]
    str q16, [x4, #0]
    str q17, [x4, #0x10]
    str q18, [x4, #0x20]
    str q19, [x4, #0x30]
    str q24, [x3, #0]
    str q25, [x3, #0x10]
    str q26, [x3, #0x20]
    str q27, [x3, #0x30]
KAI_ASM_LABEL(label_235)  // Height 5: Writeback done
    subs x11, x11, #0x10
    bgt label_190
    b label_283
KAI_ASM_LABEL(label_236)  // Height 6
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_237)  // Height 6: Column loop
    cbz x9, label_245
    cmp x11, #0x10
    bge label_243
    cbnz x16, label_242
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_239
KAI_ASM_LABEL(label_238)  // Height 6: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_238
KAI_ASM_LABEL(label_239)  // Height 6: Partial bias load: vector loop skip
    cbz x2, label_241
KAI_ASM_LABEL(label_240)  // Height 6: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_240
KAI_ASM_LABEL(label_241)  // Height 6: Partial bias load: element loop skip
KAI_ASM_LABEL(label_242)  // Height 6: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_244
KAI_ASM_LABEL(label_243)  // Height 6: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_244)  // Height 6: bias load done
    zip2 v12.2d, v8.2d, v8.2d
    zip1 v8.2d, v8.2d, v8.2d
    zip2 v13.2d, v9.2d, v9.2d
    zip1 v9.2d, v9.2d, v9.2d
    zip2 v14.2d, v10.2d, v10.2d
    zip1 v10.2d, v10.2d, v10.2d
    zip2 v15.2d, v11.2d, v11.2d
    zip1 v11.2d, v11.2d, v11.2d
    mov v16.16b, v8.16b
    mov v20.16b, v12.16b
    mov v17.16b, v9.16b
    mov v21.16b, v13.16b
    mov v18.16b, v10.16b
    mov v22.16b, v14.16b
    mov v19.16b, v11.16b
    mov v23.16b, v15.16b
    mov v24.16b, v8.16b
    mov v28.16b, v12.16b
    mov v25.16b, v9.16b
    mov v29.16b, v13.16b
    mov v26.16b, v10.16b
    mov v30.16b, v14.16b
    mov v27.16b, v11.16b
    mov v31.16b, v15.16b
    b label_258
KAI_ASM_LABEL(label_245)  // Height 6: no bias
    tbz x14, #0, label_257
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x6, x12, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    add x2, x3, x1
    bge label_254
    tbz x11, #3, label_249
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    ld1 { v17.4s }, [x5], #0x10
    ld1 { v20.4s }, [x4], #0x10
    ld1 { v25.4s }, [x3], #0x10
    ld1 { v28.4s }, [x2], #0x10
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v13.4s }, [x6], #0x10
    ld1 { v18.4s }, [x5], #0x10
    ld1 { v21.4s }, [x4], #0x10
    ld1 { v26.4s }, [x3], #0x10
    ld1 { v29.4s }, [x2], #0x10
    tbz x11, #2, label_247
    ld1 { v11.4s }, [x12], #0x10
    ld1 { v14.4s }, [x6], #0x10
    ld1 { v19.4s }, [x5], #0x10
    ld1 { v22.4s }, [x4], #0x10
    ld1 { v27.4s }, [x3], #0x10
    ld1 { v30.4s }, [x2], #0x10
    tbz x11, #1, label_246
    ldr d16, [x12], #0x8
    ldr d15, [x6], #0x8
    mov x1, #0x38
    ldr d24, [x5], #0x8
    ldr d23, [x4], #0x8
    ldr d6, [x3], #0x8
    ldr d31, [x2], #0x8
    tbz x11, #0, label_253
    ld1 { v16.s }[2], [x12]
    ld1 { v15.s }[2], [x6]
    ld1 { v24.s }[2], [x5]
    ld1 { v23.s }[2], [x4]
    ld1 { v6.s }[2], [x3]
    ld1 { v31.s }[2], [x2]
    b label_253
KAI_ASM_LABEL(label_246)  // Height 6: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_253
    ldr s16, [x12, #0]
    ldr s15, [x6, #0]
    ldr s24, [x5, #0]
    ldr s23, [x4, #0]
    ldr s6, [x3, #0]
    ldr s31, [x2, #0]
    b label_253
KAI_ASM_LABEL(label_247)  // Height 6: Partial accumulate: partial_1_8
    tbz x11, #1, label_248
    ldr d11, [x12], #0x8
    ldr d14, [x6], #0x8
    mov x1, #0x28
    ldr d19, [x5], #0x8
    ldr d22, [x4], #0x8
    ldr d27, [x3], #0x8
    ldr d30, [x2], #0x8
    tbz x11, #0, label_253
    ld1 { v11.s }[2], [x12]
    ld1 { v14.s }[2], [x6]
    ld1 { v19.s }[2], [x5]
    ld1 { v22.s }[2], [x4]
    ld1 { v27.s }[2], [x3]
    ld1 { v30.s }[2], [x2]
    b label_253
KAI_ASM_LABEL(label_248)  // Height 6: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_253
    ldr s11, [x12, #0]
    ldr s14, [x6, #0]
    ldr s19, [x5, #0]
    ldr s22, [x4, #0]
    ldr s27, [x3, #0]
    ldr s30, [x2, #0]
    b label_253
KAI_ASM_LABEL(label_249)  // Height 6: Partial accumulate: partial_2_0
    tbz x11, #2, label_251
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v12.4s }, [x6], #0x10
    ld1 { v17.4s }, [x5], #0x10
    ld1 { v20.4s }, [x4], #0x10
    ld1 { v25.4s }, [x3], #0x10
    ld1 { v28.4s }, [x2], #0x10
    tbz x11, #1, label_250
    ldr d10, [x12], #0x8
    ldr d13, [x6], #0x8
    mov x1, #0x18
    ldr d18, [x5], #0x8
    ldr d21, [x4], #0x8
    ldr d26, [x3], #0x8
    ldr d29, [x2], #0x8
    tbz x11, #0, label_253
    ld1 { v10.s }[2], [x12]
    ld1 { v13.s }[2], [x6]
    ld1 { v18.s }[2], [x5]
    ld1 { v21.s }[2], [x4]
    ld1 { v26.s }[2], [x3]
    ld1 { v29.s }[2], [x2]
    b label_253
KAI_ASM_LABEL(label_250)  // Height 6: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_253
    ldr s10, [x12, #0]
    ldr s13, [x6, #0]
    ldr s18, [x5, #0]
    ldr s21, [x4, #0]
    ldr s26, [x3, #0]
    ldr s29, [x2, #0]
    b label_253
KAI_ASM_LABEL(label_251)  // Height 6: Partial accumulate: partial_1_0
    tbz x11, #1, label_252
    ldr d9, [x12], #0x8
    ldr d12, [x6], #0x8
    mov x1, #0x8
    ldr d17, [x5], #0x8
    ldr d20, [x4], #0x8
    ldr d25, [x3], #0x8
    ldr d28, [x2], #0x8
    tbz x11, #0, label_253
    ld1 { v9.s }[2], [x12]
    ld1 { v12.s }[2], [x6]
    ld1 { v17.s }[2], [x5]
    ld1 { v20.s }[2], [x4]
    ld1 { v25.s }[2], [x3]
    ld1 { v28.s }[2], [x2]
    b label_253
KAI_ASM_LABEL(label_252)  // Height 6: Partial accumulate: partial_0_0
    ldr s9, [x12, #0]
    ldr s12, [x6, #0]
    mov x1, #0
    ldr s17, [x5, #0]
    ldr s20, [x4, #0]
    ldr s25, [x3, #0]
    ldr s28, [x2, #0]
KAI_ASM_LABEL(label_253)  // Height 6: Partial accumulate: Done
    sub x12, x12, x1
    b label_255
KAI_ASM_LABEL(label_254)  // Height 6: full accumulate
    ldr q9, [x12, #0]
    ldr q10, [x12, #0x10]
    ldr q11, [x12, #0x20]
    ldr q16, [x12, #0x30]
    ldr q12, [x6, #0]
    ldr q13, [x6, #0x10]
    ldr q14, [x6, #0x20]
    ldr q15, [x6, #0x30]
    ldr q17, [x5, #0]
    ldr q18, [x5, #0x10]
    ldr q19, [x5, #0x20]
    ldr q24, [x5, #0x30]
    ldr q20, [x4, #0]
    ldr q21, [x4, #0x10]
    ldr q22, [x4, #0x20]
    ldr q23, [x4, #0x30]
    ldr q25, [x3, #0]
    ldr q26, [x3, #0x10]
    ldr q27, [x3, #0x20]
    ldr q6, [x3, #0x30]
    ldr q28, [x2, #0]
    ldr q29, [x2, #0x10]
    ldr q30, [x2, #0x20]
    ldr q31, [x2, #0x30]
KAI_ASM_LABEL(label_255)  // Height 6: Apply scale
    zip1 v8.2d, v9.2d, v12.2d
    zip2 v12.2d, v9.2d, v12.2d
    zip1 v9.2d, v10.2d, v13.2d
    zip2 v13.2d, v10.2d, v13.2d
    zip1 v10.2d, v11.2d, v14.2d
    zip2 v14.2d, v11.2d, v14.2d
    zip1 v11.2d, v16.2d, v15.2d
    zip2 v15.2d, v16.2d, v15.2d
    zip1 v16.2d, v17.2d, v20.2d
    zip2 v20.2d, v17.2d, v20.2d
    zip1 v17.2d, v18.2d, v21.2d
    zip2 v21.2d, v18.2d, v21.2d
    zip1 v18.2d, v19.2d, v22.2d
    zip2 v22.2d, v19.2d, v22.2d
    zip1 v19.2d, v24.2d, v23.2d
    zip2 v23.2d, v24.2d, v23.2d
    zip1 v24.2d, v25.2d, v28.2d
    zip2 v28.2d, v25.2d, v28.2d
    zip1 v25.2d, v26.2d, v29.2d
    zip2 v29.2d, v26.2d, v29.2d
    zip1 v26.2d, v27.2d, v30.2d
    zip2 v30.2d, v27.2d, v30.2d
    zip1 v27.2d, v6.2d, v31.2d
    zip2 v31.2d, v6.2d, v31.2d
    b label_258
KAI_ASM_LABEL(label_257)  // Height 6: no accumulate
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0
KAI_ASM_LABEL(label_258)  // Height 6: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_259
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    add x1, x2, x3
    b label_261
KAI_ASM_LABEL(label_259)  // Height 6: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_260)  // Height 6: String loop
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
    cbnz x13, label_261
    add x8, x8, x3
    add x6, x6, x3
    add x5, x5, x3
    add x4, x4, x3
    add x2, x2, x3
    add x1, x1, x3
KAI_ASM_LABEL(label_261)  // Height 6: input setup done
    cmp x7, #0x10
    blt label_264
    ldr q1, [x8, #0]
    ldr q2, [x6, #0]
    cmp x7, #0x20
    ldr q3, [x5, #0]
    ldr q4, [x4, #0]
    ldr q5, [x2, #0]
    ldr q6, [x1, #0]
    ldr q7, [x10, #0]
    blt label_263
KAI_ASM_LABEL(label_262)  // Height 6: Multiply loop: Main loop head
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    sub x7, x7, #0x10
    add x8, x8, #0x10
    trn1 v2.2d, v3.2d, v4.2d
    trn2 v3.2d, v3.2d, v4.2d
    add x6, x6, #0x10
    add x5, x5, #0x10
    trn1 v4.2d, v5.2d, v6.2d
    trn2 v5.2d, v5.2d, v6.2d
    ldr q6, [x10, #0x10]
    add x4, x4, #0x10
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    add x2, x2, #0x10
    add x1, x1, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    cmp x7, #0x20
    prfm pldl1keep, [x6, #0x80]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4e87ac98)  // usmmla v24.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9c)  // usmmla v28.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x30]
    prfm pldl1keep, [x2, #0x80]
    prfm pldl1keep, [x1, #0x80]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac99)  // usmmla v25.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9d)  // usmmla v29.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9a)  // usmmla v26.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9e)  // usmmla v30.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9b)  // usmmla v27.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    ldr q2, [x6, #0]
    KAI_ASM_INST(0x4e86ac9f)  // usmmla v31.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x90]
    ldr q4, [x4, #0]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac70)  // usmmla v16.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acb8)  // usmmla v24.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac74)  // usmmla v20.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbc)  // usmmla v28.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac71)  // usmmla v17.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acb9)  // usmmla v25.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac75)  // usmmla v21.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbd)  // usmmla v29.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac72)  // usmmla v18.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acba)  // usmmla v26.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac76)  // usmmla v22.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbe)  // usmmla v30.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac73)  // usmmla v19.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acbb)  // usmmla v27.4s, v5.16b, v7.16b
    ldr q7, [x10, #0]
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    ldr q1, [x8, #0]
    KAI_ASM_INST(0x4e86ac77)  // usmmla v23.4s, v3.16b, v6.16b
    ldr q3, [x5, #0]
    KAI_ASM_INST(0x4e86acbf)  // usmmla v31.4s, v5.16b, v6.16b
    ldr q5, [x2, #0]
    ldr q6, [x1, #0]
    bge label_262
KAI_ASM_LABEL(label_263)  // Height 6: Multiply loop: Single iteration only
    trn1 v0.2d, v1.2d, v2.2d
    trn2 v1.2d, v1.2d, v2.2d
    add x8, x8, #0x10
    add x6, x6, #0x10
    trn1 v2.2d, v3.2d, v4.2d
    trn2 v3.2d, v3.2d, v4.2d
    add x5, x5, #0x10
    add x4, x4, #0x10
    trn1 v4.2d, v5.2d, v6.2d
    trn2 v5.2d, v5.2d, v6.2d
    ldr q6, [x10, #0x10]
    add x2, x2, #0x10
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    add x1, x1, #0x10
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    prfm pldl1keep, [x5, #0x80]
    sub x7, x7, #0x10
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4e87ac98)  // usmmla v24.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    prfm pldl1keep, [x2, #0x80]
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9c)  // usmmla v28.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x30]
    prfm pldl1keep, [x1, #0x80]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac99)  // usmmla v25.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9d)  // usmmla v29.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9a)  // usmmla v26.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9e)  // usmmla v30.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x70]
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9b)  // usmmla v27.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x80]
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9f)  // usmmla v31.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x90]
    KAI_ASM_INST(0x4e87ac28)  // usmmla v8.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac70)  // usmmla v16.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acb8)  // usmmla v24.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xa0]
    KAI_ASM_INST(0x4e86ac2c)  // usmmla v12.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac74)  // usmmla v20.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbc)  // usmmla v28.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xb0]
    KAI_ASM_INST(0x4e87ac29)  // usmmla v9.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac71)  // usmmla v17.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acb9)  // usmmla v25.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xc0]
    KAI_ASM_INST(0x4e86ac2d)  // usmmla v13.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac75)  // usmmla v21.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbd)  // usmmla v29.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xd0]
    KAI_ASM_INST(0x4e87ac2a)  // usmmla v10.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac72)  // usmmla v18.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acba)  // usmmla v26.4s, v5.16b, v7.16b
    ldr q7, [x10, #0xe0]
    KAI_ASM_INST(0x4e86ac2e)  // usmmla v14.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac76)  // usmmla v22.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbe)  // usmmla v30.4s, v5.16b, v6.16b
    ldr q6, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4e87ac2b)  // usmmla v11.4s, v1.16b, v7.16b
    KAI_ASM_INST(0x4e87ac73)  // usmmla v19.4s, v3.16b, v7.16b
    KAI_ASM_INST(0x4e87acbb)  // usmmla v27.4s, v5.16b, v7.16b
    KAI_ASM_INST(0x4e86ac2f)  // usmmla v15.4s, v1.16b, v6.16b
    KAI_ASM_INST(0x4e86ac77)  // usmmla v23.4s, v3.16b, v6.16b
    KAI_ASM_INST(0x4e86acbf)  // usmmla v31.4s, v5.16b, v6.16b
KAI_ASM_LABEL(label_264)  // Height 6: Multiply loop: Main loop skip
    cbz x7, label_271
    cmp x7, #0x8
    blt label_266
KAI_ASM_LABEL(label_265)  // Height 6: Multiply loop: Odd block loop
    ldr d1, [x8], #0x8
    ldr d2, [x6], #0x8
    sub x7, x7, #0x8
    ldr d3, [x5], #0x8
    ldr d4, [x4], #0x8
    cmp x7, #0x8
    ldr d5, [x2], #0x8
    ldr d7, [x1], #0x8
    ldr q6, [x10, #0]
    trn1 v0.2d, v1.2d, v2.2d
    trn1 v2.2d, v3.2d, v4.2d
    trn1 v4.2d, v5.2d, v7.2d
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4e86ac08)  // usmmla v8.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac50)  // usmmla v16.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac98)  // usmmla v24.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4e87ac0c)  // usmmla v12.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac54)  // usmmla v20.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9c)  // usmmla v28.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4e86ac09)  // usmmla v9.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac51)  // usmmla v17.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac99)  // usmmla v25.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4e87ac0d)  // usmmla v13.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac55)  // usmmla v21.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9d)  // usmmla v29.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4e86ac0a)  // usmmla v10.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac52)  // usmmla v18.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9a)  // usmmla v26.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4e87ac0e)  // usmmla v14.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac56)  // usmmla v22.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9e)  // usmmla v30.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e86ac0b)  // usmmla v11.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac53)  // usmmla v19.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9b)  // usmmla v27.4s, v4.16b, v6.16b
    KAI_ASM_INST(0x4e87ac0f)  // usmmla v15.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac57)  // usmmla v23.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9f)  // usmmla v31.4s, v4.16b, v7.16b
    bge label_265
KAI_ASM_LABEL(label_266)  // Height 6: Multiply loop: Skip odd blocks
    cbz x7, label_271
    tbz x7, #2, label_268
    ldr s1, [x8], #0x4
    ldr s2, [x6], #0x4
    ldr s3, [x5], #0x4
    ldr s4, [x4], #0x4
    ldr s5, [x2], #0x4
    ldr s6, [x1], #0x4
    tbz x7, #1, label_267
    ld1 { v1.h }[2], [x8], #0x2
    ld1 { v2.h }[2], [x6], #0x2
    ld1 { v3.h }[2], [x5], #0x2
    ld1 { v4.h }[2], [x4], #0x2
    ld1 { v5.h }[2], [x2], #0x2
    ld1 { v6.h }[2], [x1], #0x2
    tbz x7, #0, label_270
    ld1 { v1.b }[6], [x8]
    ld1 { v2.b }[6], [x6]
    ld1 { v3.b }[6], [x5]
    ld1 { v4.b }[6], [x4]
    ld1 { v5.b }[6], [x2]
    ld1 { v6.b }[6], [x1]
    b label_270
KAI_ASM_LABEL(label_267)  // Height 6: Multiply loop: Ragged operand read: partial_0_4
    tbz x7, #0, label_270
    ld1 { v1.b }[4], [x8]
    ld1 { v2.b }[4], [x6]
    ld1 { v3.b }[4], [x5]
    ld1 { v4.b }[4], [x4]
    ld1 { v5.b }[4], [x2]
    ld1 { v6.b }[4], [x1]
    b label_270
KAI_ASM_LABEL(label_268)  // Height 6: Multiply loop: Ragged operand read: partial_1_0
    tbz x7, #1, label_269
    ldr h1, [x8], #0x2
    ldr h2, [x6], #0x2
    ldr h3, [x5], #0x2
    ldr h4, [x4], #0x2
    ldr h5, [x2], #0x2
    ldr h6, [x1], #0x2
    tbz x7, #0, label_270
    ld1 { v1.b }[2], [x8]
    ld1 { v2.b }[2], [x6]
    ld1 { v3.b }[2], [x5]
    ld1 { v4.b }[2], [x4]
    ld1 { v5.b }[2], [x2]
    ld1 { v6.b }[2], [x1]
    b label_270
KAI_ASM_LABEL(label_269)  // Height 6: Multiply loop: Ragged operand read: partial_0_0
    ldr b1, [x8, #0]
    ldr b2, [x6, #0]
    ldr b3, [x5, #0]
    ldr b4, [x4, #0]
    ldr b5, [x2, #0]
    ldr b6, [x1, #0]
KAI_ASM_LABEL(label_270)  // Height 6: Multiply loop: Ragged operand read: Done
    ldr q7, [x10, #0]
    trn1 v0.2d, v1.2d, v2.2d
    trn1 v2.2d, v3.2d, v4.2d
    trn1 v4.2d, v5.2d, v6.2d
    ldr q6, [x10, #0x10]
    KAI_ASM_INST(0x4e87ac08)  // usmmla v8.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac50)  // usmmla v16.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac98)  // usmmla v24.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x20]
    KAI_ASM_INST(0x4e86ac0c)  // usmmla v12.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac54)  // usmmla v20.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9c)  // usmmla v28.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x30]
    KAI_ASM_INST(0x4e87ac09)  // usmmla v9.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac51)  // usmmla v17.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac99)  // usmmla v25.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x40]
    KAI_ASM_INST(0x4e86ac0d)  // usmmla v13.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac55)  // usmmla v21.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9d)  // usmmla v29.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x50]
    KAI_ASM_INST(0x4e87ac0a)  // usmmla v10.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac52)  // usmmla v18.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9a)  // usmmla v26.4s, v4.16b, v7.16b
    ldr q7, [x10, #0x60]
    KAI_ASM_INST(0x4e86ac0e)  // usmmla v14.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac56)  // usmmla v22.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9e)  // usmmla v30.4s, v4.16b, v6.16b
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    KAI_ASM_INST(0x4e87ac0b)  // usmmla v11.4s, v0.16b, v7.16b
    KAI_ASM_INST(0x4e87ac53)  // usmmla v19.4s, v2.16b, v7.16b
    KAI_ASM_INST(0x4e87ac9b)  // usmmla v27.4s, v4.16b, v7.16b
    KAI_ASM_INST(0x4e86ac0f)  // usmmla v15.4s, v0.16b, v6.16b
    KAI_ASM_INST(0x4e86ac57)  // usmmla v23.4s, v2.16b, v6.16b
    KAI_ASM_INST(0x4e86ac9f)  // usmmla v31.4s, v4.16b, v6.16b
KAI_ASM_LABEL(label_271)  // Height 6: Multiply loop: No odd multiplies
    tbz x14, #3, label_272
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_260
KAI_ASM_LABEL(label_272)  // Height 6: no string loop
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    uzp1 v7.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    prfm pstl1keep, [x12, #0]
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    add x6, x12, x1
    add x5, x6, x1
    add x4, x5, x1
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    prfm pstl1keep, [x6, #0]
    add x3, x4, x1
    uzp1 v15.2d, v16.2d, v20.2d
    uzp2 v16.2d, v16.2d, v20.2d
    prfm pstl1keep, [x5, #0]
    add x2, x3, x1
    uzp1 v20.2d, v17.2d, v21.2d
    uzp2 v17.2d, v17.2d, v21.2d
    prfm pstl1keep, [x4, #0]
    uzp1 v21.2d, v18.2d, v22.2d
    uzp2 v18.2d, v18.2d, v22.2d
    prfm pstl1keep, [x3, #0]
    prfm pstl1keep, [x2, #0]
    uzp1 v22.2d, v19.2d, v23.2d
    uzp2 v19.2d, v19.2d, v23.2d
    uzp1 v23.2d, v24.2d, v28.2d
    uzp2 v24.2d, v24.2d, v28.2d
    uzp1 v28.2d, v25.2d, v29.2d
    uzp2 v25.2d, v25.2d, v29.2d
    uzp1 v29.2d, v26.2d, v30.2d
    uzp2 v26.2d, v26.2d, v30.2d
    uzp1 v30.2d, v27.2d, v31.2d
    uzp2 v27.2d, v27.2d, v31.2d
    bge label_281
    tbz x11, #3, label_276
    st1 { v7.4s }, [x12], #0x10
    st1 { v12.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    st1 { v9.4s }, [x6], #0x10
    st1 { v15.4s }, [x5], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v16.4s }, [x4], #0x10
    st1 { v17.4s }, [x4], #0x10
    st1 { v23.4s }, [x3], #0x10
    st1 { v28.4s }, [x3], #0x10
    st1 { v24.4s }, [x2], #0x10
    st1 { v25.4s }, [x2], #0x10
    tbz x11, #2, label_274
    st1 { v13.4s }, [x12], #0x10
    st1 { v10.4s }, [x6], #0x10
    st1 { v21.4s }, [x5], #0x10
    st1 { v18.4s }, [x4], #0x10
    st1 { v29.4s }, [x3], #0x10
    st1 { v26.4s }, [x2], #0x10
    tbz x11, #1, label_273
    str d14, [x12], #0x8
    str d11, [x6], #0x8
    str d22, [x5], #0x8
    str d19, [x4], #0x8
    str d30, [x3], #0x8
    str d27, [x2], #0x8
    tbz x11, #0, label_280
    st1 { v14.s }[2], [x12]
    st1 { v11.s }[2], [x6]
    st1 { v22.s }[2], [x5]
    st1 { v19.s }[2], [x4]
    st1 { v30.s }[2], [x3]
    st1 { v27.s }[2], [x2]
    b label_280
KAI_ASM_LABEL(label_273)  // Height 6: Partial direct writeback: partial_0_12
    tbz x11, #0, label_280
    str s14, [x12, #0]
    str s11, [x6, #0]
    str s22, [x5, #0]
    str s19, [x4, #0]
    str s30, [x3, #0]
    str s27, [x2, #0]
    b label_280
KAI_ASM_LABEL(label_274)  // Height 6: Partial direct writeback: partial_1_8
    tbz x11, #1, label_275
    str d13, [x12], #0x8
    str d10, [x6], #0x8
    str d21, [x5], #0x8
    str d18, [x4], #0x8
    str d29, [x3], #0x8
    str d26, [x2], #0x8
    tbz x11, #0, label_280
    st1 { v13.s }[2], [x12]
    st1 { v10.s }[2], [x6]
    st1 { v21.s }[2], [x5]
    st1 { v18.s }[2], [x4]
    st1 { v29.s }[2], [x3]
    st1 { v26.s }[2], [x2]
    b label_280
KAI_ASM_LABEL(label_275)  // Height 6: Partial direct writeback: partial_0_8
    tbz x11, #0, label_280
    str s13, [x12, #0]
    str s10, [x6, #0]
    str s21, [x5, #0]
    str s18, [x4, #0]
    str s29, [x3, #0]
    str s26, [x2, #0]
    b label_280
KAI_ASM_LABEL(label_276)  // Height 6: Partial direct writeback: partial_2_0
    tbz x11, #2, label_278
    st1 { v7.4s }, [x12], #0x10
    st1 { v8.4s }, [x6], #0x10
    st1 { v15.4s }, [x5], #0x10
    st1 { v16.4s }, [x4], #0x10
    st1 { v23.4s }, [x3], #0x10
    st1 { v24.4s }, [x2], #0x10
    tbz x11, #1, label_277
    str d12, [x12], #0x8
    str d9, [x6], #0x8
    str d20, [x5], #0x8
    str d17, [x4], #0x8
    str d28, [x3], #0x8
    str d25, [x2], #0x8
    tbz x11, #0, label_280
    st1 { v12.s }[2], [x12]
    st1 { v9.s }[2], [x6]
    st1 { v20.s }[2], [x5]
    st1 { v17.s }[2], [x4]
    st1 { v28.s }[2], [x3]
    st1 { v25.s }[2], [x2]
    b label_280
KAI_ASM_LABEL(label_277)  // Height 6: Partial direct writeback: partial_0_4
    tbz x11, #0, label_280
    str s12, [x12, #0]
    str s9, [x6, #0]
    str s20, [x5, #0]
    str s17, [x4, #0]
    str s28, [x3, #0]
    str s25, [x2, #0]
    b label_280
KAI_ASM_LABEL(label_278)  // Height 6: Partial direct writeback: partial_1_0
    tbz x11, #1, label_279
    str d7, [x12], #0x8
    str d8, [x6], #0x8
    str d15, [x5], #0x8
    str d16, [x4], #0x8
    str d23, [x3], #0x8
    str d24, [x2], #0x8
    tbz x11, #0, label_280
    st1 { v7.s }[2], [x12]
    st1 { v8.s }[2], [x6]
    st1 { v15.s }[2], [x5]
    st1 { v16.s }[2], [x4]
    st1 { v23.s }[2], [x3]
    st1 { v24.s }[2], [x2]
    b label_280
KAI_ASM_LABEL(label_279)  // Height 6: Partial direct writeback: partial_0_0
    str s7, [x12, #0]
    str s8, [x6, #0]
    str s15, [x5, #0]
    str s16, [x4, #0]
    str s23, [x3, #0]
    str s24, [x2, #0]
KAI_ASM_LABEL(label_280)  // Height 6: Partial direct writeback: Done
    b label_282
KAI_ASM_LABEL(label_281)  // Height 6: Full writeback
    str q7, [x12, #0]
    str q12, [x12, #0x10]
    str q13, [x12, #0x20]
    str q14, [x12, #0x30]
    add x12, x12, #0x40
    str q8, [x6, #0]
    str q9, [x6, #0x10]
    str q10, [x6, #0x20]
    str q11, [x6, #0x30]
    str q15, [x5, #0]
    str q20, [x5, #0x10]
    str q21, [x5, #0x20]
    str q22, [x5, #0x30]
    str q16, [x4, #0]
    str q17, [x4, #0x10]
    str q18, [x4, #0x20]
    str q19, [x4, #0x30]
    str q23, [x3, #0]
    str q28, [x3, #0x10]
    str q29, [x3, #0x20]
    str q30, [x3, #0x30]
    str q24, [x2, #0]
    str q25, [x2, #0x10]
    str q26, [x2, #0x20]
    str q27, [x2, #0x30]
KAI_ASM_LABEL(label_282)  // Height 6: Writeback done
    subs x11, x11, #0x10
    bgt label_237
    add x16, x16, #0x6
    cmp x16, x15
    blt label_1
KAI_ASM_LABEL(label_283)  // Exit
    add SP, SP, #0x40
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_hybrid_u8s8s32_mmla_6x16)

    KAI_ASM_END
