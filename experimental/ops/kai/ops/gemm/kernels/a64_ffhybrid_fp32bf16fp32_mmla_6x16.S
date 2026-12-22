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

    KAI_ASM_CODE(a64_ffhybrid_fp32bf16fp32_mmla_6x16)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_ffhybrid_fp32bf16fp32_mmla_6x16)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_ffhybrid_fp32bf16fp32_mmla_6x16)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_ffhybrid_fp32bf16fp32_mmla_6x16)
    stp x19, x20, [sp, -96]!
    str x21, [sp, 16]
    stp d8, d9, [sp, 24]
    stp d10, d11, [sp, 40]
    stp d12, d13, [sp, 56]
    stp d14, d15, [sp, 72]
    mov x9, #0xff800000
    mov x8, #0x7f800000
    mov x7, #0x3f800000
    sub SP, SP, #0x40
    mov x21, #0
    ldr x6, [x0, #0x40]
    ldr w5, [x0, #0x94]
    ldr w1, [x0, #0xa8]
    ldr w3, [x0, #0xac]
    ldr w2, [x0, #0x90]
    ldr x4, [x0, #0x18]
    cmp x6, #0
    csel x5, x5, XZR, EQ
    ldr x20, [x0, #0]
    tst w5, #0x7fffffff
    cset x19, NE
    cmp x1, x9
    cset x1, NE
    cmp x3, x8
    cset x3, NE
    cmp x2, x7
    orr x19, x19, x1, LSL #1
    cset x2, NE
    cmp x4, #0
    cset x1, NE
    orr x19, x19, x3, LSL #1
    orr x19, x19, x2, LSL #1
    orr x19, x19, x1, LSL #3
KAI_ASM_LABEL(label_1)  // Row loop
    sub x1, x20, x21
    cmp x1, #0x6
    bge label_226
    cmp x1, #0x4
    bgt label_181
    beq label_136
    cmp x1, #0x2
    bgt label_91
    beq label_46
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_2)  // Height 1: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0xc
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_3
    cmp x15, #0x8
    mov x9, x12
    bgt label_3
    cmp x15, #0x4
    mov x10, x12
    bgt label_3
    mov x11, x12
KAI_ASM_LABEL(label_3)  // Height 1: B setup done
    cbz x13, label_11
    cmp x15, #0x10
    bge label_9
    cbnz x21, label_8
    mov x2, x15
    mov x1, SP
    cmp x2, #0x4
    blt label_5
KAI_ASM_LABEL(label_4)  // Height 1: Partial bias load: vector loop
    ld1 { v16.4s }, [x13], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_4
KAI_ASM_LABEL(label_5)  // Height 1: Partial bias load: vector loop skip
    cbz x2, label_7
KAI_ASM_LABEL(label_6)  // Height 1: Partial bias load: element loop
    ldr s16, [x13], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_6
KAI_ASM_LABEL(label_7)  // Height 1: Partial bias load: element loop skip
KAI_ASM_LABEL(label_8)  // Height 1: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_10
KAI_ASM_LABEL(label_9)  // Height 1: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_10)  // Height 1: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
    zip2 v12.2d, v8.2d, v8.2d
    zip1 v8.2d, v8.2d, v8.2d
    zip2 v13.2d, v9.2d, v9.2d
    zip1 v9.2d, v9.2d, v9.2d
    zip2 v14.2d, v10.2d, v10.2d
    zip1 v10.2d, v10.2d, v10.2d
    zip2 v15.2d, v11.2d, v11.2d
    zip1 v11.2d, v11.2d, v11.2d
    b label_24
KAI_ASM_LABEL(label_11)  // Height 1: no bias
    tbz x19, #0, label_23
    cmp x15, #0x10
    bge label_20
    tbz x15, #3, label_15
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v10.4s }, [x16], #0x10
    tbz x15, #2, label_13
    ld1 { v11.4s }, [x16], #0x10
    tbz x15, #1, label_12
    ldr d16, [x16], #0x8
    mov x1, #0x38
    tbz x15, #0, label_19
    ld1 { v16.s }[2], [x16]
    b label_19
KAI_ASM_LABEL(label_12)  // Height 1: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x15, #0, label_19
    ldr s16, [x16, #0]
    b label_19
KAI_ASM_LABEL(label_13)  // Height 1: Partial accumulate: partial_1_8
    tbz x15, #1, label_14
    ldr d11, [x16], #0x8
    mov x1, #0x28
    tbz x15, #0, label_19
    ld1 { v11.s }[2], [x16]
    b label_19
KAI_ASM_LABEL(label_14)  // Height 1: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x15, #0, label_19
    ldr s11, [x16, #0]
    b label_19
KAI_ASM_LABEL(label_15)  // Height 1: Partial accumulate: partial_2_0
    tbz x15, #2, label_17
    ld1 { v9.4s }, [x16], #0x10
    tbz x15, #1, label_16
    ldr d10, [x16], #0x8
    mov x1, #0x18
    tbz x15, #0, label_19
    ld1 { v10.s }[2], [x16]
    b label_19
KAI_ASM_LABEL(label_16)  // Height 1: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x15, #0, label_19
    ldr s10, [x16, #0]
    b label_19
KAI_ASM_LABEL(label_17)  // Height 1: Partial accumulate: partial_1_0
    tbz x15, #1, label_18
    ldr d9, [x16], #0x8
    mov x1, #0x8
    tbz x15, #0, label_19
    ld1 { v9.s }[2], [x16]
    b label_19
KAI_ASM_LABEL(label_18)  // Height 1: Partial accumulate: partial_0_0
    ldr s9, [x16, #0]
    mov x1, #0
KAI_ASM_LABEL(label_19)  // Height 1: Partial accumulate: Done
    sub x16, x16, x1
    b label_21
KAI_ASM_LABEL(label_20)  // Height 1: full accumulate
    ldr q9, [x16, #0]
    ldr q10, [x16, #0x10]
    ldr q11, [x16, #0x20]
    ldr q16, [x16, #0x30]
KAI_ASM_LABEL(label_21)  // Height 1: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v6.4s, v6.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    zip1 v8.2d, v9.2d, v12.2d
    zip2 v12.2d, v9.2d, v12.2d
    zip1 v9.2d, v10.2d, v13.2d
    zip2 v13.2d, v10.2d, v13.2d
    zip1 v10.2d, v11.2d, v14.2d
    zip2 v14.2d, v11.2d, v14.2d
    zip1 v11.2d, v16.2d, v15.2d
    zip2 v15.2d, v16.2d, v15.2d
    b label_24
KAI_ASM_LABEL(label_23)  // Height 1: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
KAI_ASM_LABEL(label_24)  // Height 1: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_25
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    b label_27
KAI_ASM_LABEL(label_25)  // Height 1: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_26)  // Height 1: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    cbnz x17, label_27
    add x8, x8, x3, LSL #2
KAI_ASM_LABEL(label_27)  // Height 1: input setup done
    cmp x7, #0x4
    blt label_30
    ld1 { v0.4s }, [x8], #0x10
    ldr q6, [x12, #0]
    cmp x7, #0x8
    ldr q7, [x12, #0x10]
    blt label_29
KAI_ASM_LABEL(label_28)  // Height 1: Multiply loop: Main loop head
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    cmp x7, #0x8
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    ldr q6, [x12, #0]
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    ld1 { v0.4s }, [x8], #0x10
    ldr q7, [x12, #0x10]
    bge label_28
KAI_ASM_LABEL(label_29)  // Height 1: Multiply loop: Single iteration only
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
KAI_ASM_LABEL(label_30)  // Height 1: Multiply loop: Main loop skip
    cbz x7, label_33
    cbz x7, label_33
    tbz x7, #1, label_31
    ldr d0, [x8], #0x8
    tbz x7, #0, label_32
    ld1 { v0.s }[2], [x8]
    b label_32
KAI_ASM_LABEL(label_31)  // Height 1: Multiply loop: Ragged operand read: partial_0_0
    ldr s0, [x8, #0]
KAI_ASM_LABEL(label_32)  // Height 1: Multiply loop: Ragged operand read: Done
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    add x12, x12, #0x20
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
KAI_ASM_LABEL(label_33)  // Height 1: Multiply loop: No odd multiplies
    tbz x19, #3, label_34
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_26
KAI_ASM_LABEL(label_34)  // Height 1: no string loop
    uzp1 v8.2d, v8.2d, v12.2d
    uzp1 v9.2d, v9.2d, v13.2d
    uzp1 v10.2d, v10.2d, v14.2d
    uzp1 v11.2d, v11.2d, v15.2d
    tbz x19, #1, label_35
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v1.4s }, [x2]
    ld1r { v0.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v1.4s
    fmul v9.4s, v9.4s, v1.4s
    fmul v10.4s, v10.4s, v1.4s
    fmul v11.4s, v11.4s, v1.4s
    fmin v8.4s, v8.4s, v0.4s
    fmin v9.4s, v9.4s, v0.4s
    fmin v10.4s, v10.4s, v0.4s
    fmin v11.4s, v11.4s, v0.4s
    fmax v8.4s, v8.4s, v16.4s
    fmax v9.4s, v9.4s, v16.4s
    fmax v10.4s, v10.4s, v16.4s
    fmax v11.4s, v11.4s, v16.4s
KAI_ASM_LABEL(label_35)  // Height 1: No activation
    cmp x15, #0x10
    bge label_44
    tbz x15, #3, label_39
    st1 { v8.4s }, [x16], #0x10
    st1 { v9.4s }, [x16], #0x10
    tbz x15, #2, label_37
    st1 { v10.4s }, [x16], #0x10
    tbz x15, #1, label_36
    str d11, [x16], #0x8
    tbz x15, #0, label_43
    st1 { v11.s }[2], [x16]
    b label_43
KAI_ASM_LABEL(label_36)  // Height 1: Partial direct writeback: partial_0_12
    tbz x15, #0, label_43
    str s11, [x16, #0]
    b label_43
KAI_ASM_LABEL(label_37)  // Height 1: Partial direct writeback: partial_1_8
    tbz x15, #1, label_38
    str d10, [x16], #0x8
    tbz x15, #0, label_43
    st1 { v10.s }[2], [x16]
    b label_43
KAI_ASM_LABEL(label_38)  // Height 1: Partial direct writeback: partial_0_8
    tbz x15, #0, label_43
    str s10, [x16, #0]
    b label_43
KAI_ASM_LABEL(label_39)  // Height 1: Partial direct writeback: partial_2_0
    tbz x15, #2, label_41
    st1 { v8.4s }, [x16], #0x10
    tbz x15, #1, label_40
    str d9, [x16], #0x8
    tbz x15, #0, label_43
    st1 { v9.s }[2], [x16]
    b label_43
KAI_ASM_LABEL(label_40)  // Height 1: Partial direct writeback: partial_0_4
    tbz x15, #0, label_43
    str s9, [x16, #0]
    b label_43
KAI_ASM_LABEL(label_41)  // Height 1: Partial direct writeback: partial_1_0
    tbz x15, #1, label_42
    str d8, [x16], #0x8
    tbz x15, #0, label_43
    st1 { v8.s }[2], [x16]
    b label_43
KAI_ASM_LABEL(label_42)  // Height 1: Partial direct writeback: partial_0_0
    str s8, [x16, #0]
KAI_ASM_LABEL(label_43)  // Height 1: Partial direct writeback: Done
    b label_45
KAI_ASM_LABEL(label_44)  // Height 1: Full writeback
    str q8, [x16, #0]
    str q9, [x16, #0x10]
    str q10, [x16, #0x20]
    str q11, [x16, #0x30]
    add x16, x16, #0x40
KAI_ASM_LABEL(label_45)  // Height 1: Writeback done
    subs x15, x15, #0x10
    bgt label_2
    b label_271
KAI_ASM_LABEL(label_46)  // Height 2
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_47)  // Height 2: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0xc
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_48
    cmp x15, #0x8
    mov x9, x12
    bgt label_48
    cmp x15, #0x4
    mov x10, x12
    bgt label_48
    mov x11, x12
KAI_ASM_LABEL(label_48)  // Height 2: B setup done
    cbz x13, label_56
    cmp x15, #0x10
    bge label_54
    cbnz x21, label_53
    mov x2, x15
    mov x1, SP
    cmp x2, #0x4
    blt label_50
KAI_ASM_LABEL(label_49)  // Height 2: Partial bias load: vector loop
    ld1 { v16.4s }, [x13], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_49
KAI_ASM_LABEL(label_50)  // Height 2: Partial bias load: vector loop skip
    cbz x2, label_52
KAI_ASM_LABEL(label_51)  // Height 2: Partial bias load: element loop
    ldr s16, [x13], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_51
KAI_ASM_LABEL(label_52)  // Height 2: Partial bias load: element loop skip
KAI_ASM_LABEL(label_53)  // Height 2: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_55
KAI_ASM_LABEL(label_54)  // Height 2: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_55)  // Height 2: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
    zip2 v12.2d, v8.2d, v8.2d
    zip1 v8.2d, v8.2d, v8.2d
    zip2 v13.2d, v9.2d, v9.2d
    zip1 v9.2d, v9.2d, v9.2d
    zip2 v14.2d, v10.2d, v10.2d
    zip1 v10.2d, v10.2d, v10.2d
    zip2 v15.2d, v11.2d, v11.2d
    zip1 v11.2d, v11.2d, v11.2d
    b label_69
KAI_ASM_LABEL(label_56)  // Height 2: no bias
    tbz x19, #0, label_68
    ldr x1, [x0, #0x58]
    cmp x15, #0x10
    add x7, x16, x1
    bge label_65
    tbz x15, #3, label_60
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v10.4s }, [x16], #0x10
    ld1 { v13.4s }, [x7], #0x10
    tbz x15, #2, label_58
    ld1 { v11.4s }, [x16], #0x10
    ld1 { v14.4s }, [x7], #0x10
    tbz x15, #1, label_57
    ldr d16, [x16], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    tbz x15, #0, label_64
    ld1 { v16.s }[2], [x16]
    ld1 { v15.s }[2], [x7]
    b label_64
KAI_ASM_LABEL(label_57)  // Height 2: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x15, #0, label_64
    ldr s16, [x16, #0]
    ldr s15, [x7, #0]
    b label_64
KAI_ASM_LABEL(label_58)  // Height 2: Partial accumulate: partial_1_8
    tbz x15, #1, label_59
    ldr d11, [x16], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    tbz x15, #0, label_64
    ld1 { v11.s }[2], [x16]
    ld1 { v14.s }[2], [x7]
    b label_64
KAI_ASM_LABEL(label_59)  // Height 2: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x15, #0, label_64
    ldr s11, [x16, #0]
    ldr s14, [x7, #0]
    b label_64
KAI_ASM_LABEL(label_60)  // Height 2: Partial accumulate: partial_2_0
    tbz x15, #2, label_62
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    tbz x15, #1, label_61
    ldr d10, [x16], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    tbz x15, #0, label_64
    ld1 { v10.s }[2], [x16]
    ld1 { v13.s }[2], [x7]
    b label_64
KAI_ASM_LABEL(label_61)  // Height 2: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x15, #0, label_64
    ldr s10, [x16, #0]
    ldr s13, [x7, #0]
    b label_64
KAI_ASM_LABEL(label_62)  // Height 2: Partial accumulate: partial_1_0
    tbz x15, #1, label_63
    ldr d9, [x16], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    tbz x15, #0, label_64
    ld1 { v9.s }[2], [x16]
    ld1 { v12.s }[2], [x7]
    b label_64
KAI_ASM_LABEL(label_63)  // Height 2: Partial accumulate: partial_0_0
    ldr s9, [x16, #0]
    ldr s12, [x7, #0]
    mov x1, #0
KAI_ASM_LABEL(label_64)  // Height 2: Partial accumulate: Done
    sub x16, x16, x1
    b label_66
KAI_ASM_LABEL(label_65)  // Height 2: full accumulate
    ldr q9, [x16, #0]
    ldr q10, [x16, #0x10]
    ldr q11, [x16, #0x20]
    ldr q16, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
KAI_ASM_LABEL(label_66)  // Height 2: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    zip1 v8.2d, v9.2d, v12.2d
    zip2 v12.2d, v9.2d, v12.2d
    zip1 v9.2d, v10.2d, v13.2d
    zip2 v13.2d, v10.2d, v13.2d
    zip1 v10.2d, v11.2d, v14.2d
    zip2 v14.2d, v11.2d, v14.2d
    zip1 v11.2d, v16.2d, v15.2d
    zip2 v15.2d, v16.2d, v15.2d
    b label_69
KAI_ASM_LABEL(label_68)  // Height 2: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
KAI_ASM_LABEL(label_69)  // Height 2: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_70
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    b label_72
KAI_ASM_LABEL(label_70)  // Height 2: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_71)  // Height 2: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    cbnz x17, label_72
    add x8, x8, x3, LSL #2
    add x6, x6, x3, LSL #2
KAI_ASM_LABEL(label_72)  // Height 2: input setup done
    cmp x7, #0x4
    blt label_75
    ld1 { v0.4s }, [x8], #0x10
    ld1 { v1.4s }, [x6], #0x10
    cmp x7, #0x8
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    blt label_74
KAI_ASM_LABEL(label_73)  // Height 2: Multiply loop: Main loop head
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    cmp x7, #0x8
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    ld1 { v1.4s }, [x6], #0x10
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    ldr q6, [x12, #0]
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    ld1 { v0.4s }, [x8], #0x10
    ldr q7, [x12, #0x10]
    bge label_73
KAI_ASM_LABEL(label_74)  // Height 2: Multiply loop: Single iteration only
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
KAI_ASM_LABEL(label_75)  // Height 2: Multiply loop: Main loop skip
    cbz x7, label_78
    cbz x7, label_78
    tbz x7, #1, label_76
    ldr d0, [x8], #0x8
    ldr d1, [x6], #0x8
    tbz x7, #0, label_77
    ld1 { v0.s }[2], [x8]
    ld1 { v1.s }[2], [x6]
    b label_77
KAI_ASM_LABEL(label_76)  // Height 2: Multiply loop: Ragged operand read: partial_0_0
    ldr s0, [x8, #0]
    ldr s1, [x6, #0]
KAI_ASM_LABEL(label_77)  // Height 2: Multiply loop: Ragged operand read: Done
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    add x12, x12, #0x20
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
KAI_ASM_LABEL(label_78)  // Height 2: Multiply loop: No odd multiplies
    tbz x19, #3, label_79
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_71
KAI_ASM_LABEL(label_79)  // Height 2: no string loop
    ldr x1, [x0, #0x58]
    uzp1 v6.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    add x7, x16, x1
    tbz x19, #1, label_80
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v1.4s }, [x2]
    ld1r { v0.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v16.4s }, [x1]
    fmul v6.4s, v6.4s, v1.4s
    fmul v12.4s, v12.4s, v1.4s
    fmul v13.4s, v13.4s, v1.4s
    fmul v14.4s, v14.4s, v1.4s
    fmul v8.4s, v8.4s, v1.4s
    fmul v9.4s, v9.4s, v1.4s
    fmul v10.4s, v10.4s, v1.4s
    fmul v11.4s, v11.4s, v1.4s
    fmin v6.4s, v6.4s, v0.4s
    fmin v12.4s, v12.4s, v0.4s
    fmin v13.4s, v13.4s, v0.4s
    fmin v14.4s, v14.4s, v0.4s
    fmin v8.4s, v8.4s, v0.4s
    fmin v9.4s, v9.4s, v0.4s
    fmin v10.4s, v10.4s, v0.4s
    fmin v11.4s, v11.4s, v0.4s
    fmax v6.4s, v6.4s, v16.4s
    fmax v12.4s, v12.4s, v16.4s
    fmax v13.4s, v13.4s, v16.4s
    fmax v14.4s, v14.4s, v16.4s
    fmax v8.4s, v8.4s, v16.4s
    fmax v9.4s, v9.4s, v16.4s
    fmax v10.4s, v10.4s, v16.4s
    fmax v11.4s, v11.4s, v16.4s
KAI_ASM_LABEL(label_80)  // Height 2: No activation
    cmp x15, #0x10
    bge label_89
    tbz x15, #3, label_84
    st1 { v6.4s }, [x16], #0x10
    st1 { v12.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    st1 { v9.4s }, [x7], #0x10
    tbz x15, #2, label_82
    st1 { v13.4s }, [x16], #0x10
    st1 { v10.4s }, [x7], #0x10
    tbz x15, #1, label_81
    str d14, [x16], #0x8
    str d11, [x7], #0x8
    tbz x15, #0, label_88
    st1 { v14.s }[2], [x16]
    st1 { v11.s }[2], [x7]
    b label_88
KAI_ASM_LABEL(label_81)  // Height 2: Partial direct writeback: partial_0_12
    tbz x15, #0, label_88
    str s14, [x16, #0]
    str s11, [x7, #0]
    b label_88
KAI_ASM_LABEL(label_82)  // Height 2: Partial direct writeback: partial_1_8
    tbz x15, #1, label_83
    str d13, [x16], #0x8
    str d10, [x7], #0x8
    tbz x15, #0, label_88
    st1 { v13.s }[2], [x16]
    st1 { v10.s }[2], [x7]
    b label_88
KAI_ASM_LABEL(label_83)  // Height 2: Partial direct writeback: partial_0_8
    tbz x15, #0, label_88
    str s13, [x16, #0]
    str s10, [x7, #0]
    b label_88
KAI_ASM_LABEL(label_84)  // Height 2: Partial direct writeback: partial_2_0
    tbz x15, #2, label_86
    st1 { v6.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    tbz x15, #1, label_85
    str d12, [x16], #0x8
    str d9, [x7], #0x8
    tbz x15, #0, label_88
    st1 { v12.s }[2], [x16]
    st1 { v9.s }[2], [x7]
    b label_88
KAI_ASM_LABEL(label_85)  // Height 2: Partial direct writeback: partial_0_4
    tbz x15, #0, label_88
    str s12, [x16, #0]
    str s9, [x7, #0]
    b label_88
KAI_ASM_LABEL(label_86)  // Height 2: Partial direct writeback: partial_1_0
    tbz x15, #1, label_87
    str d6, [x16], #0x8
    str d8, [x7], #0x8
    tbz x15, #0, label_88
    st1 { v6.s }[2], [x16]
    st1 { v8.s }[2], [x7]
    b label_88
KAI_ASM_LABEL(label_87)  // Height 2: Partial direct writeback: partial_0_0
    str s6, [x16, #0]
    str s8, [x7, #0]
KAI_ASM_LABEL(label_88)  // Height 2: Partial direct writeback: Done
    b label_90
KAI_ASM_LABEL(label_89)  // Height 2: Full writeback
    str q6, [x16, #0]
    str q12, [x16, #0x10]
    str q13, [x16, #0x20]
    str q14, [x16, #0x30]
    add x16, x16, #0x40
    str q8, [x7, #0]
    str q9, [x7, #0x10]
    str q10, [x7, #0x20]
    str q11, [x7, #0x30]
KAI_ASM_LABEL(label_90)  // Height 2: Writeback done
    subs x15, x15, #0x10
    bgt label_47
    b label_271
KAI_ASM_LABEL(label_91)  // Height 3
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_92)  // Height 3: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0xc
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_93
    cmp x15, #0x8
    mov x9, x12
    bgt label_93
    cmp x15, #0x4
    mov x10, x12
    bgt label_93
    mov x11, x12
KAI_ASM_LABEL(label_93)  // Height 3: B setup done
    cbz x13, label_101
    cmp x15, #0x10
    bge label_99
    cbnz x21, label_98
    mov x2, x15
    mov x1, SP
    cmp x2, #0x4
    blt label_95
KAI_ASM_LABEL(label_94)  // Height 3: Partial bias load: vector loop
    ld1 { v16.4s }, [x13], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_94
KAI_ASM_LABEL(label_95)  // Height 3: Partial bias load: vector loop skip
    cbz x2, label_97
KAI_ASM_LABEL(label_96)  // Height 3: Partial bias load: element loop
    ldr s16, [x13], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_96
KAI_ASM_LABEL(label_97)  // Height 3: Partial bias load: element loop skip
KAI_ASM_LABEL(label_98)  // Height 3: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_100
KAI_ASM_LABEL(label_99)  // Height 3: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_100)  // Height 3: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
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
    b label_114
KAI_ASM_LABEL(label_101)  // Height 3: no bias
    tbz x19, #0, label_113
    ldr x1, [x0, #0x58]
    cmp x15, #0x10
    add x7, x16, x1
    add x6, x7, x1
    bge label_110
    tbz x15, #3, label_105
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v10.4s }, [x16], #0x10
    ld1 { v13.4s }, [x7], #0x10
    ld1 { v18.4s }, [x6], #0x10
    tbz x15, #2, label_103
    ld1 { v11.4s }, [x16], #0x10
    ld1 { v14.4s }, [x7], #0x10
    ld1 { v19.4s }, [x6], #0x10
    tbz x15, #1, label_102
    ldr d16, [x16], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    ldr d24, [x6], #0x8
    tbz x15, #0, label_109
    ld1 { v16.s }[2], [x16]
    ld1 { v15.s }[2], [x7]
    ld1 { v24.s }[2], [x6]
    b label_109
KAI_ASM_LABEL(label_102)  // Height 3: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x15, #0, label_109
    ldr s16, [x16, #0]
    ldr s15, [x7, #0]
    ldr s24, [x6, #0]
    b label_109
KAI_ASM_LABEL(label_103)  // Height 3: Partial accumulate: partial_1_8
    tbz x15, #1, label_104
    ldr d11, [x16], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    ldr d19, [x6], #0x8
    tbz x15, #0, label_109
    ld1 { v11.s }[2], [x16]
    ld1 { v14.s }[2], [x7]
    ld1 { v19.s }[2], [x6]
    b label_109
KAI_ASM_LABEL(label_104)  // Height 3: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x15, #0, label_109
    ldr s11, [x16, #0]
    ldr s14, [x7, #0]
    ldr s19, [x6, #0]
    b label_109
KAI_ASM_LABEL(label_105)  // Height 3: Partial accumulate: partial_2_0
    tbz x15, #2, label_107
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    tbz x15, #1, label_106
    ldr d10, [x16], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    ldr d18, [x6], #0x8
    tbz x15, #0, label_109
    ld1 { v10.s }[2], [x16]
    ld1 { v13.s }[2], [x7]
    ld1 { v18.s }[2], [x6]
    b label_109
KAI_ASM_LABEL(label_106)  // Height 3: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x15, #0, label_109
    ldr s10, [x16, #0]
    ldr s13, [x7, #0]
    ldr s18, [x6, #0]
    b label_109
KAI_ASM_LABEL(label_107)  // Height 3: Partial accumulate: partial_1_0
    tbz x15, #1, label_108
    ldr d9, [x16], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    ldr d17, [x6], #0x8
    tbz x15, #0, label_109
    ld1 { v9.s }[2], [x16]
    ld1 { v12.s }[2], [x7]
    ld1 { v17.s }[2], [x6]
    b label_109
KAI_ASM_LABEL(label_108)  // Height 3: Partial accumulate: partial_0_0
    ldr s9, [x16, #0]
    ldr s12, [x7, #0]
    mov x1, #0
    ldr s17, [x6, #0]
KAI_ASM_LABEL(label_109)  // Height 3: Partial accumulate: Done
    sub x16, x16, x1
    b label_111
KAI_ASM_LABEL(label_110)  // Height 3: full accumulate
    ldr q9, [x16, #0]
    ldr q10, [x16, #0x10]
    ldr q11, [x16, #0x20]
    ldr q16, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q17, [x6, #0]
    ldr q18, [x6, #0x10]
    ldr q19, [x6, #0x20]
    ldr q24, [x6, #0x30]
KAI_ASM_LABEL(label_111)  // Height 3: Apply scale
    add x1, x0, #0x94
    ld1r { v20.4s }, [x1]
    fmul v9.4s, v9.4s, v20.4s
    fmul v10.4s, v10.4s, v20.4s
    fmul v11.4s, v11.4s, v20.4s
    fmul v16.4s, v16.4s, v20.4s
    fmul v12.4s, v12.4s, v20.4s
    fmul v13.4s, v13.4s, v20.4s
    fmul v14.4s, v14.4s, v20.4s
    fmul v15.4s, v15.4s, v20.4s
    fmul v17.4s, v17.4s, v20.4s
    fmul v18.4s, v18.4s, v20.4s
    fmul v19.4s, v19.4s, v20.4s
    fmul v24.4s, v24.4s, v20.4s
    fmul v25.4s, v25.4s, v20.4s
    fmul v26.4s, v26.4s, v20.4s
    fmul v27.4s, v27.4s, v20.4s
    fmul v28.4s, v28.4s, v20.4s
    fmul v29.4s, v29.4s, v20.4s
    fmul v30.4s, v30.4s, v20.4s
    fmul v31.4s, v31.4s, v20.4s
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
    b label_114
KAI_ASM_LABEL(label_113)  // Height 3: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
    movi v16.16b, #0
    movi v17.16b, #0
    movi v18.16b, #0
    movi v19.16b, #0
    movi v20.16b, #0
    movi v21.16b, #0
    movi v22.16b, #0
    movi v23.16b, #0
KAI_ASM_LABEL(label_114)  // Height 3: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_115
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    b label_117
KAI_ASM_LABEL(label_115)  // Height 3: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_116)  // Height 3: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    cbnz x17, label_117
    add x8, x8, x3, LSL #2
    add x6, x6, x3, LSL #2
    add x5, x5, x3, LSL #2
KAI_ASM_LABEL(label_117)  // Height 3: input setup done
    cmp x7, #0x4
    blt label_120
    ld1 { v0.4s }, [x8], #0x10
    ld1 { v1.4s }, [x6], #0x10
    cmp x7, #0x8
    ld1 { v2.4s }, [x5], #0x10
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    blt label_119
KAI_ASM_LABEL(label_118)  // Height 3: Multiply loop: Main loop head
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    cmp x7, #0x8
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    ld1 { v1.4s }, [x6], #0x10
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    ldr q6, [x12, #0]
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    ld1 { v0.4s }, [x8], #0x10
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
    ld1 { v2.4s }, [x5], #0x10
    ldr q7, [x12, #0x10]
    bge label_118
KAI_ASM_LABEL(label_119)  // Height 3: Multiply loop: Single iteration only
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
KAI_ASM_LABEL(label_120)  // Height 3: Multiply loop: Main loop skip
    cbz x7, label_123
    cbz x7, label_123
    tbz x7, #1, label_121
    ldr d0, [x8], #0x8
    ldr d1, [x6], #0x8
    ldr d2, [x5], #0x8
    tbz x7, #0, label_122
    ld1 { v0.s }[2], [x8]
    ld1 { v1.s }[2], [x6]
    ld1 { v2.s }[2], [x5]
    b label_122
KAI_ASM_LABEL(label_121)  // Height 3: Multiply loop: Ragged operand read: partial_0_0
    ldr s0, [x8, #0]
    ldr s1, [x6, #0]
    ldr s2, [x5, #0]
KAI_ASM_LABEL(label_122)  // Height 3: Multiply loop: Ragged operand read: Done
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    add x12, x12, #0x20
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
KAI_ASM_LABEL(label_123)  // Height 3: Multiply loop: No odd multiplies
    tbz x19, #3, label_124
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_116
KAI_ASM_LABEL(label_124)  // Height 3: no string loop
    ldr x1, [x0, #0x58]
    uzp1 v6.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    add x7, x16, x1
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    add x6, x7, x1
    uzp1 v16.2d, v16.2d, v20.2d
    uzp1 v17.2d, v17.2d, v21.2d
    uzp1 v18.2d, v18.2d, v22.2d
    uzp1 v19.2d, v19.2d, v23.2d
    tbz x19, #1, label_125
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v22.4s }, [x2]
    ld1r { v21.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v20.4s }, [x1]
    fmul v6.4s, v6.4s, v22.4s
    fmul v12.4s, v12.4s, v22.4s
    fmul v13.4s, v13.4s, v22.4s
    fmul v14.4s, v14.4s, v22.4s
    fmul v8.4s, v8.4s, v22.4s
    fmul v9.4s, v9.4s, v22.4s
    fmul v10.4s, v10.4s, v22.4s
    fmul v11.4s, v11.4s, v22.4s
    fmul v16.4s, v16.4s, v22.4s
    fmul v17.4s, v17.4s, v22.4s
    fmul v18.4s, v18.4s, v22.4s
    fmul v19.4s, v19.4s, v22.4s
    fmin v6.4s, v6.4s, v21.4s
    fmin v12.4s, v12.4s, v21.4s
    fmin v13.4s, v13.4s, v21.4s
    fmin v14.4s, v14.4s, v21.4s
    fmin v8.4s, v8.4s, v21.4s
    fmin v9.4s, v9.4s, v21.4s
    fmin v10.4s, v10.4s, v21.4s
    fmin v11.4s, v11.4s, v21.4s
    fmin v16.4s, v16.4s, v21.4s
    fmin v17.4s, v17.4s, v21.4s
    fmin v18.4s, v18.4s, v21.4s
    fmin v19.4s, v19.4s, v21.4s
    fmax v6.4s, v6.4s, v20.4s
    fmax v12.4s, v12.4s, v20.4s
    fmax v13.4s, v13.4s, v20.4s
    fmax v14.4s, v14.4s, v20.4s
    fmax v8.4s, v8.4s, v20.4s
    fmax v9.4s, v9.4s, v20.4s
    fmax v10.4s, v10.4s, v20.4s
    fmax v11.4s, v11.4s, v20.4s
    fmax v16.4s, v16.4s, v20.4s
    fmax v17.4s, v17.4s, v20.4s
    fmax v18.4s, v18.4s, v20.4s
    fmax v19.4s, v19.4s, v20.4s
KAI_ASM_LABEL(label_125)  // Height 3: No activation
    cmp x15, #0x10
    bge label_134
    tbz x15, #3, label_129
    st1 { v6.4s }, [x16], #0x10
    st1 { v12.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    st1 { v9.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v17.4s }, [x6], #0x10
    tbz x15, #2, label_127
    st1 { v13.4s }, [x16], #0x10
    st1 { v10.4s }, [x7], #0x10
    st1 { v18.4s }, [x6], #0x10
    tbz x15, #1, label_126
    str d14, [x16], #0x8
    str d11, [x7], #0x8
    str d19, [x6], #0x8
    tbz x15, #0, label_133
    st1 { v14.s }[2], [x16]
    st1 { v11.s }[2], [x7]
    st1 { v19.s }[2], [x6]
    b label_133
KAI_ASM_LABEL(label_126)  // Height 3: Partial direct writeback: partial_0_12
    tbz x15, #0, label_133
    str s14, [x16, #0]
    str s11, [x7, #0]
    str s19, [x6, #0]
    b label_133
KAI_ASM_LABEL(label_127)  // Height 3: Partial direct writeback: partial_1_8
    tbz x15, #1, label_128
    str d13, [x16], #0x8
    str d10, [x7], #0x8
    str d18, [x6], #0x8
    tbz x15, #0, label_133
    st1 { v13.s }[2], [x16]
    st1 { v10.s }[2], [x7]
    st1 { v18.s }[2], [x6]
    b label_133
KAI_ASM_LABEL(label_128)  // Height 3: Partial direct writeback: partial_0_8
    tbz x15, #0, label_133
    str s13, [x16, #0]
    str s10, [x7, #0]
    str s18, [x6, #0]
    b label_133
KAI_ASM_LABEL(label_129)  // Height 3: Partial direct writeback: partial_2_0
    tbz x15, #2, label_131
    st1 { v6.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    tbz x15, #1, label_130
    str d12, [x16], #0x8
    str d9, [x7], #0x8
    str d17, [x6], #0x8
    tbz x15, #0, label_133
    st1 { v12.s }[2], [x16]
    st1 { v9.s }[2], [x7]
    st1 { v17.s }[2], [x6]
    b label_133
KAI_ASM_LABEL(label_130)  // Height 3: Partial direct writeback: partial_0_4
    tbz x15, #0, label_133
    str s12, [x16, #0]
    str s9, [x7, #0]
    str s17, [x6, #0]
    b label_133
KAI_ASM_LABEL(label_131)  // Height 3: Partial direct writeback: partial_1_0
    tbz x15, #1, label_132
    str d6, [x16], #0x8
    str d8, [x7], #0x8
    str d16, [x6], #0x8
    tbz x15, #0, label_133
    st1 { v6.s }[2], [x16]
    st1 { v8.s }[2], [x7]
    st1 { v16.s }[2], [x6]
    b label_133
KAI_ASM_LABEL(label_132)  // Height 3: Partial direct writeback: partial_0_0
    str s6, [x16, #0]
    str s8, [x7, #0]
    str s16, [x6, #0]
KAI_ASM_LABEL(label_133)  // Height 3: Partial direct writeback: Done
    b label_135
KAI_ASM_LABEL(label_134)  // Height 3: Full writeback
    str q6, [x16, #0]
    str q12, [x16, #0x10]
    str q13, [x16, #0x20]
    str q14, [x16, #0x30]
    add x16, x16, #0x40
    str q8, [x7, #0]
    str q9, [x7, #0x10]
    str q10, [x7, #0x20]
    str q11, [x7, #0x30]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q18, [x6, #0x20]
    str q19, [x6, #0x30]
KAI_ASM_LABEL(label_135)  // Height 3: Writeback done
    subs x15, x15, #0x10
    bgt label_92
    b label_271
KAI_ASM_LABEL(label_136)  // Height 4
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_137)  // Height 4: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0xc
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_138
    cmp x15, #0x8
    mov x9, x12
    bgt label_138
    cmp x15, #0x4
    mov x10, x12
    bgt label_138
    mov x11, x12
KAI_ASM_LABEL(label_138)  // Height 4: B setup done
    cbz x13, label_146
    cmp x15, #0x10
    bge label_144
    cbnz x21, label_143
    mov x2, x15
    mov x1, SP
    cmp x2, #0x4
    blt label_140
KAI_ASM_LABEL(label_139)  // Height 4: Partial bias load: vector loop
    ld1 { v16.4s }, [x13], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_139
KAI_ASM_LABEL(label_140)  // Height 4: Partial bias load: vector loop skip
    cbz x2, label_142
KAI_ASM_LABEL(label_141)  // Height 4: Partial bias load: element loop
    ldr s16, [x13], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_141
KAI_ASM_LABEL(label_142)  // Height 4: Partial bias load: element loop skip
KAI_ASM_LABEL(label_143)  // Height 4: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_145
KAI_ASM_LABEL(label_144)  // Height 4: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_145)  // Height 4: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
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
    b label_159
KAI_ASM_LABEL(label_146)  // Height 4: no bias
    tbz x19, #0, label_158
    ldr x1, [x0, #0x58]
    cmp x15, #0x10
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    bge label_155
    tbz x15, #3, label_150
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v10.4s }, [x16], #0x10
    ld1 { v13.4s }, [x7], #0x10
    ld1 { v18.4s }, [x6], #0x10
    ld1 { v21.4s }, [x5], #0x10
    tbz x15, #2, label_148
    ld1 { v11.4s }, [x16], #0x10
    ld1 { v14.4s }, [x7], #0x10
    ld1 { v19.4s }, [x6], #0x10
    ld1 { v22.4s }, [x5], #0x10
    tbz x15, #1, label_147
    ldr d16, [x16], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    ldr d24, [x6], #0x8
    ldr d23, [x5], #0x8
    tbz x15, #0, label_154
    ld1 { v16.s }[2], [x16]
    ld1 { v15.s }[2], [x7]
    ld1 { v24.s }[2], [x6]
    ld1 { v23.s }[2], [x5]
    b label_154
KAI_ASM_LABEL(label_147)  // Height 4: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x15, #0, label_154
    ldr s16, [x16, #0]
    ldr s15, [x7, #0]
    ldr s24, [x6, #0]
    ldr s23, [x5, #0]
    b label_154
KAI_ASM_LABEL(label_148)  // Height 4: Partial accumulate: partial_1_8
    tbz x15, #1, label_149
    ldr d11, [x16], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    ldr d19, [x6], #0x8
    ldr d22, [x5], #0x8
    tbz x15, #0, label_154
    ld1 { v11.s }[2], [x16]
    ld1 { v14.s }[2], [x7]
    ld1 { v19.s }[2], [x6]
    ld1 { v22.s }[2], [x5]
    b label_154
KAI_ASM_LABEL(label_149)  // Height 4: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x15, #0, label_154
    ldr s11, [x16, #0]
    ldr s14, [x7, #0]
    ldr s19, [x6, #0]
    ldr s22, [x5, #0]
    b label_154
KAI_ASM_LABEL(label_150)  // Height 4: Partial accumulate: partial_2_0
    tbz x15, #2, label_152
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    tbz x15, #1, label_151
    ldr d10, [x16], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    ldr d18, [x6], #0x8
    ldr d21, [x5], #0x8
    tbz x15, #0, label_154
    ld1 { v10.s }[2], [x16]
    ld1 { v13.s }[2], [x7]
    ld1 { v18.s }[2], [x6]
    ld1 { v21.s }[2], [x5]
    b label_154
KAI_ASM_LABEL(label_151)  // Height 4: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x15, #0, label_154
    ldr s10, [x16, #0]
    ldr s13, [x7, #0]
    ldr s18, [x6, #0]
    ldr s21, [x5, #0]
    b label_154
KAI_ASM_LABEL(label_152)  // Height 4: Partial accumulate: partial_1_0
    tbz x15, #1, label_153
    ldr d9, [x16], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    ldr d17, [x6], #0x8
    ldr d20, [x5], #0x8
    tbz x15, #0, label_154
    ld1 { v9.s }[2], [x16]
    ld1 { v12.s }[2], [x7]
    ld1 { v17.s }[2], [x6]
    ld1 { v20.s }[2], [x5]
    b label_154
KAI_ASM_LABEL(label_153)  // Height 4: Partial accumulate: partial_0_0
    ldr s9, [x16, #0]
    ldr s12, [x7, #0]
    mov x1, #0
    ldr s17, [x6, #0]
    ldr s20, [x5, #0]
KAI_ASM_LABEL(label_154)  // Height 4: Partial accumulate: Done
    sub x16, x16, x1
    b label_156
KAI_ASM_LABEL(label_155)  // Height 4: full accumulate
    ldr q9, [x16, #0]
    ldr q10, [x16, #0x10]
    ldr q11, [x16, #0x20]
    ldr q16, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q17, [x6, #0]
    ldr q18, [x6, #0x10]
    ldr q19, [x6, #0x20]
    ldr q24, [x6, #0x30]
    ldr q20, [x5, #0]
    ldr q21, [x5, #0x10]
    ldr q22, [x5, #0x20]
    ldr q23, [x5, #0x30]
KAI_ASM_LABEL(label_156)  // Height 4: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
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
    b label_159
KAI_ASM_LABEL(label_158)  // Height 4: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
    movi v16.16b, #0
    movi v17.16b, #0
    movi v18.16b, #0
    movi v19.16b, #0
    movi v20.16b, #0
    movi v21.16b, #0
    movi v22.16b, #0
    movi v23.16b, #0
KAI_ASM_LABEL(label_159)  // Height 4: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_160
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    b label_162
KAI_ASM_LABEL(label_160)  // Height 4: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_161)  // Height 4: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    cbnz x17, label_162
    add x8, x8, x3, LSL #2
    add x6, x6, x3, LSL #2
    add x5, x5, x3, LSL #2
    add x4, x4, x3, LSL #2
KAI_ASM_LABEL(label_162)  // Height 4: input setup done
    cmp x7, #0x4
    blt label_165
    ld1 { v0.4s }, [x8], #0x10
    ld1 { v2.4s }, [x5], #0x10
    cmp x7, #0x8
    ld1 { v1.4s }, [x6], #0x10
    ld1 { v3.4s }, [x4], #0x10
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    blt label_164
KAI_ASM_LABEL(label_163)  // Height 4: Multiply loop: Main loop head
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    cmp x7, #0x8
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    ld1 { v1.4s }, [x6], #0x10
    KAI_ASM_INST(0x4ea16862)  // bfcvtn2 v2.8h, v3.4s
    ld1 { v3.4s }, [x4], #0x10
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    ldr q6, [x12, #0]
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    ld1 { v0.4s }, [x8], #0x10
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
    ld1 { v2.4s }, [x5], #0x10
    ldr q7, [x12, #0x10]
    bge label_163
KAI_ASM_LABEL(label_164)  // Height 4: Multiply loop: Single iteration only
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x4ea16862)  // bfcvtn2 v2.8h, v3.4s
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
KAI_ASM_LABEL(label_165)  // Height 4: Multiply loop: Main loop skip
    cbz x7, label_168
    cbz x7, label_168
    tbz x7, #1, label_166
    ldr d0, [x8], #0x8
    ldr d1, [x6], #0x8
    ldr d2, [x5], #0x8
    ldr d3, [x4], #0x8
    tbz x7, #0, label_167
    ld1 { v0.s }[2], [x8]
    ld1 { v1.s }[2], [x6]
    ld1 { v2.s }[2], [x5]
    ld1 { v3.s }[2], [x4]
    b label_167
KAI_ASM_LABEL(label_166)  // Height 4: Multiply loop: Ragged operand read: partial_0_0
    ldr s0, [x8, #0]
    ldr s1, [x6, #0]
    ldr s2, [x5, #0]
    ldr s3, [x4, #0]
KAI_ASM_LABEL(label_167)  // Height 4: Multiply loop: Ragged operand read: Done
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    add x12, x12, #0x20
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x4ea16862)  // bfcvtn2 v2.8h, v3.4s
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
KAI_ASM_LABEL(label_168)  // Height 4: Multiply loop: No odd multiplies
    tbz x19, #3, label_169
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_161
KAI_ASM_LABEL(label_169)  // Height 4: no string loop
    ldr x1, [x0, #0x58]
    uzp1 v6.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    add x7, x16, x1
    add x6, x7, x1
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    add x5, x6, x1
    uzp1 v15.2d, v16.2d, v20.2d
    uzp2 v16.2d, v16.2d, v20.2d
    uzp1 v20.2d, v17.2d, v21.2d
    uzp2 v17.2d, v17.2d, v21.2d
    uzp1 v21.2d, v18.2d, v22.2d
    uzp2 v18.2d, v18.2d, v22.2d
    uzp1 v22.2d, v19.2d, v23.2d
    uzp2 v19.2d, v19.2d, v23.2d
    tbz x19, #1, label_170
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v0.4s }, [x2]
    ld1r { v24.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v23.4s }, [x1]
    fmul v6.4s, v6.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmin v6.4s, v6.4s, v24.4s
    fmin v12.4s, v12.4s, v24.4s
    fmin v13.4s, v13.4s, v24.4s
    fmin v14.4s, v14.4s, v24.4s
    fmin v8.4s, v8.4s, v24.4s
    fmin v9.4s, v9.4s, v24.4s
    fmin v10.4s, v10.4s, v24.4s
    fmin v11.4s, v11.4s, v24.4s
    fmin v15.4s, v15.4s, v24.4s
    fmin v20.4s, v20.4s, v24.4s
    fmin v21.4s, v21.4s, v24.4s
    fmin v22.4s, v22.4s, v24.4s
    fmin v16.4s, v16.4s, v24.4s
    fmin v17.4s, v17.4s, v24.4s
    fmin v18.4s, v18.4s, v24.4s
    fmin v19.4s, v19.4s, v24.4s
    fmax v6.4s, v6.4s, v23.4s
    fmax v12.4s, v12.4s, v23.4s
    fmax v13.4s, v13.4s, v23.4s
    fmax v14.4s, v14.4s, v23.4s
    fmax v8.4s, v8.4s, v23.4s
    fmax v9.4s, v9.4s, v23.4s
    fmax v10.4s, v10.4s, v23.4s
    fmax v11.4s, v11.4s, v23.4s
    fmax v15.4s, v15.4s, v23.4s
    fmax v20.4s, v20.4s, v23.4s
    fmax v21.4s, v21.4s, v23.4s
    fmax v22.4s, v22.4s, v23.4s
    fmax v16.4s, v16.4s, v23.4s
    fmax v17.4s, v17.4s, v23.4s
    fmax v18.4s, v18.4s, v23.4s
    fmax v19.4s, v19.4s, v23.4s
KAI_ASM_LABEL(label_170)  // Height 4: No activation
    cmp x15, #0x10
    bge label_179
    tbz x15, #3, label_174
    st1 { v6.4s }, [x16], #0x10
    st1 { v12.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    st1 { v9.4s }, [x7], #0x10
    st1 { v15.4s }, [x6], #0x10
    st1 { v20.4s }, [x6], #0x10
    st1 { v16.4s }, [x5], #0x10
    st1 { v17.4s }, [x5], #0x10
    tbz x15, #2, label_172
    st1 { v13.4s }, [x16], #0x10
    st1 { v10.4s }, [x7], #0x10
    st1 { v21.4s }, [x6], #0x10
    st1 { v18.4s }, [x5], #0x10
    tbz x15, #1, label_171
    str d14, [x16], #0x8
    str d11, [x7], #0x8
    str d22, [x6], #0x8
    str d19, [x5], #0x8
    tbz x15, #0, label_178
    st1 { v14.s }[2], [x16]
    st1 { v11.s }[2], [x7]
    st1 { v22.s }[2], [x6]
    st1 { v19.s }[2], [x5]
    b label_178
KAI_ASM_LABEL(label_171)  // Height 4: Partial direct writeback: partial_0_12
    tbz x15, #0, label_178
    str s14, [x16, #0]
    str s11, [x7, #0]
    str s22, [x6, #0]
    str s19, [x5, #0]
    b label_178
KAI_ASM_LABEL(label_172)  // Height 4: Partial direct writeback: partial_1_8
    tbz x15, #1, label_173
    str d13, [x16], #0x8
    str d10, [x7], #0x8
    str d21, [x6], #0x8
    str d18, [x5], #0x8
    tbz x15, #0, label_178
    st1 { v13.s }[2], [x16]
    st1 { v10.s }[2], [x7]
    st1 { v21.s }[2], [x6]
    st1 { v18.s }[2], [x5]
    b label_178
KAI_ASM_LABEL(label_173)  // Height 4: Partial direct writeback: partial_0_8
    tbz x15, #0, label_178
    str s13, [x16, #0]
    str s10, [x7, #0]
    str s21, [x6, #0]
    str s18, [x5, #0]
    b label_178
KAI_ASM_LABEL(label_174)  // Height 4: Partial direct writeback: partial_2_0
    tbz x15, #2, label_176
    st1 { v6.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    st1 { v15.4s }, [x6], #0x10
    st1 { v16.4s }, [x5], #0x10
    tbz x15, #1, label_175
    str d12, [x16], #0x8
    str d9, [x7], #0x8
    str d20, [x6], #0x8
    str d17, [x5], #0x8
    tbz x15, #0, label_178
    st1 { v12.s }[2], [x16]
    st1 { v9.s }[2], [x7]
    st1 { v20.s }[2], [x6]
    st1 { v17.s }[2], [x5]
    b label_178
KAI_ASM_LABEL(label_175)  // Height 4: Partial direct writeback: partial_0_4
    tbz x15, #0, label_178
    str s12, [x16, #0]
    str s9, [x7, #0]
    str s20, [x6, #0]
    str s17, [x5, #0]
    b label_178
KAI_ASM_LABEL(label_176)  // Height 4: Partial direct writeback: partial_1_0
    tbz x15, #1, label_177
    str d6, [x16], #0x8
    str d8, [x7], #0x8
    str d15, [x6], #0x8
    str d16, [x5], #0x8
    tbz x15, #0, label_178
    st1 { v6.s }[2], [x16]
    st1 { v8.s }[2], [x7]
    st1 { v15.s }[2], [x6]
    st1 { v16.s }[2], [x5]
    b label_178
KAI_ASM_LABEL(label_177)  // Height 4: Partial direct writeback: partial_0_0
    str s6, [x16, #0]
    str s8, [x7, #0]
    str s15, [x6, #0]
    str s16, [x5, #0]
KAI_ASM_LABEL(label_178)  // Height 4: Partial direct writeback: Done
    b label_180
KAI_ASM_LABEL(label_179)  // Height 4: Full writeback
    str q6, [x16, #0]
    str q12, [x16, #0x10]
    str q13, [x16, #0x20]
    str q14, [x16, #0x30]
    add x16, x16, #0x40
    str q8, [x7, #0]
    str q9, [x7, #0x10]
    str q10, [x7, #0x20]
    str q11, [x7, #0x30]
    str q15, [x6, #0]
    str q20, [x6, #0x10]
    str q21, [x6, #0x20]
    str q22, [x6, #0x30]
    str q16, [x5, #0]
    str q17, [x5, #0x10]
    str q18, [x5, #0x20]
    str q19, [x5, #0x30]
KAI_ASM_LABEL(label_180)  // Height 4: Writeback done
    subs x15, x15, #0x10
    bgt label_137
    b label_271
KAI_ASM_LABEL(label_181)  // Height 5
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_182)  // Height 5: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0xc
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_183
    cmp x15, #0x8
    mov x9, x12
    bgt label_183
    cmp x15, #0x4
    mov x10, x12
    bgt label_183
    mov x11, x12
KAI_ASM_LABEL(label_183)  // Height 5: B setup done
    cbz x13, label_191
    cmp x15, #0x10
    bge label_189
    cbnz x21, label_188
    mov x2, x15
    mov x1, SP
    cmp x2, #0x4
    blt label_185
KAI_ASM_LABEL(label_184)  // Height 5: Partial bias load: vector loop
    ld1 { v16.4s }, [x13], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_184
KAI_ASM_LABEL(label_185)  // Height 5: Partial bias load: vector loop skip
    cbz x2, label_187
KAI_ASM_LABEL(label_186)  // Height 5: Partial bias load: element loop
    ldr s16, [x13], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_186
KAI_ASM_LABEL(label_187)  // Height 5: Partial bias load: element loop skip
KAI_ASM_LABEL(label_188)  // Height 5: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_190
KAI_ASM_LABEL(label_189)  // Height 5: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_190)  // Height 5: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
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
    b label_204
KAI_ASM_LABEL(label_191)  // Height 5: no bias
    tbz x19, #0, label_203
    ldr x1, [x0, #0x58]
    cmp x15, #0x10
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    bge label_200
    tbz x15, #3, label_195
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v25.4s }, [x4], #0x10
    ld1 { v10.4s }, [x16], #0x10
    ld1 { v13.4s }, [x7], #0x10
    ld1 { v18.4s }, [x6], #0x10
    ld1 { v21.4s }, [x5], #0x10
    ld1 { v26.4s }, [x4], #0x10
    tbz x15, #2, label_193
    ld1 { v11.4s }, [x16], #0x10
    ld1 { v14.4s }, [x7], #0x10
    ld1 { v19.4s }, [x6], #0x10
    ld1 { v22.4s }, [x5], #0x10
    ld1 { v27.4s }, [x4], #0x10
    tbz x15, #1, label_192
    ldr d16, [x16], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    ldr d24, [x6], #0x8
    ldr d23, [x5], #0x8
    ldr d6, [x4], #0x8
    tbz x15, #0, label_199
    ld1 { v16.s }[2], [x16]
    ld1 { v15.s }[2], [x7]
    ld1 { v24.s }[2], [x6]
    ld1 { v23.s }[2], [x5]
    ld1 { v6.s }[2], [x4]
    b label_199
KAI_ASM_LABEL(label_192)  // Height 5: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x15, #0, label_199
    ldr s16, [x16, #0]
    ldr s15, [x7, #0]
    ldr s24, [x6, #0]
    ldr s23, [x5, #0]
    ldr s6, [x4, #0]
    b label_199
KAI_ASM_LABEL(label_193)  // Height 5: Partial accumulate: partial_1_8
    tbz x15, #1, label_194
    ldr d11, [x16], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    ldr d19, [x6], #0x8
    ldr d22, [x5], #0x8
    ldr d27, [x4], #0x8
    tbz x15, #0, label_199
    ld1 { v11.s }[2], [x16]
    ld1 { v14.s }[2], [x7]
    ld1 { v19.s }[2], [x6]
    ld1 { v22.s }[2], [x5]
    ld1 { v27.s }[2], [x4]
    b label_199
KAI_ASM_LABEL(label_194)  // Height 5: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x15, #0, label_199
    ldr s11, [x16, #0]
    ldr s14, [x7, #0]
    ldr s19, [x6, #0]
    ldr s22, [x5, #0]
    ldr s27, [x4, #0]
    b label_199
KAI_ASM_LABEL(label_195)  // Height 5: Partial accumulate: partial_2_0
    tbz x15, #2, label_197
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v25.4s }, [x4], #0x10
    tbz x15, #1, label_196
    ldr d10, [x16], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    ldr d18, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d26, [x4], #0x8
    tbz x15, #0, label_199
    ld1 { v10.s }[2], [x16]
    ld1 { v13.s }[2], [x7]
    ld1 { v18.s }[2], [x6]
    ld1 { v21.s }[2], [x5]
    ld1 { v26.s }[2], [x4]
    b label_199
KAI_ASM_LABEL(label_196)  // Height 5: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x15, #0, label_199
    ldr s10, [x16, #0]
    ldr s13, [x7, #0]
    ldr s18, [x6, #0]
    ldr s21, [x5, #0]
    ldr s26, [x4, #0]
    b label_199
KAI_ASM_LABEL(label_197)  // Height 5: Partial accumulate: partial_1_0
    tbz x15, #1, label_198
    ldr d9, [x16], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    ldr d17, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d25, [x4], #0x8
    tbz x15, #0, label_199
    ld1 { v9.s }[2], [x16]
    ld1 { v12.s }[2], [x7]
    ld1 { v17.s }[2], [x6]
    ld1 { v20.s }[2], [x5]
    ld1 { v25.s }[2], [x4]
    b label_199
KAI_ASM_LABEL(label_198)  // Height 5: Partial accumulate: partial_0_0
    ldr s9, [x16, #0]
    ldr s12, [x7, #0]
    mov x1, #0
    ldr s17, [x6, #0]
    ldr s20, [x5, #0]
    ldr s25, [x4, #0]
KAI_ASM_LABEL(label_199)  // Height 5: Partial accumulate: Done
    sub x16, x16, x1
    b label_201
KAI_ASM_LABEL(label_200)  // Height 5: full accumulate
    ldr q9, [x16, #0]
    ldr q10, [x16, #0x10]
    ldr q11, [x16, #0x20]
    ldr q16, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q17, [x6, #0]
    ldr q18, [x6, #0x10]
    ldr q19, [x6, #0x20]
    ldr q24, [x6, #0x30]
    ldr q20, [x5, #0]
    ldr q21, [x5, #0x10]
    ldr q22, [x5, #0x20]
    ldr q23, [x5, #0x30]
    ldr q25, [x4, #0]
    ldr q26, [x4, #0x10]
    ldr q27, [x4, #0x20]
    ldr q6, [x4, #0x30]
KAI_ASM_LABEL(label_201)  // Height 5: Apply scale
    add x1, x0, #0x94
    ld1r { v28.4s }, [x1]
    fmul v9.4s, v9.4s, v28.4s
    fmul v10.4s, v10.4s, v28.4s
    fmul v11.4s, v11.4s, v28.4s
    fmul v16.4s, v16.4s, v28.4s
    fmul v12.4s, v12.4s, v28.4s
    fmul v13.4s, v13.4s, v28.4s
    fmul v14.4s, v14.4s, v28.4s
    fmul v15.4s, v15.4s, v28.4s
    fmul v17.4s, v17.4s, v28.4s
    fmul v18.4s, v18.4s, v28.4s
    fmul v19.4s, v19.4s, v28.4s
    fmul v24.4s, v24.4s, v28.4s
    fmul v20.4s, v20.4s, v28.4s
    fmul v21.4s, v21.4s, v28.4s
    fmul v22.4s, v22.4s, v28.4s
    fmul v23.4s, v23.4s, v28.4s
    fmul v25.4s, v25.4s, v28.4s
    fmul v26.4s, v26.4s, v28.4s
    fmul v27.4s, v27.4s, v28.4s
    fmul v6.4s, v6.4s, v28.4s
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
    b label_204
KAI_ASM_LABEL(label_203)  // Height 5: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
    movi v16.16b, #0
    movi v17.16b, #0
    movi v18.16b, #0
    movi v19.16b, #0
    movi v20.16b, #0
    movi v21.16b, #0
    movi v22.16b, #0
    movi v23.16b, #0
    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    movi v28.16b, #0
    movi v29.16b, #0
    movi v30.16b, #0
    movi v31.16b, #0
KAI_ASM_LABEL(label_204)  // Height 5: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_205
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    b label_207
KAI_ASM_LABEL(label_205)  // Height 5: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_206)  // Height 5: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    ldr x2, [x1, #0x20]
    cbnz x17, label_207
    add x8, x8, x3, LSL #2
    add x6, x6, x3, LSL #2
    add x5, x5, x3, LSL #2
    add x4, x4, x3, LSL #2
    add x2, x2, x3, LSL #2
KAI_ASM_LABEL(label_207)  // Height 5: input setup done
    cmp x7, #0x4
    blt label_210
    ld1 { v0.4s }, [x8], #0x10
    ld1 { v2.4s }, [x5], #0x10
    cmp x7, #0x8
    ld1 { v1.4s }, [x6], #0x10
    ld1 { v3.4s }, [x4], #0x10
    ld1 { v4.4s }, [x2], #0x10
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    blt label_209
KAI_ASM_LABEL(label_208)  // Height 5: Multiply loop: Main loop head
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    KAI_ASM_INST(0x0ea16884)  // bfcvtn v4.4h, v4.4s
    cmp x7, #0x8
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    ld1 { v1.4s }, [x6], #0x10
    KAI_ASM_INST(0x4ea16862)  // bfcvtn2 v2.8h, v3.4s
    ld1 { v3.4s }, [x4], #0x10
    KAI_ASM_INST(0x6e46ec98)  // bfmmla v24.4s, v4.8h, v6.8h
    KAI_ASM_INST(0x6e47ec9c)  // bfmmla v28.4s, v4.8h, v7.8h
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec99)  // bfmmla v25.4s, v4.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9d)  // bfmmla v29.4s, v4.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9a)  // bfmmla v26.4s, v4.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9e)  // bfmmla v30.4s, v4.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9b)  // bfmmla v27.4s, v4.8h, v6.8h
    ldr q6, [x12, #0]
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    ld1 { v0.4s }, [x8], #0x10
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
    ld1 { v2.4s }, [x5], #0x10
    KAI_ASM_INST(0x6e47ec9f)  // bfmmla v31.4s, v4.8h, v7.8h
    ld1 { v4.4s }, [x2], #0x10
    ldr q7, [x12, #0x10]
    bge label_208
KAI_ASM_LABEL(label_209)  // Height 5: Multiply loop: Single iteration only
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    KAI_ASM_INST(0x0ea16884)  // bfcvtn v4.4h, v4.4s
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x4ea16862)  // bfcvtn2 v2.8h, v3.4s
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e46ec98)  // bfmmla v24.4s, v4.8h, v6.8h
    KAI_ASM_INST(0x6e47ec9c)  // bfmmla v28.4s, v4.8h, v7.8h
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec99)  // bfmmla v25.4s, v4.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9d)  // bfmmla v29.4s, v4.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9a)  // bfmmla v26.4s, v4.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9e)  // bfmmla v30.4s, v4.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9b)  // bfmmla v27.4s, v4.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9f)  // bfmmla v31.4s, v4.8h, v7.8h
KAI_ASM_LABEL(label_210)  // Height 5: Multiply loop: Main loop skip
    cbz x7, label_213
    cbz x7, label_213
    tbz x7, #1, label_211
    ldr d0, [x8], #0x8
    ldr d1, [x6], #0x8
    ldr d2, [x5], #0x8
    ldr d3, [x4], #0x8
    ldr d4, [x2], #0x8
    tbz x7, #0, label_212
    ld1 { v0.s }[2], [x8]
    ld1 { v1.s }[2], [x6]
    ld1 { v2.s }[2], [x5]
    ld1 { v3.s }[2], [x4]
    ld1 { v4.s }[2], [x2]
    b label_212
KAI_ASM_LABEL(label_211)  // Height 5: Multiply loop: Ragged operand read: partial_0_0
    ldr s0, [x8, #0]
    ldr s1, [x6, #0]
    ldr s2, [x5, #0]
    ldr s3, [x4, #0]
    ldr s4, [x2, #0]
KAI_ASM_LABEL(label_212)  // Height 5: Multiply loop: Ragged operand read: Done
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    KAI_ASM_INST(0x0ea16884)  // bfcvtn v4.4h, v4.4s
    add x12, x12, #0x20
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x4ea16862)  // bfcvtn2 v2.8h, v3.4s
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec98)  // bfmmla v24.4s, v4.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9c)  // bfmmla v28.4s, v4.8h, v7.8h
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec99)  // bfmmla v25.4s, v4.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9d)  // bfmmla v29.4s, v4.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9a)  // bfmmla v26.4s, v4.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9e)  // bfmmla v30.4s, v4.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9b)  // bfmmla v27.4s, v4.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9f)  // bfmmla v31.4s, v4.8h, v7.8h
KAI_ASM_LABEL(label_213)  // Height 5: Multiply loop: No odd multiplies
    tbz x19, #3, label_214
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_206
KAI_ASM_LABEL(label_214)  // Height 5: no string loop
    ldr x1, [x0, #0x58]
    uzp1 v6.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    uzp1 v15.2d, v16.2d, v20.2d
    uzp2 v16.2d, v16.2d, v20.2d
    add x4, x5, x1
    uzp1 v20.2d, v17.2d, v21.2d
    uzp2 v17.2d, v17.2d, v21.2d
    uzp1 v21.2d, v18.2d, v22.2d
    uzp2 v18.2d, v18.2d, v22.2d
    uzp1 v22.2d, v19.2d, v23.2d
    uzp2 v19.2d, v19.2d, v23.2d
    uzp1 v24.2d, v24.2d, v28.2d
    uzp1 v25.2d, v25.2d, v29.2d
    uzp1 v26.2d, v26.2d, v30.2d
    uzp1 v27.2d, v27.2d, v31.2d
    tbz x19, #1, label_215
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v29.4s }, [x2]
    ld1r { v28.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v23.4s }, [x1]
    fmul v6.4s, v6.4s, v29.4s
    fmul v12.4s, v12.4s, v29.4s
    fmul v13.4s, v13.4s, v29.4s
    fmul v14.4s, v14.4s, v29.4s
    fmul v8.4s, v8.4s, v29.4s
    fmul v9.4s, v9.4s, v29.4s
    fmul v10.4s, v10.4s, v29.4s
    fmul v11.4s, v11.4s, v29.4s
    fmul v15.4s, v15.4s, v29.4s
    fmul v20.4s, v20.4s, v29.4s
    fmul v21.4s, v21.4s, v29.4s
    fmul v22.4s, v22.4s, v29.4s
    fmul v16.4s, v16.4s, v29.4s
    fmul v17.4s, v17.4s, v29.4s
    fmul v18.4s, v18.4s, v29.4s
    fmul v19.4s, v19.4s, v29.4s
    fmul v24.4s, v24.4s, v29.4s
    fmul v25.4s, v25.4s, v29.4s
    fmul v26.4s, v26.4s, v29.4s
    fmul v27.4s, v27.4s, v29.4s
    fmin v6.4s, v6.4s, v28.4s
    fmin v12.4s, v12.4s, v28.4s
    fmin v13.4s, v13.4s, v28.4s
    fmin v14.4s, v14.4s, v28.4s
    fmin v8.4s, v8.4s, v28.4s
    fmin v9.4s, v9.4s, v28.4s
    fmin v10.4s, v10.4s, v28.4s
    fmin v11.4s, v11.4s, v28.4s
    fmin v15.4s, v15.4s, v28.4s
    fmin v20.4s, v20.4s, v28.4s
    fmin v21.4s, v21.4s, v28.4s
    fmin v22.4s, v22.4s, v28.4s
    fmin v16.4s, v16.4s, v28.4s
    fmin v17.4s, v17.4s, v28.4s
    fmin v18.4s, v18.4s, v28.4s
    fmin v19.4s, v19.4s, v28.4s
    fmin v24.4s, v24.4s, v28.4s
    fmin v25.4s, v25.4s, v28.4s
    fmin v26.4s, v26.4s, v28.4s
    fmin v27.4s, v27.4s, v28.4s
    fmax v6.4s, v6.4s, v23.4s
    fmax v12.4s, v12.4s, v23.4s
    fmax v13.4s, v13.4s, v23.4s
    fmax v14.4s, v14.4s, v23.4s
    fmax v8.4s, v8.4s, v23.4s
    fmax v9.4s, v9.4s, v23.4s
    fmax v10.4s, v10.4s, v23.4s
    fmax v11.4s, v11.4s, v23.4s
    fmax v15.4s, v15.4s, v23.4s
    fmax v20.4s, v20.4s, v23.4s
    fmax v21.4s, v21.4s, v23.4s
    fmax v22.4s, v22.4s, v23.4s
    fmax v16.4s, v16.4s, v23.4s
    fmax v17.4s, v17.4s, v23.4s
    fmax v18.4s, v18.4s, v23.4s
    fmax v19.4s, v19.4s, v23.4s
    fmax v24.4s, v24.4s, v23.4s
    fmax v25.4s, v25.4s, v23.4s
    fmax v26.4s, v26.4s, v23.4s
    fmax v27.4s, v27.4s, v23.4s
KAI_ASM_LABEL(label_215)  // Height 5: No activation
    cmp x15, #0x10
    bge label_224
    tbz x15, #3, label_219
    st1 { v6.4s }, [x16], #0x10
    st1 { v12.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    st1 { v9.4s }, [x7], #0x10
    st1 { v15.4s }, [x6], #0x10
    st1 { v20.4s }, [x6], #0x10
    st1 { v16.4s }, [x5], #0x10
    st1 { v17.4s }, [x5], #0x10
    st1 { v24.4s }, [x4], #0x10
    st1 { v25.4s }, [x4], #0x10
    tbz x15, #2, label_217
    st1 { v13.4s }, [x16], #0x10
    st1 { v10.4s }, [x7], #0x10
    st1 { v21.4s }, [x6], #0x10
    st1 { v18.4s }, [x5], #0x10
    st1 { v26.4s }, [x4], #0x10
    tbz x15, #1, label_216
    str d14, [x16], #0x8
    str d11, [x7], #0x8
    str d22, [x6], #0x8
    str d19, [x5], #0x8
    str d27, [x4], #0x8
    tbz x15, #0, label_223
    st1 { v14.s }[2], [x16]
    st1 { v11.s }[2], [x7]
    st1 { v22.s }[2], [x6]
    st1 { v19.s }[2], [x5]
    st1 { v27.s }[2], [x4]
    b label_223
KAI_ASM_LABEL(label_216)  // Height 5: Partial direct writeback: partial_0_12
    tbz x15, #0, label_223
    str s14, [x16, #0]
    str s11, [x7, #0]
    str s22, [x6, #0]
    str s19, [x5, #0]
    str s27, [x4, #0]
    b label_223
KAI_ASM_LABEL(label_217)  // Height 5: Partial direct writeback: partial_1_8
    tbz x15, #1, label_218
    str d13, [x16], #0x8
    str d10, [x7], #0x8
    str d21, [x6], #0x8
    str d18, [x5], #0x8
    str d26, [x4], #0x8
    tbz x15, #0, label_223
    st1 { v13.s }[2], [x16]
    st1 { v10.s }[2], [x7]
    st1 { v21.s }[2], [x6]
    st1 { v18.s }[2], [x5]
    st1 { v26.s }[2], [x4]
    b label_223
KAI_ASM_LABEL(label_218)  // Height 5: Partial direct writeback: partial_0_8
    tbz x15, #0, label_223
    str s13, [x16, #0]
    str s10, [x7, #0]
    str s21, [x6, #0]
    str s18, [x5, #0]
    str s26, [x4, #0]
    b label_223
KAI_ASM_LABEL(label_219)  // Height 5: Partial direct writeback: partial_2_0
    tbz x15, #2, label_221
    st1 { v6.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    st1 { v15.4s }, [x6], #0x10
    st1 { v16.4s }, [x5], #0x10
    st1 { v24.4s }, [x4], #0x10
    tbz x15, #1, label_220
    str d12, [x16], #0x8
    str d9, [x7], #0x8
    str d20, [x6], #0x8
    str d17, [x5], #0x8
    str d25, [x4], #0x8
    tbz x15, #0, label_223
    st1 { v12.s }[2], [x16]
    st1 { v9.s }[2], [x7]
    st1 { v20.s }[2], [x6]
    st1 { v17.s }[2], [x5]
    st1 { v25.s }[2], [x4]
    b label_223
KAI_ASM_LABEL(label_220)  // Height 5: Partial direct writeback: partial_0_4
    tbz x15, #0, label_223
    str s12, [x16, #0]
    str s9, [x7, #0]
    str s20, [x6, #0]
    str s17, [x5, #0]
    str s25, [x4, #0]
    b label_223
KAI_ASM_LABEL(label_221)  // Height 5: Partial direct writeback: partial_1_0
    tbz x15, #1, label_222
    str d6, [x16], #0x8
    str d8, [x7], #0x8
    str d15, [x6], #0x8
    str d16, [x5], #0x8
    str d24, [x4], #0x8
    tbz x15, #0, label_223
    st1 { v6.s }[2], [x16]
    st1 { v8.s }[2], [x7]
    st1 { v15.s }[2], [x6]
    st1 { v16.s }[2], [x5]
    st1 { v24.s }[2], [x4]
    b label_223
KAI_ASM_LABEL(label_222)  // Height 5: Partial direct writeback: partial_0_0
    str s6, [x16, #0]
    str s8, [x7, #0]
    str s15, [x6, #0]
    str s16, [x5, #0]
    str s24, [x4, #0]
KAI_ASM_LABEL(label_223)  // Height 5: Partial direct writeback: Done
    b label_225
KAI_ASM_LABEL(label_224)  // Height 5: Full writeback
    str q6, [x16, #0]
    str q12, [x16, #0x10]
    str q13, [x16, #0x20]
    str q14, [x16, #0x30]
    add x16, x16, #0x40
    str q8, [x7, #0]
    str q9, [x7, #0x10]
    str q10, [x7, #0x20]
    str q11, [x7, #0x30]
    str q15, [x6, #0]
    str q20, [x6, #0x10]
    str q21, [x6, #0x20]
    str q22, [x6, #0x30]
    str q16, [x5, #0]
    str q17, [x5, #0x10]
    str q18, [x5, #0x20]
    str q19, [x5, #0x30]
    str q24, [x4, #0]
    str q25, [x4, #0x10]
    str q26, [x4, #0x20]
    str q27, [x4, #0x30]
KAI_ASM_LABEL(label_225)  // Height 5: Writeback done
    subs x15, x15, #0x10
    bgt label_182
    b label_271
KAI_ASM_LABEL(label_226)  // Height 6
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_227)  // Height 6: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0xc
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_228
    cmp x15, #0x8
    mov x9, x12
    bgt label_228
    cmp x15, #0x4
    mov x10, x12
    bgt label_228
    mov x11, x12
KAI_ASM_LABEL(label_228)  // Height 6: B setup done
    cbz x13, label_236
    cmp x15, #0x10
    bge label_234
    cbnz x21, label_233
    mov x2, x15
    mov x1, SP
    cmp x2, #0x4
    blt label_230
KAI_ASM_LABEL(label_229)  // Height 6: Partial bias load: vector loop
    ld1 { v16.4s }, [x13], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_229
KAI_ASM_LABEL(label_230)  // Height 6: Partial bias load: vector loop skip
    cbz x2, label_232
KAI_ASM_LABEL(label_231)  // Height 6: Partial bias load: element loop
    ldr s16, [x13], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_231
KAI_ASM_LABEL(label_232)  // Height 6: Partial bias load: element loop skip
KAI_ASM_LABEL(label_233)  // Height 6: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_235
KAI_ASM_LABEL(label_234)  // Height 6: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_235)  // Height 6: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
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
    b label_249
KAI_ASM_LABEL(label_236)  // Height 6: no bias
    tbz x19, #0, label_248
    ldr x1, [x0, #0x58]
    cmp x15, #0x10
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    bge label_245
    tbz x15, #3, label_240
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v25.4s }, [x4], #0x10
    ld1 { v28.4s }, [x3], #0x10
    ld1 { v10.4s }, [x16], #0x10
    ld1 { v13.4s }, [x7], #0x10
    ld1 { v18.4s }, [x6], #0x10
    ld1 { v21.4s }, [x5], #0x10
    ld1 { v26.4s }, [x4], #0x10
    ld1 { v29.4s }, [x3], #0x10
    tbz x15, #2, label_238
    ld1 { v11.4s }, [x16], #0x10
    ld1 { v14.4s }, [x7], #0x10
    ld1 { v19.4s }, [x6], #0x10
    ld1 { v22.4s }, [x5], #0x10
    ld1 { v27.4s }, [x4], #0x10
    ld1 { v30.4s }, [x3], #0x10
    tbz x15, #1, label_237
    ldr d16, [x16], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    ldr d24, [x6], #0x8
    ldr d23, [x5], #0x8
    ldr d6, [x4], #0x8
    ldr d31, [x3], #0x8
    tbz x15, #0, label_244
    ld1 { v16.s }[2], [x16]
    ld1 { v15.s }[2], [x7]
    ld1 { v24.s }[2], [x6]
    ld1 { v23.s }[2], [x5]
    ld1 { v6.s }[2], [x4]
    ld1 { v31.s }[2], [x3]
    b label_244
KAI_ASM_LABEL(label_237)  // Height 6: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x15, #0, label_244
    ldr s16, [x16, #0]
    ldr s15, [x7, #0]
    ldr s24, [x6, #0]
    ldr s23, [x5, #0]
    ldr s6, [x4, #0]
    ldr s31, [x3, #0]
    b label_244
KAI_ASM_LABEL(label_238)  // Height 6: Partial accumulate: partial_1_8
    tbz x15, #1, label_239
    ldr d11, [x16], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    ldr d19, [x6], #0x8
    ldr d22, [x5], #0x8
    ldr d27, [x4], #0x8
    ldr d30, [x3], #0x8
    tbz x15, #0, label_244
    ld1 { v11.s }[2], [x16]
    ld1 { v14.s }[2], [x7]
    ld1 { v19.s }[2], [x6]
    ld1 { v22.s }[2], [x5]
    ld1 { v27.s }[2], [x4]
    ld1 { v30.s }[2], [x3]
    b label_244
KAI_ASM_LABEL(label_239)  // Height 6: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x15, #0, label_244
    ldr s11, [x16, #0]
    ldr s14, [x7, #0]
    ldr s19, [x6, #0]
    ldr s22, [x5, #0]
    ldr s27, [x4, #0]
    ldr s30, [x3, #0]
    b label_244
KAI_ASM_LABEL(label_240)  // Height 6: Partial accumulate: partial_2_0
    tbz x15, #2, label_242
    ld1 { v9.4s }, [x16], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v25.4s }, [x4], #0x10
    ld1 { v28.4s }, [x3], #0x10
    tbz x15, #1, label_241
    ldr d10, [x16], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    ldr d18, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d26, [x4], #0x8
    ldr d29, [x3], #0x8
    tbz x15, #0, label_244
    ld1 { v10.s }[2], [x16]
    ld1 { v13.s }[2], [x7]
    ld1 { v18.s }[2], [x6]
    ld1 { v21.s }[2], [x5]
    ld1 { v26.s }[2], [x4]
    ld1 { v29.s }[2], [x3]
    b label_244
KAI_ASM_LABEL(label_241)  // Height 6: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x15, #0, label_244
    ldr s10, [x16, #0]
    ldr s13, [x7, #0]
    ldr s18, [x6, #0]
    ldr s21, [x5, #0]
    ldr s26, [x4, #0]
    ldr s29, [x3, #0]
    b label_244
KAI_ASM_LABEL(label_242)  // Height 6: Partial accumulate: partial_1_0
    tbz x15, #1, label_243
    ldr d9, [x16], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    ldr d17, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d25, [x4], #0x8
    ldr d28, [x3], #0x8
    tbz x15, #0, label_244
    ld1 { v9.s }[2], [x16]
    ld1 { v12.s }[2], [x7]
    ld1 { v17.s }[2], [x6]
    ld1 { v20.s }[2], [x5]
    ld1 { v25.s }[2], [x4]
    ld1 { v28.s }[2], [x3]
    b label_244
KAI_ASM_LABEL(label_243)  // Height 6: Partial accumulate: partial_0_0
    ldr s9, [x16, #0]
    ldr s12, [x7, #0]
    mov x1, #0
    ldr s17, [x6, #0]
    ldr s20, [x5, #0]
    ldr s25, [x4, #0]
    ldr s28, [x3, #0]
KAI_ASM_LABEL(label_244)  // Height 6: Partial accumulate: Done
    sub x16, x16, x1
    b label_246
KAI_ASM_LABEL(label_245)  // Height 6: full accumulate
    ldr q9, [x16, #0]
    ldr q10, [x16, #0x10]
    ldr q11, [x16, #0x20]
    ldr q16, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q17, [x6, #0]
    ldr q18, [x6, #0x10]
    ldr q19, [x6, #0x20]
    ldr q24, [x6, #0x30]
    ldr q20, [x5, #0]
    ldr q21, [x5, #0x10]
    ldr q22, [x5, #0x20]
    ldr q23, [x5, #0x30]
    ldr q25, [x4, #0]
    ldr q26, [x4, #0x10]
    ldr q27, [x4, #0x20]
    ldr q6, [x4, #0x30]
    ldr q28, [x3, #0]
    ldr q29, [x3, #0x10]
    ldr q30, [x3, #0x20]
    ldr q31, [x3, #0x30]
KAI_ASM_LABEL(label_246)  // Height 6: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v6.4s, v6.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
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
    b label_249
KAI_ASM_LABEL(label_248)  // Height 6: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
    movi v16.16b, #0
    movi v17.16b, #0
    movi v18.16b, #0
    movi v19.16b, #0
    movi v20.16b, #0
    movi v21.16b, #0
    movi v22.16b, #0
    movi v23.16b, #0
    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    movi v28.16b, #0
    movi v29.16b, #0
    movi v30.16b, #0
    movi v31.16b, #0
KAI_ASM_LABEL(label_249)  // Height 6: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_250
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    add x1, x2, x3
    b label_252
KAI_ASM_LABEL(label_250)  // Height 6: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_251)  // Height 6: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    ldr x2, [x1, #0x20]
    ldr x1, [x1, #0x28]
    cbnz x17, label_252
    add x8, x8, x3, LSL #2
    add x6, x6, x3, LSL #2
    add x5, x5, x3, LSL #2
    add x4, x4, x3, LSL #2
    add x2, x2, x3, LSL #2
    add x1, x1, x3, LSL #2
KAI_ASM_LABEL(label_252)  // Height 6: input setup done
    cmp x7, #0x4
    blt label_255
    ld1 { v0.4s }, [x8], #0x10
    ld1 { v2.4s }, [x5], #0x10
    cmp x7, #0x8
    ld1 { v4.4s }, [x2], #0x10
    ld1 { v1.4s }, [x6], #0x10
    ld1 { v3.4s }, [x4], #0x10
    ld1 { v5.4s }, [x1], #0x10
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    blt label_254
KAI_ASM_LABEL(label_253)  // Height 6: Multiply loop: Main loop head
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    KAI_ASM_INST(0x0ea16884)  // bfcvtn v4.4h, v4.4s
    cmp x7, #0x8
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    ld1 { v1.4s }, [x6], #0x10
    KAI_ASM_INST(0x4ea16862)  // bfcvtn2 v2.8h, v3.4s
    ld1 { v3.4s }, [x4], #0x10
    KAI_ASM_INST(0x4ea168a4)  // bfcvtn2 v4.8h, v5.4s
    ld1 { v5.4s }, [x1], #0x10
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e46ec98)  // bfmmla v24.4s, v4.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec9c)  // bfmmla v28.4s, v4.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec99)  // bfmmla v25.4s, v4.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9d)  // bfmmla v29.4s, v4.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9a)  // bfmmla v26.4s, v4.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9e)  // bfmmla v30.4s, v4.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9b)  // bfmmla v27.4s, v4.8h, v6.8h
    ldr q6, [x12, #0]
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    ld1 { v0.4s }, [x8], #0x10
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
    ld1 { v2.4s }, [x5], #0x10
    KAI_ASM_INST(0x6e47ec9f)  // bfmmla v31.4s, v4.8h, v7.8h
    ld1 { v4.4s }, [x2], #0x10
    ldr q7, [x12, #0x10]
    bge label_253
KAI_ASM_LABEL(label_254)  // Height 6: Multiply loop: Single iteration only
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    sub x7, x7, #0x4
    add x12, x12, #0x20
    KAI_ASM_INST(0x0ea16884)  // bfcvtn v4.4h, v4.4s
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x4ea16862)  // bfcvtn2 v2.8h, v3.4s
    KAI_ASM_INST(0x4ea168a4)  // bfcvtn2 v4.8h, v5.4s
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e46ec98)  // bfmmla v24.4s, v4.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec9c)  // bfmmla v28.4s, v4.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec99)  // bfmmla v25.4s, v4.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9d)  // bfmmla v29.4s, v4.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9a)  // bfmmla v26.4s, v4.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9e)  // bfmmla v30.4s, v4.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9b)  // bfmmla v27.4s, v4.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9f)  // bfmmla v31.4s, v4.8h, v7.8h
KAI_ASM_LABEL(label_255)  // Height 6: Multiply loop: Main loop skip
    cbz x7, label_258
    cbz x7, label_258
    tbz x7, #1, label_256
    ldr d0, [x8], #0x8
    ldr d1, [x6], #0x8
    ldr d2, [x5], #0x8
    ldr d3, [x4], #0x8
    ldr d4, [x2], #0x8
    ldr d5, [x1], #0x8
    tbz x7, #0, label_257
    ld1 { v0.s }[2], [x8]
    ld1 { v1.s }[2], [x6]
    ld1 { v2.s }[2], [x5]
    ld1 { v3.s }[2], [x4]
    ld1 { v4.s }[2], [x2]
    ld1 { v5.s }[2], [x1]
    b label_257
KAI_ASM_LABEL(label_256)  // Height 6: Multiply loop: Ragged operand read: partial_0_0
    ldr s0, [x8, #0]
    ldr s1, [x6, #0]
    ldr s2, [x5, #0]
    ldr s3, [x4, #0]
    ldr s4, [x2, #0]
    ldr s5, [x1, #0]
KAI_ASM_LABEL(label_257)  // Height 6: Multiply loop: Ragged operand read: Done
    ldr q6, [x12, #0]
    ldr q7, [x12, #0x10]
    KAI_ASM_INST(0x0ea16800)  // bfcvtn v0.4h, v0.4s
    KAI_ASM_INST(0x0ea16842)  // bfcvtn v2.4h, v2.4s
    KAI_ASM_INST(0x0ea16884)  // bfcvtn v4.4h, v4.4s
    add x12, x12, #0x20
    KAI_ASM_INST(0x4ea16820)  // bfcvtn2 v0.8h, v1.4s
    KAI_ASM_INST(0x4ea16862)  // bfcvtn2 v2.8h, v3.4s
    KAI_ASM_INST(0x4ea168a4)  // bfcvtn2 v4.8h, v5.4s
    KAI_ASM_INST(0x6e46ec08)  // bfmmla v8.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0c)  // bfmmla v12.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e46ec50)  // bfmmla v16.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec98)  // bfmmla v24.4s, v4.8h, v6.8h
    ldr q6, [x11, #0]
    KAI_ASM_INST(0x6e47ec54)  // bfmmla v20.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9c)  // bfmmla v28.4s, v4.8h, v7.8h
    ldr q7, [x11, #0x10]
    add x11, x11, #0x20
    KAI_ASM_INST(0x6e46ec09)  // bfmmla v9.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec51)  // bfmmla v17.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec99)  // bfmmla v25.4s, v4.8h, v6.8h
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x6e47ec0d)  // bfmmla v13.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec55)  // bfmmla v21.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9d)  // bfmmla v29.4s, v4.8h, v7.8h
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x6e46ec0a)  // bfmmla v10.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec52)  // bfmmla v18.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9a)  // bfmmla v26.4s, v4.8h, v6.8h
    ldr q6, [x9, #0]
    KAI_ASM_INST(0x6e47ec0e)  // bfmmla v14.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec56)  // bfmmla v22.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9e)  // bfmmla v30.4s, v4.8h, v7.8h
    ldr q7, [x9, #0x10]
    add x9, x9, #0x20
    KAI_ASM_INST(0x6e46ec0b)  // bfmmla v11.4s, v0.8h, v6.8h
    KAI_ASM_INST(0x6e46ec53)  // bfmmla v19.4s, v2.8h, v6.8h
    KAI_ASM_INST(0x6e46ec9b)  // bfmmla v27.4s, v4.8h, v6.8h
    KAI_ASM_INST(0x6e47ec0f)  // bfmmla v15.4s, v0.8h, v7.8h
    KAI_ASM_INST(0x6e47ec57)  // bfmmla v23.4s, v2.8h, v7.8h
    KAI_ASM_INST(0x6e47ec9f)  // bfmmla v31.4s, v4.8h, v7.8h
KAI_ASM_LABEL(label_258)  // Height 6: Multiply loop: No odd multiplies
    tbz x19, #3, label_259
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_251
KAI_ASM_LABEL(label_259)  // Height 6: no string loop
    ldr x1, [x0, #0x58]
    uzp1 v6.2d, v8.2d, v12.2d
    uzp2 v8.2d, v8.2d, v12.2d
    uzp1 v12.2d, v9.2d, v13.2d
    uzp2 v9.2d, v9.2d, v13.2d
    uzp1 v13.2d, v10.2d, v14.2d
    uzp2 v10.2d, v10.2d, v14.2d
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    uzp1 v14.2d, v11.2d, v15.2d
    uzp2 v11.2d, v11.2d, v15.2d
    add x4, x5, x1
    uzp1 v15.2d, v16.2d, v20.2d
    uzp2 v16.2d, v16.2d, v20.2d
    add x3, x4, x1
    uzp1 v20.2d, v17.2d, v21.2d
    uzp2 v17.2d, v17.2d, v21.2d
    uzp1 v21.2d, v18.2d, v22.2d
    uzp2 v18.2d, v18.2d, v22.2d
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
    tbz x19, #1, label_260
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.4s }, [x1]
    fmul v6.4s, v6.4s, v2.4s
    fmul v12.4s, v12.4s, v2.4s
    fmul v13.4s, v13.4s, v2.4s
    fmul v14.4s, v14.4s, v2.4s
    fmul v8.4s, v8.4s, v2.4s
    fmul v9.4s, v9.4s, v2.4s
    fmul v10.4s, v10.4s, v2.4s
    fmul v11.4s, v11.4s, v2.4s
    fmul v15.4s, v15.4s, v2.4s
    fmul v20.4s, v20.4s, v2.4s
    fmul v21.4s, v21.4s, v2.4s
    fmul v22.4s, v22.4s, v2.4s
    fmul v16.4s, v16.4s, v2.4s
    fmul v17.4s, v17.4s, v2.4s
    fmul v18.4s, v18.4s, v2.4s
    fmul v19.4s, v19.4s, v2.4s
    fmul v23.4s, v23.4s, v2.4s
    fmul v28.4s, v28.4s, v2.4s
    fmul v29.4s, v29.4s, v2.4s
    fmul v30.4s, v30.4s, v2.4s
    fmul v24.4s, v24.4s, v2.4s
    fmul v25.4s, v25.4s, v2.4s
    fmul v26.4s, v26.4s, v2.4s
    fmul v27.4s, v27.4s, v2.4s
    fmin v6.4s, v6.4s, v1.4s
    fmin v12.4s, v12.4s, v1.4s
    fmin v13.4s, v13.4s, v1.4s
    fmin v14.4s, v14.4s, v1.4s
    fmin v8.4s, v8.4s, v1.4s
    fmin v9.4s, v9.4s, v1.4s
    fmin v10.4s, v10.4s, v1.4s
    fmin v11.4s, v11.4s, v1.4s
    fmin v15.4s, v15.4s, v1.4s
    fmin v20.4s, v20.4s, v1.4s
    fmin v21.4s, v21.4s, v1.4s
    fmin v22.4s, v22.4s, v1.4s
    fmin v16.4s, v16.4s, v1.4s
    fmin v17.4s, v17.4s, v1.4s
    fmin v18.4s, v18.4s, v1.4s
    fmin v19.4s, v19.4s, v1.4s
    fmin v23.4s, v23.4s, v1.4s
    fmin v28.4s, v28.4s, v1.4s
    fmin v29.4s, v29.4s, v1.4s
    fmin v30.4s, v30.4s, v1.4s
    fmin v24.4s, v24.4s, v1.4s
    fmin v25.4s, v25.4s, v1.4s
    fmin v26.4s, v26.4s, v1.4s
    fmin v27.4s, v27.4s, v1.4s
    fmax v6.4s, v6.4s, v0.4s
    fmax v12.4s, v12.4s, v0.4s
    fmax v13.4s, v13.4s, v0.4s
    fmax v14.4s, v14.4s, v0.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
    fmax v15.4s, v15.4s, v0.4s
    fmax v20.4s, v20.4s, v0.4s
    fmax v21.4s, v21.4s, v0.4s
    fmax v22.4s, v22.4s, v0.4s
    fmax v16.4s, v16.4s, v0.4s
    fmax v17.4s, v17.4s, v0.4s
    fmax v18.4s, v18.4s, v0.4s
    fmax v19.4s, v19.4s, v0.4s
    fmax v23.4s, v23.4s, v0.4s
    fmax v28.4s, v28.4s, v0.4s
    fmax v29.4s, v29.4s, v0.4s
    fmax v30.4s, v30.4s, v0.4s
    fmax v24.4s, v24.4s, v0.4s
    fmax v25.4s, v25.4s, v0.4s
    fmax v26.4s, v26.4s, v0.4s
    fmax v27.4s, v27.4s, v0.4s
KAI_ASM_LABEL(label_260)  // Height 6: No activation
    cmp x15, #0x10
    bge label_269
    tbz x15, #3, label_264
    st1 { v6.4s }, [x16], #0x10
    st1 { v12.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    st1 { v9.4s }, [x7], #0x10
    st1 { v15.4s }, [x6], #0x10
    st1 { v20.4s }, [x6], #0x10
    st1 { v16.4s }, [x5], #0x10
    st1 { v17.4s }, [x5], #0x10
    st1 { v23.4s }, [x4], #0x10
    st1 { v28.4s }, [x4], #0x10
    st1 { v24.4s }, [x3], #0x10
    st1 { v25.4s }, [x3], #0x10
    tbz x15, #2, label_262
    st1 { v13.4s }, [x16], #0x10
    st1 { v10.4s }, [x7], #0x10
    st1 { v21.4s }, [x6], #0x10
    st1 { v18.4s }, [x5], #0x10
    st1 { v29.4s }, [x4], #0x10
    st1 { v26.4s }, [x3], #0x10
    tbz x15, #1, label_261
    str d14, [x16], #0x8
    str d11, [x7], #0x8
    str d22, [x6], #0x8
    str d19, [x5], #0x8
    str d30, [x4], #0x8
    str d27, [x3], #0x8
    tbz x15, #0, label_268
    st1 { v14.s }[2], [x16]
    st1 { v11.s }[2], [x7]
    st1 { v22.s }[2], [x6]
    st1 { v19.s }[2], [x5]
    st1 { v30.s }[2], [x4]
    st1 { v27.s }[2], [x3]
    b label_268
KAI_ASM_LABEL(label_261)  // Height 6: Partial direct writeback: partial_0_12
    tbz x15, #0, label_268
    str s14, [x16, #0]
    str s11, [x7, #0]
    str s22, [x6, #0]
    str s19, [x5, #0]
    str s30, [x4, #0]
    str s27, [x3, #0]
    b label_268
KAI_ASM_LABEL(label_262)  // Height 6: Partial direct writeback: partial_1_8
    tbz x15, #1, label_263
    str d13, [x16], #0x8
    str d10, [x7], #0x8
    str d21, [x6], #0x8
    str d18, [x5], #0x8
    str d29, [x4], #0x8
    str d26, [x3], #0x8
    tbz x15, #0, label_268
    st1 { v13.s }[2], [x16]
    st1 { v10.s }[2], [x7]
    st1 { v21.s }[2], [x6]
    st1 { v18.s }[2], [x5]
    st1 { v29.s }[2], [x4]
    st1 { v26.s }[2], [x3]
    b label_268
KAI_ASM_LABEL(label_263)  // Height 6: Partial direct writeback: partial_0_8
    tbz x15, #0, label_268
    str s13, [x16, #0]
    str s10, [x7, #0]
    str s21, [x6, #0]
    str s18, [x5, #0]
    str s29, [x4, #0]
    str s26, [x3, #0]
    b label_268
KAI_ASM_LABEL(label_264)  // Height 6: Partial direct writeback: partial_2_0
    tbz x15, #2, label_266
    st1 { v6.4s }, [x16], #0x10
    st1 { v8.4s }, [x7], #0x10
    st1 { v15.4s }, [x6], #0x10
    st1 { v16.4s }, [x5], #0x10
    st1 { v23.4s }, [x4], #0x10
    st1 { v24.4s }, [x3], #0x10
    tbz x15, #1, label_265
    str d12, [x16], #0x8
    str d9, [x7], #0x8
    str d20, [x6], #0x8
    str d17, [x5], #0x8
    str d28, [x4], #0x8
    str d25, [x3], #0x8
    tbz x15, #0, label_268
    st1 { v12.s }[2], [x16]
    st1 { v9.s }[2], [x7]
    st1 { v20.s }[2], [x6]
    st1 { v17.s }[2], [x5]
    st1 { v28.s }[2], [x4]
    st1 { v25.s }[2], [x3]
    b label_268
KAI_ASM_LABEL(label_265)  // Height 6: Partial direct writeback: partial_0_4
    tbz x15, #0, label_268
    str s12, [x16, #0]
    str s9, [x7, #0]
    str s20, [x6, #0]
    str s17, [x5, #0]
    str s28, [x4, #0]
    str s25, [x3, #0]
    b label_268
KAI_ASM_LABEL(label_266)  // Height 6: Partial direct writeback: partial_1_0
    tbz x15, #1, label_267
    str d6, [x16], #0x8
    str d8, [x7], #0x8
    str d15, [x6], #0x8
    str d16, [x5], #0x8
    str d23, [x4], #0x8
    str d24, [x3], #0x8
    tbz x15, #0, label_268
    st1 { v6.s }[2], [x16]
    st1 { v8.s }[2], [x7]
    st1 { v15.s }[2], [x6]
    st1 { v16.s }[2], [x5]
    st1 { v23.s }[2], [x4]
    st1 { v24.s }[2], [x3]
    b label_268
KAI_ASM_LABEL(label_267)  // Height 6: Partial direct writeback: partial_0_0
    str s6, [x16, #0]
    str s8, [x7, #0]
    str s15, [x6, #0]
    str s16, [x5, #0]
    str s23, [x4, #0]
    str s24, [x3, #0]
KAI_ASM_LABEL(label_268)  // Height 6: Partial direct writeback: Done
    b label_270
KAI_ASM_LABEL(label_269)  // Height 6: Full writeback
    str q6, [x16, #0]
    str q12, [x16, #0x10]
    str q13, [x16, #0x20]
    str q14, [x16, #0x30]
    add x16, x16, #0x40
    str q8, [x7, #0]
    str q9, [x7, #0x10]
    str q10, [x7, #0x20]
    str q11, [x7, #0x30]
    str q15, [x6, #0]
    str q20, [x6, #0x10]
    str q21, [x6, #0x20]
    str q22, [x6, #0x30]
    str q16, [x5, #0]
    str q17, [x5, #0x10]
    str q18, [x5, #0x20]
    str q19, [x5, #0x30]
    str q23, [x4, #0]
    str q28, [x4, #0x10]
    str q29, [x4, #0x20]
    str q30, [x4, #0x30]
    str q24, [x3, #0]
    str q25, [x3, #0x10]
    str q26, [x3, #0x20]
    str q27, [x3, #0x30]
KAI_ASM_LABEL(label_270)  // Height 6: Writeback done
    subs x15, x15, #0x10
    bgt label_227
    add x21, x21, #0x6
    cmp x21, x20
    blt label_1
KAI_ASM_LABEL(label_271)  // Exit
    add SP, SP, #0x40
    ldr x21, [sp, 16]
    ldp d8, d9, [sp, 24]
    ldp d10, d11, [sp, 40]
    ldp d12, d13, [sp, 56]
    ldp d14, d15, [sp, 72]
    ldp x19, x20, [sp], 96
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_ffhybrid_fp32bf16fp32_mmla_6x16)

    KAI_ASM_END
