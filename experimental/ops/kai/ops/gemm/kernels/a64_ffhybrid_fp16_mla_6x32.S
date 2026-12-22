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

    KAI_ASM_CODE(a64_ffhybrid_fp16_mla_6x32)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_ffhybrid_fp16_mla_6x32)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_ffhybrid_fp16_mla_6x32)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_ffhybrid_fp16_mla_6x32)
    stp x19, x20, [sp, -96]!
    str x21, [sp, 16]
    stp d8, d9, [sp, 24]
    stp d10, d11, [sp, 40]
    stp d12, d13, [sp, 56]
    stp d14, d15, [sp, 72]
    mov x9, #0xfc00
    mov x8, #0x7c00
    mov x7, #0x3f800000
    sub SP, SP, #0x40
    mov x21, #0
    ldr x6, [x0, #0x40]
    ldr w5, [x0, #0x94]
    ldrh w1, [x0, #0xa8]
    ldrh w3, [x0, #0xac]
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
    bge label_296
    cmp x1, #0x4
    bgt label_237
    beq label_178
    cmp x1, #0x2
    bgt label_119
    beq label_60
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_2)  // Height 1: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0x18
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_3
    cmp x15, #0x10
    mov x9, x12
    bgt label_3
    cmp x15, #0x8
    mov x10, x12
    bgt label_3
    mov x11, x12
KAI_ASM_LABEL(label_3)  // Height 1: B setup done
    cbz x13, label_11
    cmp x15, #0x20
    bge label_9
    cbnz x21, label_8
    mov x2, x15
    mov x1, SP
    cmp x2, #0x8
    blt label_5
KAI_ASM_LABEL(label_4)  // Height 1: Partial bias load: vector loop
    ld1 { v0.8h }, [x13], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q0, [x1, #0]
    add x1, x1, #0x10
    bge label_4
KAI_ASM_LABEL(label_5)  // Height 1: Partial bias load: vector loop skip
    cbz x2, label_7
KAI_ASM_LABEL(label_6)  // Height 1: Partial bias load: element loop
    ldr h0, [x13], #0x2
    subs x2, x2, #0x1
    str h0, [x1, #0]
    add x1, x1, #0x2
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
    ld1r { v0.4s }, [x1]
    fcvtn v0.4h, v0.4s
    dup v0.8h, v0.h[0]
    fmul v8.8h, v8.8h, v0.8h
    fmul v9.8h, v9.8h, v0.8h
    fmul v10.8h, v10.8h, v0.8h
    fmul v11.8h, v11.8h, v0.8h
    b label_31
KAI_ASM_LABEL(label_11)  // Height 1: no bias
    tbz x19, #0, label_30
    cmp x15, #0x20
    bge label_28
    tbz x15, #4, label_19
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v9.8h }, [x16], #0x10
    tbz x15, #3, label_15
    ld1 { v10.8h }, [x16], #0x10
    tbz x15, #2, label_13
    ldr d11, [x16], #0x8
    tbz x15, #1, label_12
    ld1 { v11.s }[2], [x16], #0x4
    mov x1, #0x3c
    tbz x15, #0, label_27
    ld1 { v11.h }[6], [x16]
    b label_27
KAI_ASM_LABEL(label_12)  // Height 1: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x15, #0, label_27
    ld1 { v11.h }[4], [x16]
    b label_27
KAI_ASM_LABEL(label_13)  // Height 1: Partial accumulate: partial_1_24
    tbz x15, #1, label_14
    ldr s11, [x16], #0x4
    mov x1, #0x34
    tbz x15, #0, label_27
    ld1 { v11.h }[2], [x16]
    b label_27
KAI_ASM_LABEL(label_14)  // Height 1: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x15, #0, label_27
    ldr h11, [x16, #0]
    b label_27
KAI_ASM_LABEL(label_15)  // Height 1: Partial accumulate: partial_2_16
    tbz x15, #2, label_17
    ldr d10, [x16], #0x8
    tbz x15, #1, label_16
    ld1 { v10.s }[2], [x16], #0x4
    mov x1, #0x2c
    tbz x15, #0, label_27
    ld1 { v10.h }[6], [x16]
    b label_27
KAI_ASM_LABEL(label_16)  // Height 1: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x15, #0, label_27
    ld1 { v10.h }[4], [x16]
    b label_27
KAI_ASM_LABEL(label_17)  // Height 1: Partial accumulate: partial_1_16
    tbz x15, #1, label_18
    ldr s10, [x16], #0x4
    mov x1, #0x24
    tbz x15, #0, label_27
    ld1 { v10.h }[2], [x16]
    b label_27
KAI_ASM_LABEL(label_18)  // Height 1: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x15, #0, label_27
    ldr h10, [x16, #0]
    b label_27
KAI_ASM_LABEL(label_19)  // Height 1: Partial accumulate: partial_3_0
    tbz x15, #3, label_23
    ld1 { v8.8h }, [x16], #0x10
    tbz x15, #2, label_21
    ldr d9, [x16], #0x8
    tbz x15, #1, label_20
    ld1 { v9.s }[2], [x16], #0x4
    mov x1, #0x1c
    tbz x15, #0, label_27
    ld1 { v9.h }[6], [x16]
    b label_27
KAI_ASM_LABEL(label_20)  // Height 1: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x15, #0, label_27
    ld1 { v9.h }[4], [x16]
    b label_27
KAI_ASM_LABEL(label_21)  // Height 1: Partial accumulate: partial_1_8
    tbz x15, #1, label_22
    ldr s9, [x16], #0x4
    mov x1, #0x14
    tbz x15, #0, label_27
    ld1 { v9.h }[2], [x16]
    b label_27
KAI_ASM_LABEL(label_22)  // Height 1: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x15, #0, label_27
    ldr h9, [x16, #0]
    b label_27
KAI_ASM_LABEL(label_23)  // Height 1: Partial accumulate: partial_2_0
    tbz x15, #2, label_25
    ldr d8, [x16], #0x8
    tbz x15, #1, label_24
    ld1 { v8.s }[2], [x16], #0x4
    mov x1, #0xc
    tbz x15, #0, label_27
    ld1 { v8.h }[6], [x16]
    b label_27
KAI_ASM_LABEL(label_24)  // Height 1: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x15, #0, label_27
    ld1 { v8.h }[4], [x16]
    b label_27
KAI_ASM_LABEL(label_25)  // Height 1: Partial accumulate: partial_1_0
    tbz x15, #1, label_26
    ldr s8, [x16], #0x4
    mov x1, #0x4
    tbz x15, #0, label_27
    ld1 { v8.h }[2], [x16]
    b label_27
KAI_ASM_LABEL(label_26)  // Height 1: Partial accumulate: partial_0_0
    ldr h8, [x16, #0]
    mov x1, #0
KAI_ASM_LABEL(label_27)  // Height 1: Partial accumulate: Done
    sub x16, x16, x1
    b label_29
KAI_ASM_LABEL(label_28)  // Height 1: full accumulate
    ldr q8, [x16, #0]
    ldr q9, [x16, #0x10]
    ldr q10, [x16, #0x20]
    ldr q11, [x16, #0x30]
KAI_ASM_LABEL(label_29)  // Height 1: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fcvtn v0.4h, v0.4s
    dup v0.8h, v0.h[0]
    fmul v8.8h, v8.8h, v0.8h
    fmul v9.8h, v9.8h, v0.8h
    fmul v10.8h, v10.8h, v0.8h
    fmul v11.8h, v11.8h, v0.8h
    fmul v12.8h, v12.8h, v0.8h
    fmul v13.8h, v13.8h, v0.8h
    fmul v14.8h, v14.8h, v0.8h
    fmul v15.8h, v15.8h, v0.8h
    fmul v16.8h, v16.8h, v0.8h
    fmul v17.8h, v17.8h, v0.8h
    fmul v18.8h, v18.8h, v0.8h
    fmul v19.8h, v19.8h, v0.8h
    fmul v20.8h, v20.8h, v0.8h
    fmul v21.8h, v21.8h, v0.8h
    fmul v22.8h, v22.8h, v0.8h
    fmul v23.8h, v23.8h, v0.8h
    fmul v24.8h, v24.8h, v0.8h
    fmul v25.8h, v25.8h, v0.8h
    fmul v26.8h, v26.8h, v0.8h
    fmul v27.8h, v27.8h, v0.8h
    fmul v28.8h, v28.8h, v0.8h
    fmul v29.8h, v29.8h, v0.8h
    fmul v30.8h, v30.8h, v0.8h
    fmul v31.8h, v31.8h, v0.8h
    b label_31
KAI_ASM_LABEL(label_30)  // Height 1: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
KAI_ASM_LABEL(label_31)  // Height 1: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_32
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    b label_34
KAI_ASM_LABEL(label_32)  // Height 1: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_33)  // Height 1: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    cbnz x17, label_34
    add x8, x8, x3, LSL #1
KAI_ASM_LABEL(label_34)  // Height 1: input setup done
    cmp x7, #0x8
    blt label_37
    ldr q0, [x8, #0]
    ldr q6, [x12, #0]
    cmp x7, #0x10
    ldr q7, [x11, #0]
    blt label_36
KAI_ASM_LABEL(label_35)  // Height 1: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    ldr q6, [x10, #0]
    fmla v9.8h, v7.8h, v0.h[0]
    ldr q7, [x9, #0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    cmp x7, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    ldr q6, [x12, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr q0, [x8, #0]
    ldr q7, [x11, #0]
    bge label_35
KAI_ASM_LABEL(label_36)  // Height 1: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    ldr q6, [x10, #0]
    fmla v9.8h, v7.8h, v0.h[0]
    ldr q7, [x9, #0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
KAI_ASM_LABEL(label_37)  // Height 1: Multiply loop: Main loop skip
    cbz x7, label_39
KAI_ASM_LABEL(label_38)  // Height 1: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr q6, [x12, #0]
    sub x7, x7, #0x1
    add x12, x12, #0x10
    ldr q7, [x11, #0]
    add x11, x11, #0x10
    fmla v8.8h, v6.8h, v0.h[0]
    ldr q6, [x10, #0]
    add x10, x10, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    ldr q7, [x9, #0]
    add x9, x9, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    cbnz x7, label_38
KAI_ASM_LABEL(label_39)  // Height 1: Multiply loop: No odd multiplies
    tbz x19, #3, label_40
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_33
KAI_ASM_LABEL(label_40)  // Height 1: no string loop
    tbz x19, #1, label_41
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.8h }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtn v2.4h, v2.4s
    dup v2.8h, v2.h[0]
    fmul v8.8h, v8.8h, v2.8h
    fmul v9.8h, v9.8h, v2.8h
    fmul v10.8h, v10.8h, v2.8h
    fmul v11.8h, v11.8h, v2.8h
    fmin v8.8h, v8.8h, v1.8h
    fmin v9.8h, v9.8h, v1.8h
    fmin v10.8h, v10.8h, v1.8h
    fmin v11.8h, v11.8h, v1.8h
    fmax v8.8h, v8.8h, v0.8h
    fmax v9.8h, v9.8h, v0.8h
    fmax v10.8h, v10.8h, v0.8h
    fmax v11.8h, v11.8h, v0.8h
KAI_ASM_LABEL(label_41)  // Height 1: No activation
    cmp x15, #0x20
    bge label_58
    tbz x15, #4, label_49
    st1 { v8.8h }, [x16], #0x10
    st1 { v9.8h }, [x16], #0x10
    tbz x15, #3, label_45
    st1 { v10.8h }, [x16], #0x10
    tbz x15, #2, label_43
    str d11, [x16], #0x8
    tbz x15, #1, label_42
    st1 { v11.s }[2], [x16], #0x4
    tbz x15, #0, label_57
    st1 { v11.h }[6], [x16]
    b label_57
KAI_ASM_LABEL(label_42)  // Height 1: Partial direct writeback: partial_0_28
    tbz x15, #0, label_57
    st1 { v11.h }[4], [x16]
    b label_57
KAI_ASM_LABEL(label_43)  // Height 1: Partial direct writeback: partial_1_24
    tbz x15, #1, label_44
    str s11, [x16], #0x4
    tbz x15, #0, label_57
    st1 { v11.h }[2], [x16]
    b label_57
KAI_ASM_LABEL(label_44)  // Height 1: Partial direct writeback: partial_0_24
    tbz x15, #0, label_57
    str h11, [x16, #0]
    b label_57
KAI_ASM_LABEL(label_45)  // Height 1: Partial direct writeback: partial_2_16
    tbz x15, #2, label_47
    str d10, [x16], #0x8
    tbz x15, #1, label_46
    st1 { v10.s }[2], [x16], #0x4
    tbz x15, #0, label_57
    st1 { v10.h }[6], [x16]
    b label_57
KAI_ASM_LABEL(label_46)  // Height 1: Partial direct writeback: partial_0_20
    tbz x15, #0, label_57
    st1 { v10.h }[4], [x16]
    b label_57
KAI_ASM_LABEL(label_47)  // Height 1: Partial direct writeback: partial_1_16
    tbz x15, #1, label_48
    str s10, [x16], #0x4
    tbz x15, #0, label_57
    st1 { v10.h }[2], [x16]
    b label_57
KAI_ASM_LABEL(label_48)  // Height 1: Partial direct writeback: partial_0_16
    tbz x15, #0, label_57
    str h10, [x16, #0]
    b label_57
KAI_ASM_LABEL(label_49)  // Height 1: Partial direct writeback: partial_3_0
    tbz x15, #3, label_53
    st1 { v8.8h }, [x16], #0x10
    tbz x15, #2, label_51
    str d9, [x16], #0x8
    tbz x15, #1, label_50
    st1 { v9.s }[2], [x16], #0x4
    tbz x15, #0, label_57
    st1 { v9.h }[6], [x16]
    b label_57
KAI_ASM_LABEL(label_50)  // Height 1: Partial direct writeback: partial_0_12
    tbz x15, #0, label_57
    st1 { v9.h }[4], [x16]
    b label_57
KAI_ASM_LABEL(label_51)  // Height 1: Partial direct writeback: partial_1_8
    tbz x15, #1, label_52
    str s9, [x16], #0x4
    tbz x15, #0, label_57
    st1 { v9.h }[2], [x16]
    b label_57
KAI_ASM_LABEL(label_52)  // Height 1: Partial direct writeback: partial_0_8
    tbz x15, #0, label_57
    str h9, [x16, #0]
    b label_57
KAI_ASM_LABEL(label_53)  // Height 1: Partial direct writeback: partial_2_0
    tbz x15, #2, label_55
    str d8, [x16], #0x8
    tbz x15, #1, label_54
    st1 { v8.s }[2], [x16], #0x4
    tbz x15, #0, label_57
    st1 { v8.h }[6], [x16]
    b label_57
KAI_ASM_LABEL(label_54)  // Height 1: Partial direct writeback: partial_0_4
    tbz x15, #0, label_57
    st1 { v8.h }[4], [x16]
    b label_57
KAI_ASM_LABEL(label_55)  // Height 1: Partial direct writeback: partial_1_0
    tbz x15, #1, label_56
    str s8, [x16], #0x4
    tbz x15, #0, label_57
    st1 { v8.h }[2], [x16]
    b label_57
KAI_ASM_LABEL(label_56)  // Height 1: Partial direct writeback: partial_0_0
    str h8, [x16, #0]
KAI_ASM_LABEL(label_57)  // Height 1: Partial direct writeback: Done
    b label_59
KAI_ASM_LABEL(label_58)  // Height 1: Full writeback
    str q8, [x16, #0]
    str q9, [x16, #0x10]
    str q10, [x16, #0x20]
    str q11, [x16, #0x30]
    add x16, x16, #0x40
KAI_ASM_LABEL(label_59)  // Height 1: Writeback done
    subs x15, x15, #0x20
    bgt label_2
    b label_355
KAI_ASM_LABEL(label_60)  // Height 2
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_61)  // Height 2: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0x18
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_62
    cmp x15, #0x10
    mov x9, x12
    bgt label_62
    cmp x15, #0x8
    mov x10, x12
    bgt label_62
    mov x11, x12
KAI_ASM_LABEL(label_62)  // Height 2: B setup done
    cbz x13, label_70
    cmp x15, #0x20
    bge label_68
    cbnz x21, label_67
    mov x2, x15
    mov x1, SP
    cmp x2, #0x8
    blt label_64
KAI_ASM_LABEL(label_63)  // Height 2: Partial bias load: vector loop
    ld1 { v0.8h }, [x13], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q0, [x1, #0]
    add x1, x1, #0x10
    bge label_63
KAI_ASM_LABEL(label_64)  // Height 2: Partial bias load: vector loop skip
    cbz x2, label_66
KAI_ASM_LABEL(label_65)  // Height 2: Partial bias load: element loop
    ldr h0, [x13], #0x2
    subs x2, x2, #0x1
    str h0, [x1, #0]
    add x1, x1, #0x2
    bgt label_65
KAI_ASM_LABEL(label_66)  // Height 2: Partial bias load: element loop skip
KAI_ASM_LABEL(label_67)  // Height 2: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_69
KAI_ASM_LABEL(label_68)  // Height 2: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_69)  // Height 2: bias load done
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fcvtn v0.4h, v0.4s
    dup v0.8h, v0.h[0]
    fmul v8.8h, v8.8h, v0.8h
    fmul v9.8h, v9.8h, v0.8h
    fmul v10.8h, v10.8h, v0.8h
    fmul v11.8h, v11.8h, v0.8h
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    b label_90
KAI_ASM_LABEL(label_70)  // Height 2: no bias
    tbz x19, #0, label_89
    ldr x1, [x0, #0x58]
    cmp x15, #0x20
    add x7, x16, x1
    bge label_87
    tbz x15, #4, label_78
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v9.8h }, [x16], #0x10
    ld1 { v13.8h }, [x7], #0x10
    tbz x15, #3, label_74
    ld1 { v10.8h }, [x16], #0x10
    ld1 { v14.8h }, [x7], #0x10
    tbz x15, #2, label_72
    ldr d11, [x16], #0x8
    ldr d15, [x7], #0x8
    tbz x15, #1, label_71
    ld1 { v11.s }[2], [x16], #0x4
    ld1 { v15.s }[2], [x7], #0x4
    mov x1, #0x3c
    tbz x15, #0, label_86
    ld1 { v11.h }[6], [x16]
    ld1 { v15.h }[6], [x7]
    b label_86
KAI_ASM_LABEL(label_71)  // Height 2: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x15, #0, label_86
    ld1 { v11.h }[4], [x16]
    ld1 { v15.h }[4], [x7]
    b label_86
KAI_ASM_LABEL(label_72)  // Height 2: Partial accumulate: partial_1_24
    tbz x15, #1, label_73
    ldr s11, [x16], #0x4
    ldr s15, [x7], #0x4
    mov x1, #0x34
    tbz x15, #0, label_86
    ld1 { v11.h }[2], [x16]
    ld1 { v15.h }[2], [x7]
    b label_86
KAI_ASM_LABEL(label_73)  // Height 2: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x15, #0, label_86
    ldr h11, [x16, #0]
    ldr h15, [x7, #0]
    b label_86
KAI_ASM_LABEL(label_74)  // Height 2: Partial accumulate: partial_2_16
    tbz x15, #2, label_76
    ldr d10, [x16], #0x8
    ldr d14, [x7], #0x8
    tbz x15, #1, label_75
    ld1 { v10.s }[2], [x16], #0x4
    ld1 { v14.s }[2], [x7], #0x4
    mov x1, #0x2c
    tbz x15, #0, label_86
    ld1 { v10.h }[6], [x16]
    ld1 { v14.h }[6], [x7]
    b label_86
KAI_ASM_LABEL(label_75)  // Height 2: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x15, #0, label_86
    ld1 { v10.h }[4], [x16]
    ld1 { v14.h }[4], [x7]
    b label_86
KAI_ASM_LABEL(label_76)  // Height 2: Partial accumulate: partial_1_16
    tbz x15, #1, label_77
    ldr s10, [x16], #0x4
    ldr s14, [x7], #0x4
    mov x1, #0x24
    tbz x15, #0, label_86
    ld1 { v10.h }[2], [x16]
    ld1 { v14.h }[2], [x7]
    b label_86
KAI_ASM_LABEL(label_77)  // Height 2: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x15, #0, label_86
    ldr h10, [x16, #0]
    ldr h14, [x7, #0]
    b label_86
KAI_ASM_LABEL(label_78)  // Height 2: Partial accumulate: partial_3_0
    tbz x15, #3, label_82
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    tbz x15, #2, label_80
    ldr d9, [x16], #0x8
    ldr d13, [x7], #0x8
    tbz x15, #1, label_79
    ld1 { v9.s }[2], [x16], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    tbz x15, #0, label_86
    ld1 { v9.h }[6], [x16]
    ld1 { v13.h }[6], [x7]
    b label_86
KAI_ASM_LABEL(label_79)  // Height 2: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x15, #0, label_86
    ld1 { v9.h }[4], [x16]
    ld1 { v13.h }[4], [x7]
    b label_86
KAI_ASM_LABEL(label_80)  // Height 2: Partial accumulate: partial_1_8
    tbz x15, #1, label_81
    ldr s9, [x16], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    tbz x15, #0, label_86
    ld1 { v9.h }[2], [x16]
    ld1 { v13.h }[2], [x7]
    b label_86
KAI_ASM_LABEL(label_81)  // Height 2: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x15, #0, label_86
    ldr h9, [x16, #0]
    ldr h13, [x7, #0]
    b label_86
KAI_ASM_LABEL(label_82)  // Height 2: Partial accumulate: partial_2_0
    tbz x15, #2, label_84
    ldr d8, [x16], #0x8
    ldr d12, [x7], #0x8
    tbz x15, #1, label_83
    ld1 { v8.s }[2], [x16], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    tbz x15, #0, label_86
    ld1 { v8.h }[6], [x16]
    ld1 { v12.h }[6], [x7]
    b label_86
KAI_ASM_LABEL(label_83)  // Height 2: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x15, #0, label_86
    ld1 { v8.h }[4], [x16]
    ld1 { v12.h }[4], [x7]
    b label_86
KAI_ASM_LABEL(label_84)  // Height 2: Partial accumulate: partial_1_0
    tbz x15, #1, label_85
    ldr s8, [x16], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    tbz x15, #0, label_86
    ld1 { v8.h }[2], [x16]
    ld1 { v12.h }[2], [x7]
    b label_86
KAI_ASM_LABEL(label_85)  // Height 2: Partial accumulate: partial_0_0
    ldr h8, [x16, #0]
    ldr h12, [x7, #0]
    mov x1, #0
KAI_ASM_LABEL(label_86)  // Height 2: Partial accumulate: Done
    sub x16, x16, x1
    b label_88
KAI_ASM_LABEL(label_87)  // Height 2: full accumulate
    ldr q8, [x16, #0]
    ldr q9, [x16, #0x10]
    ldr q10, [x16, #0x20]
    ldr q11, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
KAI_ASM_LABEL(label_88)  // Height 2: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fcvtn v0.4h, v0.4s
    dup v0.8h, v0.h[0]
    fmul v8.8h, v8.8h, v0.8h
    fmul v9.8h, v9.8h, v0.8h
    fmul v10.8h, v10.8h, v0.8h
    fmul v11.8h, v11.8h, v0.8h
    fmul v12.8h, v12.8h, v0.8h
    fmul v13.8h, v13.8h, v0.8h
    fmul v14.8h, v14.8h, v0.8h
    fmul v15.8h, v15.8h, v0.8h
    fmul v16.8h, v16.8h, v0.8h
    fmul v17.8h, v17.8h, v0.8h
    fmul v18.8h, v18.8h, v0.8h
    fmul v19.8h, v19.8h, v0.8h
    fmul v20.8h, v20.8h, v0.8h
    fmul v21.8h, v21.8h, v0.8h
    fmul v22.8h, v22.8h, v0.8h
    fmul v23.8h, v23.8h, v0.8h
    fmul v24.8h, v24.8h, v0.8h
    fmul v25.8h, v25.8h, v0.8h
    fmul v26.8h, v26.8h, v0.8h
    fmul v27.8h, v27.8h, v0.8h
    fmul v28.8h, v28.8h, v0.8h
    fmul v29.8h, v29.8h, v0.8h
    fmul v30.8h, v30.8h, v0.8h
    fmul v31.8h, v31.8h, v0.8h
    b label_90
KAI_ASM_LABEL(label_89)  // Height 2: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
KAI_ASM_LABEL(label_90)  // Height 2: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_91
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    b label_93
KAI_ASM_LABEL(label_91)  // Height 2: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_92)  // Height 2: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    cbnz x17, label_93
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
KAI_ASM_LABEL(label_93)  // Height 2: input setup done
    cmp x7, #0x8
    blt label_96
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q6, [x12, #0]
    ldr q7, [x11, #0]
    blt label_95
KAI_ASM_LABEL(label_94)  // Height 2: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    ldr q6, [x10, #0]
    sub x7, x7, #0x8
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    ldr q7, [x9, #0]
    add x8, x8, #0x10
    cmp x7, #0x10
    add x6, x6, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    ldr q6, [x12, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr q0, [x8, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr q1, [x6, #0]
    ldr q7, [x11, #0]
    bge label_94
KAI_ASM_LABEL(label_95)  // Height 2: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    ldr q6, [x10, #0]
    sub x7, x7, #0x8
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    ldr q7, [x9, #0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
    fmla v15.8h, v7.8h, v1.h[7]
KAI_ASM_LABEL(label_96)  // Height 2: Multiply loop: Main loop skip
    cbz x7, label_98
KAI_ASM_LABEL(label_97)  // Height 2: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr q6, [x12, #0]
    ldr q7, [x11, #0]
    add x12, x12, #0x10
    add x11, x11, #0x10
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    ldr q6, [x10, #0]
    add x10, x10, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    ldr q7, [x9, #0]
    add x9, x9, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    cbnz x7, label_97
KAI_ASM_LABEL(label_98)  // Height 2: Multiply loop: No odd multiplies
    tbz x19, #3, label_99
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_92
KAI_ASM_LABEL(label_99)  // Height 2: no string loop
    ldr x1, [x0, #0x58]
    add x7, x16, x1
    tbz x19, #1, label_100
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.8h }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtn v2.4h, v2.4s
    dup v2.8h, v2.h[0]
    fmul v8.8h, v8.8h, v2.8h
    fmul v9.8h, v9.8h, v2.8h
    fmul v10.8h, v10.8h, v2.8h
    fmul v11.8h, v11.8h, v2.8h
    fmul v12.8h, v12.8h, v2.8h
    fmul v13.8h, v13.8h, v2.8h
    fmul v14.8h, v14.8h, v2.8h
    fmul v15.8h, v15.8h, v2.8h
    fmin v8.8h, v8.8h, v1.8h
    fmin v9.8h, v9.8h, v1.8h
    fmin v10.8h, v10.8h, v1.8h
    fmin v11.8h, v11.8h, v1.8h
    fmin v12.8h, v12.8h, v1.8h
    fmin v13.8h, v13.8h, v1.8h
    fmin v14.8h, v14.8h, v1.8h
    fmin v15.8h, v15.8h, v1.8h
    fmax v8.8h, v8.8h, v0.8h
    fmax v9.8h, v9.8h, v0.8h
    fmax v10.8h, v10.8h, v0.8h
    fmax v11.8h, v11.8h, v0.8h
    fmax v12.8h, v12.8h, v0.8h
    fmax v13.8h, v13.8h, v0.8h
    fmax v14.8h, v14.8h, v0.8h
    fmax v15.8h, v15.8h, v0.8h
KAI_ASM_LABEL(label_100)  // Height 2: No activation
    cmp x15, #0x20
    bge label_117
    tbz x15, #4, label_108
    st1 { v8.8h }, [x16], #0x10
    st1 { v9.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v13.8h }, [x7], #0x10
    tbz x15, #3, label_104
    st1 { v10.8h }, [x16], #0x10
    st1 { v14.8h }, [x7], #0x10
    tbz x15, #2, label_102
    str d11, [x16], #0x8
    str d15, [x7], #0x8
    tbz x15, #1, label_101
    st1 { v11.s }[2], [x16], #0x4
    st1 { v15.s }[2], [x7], #0x4
    tbz x15, #0, label_116
    st1 { v11.h }[6], [x16]
    st1 { v15.h }[6], [x7]
    b label_116
KAI_ASM_LABEL(label_101)  // Height 2: Partial direct writeback: partial_0_28
    tbz x15, #0, label_116
    st1 { v11.h }[4], [x16]
    st1 { v15.h }[4], [x7]
    b label_116
KAI_ASM_LABEL(label_102)  // Height 2: Partial direct writeback: partial_1_24
    tbz x15, #1, label_103
    str s11, [x16], #0x4
    str s15, [x7], #0x4
    tbz x15, #0, label_116
    st1 { v11.h }[2], [x16]
    st1 { v15.h }[2], [x7]
    b label_116
KAI_ASM_LABEL(label_103)  // Height 2: Partial direct writeback: partial_0_24
    tbz x15, #0, label_116
    str h11, [x16, #0]
    str h15, [x7, #0]
    b label_116
KAI_ASM_LABEL(label_104)  // Height 2: Partial direct writeback: partial_2_16
    tbz x15, #2, label_106
    str d10, [x16], #0x8
    str d14, [x7], #0x8
    tbz x15, #1, label_105
    st1 { v10.s }[2], [x16], #0x4
    st1 { v14.s }[2], [x7], #0x4
    tbz x15, #0, label_116
    st1 { v10.h }[6], [x16]
    st1 { v14.h }[6], [x7]
    b label_116
KAI_ASM_LABEL(label_105)  // Height 2: Partial direct writeback: partial_0_20
    tbz x15, #0, label_116
    st1 { v10.h }[4], [x16]
    st1 { v14.h }[4], [x7]
    b label_116
KAI_ASM_LABEL(label_106)  // Height 2: Partial direct writeback: partial_1_16
    tbz x15, #1, label_107
    str s10, [x16], #0x4
    str s14, [x7], #0x4
    tbz x15, #0, label_116
    st1 { v10.h }[2], [x16]
    st1 { v14.h }[2], [x7]
    b label_116
KAI_ASM_LABEL(label_107)  // Height 2: Partial direct writeback: partial_0_16
    tbz x15, #0, label_116
    str h10, [x16, #0]
    str h14, [x7, #0]
    b label_116
KAI_ASM_LABEL(label_108)  // Height 2: Partial direct writeback: partial_3_0
    tbz x15, #3, label_112
    st1 { v8.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    tbz x15, #2, label_110
    str d9, [x16], #0x8
    str d13, [x7], #0x8
    tbz x15, #1, label_109
    st1 { v9.s }[2], [x16], #0x4
    st1 { v13.s }[2], [x7], #0x4
    tbz x15, #0, label_116
    st1 { v9.h }[6], [x16]
    st1 { v13.h }[6], [x7]
    b label_116
KAI_ASM_LABEL(label_109)  // Height 2: Partial direct writeback: partial_0_12
    tbz x15, #0, label_116
    st1 { v9.h }[4], [x16]
    st1 { v13.h }[4], [x7]
    b label_116
KAI_ASM_LABEL(label_110)  // Height 2: Partial direct writeback: partial_1_8
    tbz x15, #1, label_111
    str s9, [x16], #0x4
    str s13, [x7], #0x4
    tbz x15, #0, label_116
    st1 { v9.h }[2], [x16]
    st1 { v13.h }[2], [x7]
    b label_116
KAI_ASM_LABEL(label_111)  // Height 2: Partial direct writeback: partial_0_8
    tbz x15, #0, label_116
    str h9, [x16, #0]
    str h13, [x7, #0]
    b label_116
KAI_ASM_LABEL(label_112)  // Height 2: Partial direct writeback: partial_2_0
    tbz x15, #2, label_114
    str d8, [x16], #0x8
    str d12, [x7], #0x8
    tbz x15, #1, label_113
    st1 { v8.s }[2], [x16], #0x4
    st1 { v12.s }[2], [x7], #0x4
    tbz x15, #0, label_116
    st1 { v8.h }[6], [x16]
    st1 { v12.h }[6], [x7]
    b label_116
KAI_ASM_LABEL(label_113)  // Height 2: Partial direct writeback: partial_0_4
    tbz x15, #0, label_116
    st1 { v8.h }[4], [x16]
    st1 { v12.h }[4], [x7]
    b label_116
KAI_ASM_LABEL(label_114)  // Height 2: Partial direct writeback: partial_1_0
    tbz x15, #1, label_115
    str s8, [x16], #0x4
    str s12, [x7], #0x4
    tbz x15, #0, label_116
    st1 { v8.h }[2], [x16]
    st1 { v12.h }[2], [x7]
    b label_116
KAI_ASM_LABEL(label_115)  // Height 2: Partial direct writeback: partial_0_0
    str h8, [x16, #0]
    str h12, [x7, #0]
KAI_ASM_LABEL(label_116)  // Height 2: Partial direct writeback: Done
    b label_118
KAI_ASM_LABEL(label_117)  // Height 2: Full writeback
    str q8, [x16, #0]
    str q9, [x16, #0x10]
    str q10, [x16, #0x20]
    str q11, [x16, #0x30]
    add x16, x16, #0x40
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q14, [x7, #0x20]
    str q15, [x7, #0x30]
KAI_ASM_LABEL(label_118)  // Height 2: Writeback done
    subs x15, x15, #0x20
    bgt label_61
    b label_355
KAI_ASM_LABEL(label_119)  // Height 3
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_120)  // Height 3: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0x18
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_121
    cmp x15, #0x10
    mov x9, x12
    bgt label_121
    cmp x15, #0x8
    mov x10, x12
    bgt label_121
    mov x11, x12
KAI_ASM_LABEL(label_121)  // Height 3: B setup done
    cbz x13, label_129
    cmp x15, #0x20
    bge label_127
    cbnz x21, label_126
    mov x2, x15
    mov x1, SP
    cmp x2, #0x8
    blt label_123
KAI_ASM_LABEL(label_122)  // Height 3: Partial bias load: vector loop
    ld1 { v16.8h }, [x13], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_122
KAI_ASM_LABEL(label_123)  // Height 3: Partial bias load: vector loop skip
    cbz x2, label_125
KAI_ASM_LABEL(label_124)  // Height 3: Partial bias load: element loop
    ldr h16, [x13], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_124
KAI_ASM_LABEL(label_125)  // Height 3: Partial bias load: element loop skip
KAI_ASM_LABEL(label_126)  // Height 3: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_128
KAI_ASM_LABEL(label_127)  // Height 3: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_128)  // Height 3: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fcvtn v16.4h, v16.4s
    dup v16.8h, v16.h[0]
    fmul v8.8h, v8.8h, v16.8h
    fmul v9.8h, v9.8h, v16.8h
    fmul v10.8h, v10.8h, v16.8h
    fmul v11.8h, v11.8h, v16.8h
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    b label_149
KAI_ASM_LABEL(label_129)  // Height 3: no bias
    tbz x19, #0, label_148
    ldr x1, [x0, #0x58]
    cmp x15, #0x20
    add x7, x16, x1
    add x6, x7, x1
    bge label_146
    tbz x15, #4, label_137
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v9.8h }, [x16], #0x10
    ld1 { v13.8h }, [x7], #0x10
    ld1 { v17.8h }, [x6], #0x10
    tbz x15, #3, label_133
    ld1 { v10.8h }, [x16], #0x10
    ld1 { v14.8h }, [x7], #0x10
    ld1 { v18.8h }, [x6], #0x10
    tbz x15, #2, label_131
    ldr d11, [x16], #0x8
    ldr d15, [x7], #0x8
    ldr d19, [x6], #0x8
    tbz x15, #1, label_130
    ld1 { v11.s }[2], [x16], #0x4
    ld1 { v15.s }[2], [x7], #0x4
    mov x1, #0x3c
    ld1 { v19.s }[2], [x6], #0x4
    tbz x15, #0, label_145
    ld1 { v11.h }[6], [x16]
    ld1 { v15.h }[6], [x7]
    ld1 { v19.h }[6], [x6]
    b label_145
KAI_ASM_LABEL(label_130)  // Height 3: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x15, #0, label_145
    ld1 { v11.h }[4], [x16]
    ld1 { v15.h }[4], [x7]
    ld1 { v19.h }[4], [x6]
    b label_145
KAI_ASM_LABEL(label_131)  // Height 3: Partial accumulate: partial_1_24
    tbz x15, #1, label_132
    ldr s11, [x16], #0x4
    ldr s15, [x7], #0x4
    mov x1, #0x34
    ldr s19, [x6], #0x4
    tbz x15, #0, label_145
    ld1 { v11.h }[2], [x16]
    ld1 { v15.h }[2], [x7]
    ld1 { v19.h }[2], [x6]
    b label_145
KAI_ASM_LABEL(label_132)  // Height 3: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x15, #0, label_145
    ldr h11, [x16, #0]
    ldr h15, [x7, #0]
    ldr h19, [x6, #0]
    b label_145
KAI_ASM_LABEL(label_133)  // Height 3: Partial accumulate: partial_2_16
    tbz x15, #2, label_135
    ldr d10, [x16], #0x8
    ldr d14, [x7], #0x8
    ldr d18, [x6], #0x8
    tbz x15, #1, label_134
    ld1 { v10.s }[2], [x16], #0x4
    ld1 { v14.s }[2], [x7], #0x4
    mov x1, #0x2c
    ld1 { v18.s }[2], [x6], #0x4
    tbz x15, #0, label_145
    ld1 { v10.h }[6], [x16]
    ld1 { v14.h }[6], [x7]
    ld1 { v18.h }[6], [x6]
    b label_145
KAI_ASM_LABEL(label_134)  // Height 3: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x15, #0, label_145
    ld1 { v10.h }[4], [x16]
    ld1 { v14.h }[4], [x7]
    ld1 { v18.h }[4], [x6]
    b label_145
KAI_ASM_LABEL(label_135)  // Height 3: Partial accumulate: partial_1_16
    tbz x15, #1, label_136
    ldr s10, [x16], #0x4
    ldr s14, [x7], #0x4
    mov x1, #0x24
    ldr s18, [x6], #0x4
    tbz x15, #0, label_145
    ld1 { v10.h }[2], [x16]
    ld1 { v14.h }[2], [x7]
    ld1 { v18.h }[2], [x6]
    b label_145
KAI_ASM_LABEL(label_136)  // Height 3: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x15, #0, label_145
    ldr h10, [x16, #0]
    ldr h14, [x7, #0]
    ldr h18, [x6, #0]
    b label_145
KAI_ASM_LABEL(label_137)  // Height 3: Partial accumulate: partial_3_0
    tbz x15, #3, label_141
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    tbz x15, #2, label_139
    ldr d9, [x16], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    tbz x15, #1, label_138
    ld1 { v9.s }[2], [x16], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    ld1 { v17.s }[2], [x6], #0x4
    tbz x15, #0, label_145
    ld1 { v9.h }[6], [x16]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    b label_145
KAI_ASM_LABEL(label_138)  // Height 3: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x15, #0, label_145
    ld1 { v9.h }[4], [x16]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    b label_145
KAI_ASM_LABEL(label_139)  // Height 3: Partial accumulate: partial_1_8
    tbz x15, #1, label_140
    ldr s9, [x16], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    ldr s17, [x6], #0x4
    tbz x15, #0, label_145
    ld1 { v9.h }[2], [x16]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    b label_145
KAI_ASM_LABEL(label_140)  // Height 3: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x15, #0, label_145
    ldr h9, [x16, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    b label_145
KAI_ASM_LABEL(label_141)  // Height 3: Partial accumulate: partial_2_0
    tbz x15, #2, label_143
    ldr d8, [x16], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    tbz x15, #1, label_142
    ld1 { v8.s }[2], [x16], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    ld1 { v16.s }[2], [x6], #0x4
    tbz x15, #0, label_145
    ld1 { v8.h }[6], [x16]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    b label_145
KAI_ASM_LABEL(label_142)  // Height 3: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x15, #0, label_145
    ld1 { v8.h }[4], [x16]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    b label_145
KAI_ASM_LABEL(label_143)  // Height 3: Partial accumulate: partial_1_0
    tbz x15, #1, label_144
    ldr s8, [x16], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    ldr s16, [x6], #0x4
    tbz x15, #0, label_145
    ld1 { v8.h }[2], [x16]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    b label_145
KAI_ASM_LABEL(label_144)  // Height 3: Partial accumulate: partial_0_0
    ldr h8, [x16, #0]
    ldr h12, [x7, #0]
    mov x1, #0
    ldr h16, [x6, #0]
KAI_ASM_LABEL(label_145)  // Height 3: Partial accumulate: Done
    sub x16, x16, x1
    b label_147
KAI_ASM_LABEL(label_146)  // Height 3: full accumulate
    ldr q8, [x16, #0]
    ldr q9, [x16, #0x10]
    ldr q10, [x16, #0x20]
    ldr q11, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q16, [x6, #0]
    ldr q17, [x6, #0x10]
    ldr q18, [x6, #0x20]
    ldr q19, [x6, #0x30]
KAI_ASM_LABEL(label_147)  // Height 3: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fcvtn v0.4h, v0.4s
    dup v0.8h, v0.h[0]
    fmul v8.8h, v8.8h, v0.8h
    fmul v9.8h, v9.8h, v0.8h
    fmul v10.8h, v10.8h, v0.8h
    fmul v11.8h, v11.8h, v0.8h
    fmul v12.8h, v12.8h, v0.8h
    fmul v13.8h, v13.8h, v0.8h
    fmul v14.8h, v14.8h, v0.8h
    fmul v15.8h, v15.8h, v0.8h
    fmul v16.8h, v16.8h, v0.8h
    fmul v17.8h, v17.8h, v0.8h
    fmul v18.8h, v18.8h, v0.8h
    fmul v19.8h, v19.8h, v0.8h
    fmul v20.8h, v20.8h, v0.8h
    fmul v21.8h, v21.8h, v0.8h
    fmul v22.8h, v22.8h, v0.8h
    fmul v23.8h, v23.8h, v0.8h
    fmul v24.8h, v24.8h, v0.8h
    fmul v25.8h, v25.8h, v0.8h
    fmul v26.8h, v26.8h, v0.8h
    fmul v27.8h, v27.8h, v0.8h
    fmul v28.8h, v28.8h, v0.8h
    fmul v29.8h, v29.8h, v0.8h
    fmul v30.8h, v30.8h, v0.8h
    fmul v31.8h, v31.8h, v0.8h
    b label_149
KAI_ASM_LABEL(label_148)  // Height 3: no accumulate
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
KAI_ASM_LABEL(label_149)  // Height 3: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_150
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    b label_152
KAI_ASM_LABEL(label_150)  // Height 3: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_151)  // Height 3: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    cbnz x17, label_152
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
KAI_ASM_LABEL(label_152)  // Height 3: input setup done
    cmp x7, #0x8
    blt label_155
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q6, [x12, #0]
    ldr q7, [x11, #0]
    blt label_154
KAI_ASM_LABEL(label_153)  // Height 3: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    ldr q6, [x10, #0]
    fmla v9.8h, v7.8h, v0.h[0]
    cmp x7, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    ldr q7, [x9, #0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    ldr q6, [x12, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr q0, [x8, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr q1, [x6, #0]
    fmla v19.8h, v7.8h, v2.h[7]
    ldr q2, [x5, #0]
    ldr q7, [x11, #0]
    bge label_153
KAI_ASM_LABEL(label_154)  // Height 3: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    ldr q6, [x10, #0]
    fmla v9.8h, v7.8h, v0.h[0]
    add x6, x6, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    ldr q7, [x9, #0]
    add x5, x5, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
    fmla v15.8h, v7.8h, v1.h[7]
    fmla v19.8h, v7.8h, v2.h[7]
KAI_ASM_LABEL(label_155)  // Height 3: Multiply loop: Main loop skip
    cbz x7, label_157
KAI_ASM_LABEL(label_156)  // Height 3: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr h2, [x5], #0x2
    ldr q6, [x12, #0]
    add x12, x12, #0x10
    ldr q7, [x11, #0]
    add x11, x11, #0x10
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    fmla v16.8h, v6.8h, v2.h[0]
    ldr q6, [x10, #0]
    add x10, x10, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    ldr q7, [x9, #0]
    add x9, x9, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    cbnz x7, label_156
KAI_ASM_LABEL(label_157)  // Height 3: Multiply loop: No odd multiplies
    tbz x19, #3, label_158
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_151
KAI_ASM_LABEL(label_158)  // Height 3: no string loop
    ldr x1, [x0, #0x58]
    add x7, x16, x1
    add x6, x7, x1
    tbz x19, #1, label_159
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.8h }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtn v2.4h, v2.4s
    dup v2.8h, v2.h[0]
    fmul v8.8h, v8.8h, v2.8h
    fmul v9.8h, v9.8h, v2.8h
    fmul v10.8h, v10.8h, v2.8h
    fmul v11.8h, v11.8h, v2.8h
    fmul v12.8h, v12.8h, v2.8h
    fmul v13.8h, v13.8h, v2.8h
    fmul v14.8h, v14.8h, v2.8h
    fmul v15.8h, v15.8h, v2.8h
    fmul v16.8h, v16.8h, v2.8h
    fmul v17.8h, v17.8h, v2.8h
    fmul v18.8h, v18.8h, v2.8h
    fmul v19.8h, v19.8h, v2.8h
    fmin v8.8h, v8.8h, v1.8h
    fmin v9.8h, v9.8h, v1.8h
    fmin v10.8h, v10.8h, v1.8h
    fmin v11.8h, v11.8h, v1.8h
    fmin v12.8h, v12.8h, v1.8h
    fmin v13.8h, v13.8h, v1.8h
    fmin v14.8h, v14.8h, v1.8h
    fmin v15.8h, v15.8h, v1.8h
    fmin v16.8h, v16.8h, v1.8h
    fmin v17.8h, v17.8h, v1.8h
    fmin v18.8h, v18.8h, v1.8h
    fmin v19.8h, v19.8h, v1.8h
    fmax v8.8h, v8.8h, v0.8h
    fmax v9.8h, v9.8h, v0.8h
    fmax v10.8h, v10.8h, v0.8h
    fmax v11.8h, v11.8h, v0.8h
    fmax v12.8h, v12.8h, v0.8h
    fmax v13.8h, v13.8h, v0.8h
    fmax v14.8h, v14.8h, v0.8h
    fmax v15.8h, v15.8h, v0.8h
    fmax v16.8h, v16.8h, v0.8h
    fmax v17.8h, v17.8h, v0.8h
    fmax v18.8h, v18.8h, v0.8h
    fmax v19.8h, v19.8h, v0.8h
KAI_ASM_LABEL(label_159)  // Height 3: No activation
    cmp x15, #0x20
    bge label_176
    tbz x15, #4, label_167
    st1 { v8.8h }, [x16], #0x10
    st1 { v9.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v13.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v17.8h }, [x6], #0x10
    tbz x15, #3, label_163
    st1 { v10.8h }, [x16], #0x10
    st1 { v14.8h }, [x7], #0x10
    st1 { v18.8h }, [x6], #0x10
    tbz x15, #2, label_161
    str d11, [x16], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    tbz x15, #1, label_160
    st1 { v11.s }[2], [x16], #0x4
    st1 { v15.s }[2], [x7], #0x4
    st1 { v19.s }[2], [x6], #0x4
    tbz x15, #0, label_175
    st1 { v11.h }[6], [x16]
    st1 { v15.h }[6], [x7]
    st1 { v19.h }[6], [x6]
    b label_175
KAI_ASM_LABEL(label_160)  // Height 3: Partial direct writeback: partial_0_28
    tbz x15, #0, label_175
    st1 { v11.h }[4], [x16]
    st1 { v15.h }[4], [x7]
    st1 { v19.h }[4], [x6]
    b label_175
KAI_ASM_LABEL(label_161)  // Height 3: Partial direct writeback: partial_1_24
    tbz x15, #1, label_162
    str s11, [x16], #0x4
    str s15, [x7], #0x4
    str s19, [x6], #0x4
    tbz x15, #0, label_175
    st1 { v11.h }[2], [x16]
    st1 { v15.h }[2], [x7]
    st1 { v19.h }[2], [x6]
    b label_175
KAI_ASM_LABEL(label_162)  // Height 3: Partial direct writeback: partial_0_24
    tbz x15, #0, label_175
    str h11, [x16, #0]
    str h15, [x7, #0]
    str h19, [x6, #0]
    b label_175
KAI_ASM_LABEL(label_163)  // Height 3: Partial direct writeback: partial_2_16
    tbz x15, #2, label_165
    str d10, [x16], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    tbz x15, #1, label_164
    st1 { v10.s }[2], [x16], #0x4
    st1 { v14.s }[2], [x7], #0x4
    st1 { v18.s }[2], [x6], #0x4
    tbz x15, #0, label_175
    st1 { v10.h }[6], [x16]
    st1 { v14.h }[6], [x7]
    st1 { v18.h }[6], [x6]
    b label_175
KAI_ASM_LABEL(label_164)  // Height 3: Partial direct writeback: partial_0_20
    tbz x15, #0, label_175
    st1 { v10.h }[4], [x16]
    st1 { v14.h }[4], [x7]
    st1 { v18.h }[4], [x6]
    b label_175
KAI_ASM_LABEL(label_165)  // Height 3: Partial direct writeback: partial_1_16
    tbz x15, #1, label_166
    str s10, [x16], #0x4
    str s14, [x7], #0x4
    str s18, [x6], #0x4
    tbz x15, #0, label_175
    st1 { v10.h }[2], [x16]
    st1 { v14.h }[2], [x7]
    st1 { v18.h }[2], [x6]
    b label_175
KAI_ASM_LABEL(label_166)  // Height 3: Partial direct writeback: partial_0_16
    tbz x15, #0, label_175
    str h10, [x16, #0]
    str h14, [x7, #0]
    str h18, [x6, #0]
    b label_175
KAI_ASM_LABEL(label_167)  // Height 3: Partial direct writeback: partial_3_0
    tbz x15, #3, label_171
    st1 { v8.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    tbz x15, #2, label_169
    str d9, [x16], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    tbz x15, #1, label_168
    st1 { v9.s }[2], [x16], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    tbz x15, #0, label_175
    st1 { v9.h }[6], [x16]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    b label_175
KAI_ASM_LABEL(label_168)  // Height 3: Partial direct writeback: partial_0_12
    tbz x15, #0, label_175
    st1 { v9.h }[4], [x16]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    b label_175
KAI_ASM_LABEL(label_169)  // Height 3: Partial direct writeback: partial_1_8
    tbz x15, #1, label_170
    str s9, [x16], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    tbz x15, #0, label_175
    st1 { v9.h }[2], [x16]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    b label_175
KAI_ASM_LABEL(label_170)  // Height 3: Partial direct writeback: partial_0_8
    tbz x15, #0, label_175
    str h9, [x16, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    b label_175
KAI_ASM_LABEL(label_171)  // Height 3: Partial direct writeback: partial_2_0
    tbz x15, #2, label_173
    str d8, [x16], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    tbz x15, #1, label_172
    st1 { v8.s }[2], [x16], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    tbz x15, #0, label_175
    st1 { v8.h }[6], [x16]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    b label_175
KAI_ASM_LABEL(label_172)  // Height 3: Partial direct writeback: partial_0_4
    tbz x15, #0, label_175
    st1 { v8.h }[4], [x16]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    b label_175
KAI_ASM_LABEL(label_173)  // Height 3: Partial direct writeback: partial_1_0
    tbz x15, #1, label_174
    str s8, [x16], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    tbz x15, #0, label_175
    st1 { v8.h }[2], [x16]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    b label_175
KAI_ASM_LABEL(label_174)  // Height 3: Partial direct writeback: partial_0_0
    str h8, [x16, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
KAI_ASM_LABEL(label_175)  // Height 3: Partial direct writeback: Done
    b label_177
KAI_ASM_LABEL(label_176)  // Height 3: Full writeback
    str q8, [x16, #0]
    str q9, [x16, #0x10]
    str q10, [x16, #0x20]
    str q11, [x16, #0x30]
    add x16, x16, #0x40
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q14, [x7, #0x20]
    str q15, [x7, #0x30]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q18, [x6, #0x20]
    str q19, [x6, #0x30]
KAI_ASM_LABEL(label_177)  // Height 3: Writeback done
    subs x15, x15, #0x20
    bgt label_120
    b label_355
KAI_ASM_LABEL(label_178)  // Height 4
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_179)  // Height 4: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0x18
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_180
    cmp x15, #0x10
    mov x9, x12
    bgt label_180
    cmp x15, #0x8
    mov x10, x12
    bgt label_180
    mov x11, x12
KAI_ASM_LABEL(label_180)  // Height 4: B setup done
    cbz x13, label_188
    cmp x15, #0x20
    bge label_186
    cbnz x21, label_185
    mov x2, x15
    mov x1, SP
    cmp x2, #0x8
    blt label_182
KAI_ASM_LABEL(label_181)  // Height 4: Partial bias load: vector loop
    ld1 { v16.8h }, [x13], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_181
KAI_ASM_LABEL(label_182)  // Height 4: Partial bias load: vector loop skip
    cbz x2, label_184
KAI_ASM_LABEL(label_183)  // Height 4: Partial bias load: element loop
    ldr h16, [x13], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_183
KAI_ASM_LABEL(label_184)  // Height 4: Partial bias load: element loop skip
KAI_ASM_LABEL(label_185)  // Height 4: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_187
KAI_ASM_LABEL(label_186)  // Height 4: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_187)  // Height 4: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fcvtn v16.4h, v16.4s
    dup v16.8h, v16.h[0]
    fmul v8.8h, v8.8h, v16.8h
    fmul v9.8h, v9.8h, v16.8h
    fmul v10.8h, v10.8h, v16.8h
    fmul v11.8h, v11.8h, v16.8h
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    mov v20.16b, v8.16b
    mov v21.16b, v9.16b
    mov v22.16b, v10.16b
    mov v23.16b, v11.16b
    b label_208
KAI_ASM_LABEL(label_188)  // Height 4: no bias
    tbz x19, #0, label_207
    ldr x1, [x0, #0x58]
    cmp x15, #0x20
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    bge label_205
    tbz x15, #4, label_196
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v9.8h }, [x16], #0x10
    ld1 { v13.8h }, [x7], #0x10
    ld1 { v17.8h }, [x6], #0x10
    ld1 { v21.8h }, [x5], #0x10
    tbz x15, #3, label_192
    ld1 { v10.8h }, [x16], #0x10
    ld1 { v14.8h }, [x7], #0x10
    ld1 { v18.8h }, [x6], #0x10
    ld1 { v22.8h }, [x5], #0x10
    tbz x15, #2, label_190
    ldr d11, [x16], #0x8
    ldr d15, [x7], #0x8
    ldr d19, [x6], #0x8
    ldr d23, [x5], #0x8
    tbz x15, #1, label_189
    ld1 { v11.s }[2], [x16], #0x4
    ld1 { v15.s }[2], [x7], #0x4
    mov x1, #0x3c
    ld1 { v19.s }[2], [x6], #0x4
    ld1 { v23.s }[2], [x5], #0x4
    tbz x15, #0, label_204
    ld1 { v11.h }[6], [x16]
    ld1 { v15.h }[6], [x7]
    ld1 { v19.h }[6], [x6]
    ld1 { v23.h }[6], [x5]
    b label_204
KAI_ASM_LABEL(label_189)  // Height 4: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x15, #0, label_204
    ld1 { v11.h }[4], [x16]
    ld1 { v15.h }[4], [x7]
    ld1 { v19.h }[4], [x6]
    ld1 { v23.h }[4], [x5]
    b label_204
KAI_ASM_LABEL(label_190)  // Height 4: Partial accumulate: partial_1_24
    tbz x15, #1, label_191
    ldr s11, [x16], #0x4
    ldr s15, [x7], #0x4
    mov x1, #0x34
    ldr s19, [x6], #0x4
    ldr s23, [x5], #0x4
    tbz x15, #0, label_204
    ld1 { v11.h }[2], [x16]
    ld1 { v15.h }[2], [x7]
    ld1 { v19.h }[2], [x6]
    ld1 { v23.h }[2], [x5]
    b label_204
KAI_ASM_LABEL(label_191)  // Height 4: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x15, #0, label_204
    ldr h11, [x16, #0]
    ldr h15, [x7, #0]
    ldr h19, [x6, #0]
    ldr h23, [x5, #0]
    b label_204
KAI_ASM_LABEL(label_192)  // Height 4: Partial accumulate: partial_2_16
    tbz x15, #2, label_194
    ldr d10, [x16], #0x8
    ldr d14, [x7], #0x8
    ldr d18, [x6], #0x8
    ldr d22, [x5], #0x8
    tbz x15, #1, label_193
    ld1 { v10.s }[2], [x16], #0x4
    ld1 { v14.s }[2], [x7], #0x4
    mov x1, #0x2c
    ld1 { v18.s }[2], [x6], #0x4
    ld1 { v22.s }[2], [x5], #0x4
    tbz x15, #0, label_204
    ld1 { v10.h }[6], [x16]
    ld1 { v14.h }[6], [x7]
    ld1 { v18.h }[6], [x6]
    ld1 { v22.h }[6], [x5]
    b label_204
KAI_ASM_LABEL(label_193)  // Height 4: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x15, #0, label_204
    ld1 { v10.h }[4], [x16]
    ld1 { v14.h }[4], [x7]
    ld1 { v18.h }[4], [x6]
    ld1 { v22.h }[4], [x5]
    b label_204
KAI_ASM_LABEL(label_194)  // Height 4: Partial accumulate: partial_1_16
    tbz x15, #1, label_195
    ldr s10, [x16], #0x4
    ldr s14, [x7], #0x4
    mov x1, #0x24
    ldr s18, [x6], #0x4
    ldr s22, [x5], #0x4
    tbz x15, #0, label_204
    ld1 { v10.h }[2], [x16]
    ld1 { v14.h }[2], [x7]
    ld1 { v18.h }[2], [x6]
    ld1 { v22.h }[2], [x5]
    b label_204
KAI_ASM_LABEL(label_195)  // Height 4: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x15, #0, label_204
    ldr h10, [x16, #0]
    ldr h14, [x7, #0]
    ldr h18, [x6, #0]
    ldr h22, [x5, #0]
    b label_204
KAI_ASM_LABEL(label_196)  // Height 4: Partial accumulate: partial_3_0
    tbz x15, #3, label_200
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    tbz x15, #2, label_198
    ldr d9, [x16], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    tbz x15, #1, label_197
    ld1 { v9.s }[2], [x16], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    ld1 { v17.s }[2], [x6], #0x4
    ld1 { v21.s }[2], [x5], #0x4
    tbz x15, #0, label_204
    ld1 { v9.h }[6], [x16]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    ld1 { v21.h }[6], [x5]
    b label_204
KAI_ASM_LABEL(label_197)  // Height 4: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x15, #0, label_204
    ld1 { v9.h }[4], [x16]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    ld1 { v21.h }[4], [x5]
    b label_204
KAI_ASM_LABEL(label_198)  // Height 4: Partial accumulate: partial_1_8
    tbz x15, #1, label_199
    ldr s9, [x16], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    ldr s17, [x6], #0x4
    ldr s21, [x5], #0x4
    tbz x15, #0, label_204
    ld1 { v9.h }[2], [x16]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    ld1 { v21.h }[2], [x5]
    b label_204
KAI_ASM_LABEL(label_199)  // Height 4: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x15, #0, label_204
    ldr h9, [x16, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    ldr h21, [x5, #0]
    b label_204
KAI_ASM_LABEL(label_200)  // Height 4: Partial accumulate: partial_2_0
    tbz x15, #2, label_202
    ldr d8, [x16], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    tbz x15, #1, label_201
    ld1 { v8.s }[2], [x16], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    ld1 { v16.s }[2], [x6], #0x4
    ld1 { v20.s }[2], [x5], #0x4
    tbz x15, #0, label_204
    ld1 { v8.h }[6], [x16]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    ld1 { v20.h }[6], [x5]
    b label_204
KAI_ASM_LABEL(label_201)  // Height 4: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x15, #0, label_204
    ld1 { v8.h }[4], [x16]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    ld1 { v20.h }[4], [x5]
    b label_204
KAI_ASM_LABEL(label_202)  // Height 4: Partial accumulate: partial_1_0
    tbz x15, #1, label_203
    ldr s8, [x16], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    ldr s16, [x6], #0x4
    ldr s20, [x5], #0x4
    tbz x15, #0, label_204
    ld1 { v8.h }[2], [x16]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    ld1 { v20.h }[2], [x5]
    b label_204
KAI_ASM_LABEL(label_203)  // Height 4: Partial accumulate: partial_0_0
    ldr h8, [x16, #0]
    ldr h12, [x7, #0]
    mov x1, #0
    ldr h16, [x6, #0]
    ldr h20, [x5, #0]
KAI_ASM_LABEL(label_204)  // Height 4: Partial accumulate: Done
    sub x16, x16, x1
    b label_206
KAI_ASM_LABEL(label_205)  // Height 4: full accumulate
    ldr q8, [x16, #0]
    ldr q9, [x16, #0x10]
    ldr q10, [x16, #0x20]
    ldr q11, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q16, [x6, #0]
    ldr q17, [x6, #0x10]
    ldr q18, [x6, #0x20]
    ldr q19, [x6, #0x30]
    ldr q20, [x5, #0]
    ldr q21, [x5, #0x10]
    ldr q22, [x5, #0x20]
    ldr q23, [x5, #0x30]
KAI_ASM_LABEL(label_206)  // Height 4: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fcvtn v0.4h, v0.4s
    dup v0.8h, v0.h[0]
    fmul v8.8h, v8.8h, v0.8h
    fmul v9.8h, v9.8h, v0.8h
    fmul v10.8h, v10.8h, v0.8h
    fmul v11.8h, v11.8h, v0.8h
    fmul v12.8h, v12.8h, v0.8h
    fmul v13.8h, v13.8h, v0.8h
    fmul v14.8h, v14.8h, v0.8h
    fmul v15.8h, v15.8h, v0.8h
    fmul v16.8h, v16.8h, v0.8h
    fmul v17.8h, v17.8h, v0.8h
    fmul v18.8h, v18.8h, v0.8h
    fmul v19.8h, v19.8h, v0.8h
    fmul v20.8h, v20.8h, v0.8h
    fmul v21.8h, v21.8h, v0.8h
    fmul v22.8h, v22.8h, v0.8h
    fmul v23.8h, v23.8h, v0.8h
    fmul v24.8h, v24.8h, v0.8h
    fmul v25.8h, v25.8h, v0.8h
    fmul v26.8h, v26.8h, v0.8h
    fmul v27.8h, v27.8h, v0.8h
    fmul v28.8h, v28.8h, v0.8h
    fmul v29.8h, v29.8h, v0.8h
    fmul v30.8h, v30.8h, v0.8h
    fmul v31.8h, v31.8h, v0.8h
    b label_208
KAI_ASM_LABEL(label_207)  // Height 4: no accumulate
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
KAI_ASM_LABEL(label_208)  // Height 4: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_209
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    b label_211
KAI_ASM_LABEL(label_209)  // Height 4: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_210)  // Height 4: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x17, LSL #0x3]
    ldr x7, [x2, x17, LSL #0x3]
    add x1, x1, x21, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    cbnz x17, label_211
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
    add x4, x4, x3, LSL #1
KAI_ASM_LABEL(label_211)  // Height 4: input setup done
    cmp x7, #0x8
    blt label_214
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q3, [x4, #0]
    ldr q6, [x12, #0]
    ldr q7, [x11, #0]
    blt label_213
KAI_ASM_LABEL(label_212)  // Height 4: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    ldr q6, [x10, #0]
    cmp x7, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    ldr q7, [x9, #0]
    add x4, x4, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    fmla v21.8h, v7.8h, v3.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    fmla v23.8h, v7.8h, v3.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    fmla v21.8h, v7.8h, v3.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    fmla v23.8h, v7.8h, v3.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    fmla v21.8h, v7.8h, v3.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    fmla v23.8h, v7.8h, v3.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    fmla v21.8h, v7.8h, v3.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    fmla v23.8h, v7.8h, v3.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    fmla v21.8h, v7.8h, v3.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    fmla v23.8h, v7.8h, v3.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    fmla v21.8h, v7.8h, v3.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    fmla v23.8h, v7.8h, v3.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    fmla v21.8h, v7.8h, v3.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    ldr q6, [x12, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr q0, [x8, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr q1, [x6, #0]
    fmla v19.8h, v7.8h, v2.h[7]
    ldr q2, [x5, #0]
    fmla v23.8h, v7.8h, v3.h[7]
    ldr q3, [x4, #0]
    ldr q7, [x11, #0]
    bge label_212
KAI_ASM_LABEL(label_213)  // Height 4: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    ldr q6, [x10, #0]
    add x6, x6, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    add x5, x5, #0x10
    add x4, x4, #0x10
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    ldr q7, [x9, #0]
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    fmla v21.8h, v7.8h, v3.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    fmla v23.8h, v7.8h, v3.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    fmla v21.8h, v7.8h, v3.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    fmla v23.8h, v7.8h, v3.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    fmla v21.8h, v7.8h, v3.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    fmla v23.8h, v7.8h, v3.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    fmla v21.8h, v7.8h, v3.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    fmla v23.8h, v7.8h, v3.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    fmla v21.8h, v7.8h, v3.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    fmla v23.8h, v7.8h, v3.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    fmla v21.8h, v7.8h, v3.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    fmla v23.8h, v7.8h, v3.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    fmla v21.8h, v7.8h, v3.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
    fmla v15.8h, v7.8h, v1.h[7]
    fmla v19.8h, v7.8h, v2.h[7]
    fmla v23.8h, v7.8h, v3.h[7]
KAI_ASM_LABEL(label_214)  // Height 4: Multiply loop: Main loop skip
    cbz x7, label_216
KAI_ASM_LABEL(label_215)  // Height 4: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr h2, [x5], #0x2
    ldr h3, [x4], #0x2
    ldr q6, [x12, #0]
    ldr q7, [x11, #0]
    add x12, x12, #0x10
    add x11, x11, #0x10
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    ldr q6, [x10, #0]
    add x10, x10, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    ldr q7, [x9, #0]
    add x9, x9, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    cbnz x7, label_215
KAI_ASM_LABEL(label_216)  // Height 4: Multiply loop: No odd multiplies
    tbz x19, #3, label_217
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_210
KAI_ASM_LABEL(label_217)  // Height 4: no string loop
    ldr x1, [x0, #0x58]
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    tbz x19, #1, label_218
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.8h }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtn v2.4h, v2.4s
    dup v2.8h, v2.h[0]
    fmul v8.8h, v8.8h, v2.8h
    fmul v9.8h, v9.8h, v2.8h
    fmul v10.8h, v10.8h, v2.8h
    fmul v11.8h, v11.8h, v2.8h
    fmul v12.8h, v12.8h, v2.8h
    fmul v13.8h, v13.8h, v2.8h
    fmul v14.8h, v14.8h, v2.8h
    fmul v15.8h, v15.8h, v2.8h
    fmul v16.8h, v16.8h, v2.8h
    fmul v17.8h, v17.8h, v2.8h
    fmul v18.8h, v18.8h, v2.8h
    fmul v19.8h, v19.8h, v2.8h
    fmul v20.8h, v20.8h, v2.8h
    fmul v21.8h, v21.8h, v2.8h
    fmul v22.8h, v22.8h, v2.8h
    fmul v23.8h, v23.8h, v2.8h
    fmin v8.8h, v8.8h, v1.8h
    fmin v9.8h, v9.8h, v1.8h
    fmin v10.8h, v10.8h, v1.8h
    fmin v11.8h, v11.8h, v1.8h
    fmin v12.8h, v12.8h, v1.8h
    fmin v13.8h, v13.8h, v1.8h
    fmin v14.8h, v14.8h, v1.8h
    fmin v15.8h, v15.8h, v1.8h
    fmin v16.8h, v16.8h, v1.8h
    fmin v17.8h, v17.8h, v1.8h
    fmin v18.8h, v18.8h, v1.8h
    fmin v19.8h, v19.8h, v1.8h
    fmin v20.8h, v20.8h, v1.8h
    fmin v21.8h, v21.8h, v1.8h
    fmin v22.8h, v22.8h, v1.8h
    fmin v23.8h, v23.8h, v1.8h
    fmax v8.8h, v8.8h, v0.8h
    fmax v9.8h, v9.8h, v0.8h
    fmax v10.8h, v10.8h, v0.8h
    fmax v11.8h, v11.8h, v0.8h
    fmax v12.8h, v12.8h, v0.8h
    fmax v13.8h, v13.8h, v0.8h
    fmax v14.8h, v14.8h, v0.8h
    fmax v15.8h, v15.8h, v0.8h
    fmax v16.8h, v16.8h, v0.8h
    fmax v17.8h, v17.8h, v0.8h
    fmax v18.8h, v18.8h, v0.8h
    fmax v19.8h, v19.8h, v0.8h
    fmax v20.8h, v20.8h, v0.8h
    fmax v21.8h, v21.8h, v0.8h
    fmax v22.8h, v22.8h, v0.8h
    fmax v23.8h, v23.8h, v0.8h
KAI_ASM_LABEL(label_218)  // Height 4: No activation
    cmp x15, #0x20
    bge label_235
    tbz x15, #4, label_226
    st1 { v8.8h }, [x16], #0x10
    st1 { v9.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v13.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v17.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    st1 { v21.8h }, [x5], #0x10
    tbz x15, #3, label_222
    st1 { v10.8h }, [x16], #0x10
    st1 { v14.8h }, [x7], #0x10
    st1 { v18.8h }, [x6], #0x10
    st1 { v22.8h }, [x5], #0x10
    tbz x15, #2, label_220
    str d11, [x16], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    str d23, [x5], #0x8
    tbz x15, #1, label_219
    st1 { v11.s }[2], [x16], #0x4
    st1 { v15.s }[2], [x7], #0x4
    st1 { v19.s }[2], [x6], #0x4
    st1 { v23.s }[2], [x5], #0x4
    tbz x15, #0, label_234
    st1 { v11.h }[6], [x16]
    st1 { v15.h }[6], [x7]
    st1 { v19.h }[6], [x6]
    st1 { v23.h }[6], [x5]
    b label_234
KAI_ASM_LABEL(label_219)  // Height 4: Partial direct writeback: partial_0_28
    tbz x15, #0, label_234
    st1 { v11.h }[4], [x16]
    st1 { v15.h }[4], [x7]
    st1 { v19.h }[4], [x6]
    st1 { v23.h }[4], [x5]
    b label_234
KAI_ASM_LABEL(label_220)  // Height 4: Partial direct writeback: partial_1_24
    tbz x15, #1, label_221
    str s11, [x16], #0x4
    str s15, [x7], #0x4
    str s19, [x6], #0x4
    str s23, [x5], #0x4
    tbz x15, #0, label_234
    st1 { v11.h }[2], [x16]
    st1 { v15.h }[2], [x7]
    st1 { v19.h }[2], [x6]
    st1 { v23.h }[2], [x5]
    b label_234
KAI_ASM_LABEL(label_221)  // Height 4: Partial direct writeback: partial_0_24
    tbz x15, #0, label_234
    str h11, [x16, #0]
    str h15, [x7, #0]
    str h19, [x6, #0]
    str h23, [x5, #0]
    b label_234
KAI_ASM_LABEL(label_222)  // Height 4: Partial direct writeback: partial_2_16
    tbz x15, #2, label_224
    str d10, [x16], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    str d22, [x5], #0x8
    tbz x15, #1, label_223
    st1 { v10.s }[2], [x16], #0x4
    st1 { v14.s }[2], [x7], #0x4
    st1 { v18.s }[2], [x6], #0x4
    st1 { v22.s }[2], [x5], #0x4
    tbz x15, #0, label_234
    st1 { v10.h }[6], [x16]
    st1 { v14.h }[6], [x7]
    st1 { v18.h }[6], [x6]
    st1 { v22.h }[6], [x5]
    b label_234
KAI_ASM_LABEL(label_223)  // Height 4: Partial direct writeback: partial_0_20
    tbz x15, #0, label_234
    st1 { v10.h }[4], [x16]
    st1 { v14.h }[4], [x7]
    st1 { v18.h }[4], [x6]
    st1 { v22.h }[4], [x5]
    b label_234
KAI_ASM_LABEL(label_224)  // Height 4: Partial direct writeback: partial_1_16
    tbz x15, #1, label_225
    str s10, [x16], #0x4
    str s14, [x7], #0x4
    str s18, [x6], #0x4
    str s22, [x5], #0x4
    tbz x15, #0, label_234
    st1 { v10.h }[2], [x16]
    st1 { v14.h }[2], [x7]
    st1 { v18.h }[2], [x6]
    st1 { v22.h }[2], [x5]
    b label_234
KAI_ASM_LABEL(label_225)  // Height 4: Partial direct writeback: partial_0_16
    tbz x15, #0, label_234
    str h10, [x16, #0]
    str h14, [x7, #0]
    str h18, [x6, #0]
    str h22, [x5, #0]
    b label_234
KAI_ASM_LABEL(label_226)  // Height 4: Partial direct writeback: partial_3_0
    tbz x15, #3, label_230
    st1 { v8.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    tbz x15, #2, label_228
    str d9, [x16], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    tbz x15, #1, label_227
    st1 { v9.s }[2], [x16], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    st1 { v21.s }[2], [x5], #0x4
    tbz x15, #0, label_234
    st1 { v9.h }[6], [x16]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    st1 { v21.h }[6], [x5]
    b label_234
KAI_ASM_LABEL(label_227)  // Height 4: Partial direct writeback: partial_0_12
    tbz x15, #0, label_234
    st1 { v9.h }[4], [x16]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    st1 { v21.h }[4], [x5]
    b label_234
KAI_ASM_LABEL(label_228)  // Height 4: Partial direct writeback: partial_1_8
    tbz x15, #1, label_229
    str s9, [x16], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    str s21, [x5], #0x4
    tbz x15, #0, label_234
    st1 { v9.h }[2], [x16]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    st1 { v21.h }[2], [x5]
    b label_234
KAI_ASM_LABEL(label_229)  // Height 4: Partial direct writeback: partial_0_8
    tbz x15, #0, label_234
    str h9, [x16, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    str h21, [x5, #0]
    b label_234
KAI_ASM_LABEL(label_230)  // Height 4: Partial direct writeback: partial_2_0
    tbz x15, #2, label_232
    str d8, [x16], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    tbz x15, #1, label_231
    st1 { v8.s }[2], [x16], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    st1 { v20.s }[2], [x5], #0x4
    tbz x15, #0, label_234
    st1 { v8.h }[6], [x16]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    st1 { v20.h }[6], [x5]
    b label_234
KAI_ASM_LABEL(label_231)  // Height 4: Partial direct writeback: partial_0_4
    tbz x15, #0, label_234
    st1 { v8.h }[4], [x16]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    st1 { v20.h }[4], [x5]
    b label_234
KAI_ASM_LABEL(label_232)  // Height 4: Partial direct writeback: partial_1_0
    tbz x15, #1, label_233
    str s8, [x16], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    str s20, [x5], #0x4
    tbz x15, #0, label_234
    st1 { v8.h }[2], [x16]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    st1 { v20.h }[2], [x5]
    b label_234
KAI_ASM_LABEL(label_233)  // Height 4: Partial direct writeback: partial_0_0
    str h8, [x16, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
    str h20, [x5, #0]
KAI_ASM_LABEL(label_234)  // Height 4: Partial direct writeback: Done
    b label_236
KAI_ASM_LABEL(label_235)  // Height 4: Full writeback
    str q8, [x16, #0]
    str q9, [x16, #0x10]
    str q10, [x16, #0x20]
    str q11, [x16, #0x30]
    add x16, x16, #0x40
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q14, [x7, #0x20]
    str q15, [x7, #0x30]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q18, [x6, #0x20]
    str q19, [x6, #0x30]
    str q20, [x5, #0]
    str q21, [x5, #0x10]
    str q22, [x5, #0x20]
    str q23, [x5, #0x30]
KAI_ASM_LABEL(label_236)  // Height 4: Writeback done
    subs x15, x15, #0x20
    bgt label_179
    b label_355
KAI_ASM_LABEL(label_237)  // Height 5
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_238)  // Height 5: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0x18
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_239
    cmp x15, #0x10
    mov x9, x12
    bgt label_239
    cmp x15, #0x8
    mov x10, x12
    bgt label_239
    mov x11, x12
KAI_ASM_LABEL(label_239)  // Height 5: B setup done
    cbz x13, label_247
    cmp x15, #0x20
    bge label_245
    cbnz x21, label_244
    mov x2, x15
    mov x1, SP
    cmp x2, #0x8
    blt label_241
KAI_ASM_LABEL(label_240)  // Height 5: Partial bias load: vector loop
    ld1 { v16.8h }, [x13], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_240
KAI_ASM_LABEL(label_241)  // Height 5: Partial bias load: vector loop skip
    cbz x2, label_243
KAI_ASM_LABEL(label_242)  // Height 5: Partial bias load: element loop
    ldr h16, [x13], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_242
KAI_ASM_LABEL(label_243)  // Height 5: Partial bias load: element loop skip
KAI_ASM_LABEL(label_244)  // Height 5: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_246
KAI_ASM_LABEL(label_245)  // Height 5: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_246)  // Height 5: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fcvtn v16.4h, v16.4s
    dup v16.8h, v16.h[0]
    fmul v8.8h, v8.8h, v16.8h
    fmul v9.8h, v9.8h, v16.8h
    fmul v10.8h, v10.8h, v16.8h
    fmul v11.8h, v11.8h, v16.8h
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    mov v20.16b, v8.16b
    mov v21.16b, v9.16b
    mov v22.16b, v10.16b
    mov v23.16b, v11.16b
    mov v24.16b, v8.16b
    mov v25.16b, v9.16b
    mov v26.16b, v10.16b
    mov v27.16b, v11.16b
    b label_267
KAI_ASM_LABEL(label_247)  // Height 5: no bias
    tbz x19, #0, label_266
    ldr x1, [x0, #0x58]
    cmp x15, #0x20
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    bge label_264
    tbz x15, #4, label_255
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v24.8h }, [x4], #0x10
    ld1 { v9.8h }, [x16], #0x10
    ld1 { v13.8h }, [x7], #0x10
    ld1 { v17.8h }, [x6], #0x10
    ld1 { v21.8h }, [x5], #0x10
    ld1 { v25.8h }, [x4], #0x10
    tbz x15, #3, label_251
    ld1 { v10.8h }, [x16], #0x10
    ld1 { v14.8h }, [x7], #0x10
    ld1 { v18.8h }, [x6], #0x10
    ld1 { v22.8h }, [x5], #0x10
    ld1 { v26.8h }, [x4], #0x10
    tbz x15, #2, label_249
    ldr d11, [x16], #0x8
    ldr d15, [x7], #0x8
    ldr d19, [x6], #0x8
    ldr d23, [x5], #0x8
    ldr d27, [x4], #0x8
    tbz x15, #1, label_248
    ld1 { v11.s }[2], [x16], #0x4
    ld1 { v15.s }[2], [x7], #0x4
    mov x1, #0x3c
    ld1 { v19.s }[2], [x6], #0x4
    ld1 { v23.s }[2], [x5], #0x4
    ld1 { v27.s }[2], [x4], #0x4
    tbz x15, #0, label_263
    ld1 { v11.h }[6], [x16]
    ld1 { v15.h }[6], [x7]
    ld1 { v19.h }[6], [x6]
    ld1 { v23.h }[6], [x5]
    ld1 { v27.h }[6], [x4]
    b label_263
KAI_ASM_LABEL(label_248)  // Height 5: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x15, #0, label_263
    ld1 { v11.h }[4], [x16]
    ld1 { v15.h }[4], [x7]
    ld1 { v19.h }[4], [x6]
    ld1 { v23.h }[4], [x5]
    ld1 { v27.h }[4], [x4]
    b label_263
KAI_ASM_LABEL(label_249)  // Height 5: Partial accumulate: partial_1_24
    tbz x15, #1, label_250
    ldr s11, [x16], #0x4
    ldr s15, [x7], #0x4
    mov x1, #0x34
    ldr s19, [x6], #0x4
    ldr s23, [x5], #0x4
    ldr s27, [x4], #0x4
    tbz x15, #0, label_263
    ld1 { v11.h }[2], [x16]
    ld1 { v15.h }[2], [x7]
    ld1 { v19.h }[2], [x6]
    ld1 { v23.h }[2], [x5]
    ld1 { v27.h }[2], [x4]
    b label_263
KAI_ASM_LABEL(label_250)  // Height 5: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x15, #0, label_263
    ldr h11, [x16, #0]
    ldr h15, [x7, #0]
    ldr h19, [x6, #0]
    ldr h23, [x5, #0]
    ldr h27, [x4, #0]
    b label_263
KAI_ASM_LABEL(label_251)  // Height 5: Partial accumulate: partial_2_16
    tbz x15, #2, label_253
    ldr d10, [x16], #0x8
    ldr d14, [x7], #0x8
    ldr d18, [x6], #0x8
    ldr d22, [x5], #0x8
    ldr d26, [x4], #0x8
    tbz x15, #1, label_252
    ld1 { v10.s }[2], [x16], #0x4
    ld1 { v14.s }[2], [x7], #0x4
    mov x1, #0x2c
    ld1 { v18.s }[2], [x6], #0x4
    ld1 { v22.s }[2], [x5], #0x4
    ld1 { v26.s }[2], [x4], #0x4
    tbz x15, #0, label_263
    ld1 { v10.h }[6], [x16]
    ld1 { v14.h }[6], [x7]
    ld1 { v18.h }[6], [x6]
    ld1 { v22.h }[6], [x5]
    ld1 { v26.h }[6], [x4]
    b label_263
KAI_ASM_LABEL(label_252)  // Height 5: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x15, #0, label_263
    ld1 { v10.h }[4], [x16]
    ld1 { v14.h }[4], [x7]
    ld1 { v18.h }[4], [x6]
    ld1 { v22.h }[4], [x5]
    ld1 { v26.h }[4], [x4]
    b label_263
KAI_ASM_LABEL(label_253)  // Height 5: Partial accumulate: partial_1_16
    tbz x15, #1, label_254
    ldr s10, [x16], #0x4
    ldr s14, [x7], #0x4
    mov x1, #0x24
    ldr s18, [x6], #0x4
    ldr s22, [x5], #0x4
    ldr s26, [x4], #0x4
    tbz x15, #0, label_263
    ld1 { v10.h }[2], [x16]
    ld1 { v14.h }[2], [x7]
    ld1 { v18.h }[2], [x6]
    ld1 { v22.h }[2], [x5]
    ld1 { v26.h }[2], [x4]
    b label_263
KAI_ASM_LABEL(label_254)  // Height 5: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x15, #0, label_263
    ldr h10, [x16, #0]
    ldr h14, [x7, #0]
    ldr h18, [x6, #0]
    ldr h22, [x5, #0]
    ldr h26, [x4, #0]
    b label_263
KAI_ASM_LABEL(label_255)  // Height 5: Partial accumulate: partial_3_0
    tbz x15, #3, label_259
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v24.8h }, [x4], #0x10
    tbz x15, #2, label_257
    ldr d9, [x16], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d25, [x4], #0x8
    tbz x15, #1, label_256
    ld1 { v9.s }[2], [x16], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    ld1 { v17.s }[2], [x6], #0x4
    ld1 { v21.s }[2], [x5], #0x4
    ld1 { v25.s }[2], [x4], #0x4
    tbz x15, #0, label_263
    ld1 { v9.h }[6], [x16]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    ld1 { v21.h }[6], [x5]
    ld1 { v25.h }[6], [x4]
    b label_263
KAI_ASM_LABEL(label_256)  // Height 5: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x15, #0, label_263
    ld1 { v9.h }[4], [x16]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    ld1 { v21.h }[4], [x5]
    ld1 { v25.h }[4], [x4]
    b label_263
KAI_ASM_LABEL(label_257)  // Height 5: Partial accumulate: partial_1_8
    tbz x15, #1, label_258
    ldr s9, [x16], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    ldr s17, [x6], #0x4
    ldr s21, [x5], #0x4
    ldr s25, [x4], #0x4
    tbz x15, #0, label_263
    ld1 { v9.h }[2], [x16]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    ld1 { v21.h }[2], [x5]
    ld1 { v25.h }[2], [x4]
    b label_263
KAI_ASM_LABEL(label_258)  // Height 5: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x15, #0, label_263
    ldr h9, [x16, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    ldr h21, [x5, #0]
    ldr h25, [x4, #0]
    b label_263
KAI_ASM_LABEL(label_259)  // Height 5: Partial accumulate: partial_2_0
    tbz x15, #2, label_261
    ldr d8, [x16], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d24, [x4], #0x8
    tbz x15, #1, label_260
    ld1 { v8.s }[2], [x16], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    ld1 { v16.s }[2], [x6], #0x4
    ld1 { v20.s }[2], [x5], #0x4
    ld1 { v24.s }[2], [x4], #0x4
    tbz x15, #0, label_263
    ld1 { v8.h }[6], [x16]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    ld1 { v20.h }[6], [x5]
    ld1 { v24.h }[6], [x4]
    b label_263
KAI_ASM_LABEL(label_260)  // Height 5: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x15, #0, label_263
    ld1 { v8.h }[4], [x16]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    ld1 { v20.h }[4], [x5]
    ld1 { v24.h }[4], [x4]
    b label_263
KAI_ASM_LABEL(label_261)  // Height 5: Partial accumulate: partial_1_0
    tbz x15, #1, label_262
    ldr s8, [x16], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    ldr s16, [x6], #0x4
    ldr s20, [x5], #0x4
    ldr s24, [x4], #0x4
    tbz x15, #0, label_263
    ld1 { v8.h }[2], [x16]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    ld1 { v20.h }[2], [x5]
    ld1 { v24.h }[2], [x4]
    b label_263
KAI_ASM_LABEL(label_262)  // Height 5: Partial accumulate: partial_0_0
    ldr h8, [x16, #0]
    ldr h12, [x7, #0]
    mov x1, #0
    ldr h16, [x6, #0]
    ldr h20, [x5, #0]
    ldr h24, [x4, #0]
KAI_ASM_LABEL(label_263)  // Height 5: Partial accumulate: Done
    sub x16, x16, x1
    b label_265
KAI_ASM_LABEL(label_264)  // Height 5: full accumulate
    ldr q8, [x16, #0]
    ldr q9, [x16, #0x10]
    ldr q10, [x16, #0x20]
    ldr q11, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q16, [x6, #0]
    ldr q17, [x6, #0x10]
    ldr q18, [x6, #0x20]
    ldr q19, [x6, #0x30]
    ldr q20, [x5, #0]
    ldr q21, [x5, #0x10]
    ldr q22, [x5, #0x20]
    ldr q23, [x5, #0x30]
    ldr q24, [x4, #0]
    ldr q25, [x4, #0x10]
    ldr q26, [x4, #0x20]
    ldr q27, [x4, #0x30]
KAI_ASM_LABEL(label_265)  // Height 5: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fcvtn v0.4h, v0.4s
    dup v0.8h, v0.h[0]
    fmul v8.8h, v8.8h, v0.8h
    fmul v9.8h, v9.8h, v0.8h
    fmul v10.8h, v10.8h, v0.8h
    fmul v11.8h, v11.8h, v0.8h
    fmul v12.8h, v12.8h, v0.8h
    fmul v13.8h, v13.8h, v0.8h
    fmul v14.8h, v14.8h, v0.8h
    fmul v15.8h, v15.8h, v0.8h
    fmul v16.8h, v16.8h, v0.8h
    fmul v17.8h, v17.8h, v0.8h
    fmul v18.8h, v18.8h, v0.8h
    fmul v19.8h, v19.8h, v0.8h
    fmul v20.8h, v20.8h, v0.8h
    fmul v21.8h, v21.8h, v0.8h
    fmul v22.8h, v22.8h, v0.8h
    fmul v23.8h, v23.8h, v0.8h
    fmul v24.8h, v24.8h, v0.8h
    fmul v25.8h, v25.8h, v0.8h
    fmul v26.8h, v26.8h, v0.8h
    fmul v27.8h, v27.8h, v0.8h
    fmul v28.8h, v28.8h, v0.8h
    fmul v29.8h, v29.8h, v0.8h
    fmul v30.8h, v30.8h, v0.8h
    fmul v31.8h, v31.8h, v0.8h
    b label_267
KAI_ASM_LABEL(label_266)  // Height 5: no accumulate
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
KAI_ASM_LABEL(label_267)  // Height 5: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_268
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    b label_270
KAI_ASM_LABEL(label_268)  // Height 5: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_269)  // Height 5: String loop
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
    cbnz x17, label_270
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
    add x4, x4, x3, LSL #1
    add x2, x2, x3, LSL #1
KAI_ASM_LABEL(label_270)  // Height 5: input setup done
    cmp x7, #0x8
    blt label_273
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q3, [x4, #0]
    ldr q4, [x2, #0]
    ldr q6, [x12, #0]
    ldr q7, [x11, #0]
    blt label_272
KAI_ASM_LABEL(label_271)  // Height 5: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    cmp x7, #0x10
    add x6, x6, #0x10
    fmla v24.8h, v6.8h, v4.h[0]
    ldr q6, [x10, #0]
    fmla v9.8h, v7.8h, v0.h[0]
    add x5, x5, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    add x4, x4, #0x10
    add x2, x2, #0x10
    fmla v21.8h, v7.8h, v3.h[0]
    fmla v25.8h, v7.8h, v4.h[0]
    ldr q7, [x9, #0]
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v26.8h, v6.8h, v4.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    fmla v27.8h, v7.8h, v4.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    fmla v24.8h, v6.8h, v4.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    fmla v21.8h, v7.8h, v3.h[1]
    fmla v25.8h, v7.8h, v4.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    fmla v26.8h, v6.8h, v4.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    fmla v23.8h, v7.8h, v3.h[1]
    fmla v27.8h, v7.8h, v4.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    fmla v24.8h, v6.8h, v4.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    fmla v21.8h, v7.8h, v3.h[2]
    fmla v25.8h, v7.8h, v4.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    fmla v26.8h, v6.8h, v4.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    fmla v23.8h, v7.8h, v3.h[2]
    fmla v27.8h, v7.8h, v4.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    fmla v24.8h, v6.8h, v4.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    fmla v21.8h, v7.8h, v3.h[3]
    fmla v25.8h, v7.8h, v4.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    fmla v26.8h, v6.8h, v4.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    fmla v23.8h, v7.8h, v3.h[3]
    fmla v27.8h, v7.8h, v4.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    fmla v24.8h, v6.8h, v4.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    fmla v21.8h, v7.8h, v3.h[4]
    fmla v25.8h, v7.8h, v4.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    fmla v26.8h, v6.8h, v4.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    fmla v23.8h, v7.8h, v3.h[4]
    fmla v27.8h, v7.8h, v4.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    fmla v24.8h, v6.8h, v4.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    fmla v21.8h, v7.8h, v3.h[5]
    fmla v25.8h, v7.8h, v4.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    fmla v26.8h, v6.8h, v4.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    fmla v23.8h, v7.8h, v3.h[5]
    fmla v27.8h, v7.8h, v4.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    fmla v24.8h, v6.8h, v4.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    fmla v21.8h, v7.8h, v3.h[6]
    fmla v25.8h, v7.8h, v4.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    fmla v26.8h, v6.8h, v4.h[6]
    ldr q6, [x12, #0x70]
    fmla v11.8h, v7.8h, v0.h[6]
    add x12, x12, #0x80
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    fmla v23.8h, v7.8h, v3.h[6]
    fmla v27.8h, v7.8h, v4.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    fmla v24.8h, v6.8h, v4.h[7]
    ldr q6, [x10, #0x70]
    fmla v9.8h, v7.8h, v0.h[7]
    add x10, x10, #0x80
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    fmla v21.8h, v7.8h, v3.h[7]
    fmla v25.8h, v7.8h, v4.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    fmla v26.8h, v6.8h, v4.h[7]
    ldr q6, [x12, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr q0, [x8, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr q1, [x6, #0]
    fmla v19.8h, v7.8h, v2.h[7]
    ldr q2, [x5, #0]
    fmla v23.8h, v7.8h, v3.h[7]
    ldr q3, [x4, #0]
    fmla v27.8h, v7.8h, v4.h[7]
    ldr q4, [x2, #0]
    ldr q7, [x11, #0]
    bge label_271
KAI_ASM_LABEL(label_272)  // Height 5: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    fmla v24.8h, v6.8h, v4.h[0]
    ldr q6, [x10, #0]
    fmla v9.8h, v7.8h, v0.h[0]
    add x4, x4, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    add x2, x2, #0x10
    fmla v21.8h, v7.8h, v3.h[0]
    fmla v25.8h, v7.8h, v4.h[0]
    ldr q7, [x9, #0]
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v26.8h, v6.8h, v4.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    fmla v27.8h, v7.8h, v4.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    fmla v24.8h, v6.8h, v4.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    fmla v21.8h, v7.8h, v3.h[1]
    fmla v25.8h, v7.8h, v4.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    fmla v26.8h, v6.8h, v4.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    fmla v23.8h, v7.8h, v3.h[1]
    fmla v27.8h, v7.8h, v4.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    fmla v24.8h, v6.8h, v4.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    fmla v21.8h, v7.8h, v3.h[2]
    fmla v25.8h, v7.8h, v4.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    fmla v26.8h, v6.8h, v4.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    fmla v23.8h, v7.8h, v3.h[2]
    fmla v27.8h, v7.8h, v4.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    fmla v24.8h, v6.8h, v4.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    fmla v21.8h, v7.8h, v3.h[3]
    fmla v25.8h, v7.8h, v4.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    fmla v26.8h, v6.8h, v4.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    fmla v23.8h, v7.8h, v3.h[3]
    fmla v27.8h, v7.8h, v4.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    fmla v24.8h, v6.8h, v4.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    fmla v21.8h, v7.8h, v3.h[4]
    fmla v25.8h, v7.8h, v4.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    fmla v26.8h, v6.8h, v4.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    fmla v23.8h, v7.8h, v3.h[4]
    fmla v27.8h, v7.8h, v4.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    fmla v24.8h, v6.8h, v4.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    fmla v21.8h, v7.8h, v3.h[5]
    fmla v25.8h, v7.8h, v4.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    fmla v26.8h, v6.8h, v4.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    fmla v23.8h, v7.8h, v3.h[5]
    fmla v27.8h, v7.8h, v4.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    fmla v24.8h, v6.8h, v4.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    fmla v21.8h, v7.8h, v3.h[6]
    fmla v25.8h, v7.8h, v4.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    fmla v26.8h, v6.8h, v4.h[6]
    ldr q6, [x12, #0x70]
    fmla v11.8h, v7.8h, v0.h[6]
    add x12, x12, #0x80
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    fmla v23.8h, v7.8h, v3.h[6]
    fmla v27.8h, v7.8h, v4.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    fmla v24.8h, v6.8h, v4.h[7]
    ldr q6, [x10, #0x70]
    fmla v9.8h, v7.8h, v0.h[7]
    add x10, x10, #0x80
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    fmla v21.8h, v7.8h, v3.h[7]
    fmla v25.8h, v7.8h, v4.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    fmla v26.8h, v6.8h, v4.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
    fmla v15.8h, v7.8h, v1.h[7]
    fmla v19.8h, v7.8h, v2.h[7]
    fmla v23.8h, v7.8h, v3.h[7]
    fmla v27.8h, v7.8h, v4.h[7]
KAI_ASM_LABEL(label_273)  // Height 5: Multiply loop: Main loop skip
    cbz x7, label_275
KAI_ASM_LABEL(label_274)  // Height 5: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr h2, [x5], #0x2
    ldr h3, [x4], #0x2
    ldr h4, [x2], #0x2
    ldr q6, [x12, #0]
    add x12, x12, #0x10
    ldr q7, [x11, #0]
    add x11, x11, #0x10
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    fmla v24.8h, v6.8h, v4.h[0]
    ldr q6, [x10, #0]
    add x10, x10, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    fmla v25.8h, v7.8h, v4.h[0]
    ldr q7, [x9, #0]
    add x9, x9, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v26.8h, v6.8h, v4.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    fmla v27.8h, v7.8h, v4.h[0]
    cbnz x7, label_274
KAI_ASM_LABEL(label_275)  // Height 5: Multiply loop: No odd multiplies
    tbz x19, #3, label_276
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_269
KAI_ASM_LABEL(label_276)  // Height 5: no string loop
    ldr x1, [x0, #0x58]
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    tbz x19, #1, label_277
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.8h }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtn v2.4h, v2.4s
    dup v2.8h, v2.h[0]
    fmul v8.8h, v8.8h, v2.8h
    fmul v9.8h, v9.8h, v2.8h
    fmul v10.8h, v10.8h, v2.8h
    fmul v11.8h, v11.8h, v2.8h
    fmul v12.8h, v12.8h, v2.8h
    fmul v13.8h, v13.8h, v2.8h
    fmul v14.8h, v14.8h, v2.8h
    fmul v15.8h, v15.8h, v2.8h
    fmul v16.8h, v16.8h, v2.8h
    fmul v17.8h, v17.8h, v2.8h
    fmul v18.8h, v18.8h, v2.8h
    fmul v19.8h, v19.8h, v2.8h
    fmul v20.8h, v20.8h, v2.8h
    fmul v21.8h, v21.8h, v2.8h
    fmul v22.8h, v22.8h, v2.8h
    fmul v23.8h, v23.8h, v2.8h
    fmul v24.8h, v24.8h, v2.8h
    fmul v25.8h, v25.8h, v2.8h
    fmul v26.8h, v26.8h, v2.8h
    fmul v27.8h, v27.8h, v2.8h
    fmin v8.8h, v8.8h, v1.8h
    fmin v9.8h, v9.8h, v1.8h
    fmin v10.8h, v10.8h, v1.8h
    fmin v11.8h, v11.8h, v1.8h
    fmin v12.8h, v12.8h, v1.8h
    fmin v13.8h, v13.8h, v1.8h
    fmin v14.8h, v14.8h, v1.8h
    fmin v15.8h, v15.8h, v1.8h
    fmin v16.8h, v16.8h, v1.8h
    fmin v17.8h, v17.8h, v1.8h
    fmin v18.8h, v18.8h, v1.8h
    fmin v19.8h, v19.8h, v1.8h
    fmin v20.8h, v20.8h, v1.8h
    fmin v21.8h, v21.8h, v1.8h
    fmin v22.8h, v22.8h, v1.8h
    fmin v23.8h, v23.8h, v1.8h
    fmin v24.8h, v24.8h, v1.8h
    fmin v25.8h, v25.8h, v1.8h
    fmin v26.8h, v26.8h, v1.8h
    fmin v27.8h, v27.8h, v1.8h
    fmax v8.8h, v8.8h, v0.8h
    fmax v9.8h, v9.8h, v0.8h
    fmax v10.8h, v10.8h, v0.8h
    fmax v11.8h, v11.8h, v0.8h
    fmax v12.8h, v12.8h, v0.8h
    fmax v13.8h, v13.8h, v0.8h
    fmax v14.8h, v14.8h, v0.8h
    fmax v15.8h, v15.8h, v0.8h
    fmax v16.8h, v16.8h, v0.8h
    fmax v17.8h, v17.8h, v0.8h
    fmax v18.8h, v18.8h, v0.8h
    fmax v19.8h, v19.8h, v0.8h
    fmax v20.8h, v20.8h, v0.8h
    fmax v21.8h, v21.8h, v0.8h
    fmax v22.8h, v22.8h, v0.8h
    fmax v23.8h, v23.8h, v0.8h
    fmax v24.8h, v24.8h, v0.8h
    fmax v25.8h, v25.8h, v0.8h
    fmax v26.8h, v26.8h, v0.8h
    fmax v27.8h, v27.8h, v0.8h
KAI_ASM_LABEL(label_277)  // Height 5: No activation
    cmp x15, #0x20
    bge label_294
    tbz x15, #4, label_285
    st1 { v8.8h }, [x16], #0x10
    st1 { v9.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v13.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v17.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    st1 { v21.8h }, [x5], #0x10
    st1 { v24.8h }, [x4], #0x10
    st1 { v25.8h }, [x4], #0x10
    tbz x15, #3, label_281
    st1 { v10.8h }, [x16], #0x10
    st1 { v14.8h }, [x7], #0x10
    st1 { v18.8h }, [x6], #0x10
    st1 { v22.8h }, [x5], #0x10
    st1 { v26.8h }, [x4], #0x10
    tbz x15, #2, label_279
    str d11, [x16], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    str d23, [x5], #0x8
    str d27, [x4], #0x8
    tbz x15, #1, label_278
    st1 { v11.s }[2], [x16], #0x4
    st1 { v15.s }[2], [x7], #0x4
    st1 { v19.s }[2], [x6], #0x4
    st1 { v23.s }[2], [x5], #0x4
    st1 { v27.s }[2], [x4], #0x4
    tbz x15, #0, label_293
    st1 { v11.h }[6], [x16]
    st1 { v15.h }[6], [x7]
    st1 { v19.h }[6], [x6]
    st1 { v23.h }[6], [x5]
    st1 { v27.h }[6], [x4]
    b label_293
KAI_ASM_LABEL(label_278)  // Height 5: Partial direct writeback: partial_0_28
    tbz x15, #0, label_293
    st1 { v11.h }[4], [x16]
    st1 { v15.h }[4], [x7]
    st1 { v19.h }[4], [x6]
    st1 { v23.h }[4], [x5]
    st1 { v27.h }[4], [x4]
    b label_293
KAI_ASM_LABEL(label_279)  // Height 5: Partial direct writeback: partial_1_24
    tbz x15, #1, label_280
    str s11, [x16], #0x4
    str s15, [x7], #0x4
    str s19, [x6], #0x4
    str s23, [x5], #0x4
    str s27, [x4], #0x4
    tbz x15, #0, label_293
    st1 { v11.h }[2], [x16]
    st1 { v15.h }[2], [x7]
    st1 { v19.h }[2], [x6]
    st1 { v23.h }[2], [x5]
    st1 { v27.h }[2], [x4]
    b label_293
KAI_ASM_LABEL(label_280)  // Height 5: Partial direct writeback: partial_0_24
    tbz x15, #0, label_293
    str h11, [x16, #0]
    str h15, [x7, #0]
    str h19, [x6, #0]
    str h23, [x5, #0]
    str h27, [x4, #0]
    b label_293
KAI_ASM_LABEL(label_281)  // Height 5: Partial direct writeback: partial_2_16
    tbz x15, #2, label_283
    str d10, [x16], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    str d22, [x5], #0x8
    str d26, [x4], #0x8
    tbz x15, #1, label_282
    st1 { v10.s }[2], [x16], #0x4
    st1 { v14.s }[2], [x7], #0x4
    st1 { v18.s }[2], [x6], #0x4
    st1 { v22.s }[2], [x5], #0x4
    st1 { v26.s }[2], [x4], #0x4
    tbz x15, #0, label_293
    st1 { v10.h }[6], [x16]
    st1 { v14.h }[6], [x7]
    st1 { v18.h }[6], [x6]
    st1 { v22.h }[6], [x5]
    st1 { v26.h }[6], [x4]
    b label_293
KAI_ASM_LABEL(label_282)  // Height 5: Partial direct writeback: partial_0_20
    tbz x15, #0, label_293
    st1 { v10.h }[4], [x16]
    st1 { v14.h }[4], [x7]
    st1 { v18.h }[4], [x6]
    st1 { v22.h }[4], [x5]
    st1 { v26.h }[4], [x4]
    b label_293
KAI_ASM_LABEL(label_283)  // Height 5: Partial direct writeback: partial_1_16
    tbz x15, #1, label_284
    str s10, [x16], #0x4
    str s14, [x7], #0x4
    str s18, [x6], #0x4
    str s22, [x5], #0x4
    str s26, [x4], #0x4
    tbz x15, #0, label_293
    st1 { v10.h }[2], [x16]
    st1 { v14.h }[2], [x7]
    st1 { v18.h }[2], [x6]
    st1 { v22.h }[2], [x5]
    st1 { v26.h }[2], [x4]
    b label_293
KAI_ASM_LABEL(label_284)  // Height 5: Partial direct writeback: partial_0_16
    tbz x15, #0, label_293
    str h10, [x16, #0]
    str h14, [x7, #0]
    str h18, [x6, #0]
    str h22, [x5, #0]
    str h26, [x4, #0]
    b label_293
KAI_ASM_LABEL(label_285)  // Height 5: Partial direct writeback: partial_3_0
    tbz x15, #3, label_289
    st1 { v8.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    st1 { v24.8h }, [x4], #0x10
    tbz x15, #2, label_287
    str d9, [x16], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    str d25, [x4], #0x8
    tbz x15, #1, label_286
    st1 { v9.s }[2], [x16], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    st1 { v21.s }[2], [x5], #0x4
    st1 { v25.s }[2], [x4], #0x4
    tbz x15, #0, label_293
    st1 { v9.h }[6], [x16]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    st1 { v21.h }[6], [x5]
    st1 { v25.h }[6], [x4]
    b label_293
KAI_ASM_LABEL(label_286)  // Height 5: Partial direct writeback: partial_0_12
    tbz x15, #0, label_293
    st1 { v9.h }[4], [x16]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    st1 { v21.h }[4], [x5]
    st1 { v25.h }[4], [x4]
    b label_293
KAI_ASM_LABEL(label_287)  // Height 5: Partial direct writeback: partial_1_8
    tbz x15, #1, label_288
    str s9, [x16], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    str s21, [x5], #0x4
    str s25, [x4], #0x4
    tbz x15, #0, label_293
    st1 { v9.h }[2], [x16]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    st1 { v21.h }[2], [x5]
    st1 { v25.h }[2], [x4]
    b label_293
KAI_ASM_LABEL(label_288)  // Height 5: Partial direct writeback: partial_0_8
    tbz x15, #0, label_293
    str h9, [x16, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    str h21, [x5, #0]
    str h25, [x4, #0]
    b label_293
KAI_ASM_LABEL(label_289)  // Height 5: Partial direct writeback: partial_2_0
    tbz x15, #2, label_291
    str d8, [x16], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    str d24, [x4], #0x8
    tbz x15, #1, label_290
    st1 { v8.s }[2], [x16], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    st1 { v20.s }[2], [x5], #0x4
    st1 { v24.s }[2], [x4], #0x4
    tbz x15, #0, label_293
    st1 { v8.h }[6], [x16]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    st1 { v20.h }[6], [x5]
    st1 { v24.h }[6], [x4]
    b label_293
KAI_ASM_LABEL(label_290)  // Height 5: Partial direct writeback: partial_0_4
    tbz x15, #0, label_293
    st1 { v8.h }[4], [x16]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    st1 { v20.h }[4], [x5]
    st1 { v24.h }[4], [x4]
    b label_293
KAI_ASM_LABEL(label_291)  // Height 5: Partial direct writeback: partial_1_0
    tbz x15, #1, label_292
    str s8, [x16], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    str s20, [x5], #0x4
    str s24, [x4], #0x4
    tbz x15, #0, label_293
    st1 { v8.h }[2], [x16]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    st1 { v20.h }[2], [x5]
    st1 { v24.h }[2], [x4]
    b label_293
KAI_ASM_LABEL(label_292)  // Height 5: Partial direct writeback: partial_0_0
    str h8, [x16, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
    str h20, [x5, #0]
    str h24, [x4, #0]
KAI_ASM_LABEL(label_293)  // Height 5: Partial direct writeback: Done
    b label_295
KAI_ASM_LABEL(label_294)  // Height 5: Full writeback
    str q8, [x16, #0]
    str q9, [x16, #0x10]
    str q10, [x16, #0x20]
    str q11, [x16, #0x30]
    add x16, x16, #0x40
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q14, [x7, #0x20]
    str q15, [x7, #0x30]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q18, [x6, #0x20]
    str q19, [x6, #0x30]
    str q20, [x5, #0]
    str q21, [x5, #0x10]
    str q22, [x5, #0x20]
    str q23, [x5, #0x30]
    str q24, [x4, #0]
    str q25, [x4, #0x10]
    str q26, [x4, #0x20]
    str q27, [x4, #0x30]
KAI_ASM_LABEL(label_295)  // Height 5: Writeback done
    subs x15, x15, #0x20
    bgt label_238
    b label_355
KAI_ASM_LABEL(label_296)  // Height 6
    ldr x1, [x0, #0x58]
    ldr x16, [x0, #0x50]
    ldr x15, [x0, #0x8]
    ldr x14, [x0, #0x30]
    ldr x13, [x0, #0x40]
    madd x16, x21, x1, x16
KAI_ASM_LABEL(label_297)  // Height 6: Column loop
    mov x12, x14
    ldr x1, [x0, #0x38]
    cmp x15, #0x18
    add x11, x12, x1
    add x10, x11, x1
    add x9, x10, x1
    add x14, x9, x1
    bgt label_298
    cmp x15, #0x10
    mov x9, x12
    bgt label_298
    cmp x15, #0x8
    mov x10, x12
    bgt label_298
    mov x11, x12
KAI_ASM_LABEL(label_298)  // Height 6: B setup done
    cbz x13, label_306
    cmp x15, #0x20
    bge label_304
    cbnz x21, label_303
    mov x2, x15
    mov x1, SP
    cmp x2, #0x8
    blt label_300
KAI_ASM_LABEL(label_299)  // Height 6: Partial bias load: vector loop
    ld1 { v16.8h }, [x13], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_299
KAI_ASM_LABEL(label_300)  // Height 6: Partial bias load: vector loop skip
    cbz x2, label_302
KAI_ASM_LABEL(label_301)  // Height 6: Partial bias load: element loop
    ldr h16, [x13], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_301
KAI_ASM_LABEL(label_302)  // Height 6: Partial bias load: element loop skip
KAI_ASM_LABEL(label_303)  // Height 6: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_305
KAI_ASM_LABEL(label_304)  // Height 6: full width bias
    ldr q8, [x13, #0]
    ldr q9, [x13, #0x10]
    ldr q10, [x13, #0x20]
    ldr q11, [x13, #0x30]
    add x13, x13, #0x40
KAI_ASM_LABEL(label_305)  // Height 6: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fcvtn v16.4h, v16.4s
    dup v16.8h, v16.h[0]
    fmul v8.8h, v8.8h, v16.8h
    fmul v9.8h, v9.8h, v16.8h
    fmul v10.8h, v10.8h, v16.8h
    fmul v11.8h, v11.8h, v16.8h
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    mov v20.16b, v8.16b
    mov v21.16b, v9.16b
    mov v22.16b, v10.16b
    mov v23.16b, v11.16b
    mov v24.16b, v8.16b
    mov v25.16b, v9.16b
    mov v26.16b, v10.16b
    mov v27.16b, v11.16b
    mov v28.16b, v8.16b
    mov v29.16b, v9.16b
    mov v30.16b, v10.16b
    mov v31.16b, v11.16b
    b label_326
KAI_ASM_LABEL(label_306)  // Height 6: no bias
    tbz x19, #0, label_325
    ldr x1, [x0, #0x58]
    cmp x15, #0x20
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    bge label_323
    tbz x15, #4, label_314
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v24.8h }, [x4], #0x10
    ld1 { v28.8h }, [x3], #0x10
    ld1 { v9.8h }, [x16], #0x10
    ld1 { v13.8h }, [x7], #0x10
    ld1 { v17.8h }, [x6], #0x10
    ld1 { v21.8h }, [x5], #0x10
    ld1 { v25.8h }, [x4], #0x10
    ld1 { v29.8h }, [x3], #0x10
    tbz x15, #3, label_310
    ld1 { v10.8h }, [x16], #0x10
    ld1 { v14.8h }, [x7], #0x10
    ld1 { v18.8h }, [x6], #0x10
    ld1 { v22.8h }, [x5], #0x10
    ld1 { v26.8h }, [x4], #0x10
    ld1 { v30.8h }, [x3], #0x10
    tbz x15, #2, label_308
    ldr d11, [x16], #0x8
    ldr d15, [x7], #0x8
    ldr d19, [x6], #0x8
    ldr d23, [x5], #0x8
    ldr d27, [x4], #0x8
    ldr d31, [x3], #0x8
    tbz x15, #1, label_307
    ld1 { v11.s }[2], [x16], #0x4
    ld1 { v15.s }[2], [x7], #0x4
    mov x1, #0x3c
    ld1 { v19.s }[2], [x6], #0x4
    ld1 { v23.s }[2], [x5], #0x4
    ld1 { v27.s }[2], [x4], #0x4
    ld1 { v31.s }[2], [x3], #0x4
    tbz x15, #0, label_322
    ld1 { v11.h }[6], [x16]
    ld1 { v15.h }[6], [x7]
    ld1 { v19.h }[6], [x6]
    ld1 { v23.h }[6], [x5]
    ld1 { v27.h }[6], [x4]
    ld1 { v31.h }[6], [x3]
    b label_322
KAI_ASM_LABEL(label_307)  // Height 6: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x15, #0, label_322
    ld1 { v11.h }[4], [x16]
    ld1 { v15.h }[4], [x7]
    ld1 { v19.h }[4], [x6]
    ld1 { v23.h }[4], [x5]
    ld1 { v27.h }[4], [x4]
    ld1 { v31.h }[4], [x3]
    b label_322
KAI_ASM_LABEL(label_308)  // Height 6: Partial accumulate: partial_1_24
    tbz x15, #1, label_309
    ldr s11, [x16], #0x4
    ldr s15, [x7], #0x4
    mov x1, #0x34
    ldr s19, [x6], #0x4
    ldr s23, [x5], #0x4
    ldr s27, [x4], #0x4
    ldr s31, [x3], #0x4
    tbz x15, #0, label_322
    ld1 { v11.h }[2], [x16]
    ld1 { v15.h }[2], [x7]
    ld1 { v19.h }[2], [x6]
    ld1 { v23.h }[2], [x5]
    ld1 { v27.h }[2], [x4]
    ld1 { v31.h }[2], [x3]
    b label_322
KAI_ASM_LABEL(label_309)  // Height 6: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x15, #0, label_322
    ldr h11, [x16, #0]
    ldr h15, [x7, #0]
    ldr h19, [x6, #0]
    ldr h23, [x5, #0]
    ldr h27, [x4, #0]
    ldr h31, [x3, #0]
    b label_322
KAI_ASM_LABEL(label_310)  // Height 6: Partial accumulate: partial_2_16
    tbz x15, #2, label_312
    ldr d10, [x16], #0x8
    ldr d14, [x7], #0x8
    ldr d18, [x6], #0x8
    ldr d22, [x5], #0x8
    ldr d26, [x4], #0x8
    ldr d30, [x3], #0x8
    tbz x15, #1, label_311
    ld1 { v10.s }[2], [x16], #0x4
    ld1 { v14.s }[2], [x7], #0x4
    mov x1, #0x2c
    ld1 { v18.s }[2], [x6], #0x4
    ld1 { v22.s }[2], [x5], #0x4
    ld1 { v26.s }[2], [x4], #0x4
    ld1 { v30.s }[2], [x3], #0x4
    tbz x15, #0, label_322
    ld1 { v10.h }[6], [x16]
    ld1 { v14.h }[6], [x7]
    ld1 { v18.h }[6], [x6]
    ld1 { v22.h }[6], [x5]
    ld1 { v26.h }[6], [x4]
    ld1 { v30.h }[6], [x3]
    b label_322
KAI_ASM_LABEL(label_311)  // Height 6: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x15, #0, label_322
    ld1 { v10.h }[4], [x16]
    ld1 { v14.h }[4], [x7]
    ld1 { v18.h }[4], [x6]
    ld1 { v22.h }[4], [x5]
    ld1 { v26.h }[4], [x4]
    ld1 { v30.h }[4], [x3]
    b label_322
KAI_ASM_LABEL(label_312)  // Height 6: Partial accumulate: partial_1_16
    tbz x15, #1, label_313
    ldr s10, [x16], #0x4
    ldr s14, [x7], #0x4
    mov x1, #0x24
    ldr s18, [x6], #0x4
    ldr s22, [x5], #0x4
    ldr s26, [x4], #0x4
    ldr s30, [x3], #0x4
    tbz x15, #0, label_322
    ld1 { v10.h }[2], [x16]
    ld1 { v14.h }[2], [x7]
    ld1 { v18.h }[2], [x6]
    ld1 { v22.h }[2], [x5]
    ld1 { v26.h }[2], [x4]
    ld1 { v30.h }[2], [x3]
    b label_322
KAI_ASM_LABEL(label_313)  // Height 6: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x15, #0, label_322
    ldr h10, [x16, #0]
    ldr h14, [x7, #0]
    ldr h18, [x6, #0]
    ldr h22, [x5, #0]
    ldr h26, [x4, #0]
    ldr h30, [x3, #0]
    b label_322
KAI_ASM_LABEL(label_314)  // Height 6: Partial accumulate: partial_3_0
    tbz x15, #3, label_318
    ld1 { v8.8h }, [x16], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v24.8h }, [x4], #0x10
    ld1 { v28.8h }, [x3], #0x10
    tbz x15, #2, label_316
    ldr d9, [x16], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d25, [x4], #0x8
    ldr d29, [x3], #0x8
    tbz x15, #1, label_315
    ld1 { v9.s }[2], [x16], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    ld1 { v17.s }[2], [x6], #0x4
    ld1 { v21.s }[2], [x5], #0x4
    ld1 { v25.s }[2], [x4], #0x4
    ld1 { v29.s }[2], [x3], #0x4
    tbz x15, #0, label_322
    ld1 { v9.h }[6], [x16]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    ld1 { v21.h }[6], [x5]
    ld1 { v25.h }[6], [x4]
    ld1 { v29.h }[6], [x3]
    b label_322
KAI_ASM_LABEL(label_315)  // Height 6: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x15, #0, label_322
    ld1 { v9.h }[4], [x16]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    ld1 { v21.h }[4], [x5]
    ld1 { v25.h }[4], [x4]
    ld1 { v29.h }[4], [x3]
    b label_322
KAI_ASM_LABEL(label_316)  // Height 6: Partial accumulate: partial_1_8
    tbz x15, #1, label_317
    ldr s9, [x16], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    ldr s17, [x6], #0x4
    ldr s21, [x5], #0x4
    ldr s25, [x4], #0x4
    ldr s29, [x3], #0x4
    tbz x15, #0, label_322
    ld1 { v9.h }[2], [x16]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    ld1 { v21.h }[2], [x5]
    ld1 { v25.h }[2], [x4]
    ld1 { v29.h }[2], [x3]
    b label_322
KAI_ASM_LABEL(label_317)  // Height 6: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x15, #0, label_322
    ldr h9, [x16, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    ldr h21, [x5, #0]
    ldr h25, [x4, #0]
    ldr h29, [x3, #0]
    b label_322
KAI_ASM_LABEL(label_318)  // Height 6: Partial accumulate: partial_2_0
    tbz x15, #2, label_320
    ldr d8, [x16], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d24, [x4], #0x8
    ldr d28, [x3], #0x8
    tbz x15, #1, label_319
    ld1 { v8.s }[2], [x16], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    ld1 { v16.s }[2], [x6], #0x4
    ld1 { v20.s }[2], [x5], #0x4
    ld1 { v24.s }[2], [x4], #0x4
    ld1 { v28.s }[2], [x3], #0x4
    tbz x15, #0, label_322
    ld1 { v8.h }[6], [x16]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    ld1 { v20.h }[6], [x5]
    ld1 { v24.h }[6], [x4]
    ld1 { v28.h }[6], [x3]
    b label_322
KAI_ASM_LABEL(label_319)  // Height 6: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x15, #0, label_322
    ld1 { v8.h }[4], [x16]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    ld1 { v20.h }[4], [x5]
    ld1 { v24.h }[4], [x4]
    ld1 { v28.h }[4], [x3]
    b label_322
KAI_ASM_LABEL(label_320)  // Height 6: Partial accumulate: partial_1_0
    tbz x15, #1, label_321
    ldr s8, [x16], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    ldr s16, [x6], #0x4
    ldr s20, [x5], #0x4
    ldr s24, [x4], #0x4
    ldr s28, [x3], #0x4
    tbz x15, #0, label_322
    ld1 { v8.h }[2], [x16]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    ld1 { v20.h }[2], [x5]
    ld1 { v24.h }[2], [x4]
    ld1 { v28.h }[2], [x3]
    b label_322
KAI_ASM_LABEL(label_321)  // Height 6: Partial accumulate: partial_0_0
    ldr h8, [x16, #0]
    ldr h12, [x7, #0]
    mov x1, #0
    ldr h16, [x6, #0]
    ldr h20, [x5, #0]
    ldr h24, [x4, #0]
    ldr h28, [x3, #0]
KAI_ASM_LABEL(label_322)  // Height 6: Partial accumulate: Done
    sub x16, x16, x1
    b label_324
KAI_ASM_LABEL(label_323)  // Height 6: full accumulate
    ldr q8, [x16, #0]
    ldr q9, [x16, #0x10]
    ldr q10, [x16, #0x20]
    ldr q11, [x16, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q16, [x6, #0]
    ldr q17, [x6, #0x10]
    ldr q18, [x6, #0x20]
    ldr q19, [x6, #0x30]
    ldr q20, [x5, #0]
    ldr q21, [x5, #0x10]
    ldr q22, [x5, #0x20]
    ldr q23, [x5, #0x30]
    ldr q24, [x4, #0]
    ldr q25, [x4, #0x10]
    ldr q26, [x4, #0x20]
    ldr q27, [x4, #0x30]
    ldr q28, [x3, #0]
    ldr q29, [x3, #0x10]
    ldr q30, [x3, #0x20]
    ldr q31, [x3, #0x30]
KAI_ASM_LABEL(label_324)  // Height 6: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fcvtn v0.4h, v0.4s
    dup v0.8h, v0.h[0]
    fmul v8.8h, v8.8h, v0.8h
    fmul v9.8h, v9.8h, v0.8h
    fmul v10.8h, v10.8h, v0.8h
    fmul v11.8h, v11.8h, v0.8h
    fmul v12.8h, v12.8h, v0.8h
    fmul v13.8h, v13.8h, v0.8h
    fmul v14.8h, v14.8h, v0.8h
    fmul v15.8h, v15.8h, v0.8h
    fmul v16.8h, v16.8h, v0.8h
    fmul v17.8h, v17.8h, v0.8h
    fmul v18.8h, v18.8h, v0.8h
    fmul v19.8h, v19.8h, v0.8h
    fmul v20.8h, v20.8h, v0.8h
    fmul v21.8h, v21.8h, v0.8h
    fmul v22.8h, v22.8h, v0.8h
    fmul v23.8h, v23.8h, v0.8h
    fmul v24.8h, v24.8h, v0.8h
    fmul v25.8h, v25.8h, v0.8h
    fmul v26.8h, v26.8h, v0.8h
    fmul v27.8h, v27.8h, v0.8h
    fmul v28.8h, v28.8h, v0.8h
    fmul v29.8h, v29.8h, v0.8h
    fmul v30.8h, v30.8h, v0.8h
    fmul v31.8h, v31.8h, v0.8h
    b label_326
KAI_ASM_LABEL(label_325)  // Height 6: no accumulate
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
KAI_ASM_LABEL(label_326)  // Height 6: setup done
    ldr x3, [x0, #0x28]
    tbnz x19, #3, label_327
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x21, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    add x1, x2, x3
    b label_329
KAI_ASM_LABEL(label_327)  // Height 6: setup indirect input
    mov x17, #0
KAI_ASM_LABEL(label_328)  // Height 6: String loop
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
    cbnz x17, label_329
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
    add x4, x4, x3, LSL #1
    add x2, x2, x3, LSL #1
    add x1, x1, x3, LSL #1
KAI_ASM_LABEL(label_329)  // Height 6: input setup done
    cmp x7, #0x8
    blt label_332
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q3, [x4, #0]
    ldr q4, [x2, #0]
    ldr q5, [x1, #0]
    ldr q6, [x12, #0]
    ldr q7, [x11, #0]
    blt label_331
KAI_ASM_LABEL(label_330)  // Height 6: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    cmp x7, #0x10
    add x6, x6, #0x10
    fmla v24.8h, v6.8h, v4.h[0]
    fmla v28.8h, v6.8h, v5.h[0]
    ldr q6, [x10, #0]
    add x5, x5, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    add x4, x4, #0x10
    add x2, x2, #0x10
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    add x1, x1, #0x10
    fmla v25.8h, v7.8h, v4.h[0]
    fmla v29.8h, v7.8h, v5.h[0]
    ldr q7, [x9, #0]
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v26.8h, v6.8h, v4.h[0]
    fmla v30.8h, v6.8h, v5.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    fmla v27.8h, v7.8h, v4.h[0]
    fmla v31.8h, v7.8h, v5.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    fmla v24.8h, v6.8h, v4.h[1]
    fmla v28.8h, v6.8h, v5.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    fmla v21.8h, v7.8h, v3.h[1]
    fmla v25.8h, v7.8h, v4.h[1]
    fmla v29.8h, v7.8h, v5.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    fmla v26.8h, v6.8h, v4.h[1]
    fmla v30.8h, v6.8h, v5.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    fmla v23.8h, v7.8h, v3.h[1]
    fmla v27.8h, v7.8h, v4.h[1]
    fmla v31.8h, v7.8h, v5.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    fmla v24.8h, v6.8h, v4.h[2]
    fmla v28.8h, v6.8h, v5.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    fmla v21.8h, v7.8h, v3.h[2]
    fmla v25.8h, v7.8h, v4.h[2]
    fmla v29.8h, v7.8h, v5.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    fmla v26.8h, v6.8h, v4.h[2]
    fmla v30.8h, v6.8h, v5.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    fmla v23.8h, v7.8h, v3.h[2]
    fmla v27.8h, v7.8h, v4.h[2]
    fmla v31.8h, v7.8h, v5.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    fmla v24.8h, v6.8h, v4.h[3]
    fmla v28.8h, v6.8h, v5.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    fmla v21.8h, v7.8h, v3.h[3]
    fmla v25.8h, v7.8h, v4.h[3]
    fmla v29.8h, v7.8h, v5.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    fmla v26.8h, v6.8h, v4.h[3]
    fmla v30.8h, v6.8h, v5.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    fmla v23.8h, v7.8h, v3.h[3]
    fmla v27.8h, v7.8h, v4.h[3]
    fmla v31.8h, v7.8h, v5.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    fmla v24.8h, v6.8h, v4.h[4]
    fmla v28.8h, v6.8h, v5.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    fmla v21.8h, v7.8h, v3.h[4]
    fmla v25.8h, v7.8h, v4.h[4]
    fmla v29.8h, v7.8h, v5.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    fmla v26.8h, v6.8h, v4.h[4]
    fmla v30.8h, v6.8h, v5.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    fmla v23.8h, v7.8h, v3.h[4]
    fmla v27.8h, v7.8h, v4.h[4]
    fmla v31.8h, v7.8h, v5.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    fmla v24.8h, v6.8h, v4.h[5]
    fmla v28.8h, v6.8h, v5.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    fmla v21.8h, v7.8h, v3.h[5]
    fmla v25.8h, v7.8h, v4.h[5]
    fmla v29.8h, v7.8h, v5.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    fmla v26.8h, v6.8h, v4.h[5]
    fmla v30.8h, v6.8h, v5.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    fmla v23.8h, v7.8h, v3.h[5]
    fmla v27.8h, v7.8h, v4.h[5]
    fmla v31.8h, v7.8h, v5.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    fmla v24.8h, v6.8h, v4.h[6]
    fmla v28.8h, v6.8h, v5.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    fmla v21.8h, v7.8h, v3.h[6]
    fmla v25.8h, v7.8h, v4.h[6]
    fmla v29.8h, v7.8h, v5.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    fmla v26.8h, v6.8h, v4.h[6]
    fmla v30.8h, v6.8h, v5.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    fmla v23.8h, v7.8h, v3.h[6]
    fmla v27.8h, v7.8h, v4.h[6]
    fmla v31.8h, v7.8h, v5.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    fmla v24.8h, v6.8h, v4.h[7]
    fmla v28.8h, v6.8h, v5.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    fmla v21.8h, v7.8h, v3.h[7]
    fmla v25.8h, v7.8h, v4.h[7]
    fmla v29.8h, v7.8h, v5.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    fmla v26.8h, v6.8h, v4.h[7]
    fmla v30.8h, v6.8h, v5.h[7]
    ldr q6, [x12, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr q0, [x8, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr q1, [x6, #0]
    fmla v19.8h, v7.8h, v2.h[7]
    ldr q2, [x5, #0]
    fmla v23.8h, v7.8h, v3.h[7]
    ldr q3, [x4, #0]
    fmla v27.8h, v7.8h, v4.h[7]
    ldr q4, [x2, #0]
    fmla v31.8h, v7.8h, v5.h[7]
    ldr q5, [x1, #0]
    ldr q7, [x11, #0]
    bge label_330
KAI_ASM_LABEL(label_331)  // Height 6: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    fmla v24.8h, v6.8h, v4.h[0]
    fmla v28.8h, v6.8h, v5.h[0]
    ldr q6, [x10, #0]
    add x4, x4, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    add x2, x2, #0x10
    add x1, x1, #0x10
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    fmla v25.8h, v7.8h, v4.h[0]
    fmla v29.8h, v7.8h, v5.h[0]
    ldr q7, [x9, #0]
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v26.8h, v6.8h, v4.h[0]
    fmla v30.8h, v6.8h, v5.h[0]
    ldr q6, [x12, #0x10]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    fmla v27.8h, v7.8h, v4.h[0]
    fmla v31.8h, v7.8h, v5.h[0]
    ldr q7, [x11, #0x10]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    fmla v24.8h, v6.8h, v4.h[1]
    fmla v28.8h, v6.8h, v5.h[1]
    ldr q6, [x10, #0x10]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    fmla v21.8h, v7.8h, v3.h[1]
    fmla v25.8h, v7.8h, v4.h[1]
    fmla v29.8h, v7.8h, v5.h[1]
    ldr q7, [x9, #0x10]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    fmla v26.8h, v6.8h, v4.h[1]
    fmla v30.8h, v6.8h, v5.h[1]
    ldr q6, [x12, #0x20]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    fmla v23.8h, v7.8h, v3.h[1]
    fmla v27.8h, v7.8h, v4.h[1]
    fmla v31.8h, v7.8h, v5.h[1]
    ldr q7, [x11, #0x20]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    fmla v24.8h, v6.8h, v4.h[2]
    fmla v28.8h, v6.8h, v5.h[2]
    ldr q6, [x10, #0x20]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    fmla v21.8h, v7.8h, v3.h[2]
    fmla v25.8h, v7.8h, v4.h[2]
    fmla v29.8h, v7.8h, v5.h[2]
    ldr q7, [x9, #0x20]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    fmla v26.8h, v6.8h, v4.h[2]
    fmla v30.8h, v6.8h, v5.h[2]
    ldr q6, [x12, #0x30]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    fmla v23.8h, v7.8h, v3.h[2]
    fmla v27.8h, v7.8h, v4.h[2]
    fmla v31.8h, v7.8h, v5.h[2]
    ldr q7, [x11, #0x30]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    fmla v24.8h, v6.8h, v4.h[3]
    fmla v28.8h, v6.8h, v5.h[3]
    ldr q6, [x10, #0x30]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    fmla v21.8h, v7.8h, v3.h[3]
    fmla v25.8h, v7.8h, v4.h[3]
    fmla v29.8h, v7.8h, v5.h[3]
    ldr q7, [x9, #0x30]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    fmla v26.8h, v6.8h, v4.h[3]
    fmla v30.8h, v6.8h, v5.h[3]
    ldr q6, [x12, #0x40]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    fmla v23.8h, v7.8h, v3.h[3]
    fmla v27.8h, v7.8h, v4.h[3]
    fmla v31.8h, v7.8h, v5.h[3]
    ldr q7, [x11, #0x40]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    fmla v24.8h, v6.8h, v4.h[4]
    fmla v28.8h, v6.8h, v5.h[4]
    ldr q6, [x10, #0x40]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    fmla v21.8h, v7.8h, v3.h[4]
    fmla v25.8h, v7.8h, v4.h[4]
    fmla v29.8h, v7.8h, v5.h[4]
    ldr q7, [x9, #0x40]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    fmla v26.8h, v6.8h, v4.h[4]
    fmla v30.8h, v6.8h, v5.h[4]
    ldr q6, [x12, #0x50]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    fmla v23.8h, v7.8h, v3.h[4]
    fmla v27.8h, v7.8h, v4.h[4]
    fmla v31.8h, v7.8h, v5.h[4]
    ldr q7, [x11, #0x50]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    fmla v24.8h, v6.8h, v4.h[5]
    fmla v28.8h, v6.8h, v5.h[5]
    ldr q6, [x10, #0x50]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    fmla v21.8h, v7.8h, v3.h[5]
    fmla v25.8h, v7.8h, v4.h[5]
    fmla v29.8h, v7.8h, v5.h[5]
    ldr q7, [x9, #0x50]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    fmla v26.8h, v6.8h, v4.h[5]
    fmla v30.8h, v6.8h, v5.h[5]
    ldr q6, [x12, #0x60]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    fmla v23.8h, v7.8h, v3.h[5]
    fmla v27.8h, v7.8h, v4.h[5]
    fmla v31.8h, v7.8h, v5.h[5]
    ldr q7, [x11, #0x60]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    fmla v24.8h, v6.8h, v4.h[6]
    fmla v28.8h, v6.8h, v5.h[6]
    ldr q6, [x10, #0x60]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    fmla v21.8h, v7.8h, v3.h[6]
    fmla v25.8h, v7.8h, v4.h[6]
    fmla v29.8h, v7.8h, v5.h[6]
    ldr q7, [x9, #0x60]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    fmla v26.8h, v6.8h, v4.h[6]
    fmla v30.8h, v6.8h, v5.h[6]
    ldr q6, [x12, #0x70]
    add x12, x12, #0x80
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    fmla v23.8h, v7.8h, v3.h[6]
    fmla v27.8h, v7.8h, v4.h[6]
    fmla v31.8h, v7.8h, v5.h[6]
    ldr q7, [x11, #0x70]
    add x11, x11, #0x80
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    fmla v24.8h, v6.8h, v4.h[7]
    fmla v28.8h, v6.8h, v5.h[7]
    ldr q6, [x10, #0x70]
    add x10, x10, #0x80
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    fmla v21.8h, v7.8h, v3.h[7]
    fmla v25.8h, v7.8h, v4.h[7]
    fmla v29.8h, v7.8h, v5.h[7]
    ldr q7, [x9, #0x70]
    add x9, x9, #0x80
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    fmla v26.8h, v6.8h, v4.h[7]
    fmla v30.8h, v6.8h, v5.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
    fmla v15.8h, v7.8h, v1.h[7]
    fmla v19.8h, v7.8h, v2.h[7]
    fmla v23.8h, v7.8h, v3.h[7]
    fmla v27.8h, v7.8h, v4.h[7]
    fmla v31.8h, v7.8h, v5.h[7]
KAI_ASM_LABEL(label_332)  // Height 6: Multiply loop: Main loop skip
    cbz x7, label_334
KAI_ASM_LABEL(label_333)  // Height 6: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr h2, [x5], #0x2
    ldr h3, [x4], #0x2
    ldr h4, [x2], #0x2
    ldr h5, [x1], #0x2
    ldr q6, [x12, #0]
    ldr q7, [x11, #0]
    add x12, x12, #0x10
    add x11, x11, #0x10
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    fmla v24.8h, v6.8h, v4.h[0]
    fmla v28.8h, v6.8h, v5.h[0]
    ldr q6, [x10, #0]
    add x10, x10, #0x10
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    fmla v25.8h, v7.8h, v4.h[0]
    fmla v29.8h, v7.8h, v5.h[0]
    ldr q7, [x9, #0]
    add x9, x9, #0x10
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v26.8h, v6.8h, v4.h[0]
    fmla v30.8h, v6.8h, v5.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    fmla v27.8h, v7.8h, v4.h[0]
    fmla v31.8h, v7.8h, v5.h[0]
    cbnz x7, label_333
KAI_ASM_LABEL(label_334)  // Height 6: Multiply loop: No odd multiplies
    tbz x19, #3, label_335
    ldr x1, [x0, #0x10]
    add x17, x17, #0x1
    cmp x17, x1
    bne label_328
KAI_ASM_LABEL(label_335)  // Height 6: no string loop
    ldr x1, [x0, #0x58]
    add x7, x16, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    tbz x19, #1, label_336
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.8h }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtn v2.4h, v2.4s
    dup v2.8h, v2.h[0]
    fmul v8.8h, v8.8h, v2.8h
    fmul v9.8h, v9.8h, v2.8h
    fmul v10.8h, v10.8h, v2.8h
    fmul v11.8h, v11.8h, v2.8h
    fmul v12.8h, v12.8h, v2.8h
    fmul v13.8h, v13.8h, v2.8h
    fmul v14.8h, v14.8h, v2.8h
    fmul v15.8h, v15.8h, v2.8h
    fmul v16.8h, v16.8h, v2.8h
    fmul v17.8h, v17.8h, v2.8h
    fmul v18.8h, v18.8h, v2.8h
    fmul v19.8h, v19.8h, v2.8h
    fmul v20.8h, v20.8h, v2.8h
    fmul v21.8h, v21.8h, v2.8h
    fmul v22.8h, v22.8h, v2.8h
    fmul v23.8h, v23.8h, v2.8h
    fmul v24.8h, v24.8h, v2.8h
    fmul v25.8h, v25.8h, v2.8h
    fmul v26.8h, v26.8h, v2.8h
    fmul v27.8h, v27.8h, v2.8h
    fmul v28.8h, v28.8h, v2.8h
    fmul v29.8h, v29.8h, v2.8h
    fmul v30.8h, v30.8h, v2.8h
    fmul v31.8h, v31.8h, v2.8h
    fmin v8.8h, v8.8h, v1.8h
    fmin v9.8h, v9.8h, v1.8h
    fmin v10.8h, v10.8h, v1.8h
    fmin v11.8h, v11.8h, v1.8h
    fmin v12.8h, v12.8h, v1.8h
    fmin v13.8h, v13.8h, v1.8h
    fmin v14.8h, v14.8h, v1.8h
    fmin v15.8h, v15.8h, v1.8h
    fmin v16.8h, v16.8h, v1.8h
    fmin v17.8h, v17.8h, v1.8h
    fmin v18.8h, v18.8h, v1.8h
    fmin v19.8h, v19.8h, v1.8h
    fmin v20.8h, v20.8h, v1.8h
    fmin v21.8h, v21.8h, v1.8h
    fmin v22.8h, v22.8h, v1.8h
    fmin v23.8h, v23.8h, v1.8h
    fmin v24.8h, v24.8h, v1.8h
    fmin v25.8h, v25.8h, v1.8h
    fmin v26.8h, v26.8h, v1.8h
    fmin v27.8h, v27.8h, v1.8h
    fmin v28.8h, v28.8h, v1.8h
    fmin v29.8h, v29.8h, v1.8h
    fmin v30.8h, v30.8h, v1.8h
    fmin v31.8h, v31.8h, v1.8h
    fmax v8.8h, v8.8h, v0.8h
    fmax v9.8h, v9.8h, v0.8h
    fmax v10.8h, v10.8h, v0.8h
    fmax v11.8h, v11.8h, v0.8h
    fmax v12.8h, v12.8h, v0.8h
    fmax v13.8h, v13.8h, v0.8h
    fmax v14.8h, v14.8h, v0.8h
    fmax v15.8h, v15.8h, v0.8h
    fmax v16.8h, v16.8h, v0.8h
    fmax v17.8h, v17.8h, v0.8h
    fmax v18.8h, v18.8h, v0.8h
    fmax v19.8h, v19.8h, v0.8h
    fmax v20.8h, v20.8h, v0.8h
    fmax v21.8h, v21.8h, v0.8h
    fmax v22.8h, v22.8h, v0.8h
    fmax v23.8h, v23.8h, v0.8h
    fmax v24.8h, v24.8h, v0.8h
    fmax v25.8h, v25.8h, v0.8h
    fmax v26.8h, v26.8h, v0.8h
    fmax v27.8h, v27.8h, v0.8h
    fmax v28.8h, v28.8h, v0.8h
    fmax v29.8h, v29.8h, v0.8h
    fmax v30.8h, v30.8h, v0.8h
    fmax v31.8h, v31.8h, v0.8h
KAI_ASM_LABEL(label_336)  // Height 6: No activation
    cmp x15, #0x20
    bge label_353
    tbz x15, #4, label_344
    st1 { v8.8h }, [x16], #0x10
    st1 { v9.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v13.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v17.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    st1 { v21.8h }, [x5], #0x10
    st1 { v24.8h }, [x4], #0x10
    st1 { v25.8h }, [x4], #0x10
    st1 { v28.8h }, [x3], #0x10
    st1 { v29.8h }, [x3], #0x10
    tbz x15, #3, label_340
    st1 { v10.8h }, [x16], #0x10
    st1 { v14.8h }, [x7], #0x10
    st1 { v18.8h }, [x6], #0x10
    st1 { v22.8h }, [x5], #0x10
    st1 { v26.8h }, [x4], #0x10
    st1 { v30.8h }, [x3], #0x10
    tbz x15, #2, label_338
    str d11, [x16], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    str d23, [x5], #0x8
    str d27, [x4], #0x8
    str d31, [x3], #0x8
    tbz x15, #1, label_337
    st1 { v11.s }[2], [x16], #0x4
    st1 { v15.s }[2], [x7], #0x4
    st1 { v19.s }[2], [x6], #0x4
    st1 { v23.s }[2], [x5], #0x4
    st1 { v27.s }[2], [x4], #0x4
    st1 { v31.s }[2], [x3], #0x4
    tbz x15, #0, label_352
    st1 { v11.h }[6], [x16]
    st1 { v15.h }[6], [x7]
    st1 { v19.h }[6], [x6]
    st1 { v23.h }[6], [x5]
    st1 { v27.h }[6], [x4]
    st1 { v31.h }[6], [x3]
    b label_352
KAI_ASM_LABEL(label_337)  // Height 6: Partial direct writeback: partial_0_28
    tbz x15, #0, label_352
    st1 { v11.h }[4], [x16]
    st1 { v15.h }[4], [x7]
    st1 { v19.h }[4], [x6]
    st1 { v23.h }[4], [x5]
    st1 { v27.h }[4], [x4]
    st1 { v31.h }[4], [x3]
    b label_352
KAI_ASM_LABEL(label_338)  // Height 6: Partial direct writeback: partial_1_24
    tbz x15, #1, label_339
    str s11, [x16], #0x4
    str s15, [x7], #0x4
    str s19, [x6], #0x4
    str s23, [x5], #0x4
    str s27, [x4], #0x4
    str s31, [x3], #0x4
    tbz x15, #0, label_352
    st1 { v11.h }[2], [x16]
    st1 { v15.h }[2], [x7]
    st1 { v19.h }[2], [x6]
    st1 { v23.h }[2], [x5]
    st1 { v27.h }[2], [x4]
    st1 { v31.h }[2], [x3]
    b label_352
KAI_ASM_LABEL(label_339)  // Height 6: Partial direct writeback: partial_0_24
    tbz x15, #0, label_352
    str h11, [x16, #0]
    str h15, [x7, #0]
    str h19, [x6, #0]
    str h23, [x5, #0]
    str h27, [x4, #0]
    str h31, [x3, #0]
    b label_352
KAI_ASM_LABEL(label_340)  // Height 6: Partial direct writeback: partial_2_16
    tbz x15, #2, label_342
    str d10, [x16], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    str d22, [x5], #0x8
    str d26, [x4], #0x8
    str d30, [x3], #0x8
    tbz x15, #1, label_341
    st1 { v10.s }[2], [x16], #0x4
    st1 { v14.s }[2], [x7], #0x4
    st1 { v18.s }[2], [x6], #0x4
    st1 { v22.s }[2], [x5], #0x4
    st1 { v26.s }[2], [x4], #0x4
    st1 { v30.s }[2], [x3], #0x4
    tbz x15, #0, label_352
    st1 { v10.h }[6], [x16]
    st1 { v14.h }[6], [x7]
    st1 { v18.h }[6], [x6]
    st1 { v22.h }[6], [x5]
    st1 { v26.h }[6], [x4]
    st1 { v30.h }[6], [x3]
    b label_352
KAI_ASM_LABEL(label_341)  // Height 6: Partial direct writeback: partial_0_20
    tbz x15, #0, label_352
    st1 { v10.h }[4], [x16]
    st1 { v14.h }[4], [x7]
    st1 { v18.h }[4], [x6]
    st1 { v22.h }[4], [x5]
    st1 { v26.h }[4], [x4]
    st1 { v30.h }[4], [x3]
    b label_352
KAI_ASM_LABEL(label_342)  // Height 6: Partial direct writeback: partial_1_16
    tbz x15, #1, label_343
    str s10, [x16], #0x4
    str s14, [x7], #0x4
    str s18, [x6], #0x4
    str s22, [x5], #0x4
    str s26, [x4], #0x4
    str s30, [x3], #0x4
    tbz x15, #0, label_352
    st1 { v10.h }[2], [x16]
    st1 { v14.h }[2], [x7]
    st1 { v18.h }[2], [x6]
    st1 { v22.h }[2], [x5]
    st1 { v26.h }[2], [x4]
    st1 { v30.h }[2], [x3]
    b label_352
KAI_ASM_LABEL(label_343)  // Height 6: Partial direct writeback: partial_0_16
    tbz x15, #0, label_352
    str h10, [x16, #0]
    str h14, [x7, #0]
    str h18, [x6, #0]
    str h22, [x5, #0]
    str h26, [x4, #0]
    str h30, [x3, #0]
    b label_352
KAI_ASM_LABEL(label_344)  // Height 6: Partial direct writeback: partial_3_0
    tbz x15, #3, label_348
    st1 { v8.8h }, [x16], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    st1 { v24.8h }, [x4], #0x10
    st1 { v28.8h }, [x3], #0x10
    tbz x15, #2, label_346
    str d9, [x16], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    str d25, [x4], #0x8
    str d29, [x3], #0x8
    tbz x15, #1, label_345
    st1 { v9.s }[2], [x16], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    st1 { v21.s }[2], [x5], #0x4
    st1 { v25.s }[2], [x4], #0x4
    st1 { v29.s }[2], [x3], #0x4
    tbz x15, #0, label_352
    st1 { v9.h }[6], [x16]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    st1 { v21.h }[6], [x5]
    st1 { v25.h }[6], [x4]
    st1 { v29.h }[6], [x3]
    b label_352
KAI_ASM_LABEL(label_345)  // Height 6: Partial direct writeback: partial_0_12
    tbz x15, #0, label_352
    st1 { v9.h }[4], [x16]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    st1 { v21.h }[4], [x5]
    st1 { v25.h }[4], [x4]
    st1 { v29.h }[4], [x3]
    b label_352
KAI_ASM_LABEL(label_346)  // Height 6: Partial direct writeback: partial_1_8
    tbz x15, #1, label_347
    str s9, [x16], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    str s21, [x5], #0x4
    str s25, [x4], #0x4
    str s29, [x3], #0x4
    tbz x15, #0, label_352
    st1 { v9.h }[2], [x16]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    st1 { v21.h }[2], [x5]
    st1 { v25.h }[2], [x4]
    st1 { v29.h }[2], [x3]
    b label_352
KAI_ASM_LABEL(label_347)  // Height 6: Partial direct writeback: partial_0_8
    tbz x15, #0, label_352
    str h9, [x16, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    str h21, [x5, #0]
    str h25, [x4, #0]
    str h29, [x3, #0]
    b label_352
KAI_ASM_LABEL(label_348)  // Height 6: Partial direct writeback: partial_2_0
    tbz x15, #2, label_350
    str d8, [x16], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    str d24, [x4], #0x8
    str d28, [x3], #0x8
    tbz x15, #1, label_349
    st1 { v8.s }[2], [x16], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    st1 { v20.s }[2], [x5], #0x4
    st1 { v24.s }[2], [x4], #0x4
    st1 { v28.s }[2], [x3], #0x4
    tbz x15, #0, label_352
    st1 { v8.h }[6], [x16]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    st1 { v20.h }[6], [x5]
    st1 { v24.h }[6], [x4]
    st1 { v28.h }[6], [x3]
    b label_352
KAI_ASM_LABEL(label_349)  // Height 6: Partial direct writeback: partial_0_4
    tbz x15, #0, label_352
    st1 { v8.h }[4], [x16]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    st1 { v20.h }[4], [x5]
    st1 { v24.h }[4], [x4]
    st1 { v28.h }[4], [x3]
    b label_352
KAI_ASM_LABEL(label_350)  // Height 6: Partial direct writeback: partial_1_0
    tbz x15, #1, label_351
    str s8, [x16], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    str s20, [x5], #0x4
    str s24, [x4], #0x4
    str s28, [x3], #0x4
    tbz x15, #0, label_352
    st1 { v8.h }[2], [x16]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    st1 { v20.h }[2], [x5]
    st1 { v24.h }[2], [x4]
    st1 { v28.h }[2], [x3]
    b label_352
KAI_ASM_LABEL(label_351)  // Height 6: Partial direct writeback: partial_0_0
    str h8, [x16, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
    str h20, [x5, #0]
    str h24, [x4, #0]
    str h28, [x3, #0]
KAI_ASM_LABEL(label_352)  // Height 6: Partial direct writeback: Done
    b label_354
KAI_ASM_LABEL(label_353)  // Height 6: Full writeback
    str q8, [x16, #0]
    str q9, [x16, #0x10]
    str q10, [x16, #0x20]
    str q11, [x16, #0x30]
    add x16, x16, #0x40
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q14, [x7, #0x20]
    str q15, [x7, #0x30]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q18, [x6, #0x20]
    str q19, [x6, #0x30]
    str q20, [x5, #0]
    str q21, [x5, #0x10]
    str q22, [x5, #0x20]
    str q23, [x5, #0x30]
    str q24, [x4, #0]
    str q25, [x4, #0x10]
    str q26, [x4, #0x20]
    str q27, [x4, #0x30]
    str q28, [x3, #0]
    str q29, [x3, #0x10]
    str q30, [x3, #0x20]
    str q31, [x3, #0x30]
KAI_ASM_LABEL(label_354)  // Height 6: Writeback done
    subs x15, x15, #0x20
    bgt label_297
    add x21, x21, #0x6
    cmp x21, x20
    blt label_1
KAI_ASM_LABEL(label_355)  // Exit
    add SP, SP, #0x40
    ldr x21, [sp, 16]
    ldp d8, d9, [sp, 24]
    ldp d10, d11, [sp, 40]
    ldp d12, d13, [sp, 56]
    ldp d14, d15, [sp, 72]
    ldp x19, x20, [sp], 96
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_ffhybrid_fp16_mla_6x32)

    KAI_ASM_END
