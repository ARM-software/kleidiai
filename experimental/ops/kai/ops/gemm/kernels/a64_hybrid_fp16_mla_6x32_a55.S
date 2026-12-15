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

    KAI_ASM_CODE(a64_hybrid_fp16_mla_6x32_a55)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_hybrid_fp16_mla_6x32_a55)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_hybrid_fp16_mla_6x32_a55)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_hybrid_fp16_mla_6x32_a55)
    stp x19, x20, [sp, -128]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    str x25, [sp, 48]
    stp d8, d9, [sp, 56]
    stp d10, d11, [sp, 72]
    stp d12, d13, [sp, 88]
    stp d14, d15, [sp, 104]
    mov x8, #0xfc00
    mov x7, #0x7c00
    mov x6, #0x3f800000
    sub SP, SP, #0x40
    mov x25, #0
    ldr x2, [x0, #0x40]
    ldr w5, [x0, #0x94]
    ldrh w1, [x0, #0xa8]
    cmp x2, #0
    ldrh w3, [x0, #0xac]
    csel x5, x5, XZR, EQ
    ldr w2, [x0, #0x90]
    ldr x4, [x0, #0x18]
    ldr x24, [x0, #0]
    tst w5, #0x7fffffff
    cset x23, NE
    cmp x1, x8
    cset x1, NE
    cmp x3, x7
    cset x3, NE
    cmp x2, x6
    cset x2, NE
    cmp x4, #0
    orr x23, x23, x1, LSL #1
    cset x1, NE
    orr x23, x23, x3, LSL #1
    orr x23, x23, x2, LSL #1
    orr x23, x23, x1, LSL #3
KAI_ASM_LABEL(label_1)  // Row loop
    sub x1, x24, x25
    cmp x1, #0x6
    bge label_291
    cmp x1, #0x4
    bgt label_233
    beq label_175
    cmp x1, #0x2
    bgt label_117
    beq label_59
    ldr x1, [x0, #0x58]
    ldr x21, [x0, #0x50]
    ldr x20, [x0, #0x8]
    ldr x19, [x0, #0x30]
    ldr x17, [x0, #0x40]
    madd x21, x25, x1, x21
KAI_ASM_LABEL(label_2)  // Height 1: Column loop
    cbz x17, label_10
    cmp x20, #0x20
    bge label_8
    cbnz x25, label_7
    mov x2, x20
    mov x1, SP
    cmp x2, #0x8
    blt label_4
KAI_ASM_LABEL(label_3)  // Height 1: Partial bias load: vector loop
    ld1 { v0.8h }, [x17], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q0, [x1, #0]
    add x1, x1, #0x10
    bge label_3
KAI_ASM_LABEL(label_4)  // Height 1: Partial bias load: vector loop skip
    cbz x2, label_6
KAI_ASM_LABEL(label_5)  // Height 1: Partial bias load: element loop
    ldr h0, [x17], #0x2
    subs x2, x2, #0x1
    str h0, [x1, #0]
    add x1, x1, #0x2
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
    ldr q8, [x17, #0]
    ldr q9, [x17, #0x10]
    ldr q10, [x17, #0x20]
    ldr q11, [x17, #0x30]
    add x17, x17, #0x40
KAI_ASM_LABEL(label_9)  // Height 1: bias load done
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fcvtn v0.4h, v0.4s
    dup v0.8h, v0.h[0]
    fmul v8.8h, v8.8h, v0.8h
    fmul v9.8h, v9.8h, v0.8h
    fmul v10.8h, v10.8h, v0.8h
    fmul v11.8h, v11.8h, v0.8h
    b label_30
KAI_ASM_LABEL(label_10)  // Height 1: no bias
    tbz x23, #0, label_29
    cmp x20, #0x20
    bge label_27
    tbz x20, #4, label_18
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v9.8h }, [x21], #0x10
    tbz x20, #3, label_14
    ld1 { v10.8h }, [x21], #0x10
    tbz x20, #2, label_12
    ldr d11, [x21], #0x8
    tbz x20, #1, label_11
    ld1 { v11.s }[2], [x21], #0x4
    mov x1, #0x3c
    tbz x20, #0, label_26
    ld1 { v11.h }[6], [x21]
    b label_26
KAI_ASM_LABEL(label_11)  // Height 1: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x20, #0, label_26
    ld1 { v11.h }[4], [x21]
    b label_26
KAI_ASM_LABEL(label_12)  // Height 1: Partial accumulate: partial_1_24
    tbz x20, #1, label_13
    ldr s11, [x21], #0x4
    mov x1, #0x34
    tbz x20, #0, label_26
    ld1 { v11.h }[2], [x21]
    b label_26
KAI_ASM_LABEL(label_13)  // Height 1: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x20, #0, label_26
    ldr h11, [x21, #0]
    b label_26
KAI_ASM_LABEL(label_14)  // Height 1: Partial accumulate: partial_2_16
    tbz x20, #2, label_16
    ldr d10, [x21], #0x8
    tbz x20, #1, label_15
    ld1 { v10.s }[2], [x21], #0x4
    mov x1, #0x2c
    tbz x20, #0, label_26
    ld1 { v10.h }[6], [x21]
    b label_26
KAI_ASM_LABEL(label_15)  // Height 1: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x20, #0, label_26
    ld1 { v10.h }[4], [x21]
    b label_26
KAI_ASM_LABEL(label_16)  // Height 1: Partial accumulate: partial_1_16
    tbz x20, #1, label_17
    ldr s10, [x21], #0x4
    mov x1, #0x24
    tbz x20, #0, label_26
    ld1 { v10.h }[2], [x21]
    b label_26
KAI_ASM_LABEL(label_17)  // Height 1: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x20, #0, label_26
    ldr h10, [x21, #0]
    b label_26
KAI_ASM_LABEL(label_18)  // Height 1: Partial accumulate: partial_3_0
    tbz x20, #3, label_22
    ld1 { v8.8h }, [x21], #0x10
    tbz x20, #2, label_20
    ldr d9, [x21], #0x8
    tbz x20, #1, label_19
    ld1 { v9.s }[2], [x21], #0x4
    mov x1, #0x1c
    tbz x20, #0, label_26
    ld1 { v9.h }[6], [x21]
    b label_26
KAI_ASM_LABEL(label_19)  // Height 1: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x20, #0, label_26
    ld1 { v9.h }[4], [x21]
    b label_26
KAI_ASM_LABEL(label_20)  // Height 1: Partial accumulate: partial_1_8
    tbz x20, #1, label_21
    ldr s9, [x21], #0x4
    mov x1, #0x14
    tbz x20, #0, label_26
    ld1 { v9.h }[2], [x21]
    b label_26
KAI_ASM_LABEL(label_21)  // Height 1: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x20, #0, label_26
    ldr h9, [x21, #0]
    b label_26
KAI_ASM_LABEL(label_22)  // Height 1: Partial accumulate: partial_2_0
    tbz x20, #2, label_24
    ldr d8, [x21], #0x8
    tbz x20, #1, label_23
    ld1 { v8.s }[2], [x21], #0x4
    mov x1, #0xc
    tbz x20, #0, label_26
    ld1 { v8.h }[6], [x21]
    b label_26
KAI_ASM_LABEL(label_23)  // Height 1: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x20, #0, label_26
    ld1 { v8.h }[4], [x21]
    b label_26
KAI_ASM_LABEL(label_24)  // Height 1: Partial accumulate: partial_1_0
    tbz x20, #1, label_25
    ldr s8, [x21], #0x4
    mov x1, #0x4
    tbz x20, #0, label_26
    ld1 { v8.h }[2], [x21]
    b label_26
KAI_ASM_LABEL(label_25)  // Height 1: Partial accumulate: partial_0_0
    ldr h8, [x21, #0]
    mov x1, #0
KAI_ASM_LABEL(label_26)  // Height 1: Partial accumulate: Done
    sub x21, x21, x1
    b label_28
KAI_ASM_LABEL(label_27)  // Height 1: full accumulate
    ldr q8, [x21, #0]
    ldr q9, [x21, #0x10]
    ldr q10, [x21, #0x20]
    ldr q11, [x21, #0x30]
KAI_ASM_LABEL(label_28)  // Height 1: Apply scale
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
    b label_30
KAI_ASM_LABEL(label_29)  // Height 1: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
KAI_ASM_LABEL(label_30)  // Height 1: setup done
    ldr x4, [x0, #0x28]
    tbnz x23, #3, label_31
    ldr x16, [x0, #0x20]
    ldr x15, [x0, #0x10]
    madd x16, x25, x4, x16
    b label_33
KAI_ASM_LABEL(label_31)  // Height 1: setup indirect input
    mov x22, #0
KAI_ASM_LABEL(label_32)  // Height 1: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x22, LSL #0x3]
    ldr x15, [x2, x22, LSL #0x3]
    add x1, x1, x25, LSL #3
    ldr x16, [x1, #0]
    cbnz x22, label_33
    add x16, x16, x4, LSL #1
KAI_ASM_LABEL(label_33)  // Height 1: input setup done
    cmp x15, #0x8
    blt label_36
    ldr q0, [x16, #0]
    cmp x15, #0x10
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    blt label_35
KAI_ASM_LABEL(label_34)  // Height 1: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    ldr d6, [x19, #0x20]
    ldr x2, [x19, #0x28]
    fmla v9.8h, v7.8h, v0.h[0]
    ldr d7, [x19, #0x30]
    add x16, x16, #0x10
    ldr x1, [x19, #0x38]
    sub x15, x15, #0x8
    mov v6.d[1], x2
    ldr x2, [x19, #0x48]
    ldr x3, [x16, #0x8]
    cmp x15, #0x10
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[0]
    ldr d6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    ldr d7, [x19, #0x50]
    ldr x1, [x19, #0x58]
    mov v6.d[1], x2
    ldr x2, [x19, #0x68]
    prfm pldl1keep, [x16, #0x80]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[1]
    ldr d6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    ldr d7, [x19, #0x70]
    ldr x1, [x19, #0x78]
    mov v6.d[1], x2
    ldr x2, [x19, #0x88]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[1]
    ldr d6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    ldr d7, [x19, #0x90]
    ldr x1, [x19, #0x98]
    mov v6.d[1], x2
    ldr x2, [x19, #0xa8]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[2]
    ldr d6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    ldr d7, [x19, #0xb0]
    ldr x1, [x19, #0xb8]
    mov v6.d[1], x2
    ldr x2, [x19, #0xc8]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[2]
    ldr d6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    ldr d7, [x19, #0xd0]
    ldr x1, [x19, #0xd8]
    mov v6.d[1], x2
    ldr x2, [x19, #0xe8]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[3]
    ldr d6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    ldr d7, [x19, #0xf0]
    ldr x1, [x19, #0xf8]
    mov v6.d[1], x2
    ldr x2, [x19, #0x108]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[3]
    ldr d6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    ldr d7, [x19, #0x110]
    ldr x1, [x19, #0x118]
    mov v6.d[1], x2
    ldr x2, [x19, #0x128]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[4]
    ldr d6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    ldr d7, [x19, #0x130]
    ldr x1, [x19, #0x138]
    mov v6.d[1], x2
    ldr x2, [x19, #0x148]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[4]
    ldr d6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    ldr d7, [x19, #0x150]
    ldr x1, [x19, #0x158]
    mov v6.d[1], x2
    ldr x2, [x19, #0x168]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[5]
    ldr d6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    ldr d7, [x19, #0x170]
    ldr x1, [x19, #0x178]
    mov v6.d[1], x2
    ldr x2, [x19, #0x188]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[5]
    ldr d6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    ldr d7, [x19, #0x190]
    ldr x1, [x19, #0x198]
    mov v6.d[1], x2
    ldr x2, [x19, #0x1a8]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[6]
    ldr d6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    ldr d7, [x19, #0x1b0]
    ldr x1, [x19, #0x1b8]
    mov v6.d[1], x2
    ldr x2, [x19, #0x1c8]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[6]
    ldr d6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    ldr d7, [x19, #0x1d0]
    ldr x1, [x19, #0x1d8]
    mov v6.d[1], x2
    ldr x2, [x19, #0x1e8]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[7]
    ldr d6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    ldr d7, [x19, #0x1f0]
    ldr x1, [x19, #0x1f8]
    add x19, x19, #0x200
    mov v6.d[1], x2
    ldr x2, [x19, #0x8]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[7]
    ldr d6, [x19, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr d0, [x16, #0]
    ldr d7, [x19, #0x10]
    ldr x1, [x19, #0x18]
    mov v6.d[1], x2
    mov v0.d[1], x3
    mov v7.d[1], x1
    bge label_34
KAI_ASM_LABEL(label_35)  // Height 1: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    ldr q7, [x19, #0x30]
    add x16, x16, #0x10
    sub x15, x15, #0x8
    fmla v10.8h, v6.8h, v0.h[0]
    ldr q6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    ldr q7, [x19, #0x50]
    prfm pldl1keep, [x16, #0x80]
    fmla v8.8h, v6.8h, v0.h[1]
    ldr q6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    ldr q7, [x19, #0x70]
    fmla v10.8h, v6.8h, v0.h[1]
    ldr q6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    ldr q7, [x19, #0x90]
    fmla v8.8h, v6.8h, v0.h[2]
    ldr q6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    ldr q7, [x19, #0xb0]
    fmla v10.8h, v6.8h, v0.h[2]
    ldr q6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    ldr q7, [x19, #0xd0]
    fmla v8.8h, v6.8h, v0.h[3]
    ldr q6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    ldr q7, [x19, #0xf0]
    fmla v10.8h, v6.8h, v0.h[3]
    ldr q6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    ldr q7, [x19, #0x110]
    fmla v8.8h, v6.8h, v0.h[4]
    ldr q6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    ldr q7, [x19, #0x130]
    fmla v10.8h, v6.8h, v0.h[4]
    ldr q6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    ldr q7, [x19, #0x150]
    fmla v8.8h, v6.8h, v0.h[5]
    ldr q6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    ldr q7, [x19, #0x170]
    fmla v10.8h, v6.8h, v0.h[5]
    ldr q6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    ldr q7, [x19, #0x190]
    fmla v8.8h, v6.8h, v0.h[6]
    ldr q6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    ldr q7, [x19, #0x1b0]
    fmla v10.8h, v6.8h, v0.h[6]
    ldr q6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    ldr q7, [x19, #0x1d0]
    fmla v8.8h, v6.8h, v0.h[7]
    ldr q6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    ldr q7, [x19, #0x1f0]
    add x19, x19, #0x200
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
KAI_ASM_LABEL(label_36)  // Height 1: Multiply loop: Main loop skip
    cbz x15, label_38
KAI_ASM_LABEL(label_37)  // Height 1: Multiply loop: Odd block loop
    ldr h0, [x16], #0x2
    sub x15, x15, #0x1
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    fmla v8.8h, v6.8h, v0.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    ldr q7, [x19, #0x30]
    add x19, x19, #0x40
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    cbnz x15, label_37
KAI_ASM_LABEL(label_38)  // Height 1: Multiply loop: No odd multiplies
    tbz x23, #3, label_39
    ldr x1, [x0, #0x10]
    add x22, x22, #0x1
    cmp x22, x1
    bne label_32
KAI_ASM_LABEL(label_39)  // Height 1: no string loop
    prfm pstl1keep, [x21, #0]
    tbz x23, #1, label_40
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v2.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v1.8h }, [x2]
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
KAI_ASM_LABEL(label_40)  // Height 1: No activation
    cmp x20, #0x20
    bge label_57
    tbz x20, #4, label_48
    st1 { v8.8h }, [x21], #0x10
    st1 { v9.8h }, [x21], #0x10
    tbz x20, #3, label_44
    st1 { v10.8h }, [x21], #0x10
    tbz x20, #2, label_42
    str d11, [x21], #0x8
    tbz x20, #1, label_41
    st1 { v11.s }[2], [x21], #0x4
    tbz x20, #0, label_56
    st1 { v11.h }[6], [x21]
    b label_56
KAI_ASM_LABEL(label_41)  // Height 1: Partial direct writeback: partial_0_28
    tbz x20, #0, label_56
    st1 { v11.h }[4], [x21]
    b label_56
KAI_ASM_LABEL(label_42)  // Height 1: Partial direct writeback: partial_1_24
    tbz x20, #1, label_43
    str s11, [x21], #0x4
    tbz x20, #0, label_56
    st1 { v11.h }[2], [x21]
    b label_56
KAI_ASM_LABEL(label_43)  // Height 1: Partial direct writeback: partial_0_24
    tbz x20, #0, label_56
    str h11, [x21, #0]
    b label_56
KAI_ASM_LABEL(label_44)  // Height 1: Partial direct writeback: partial_2_16
    tbz x20, #2, label_46
    str d10, [x21], #0x8
    tbz x20, #1, label_45
    st1 { v10.s }[2], [x21], #0x4
    tbz x20, #0, label_56
    st1 { v10.h }[6], [x21]
    b label_56
KAI_ASM_LABEL(label_45)  // Height 1: Partial direct writeback: partial_0_20
    tbz x20, #0, label_56
    st1 { v10.h }[4], [x21]
    b label_56
KAI_ASM_LABEL(label_46)  // Height 1: Partial direct writeback: partial_1_16
    tbz x20, #1, label_47
    str s10, [x21], #0x4
    tbz x20, #0, label_56
    st1 { v10.h }[2], [x21]
    b label_56
KAI_ASM_LABEL(label_47)  // Height 1: Partial direct writeback: partial_0_16
    tbz x20, #0, label_56
    str h10, [x21, #0]
    b label_56
KAI_ASM_LABEL(label_48)  // Height 1: Partial direct writeback: partial_3_0
    tbz x20, #3, label_52
    st1 { v8.8h }, [x21], #0x10
    tbz x20, #2, label_50
    str d9, [x21], #0x8
    tbz x20, #1, label_49
    st1 { v9.s }[2], [x21], #0x4
    tbz x20, #0, label_56
    st1 { v9.h }[6], [x21]
    b label_56
KAI_ASM_LABEL(label_49)  // Height 1: Partial direct writeback: partial_0_12
    tbz x20, #0, label_56
    st1 { v9.h }[4], [x21]
    b label_56
KAI_ASM_LABEL(label_50)  // Height 1: Partial direct writeback: partial_1_8
    tbz x20, #1, label_51
    str s9, [x21], #0x4
    tbz x20, #0, label_56
    st1 { v9.h }[2], [x21]
    b label_56
KAI_ASM_LABEL(label_51)  // Height 1: Partial direct writeback: partial_0_8
    tbz x20, #0, label_56
    str h9, [x21, #0]
    b label_56
KAI_ASM_LABEL(label_52)  // Height 1: Partial direct writeback: partial_2_0
    tbz x20, #2, label_54
    str d8, [x21], #0x8
    tbz x20, #1, label_53
    st1 { v8.s }[2], [x21], #0x4
    tbz x20, #0, label_56
    st1 { v8.h }[6], [x21]
    b label_56
KAI_ASM_LABEL(label_53)  // Height 1: Partial direct writeback: partial_0_4
    tbz x20, #0, label_56
    st1 { v8.h }[4], [x21]
    b label_56
KAI_ASM_LABEL(label_54)  // Height 1: Partial direct writeback: partial_1_0
    tbz x20, #1, label_55
    str s8, [x21], #0x4
    tbz x20, #0, label_56
    st1 { v8.h }[2], [x21]
    b label_56
KAI_ASM_LABEL(label_55)  // Height 1: Partial direct writeback: partial_0_0
    str h8, [x21, #0]
KAI_ASM_LABEL(label_56)  // Height 1: Partial direct writeback: Done
    b label_58
KAI_ASM_LABEL(label_57)  // Height 1: Full writeback
    str q8, [x21, #0]
    str q9, [x21, #0x10]
    str q10, [x21, #0x20]
    str q11, [x21, #0x30]
    add x21, x21, #0x40
KAI_ASM_LABEL(label_58)  // Height 1: Writeback done
    subs x20, x20, #0x20
    bgt label_2
    b label_349
KAI_ASM_LABEL(label_59)  // Height 2
    ldr x1, [x0, #0x58]
    ldr x21, [x0, #0x50]
    ldr x20, [x0, #0x8]
    ldr x19, [x0, #0x30]
    ldr x17, [x0, #0x40]
    madd x21, x25, x1, x21
KAI_ASM_LABEL(label_60)  // Height 2: Column loop
    cbz x17, label_68
    cmp x20, #0x20
    bge label_66
    cbnz x25, label_65
    mov x2, x20
    mov x1, SP
    cmp x2, #0x8
    blt label_62
KAI_ASM_LABEL(label_61)  // Height 2: Partial bias load: vector loop
    ld1 { v0.8h }, [x17], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q0, [x1, #0]
    add x1, x1, #0x10
    bge label_61
KAI_ASM_LABEL(label_62)  // Height 2: Partial bias load: vector loop skip
    cbz x2, label_64
KAI_ASM_LABEL(label_63)  // Height 2: Partial bias load: element loop
    ldr h0, [x17], #0x2
    subs x2, x2, #0x1
    str h0, [x1, #0]
    add x1, x1, #0x2
    bgt label_63
KAI_ASM_LABEL(label_64)  // Height 2: Partial bias load: element loop skip
KAI_ASM_LABEL(label_65)  // Height 2: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_67
KAI_ASM_LABEL(label_66)  // Height 2: full width bias
    ldr q8, [x17, #0]
    ldr q9, [x17, #0x10]
    ldr q10, [x17, #0x20]
    ldr q11, [x17, #0x30]
    add x17, x17, #0x40
KAI_ASM_LABEL(label_67)  // Height 2: bias load done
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
    b label_88
KAI_ASM_LABEL(label_68)  // Height 2: no bias
    tbz x23, #0, label_87
    ldr x1, [x0, #0x58]
    cmp x20, #0x20
    add x7, x21, x1
    bge label_85
    tbz x20, #4, label_76
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v9.8h }, [x21], #0x10
    ld1 { v13.8h }, [x7], #0x10
    tbz x20, #3, label_72
    ld1 { v10.8h }, [x21], #0x10
    ld1 { v14.8h }, [x7], #0x10
    tbz x20, #2, label_70
    ldr d11, [x21], #0x8
    ldr d15, [x7], #0x8
    tbz x20, #1, label_69
    ld1 { v11.s }[2], [x21], #0x4
    mov x1, #0x3c
    ld1 { v15.s }[2], [x7], #0x4
    tbz x20, #0, label_84
    ld1 { v11.h }[6], [x21]
    ld1 { v15.h }[6], [x7]
    b label_84
KAI_ASM_LABEL(label_69)  // Height 2: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x20, #0, label_84
    ld1 { v11.h }[4], [x21]
    ld1 { v15.h }[4], [x7]
    b label_84
KAI_ASM_LABEL(label_70)  // Height 2: Partial accumulate: partial_1_24
    tbz x20, #1, label_71
    ldr s11, [x21], #0x4
    mov x1, #0x34
    ldr s15, [x7], #0x4
    tbz x20, #0, label_84
    ld1 { v11.h }[2], [x21]
    ld1 { v15.h }[2], [x7]
    b label_84
KAI_ASM_LABEL(label_71)  // Height 2: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x20, #0, label_84
    ldr h11, [x21, #0]
    ldr h15, [x7, #0]
    b label_84
KAI_ASM_LABEL(label_72)  // Height 2: Partial accumulate: partial_2_16
    tbz x20, #2, label_74
    ldr d10, [x21], #0x8
    ldr d14, [x7], #0x8
    tbz x20, #1, label_73
    ld1 { v10.s }[2], [x21], #0x4
    mov x1, #0x2c
    ld1 { v14.s }[2], [x7], #0x4
    tbz x20, #0, label_84
    ld1 { v10.h }[6], [x21]
    ld1 { v14.h }[6], [x7]
    b label_84
KAI_ASM_LABEL(label_73)  // Height 2: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x20, #0, label_84
    ld1 { v10.h }[4], [x21]
    ld1 { v14.h }[4], [x7]
    b label_84
KAI_ASM_LABEL(label_74)  // Height 2: Partial accumulate: partial_1_16
    tbz x20, #1, label_75
    ldr s10, [x21], #0x4
    mov x1, #0x24
    ldr s14, [x7], #0x4
    tbz x20, #0, label_84
    ld1 { v10.h }[2], [x21]
    ld1 { v14.h }[2], [x7]
    b label_84
KAI_ASM_LABEL(label_75)  // Height 2: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x20, #0, label_84
    ldr h10, [x21, #0]
    ldr h14, [x7, #0]
    b label_84
KAI_ASM_LABEL(label_76)  // Height 2: Partial accumulate: partial_3_0
    tbz x20, #3, label_80
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    tbz x20, #2, label_78
    ldr d9, [x21], #0x8
    ldr d13, [x7], #0x8
    tbz x20, #1, label_77
    ld1 { v9.s }[2], [x21], #0x4
    mov x1, #0x1c
    ld1 { v13.s }[2], [x7], #0x4
    tbz x20, #0, label_84
    ld1 { v9.h }[6], [x21]
    ld1 { v13.h }[6], [x7]
    b label_84
KAI_ASM_LABEL(label_77)  // Height 2: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x20, #0, label_84
    ld1 { v9.h }[4], [x21]
    ld1 { v13.h }[4], [x7]
    b label_84
KAI_ASM_LABEL(label_78)  // Height 2: Partial accumulate: partial_1_8
    tbz x20, #1, label_79
    ldr s9, [x21], #0x4
    mov x1, #0x14
    ldr s13, [x7], #0x4
    tbz x20, #0, label_84
    ld1 { v9.h }[2], [x21]
    ld1 { v13.h }[2], [x7]
    b label_84
KAI_ASM_LABEL(label_79)  // Height 2: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x20, #0, label_84
    ldr h9, [x21, #0]
    ldr h13, [x7, #0]
    b label_84
KAI_ASM_LABEL(label_80)  // Height 2: Partial accumulate: partial_2_0
    tbz x20, #2, label_82
    ldr d8, [x21], #0x8
    ldr d12, [x7], #0x8
    tbz x20, #1, label_81
    ld1 { v8.s }[2], [x21], #0x4
    mov x1, #0xc
    ld1 { v12.s }[2], [x7], #0x4
    tbz x20, #0, label_84
    ld1 { v8.h }[6], [x21]
    ld1 { v12.h }[6], [x7]
    b label_84
KAI_ASM_LABEL(label_81)  // Height 2: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x20, #0, label_84
    ld1 { v8.h }[4], [x21]
    ld1 { v12.h }[4], [x7]
    b label_84
KAI_ASM_LABEL(label_82)  // Height 2: Partial accumulate: partial_1_0
    tbz x20, #1, label_83
    ldr s8, [x21], #0x4
    mov x1, #0x4
    ldr s12, [x7], #0x4
    tbz x20, #0, label_84
    ld1 { v8.h }[2], [x21]
    ld1 { v12.h }[2], [x7]
    b label_84
KAI_ASM_LABEL(label_83)  // Height 2: Partial accumulate: partial_0_0
    ldr h8, [x21, #0]
    mov x1, #0
    ldr h12, [x7, #0]
KAI_ASM_LABEL(label_84)  // Height 2: Partial accumulate: Done
    sub x21, x21, x1
    b label_86
KAI_ASM_LABEL(label_85)  // Height 2: full accumulate
    ldr q8, [x21, #0]
    ldr q9, [x21, #0x10]
    ldr q10, [x21, #0x20]
    ldr q11, [x21, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
KAI_ASM_LABEL(label_86)  // Height 2: Apply scale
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
    b label_88
KAI_ASM_LABEL(label_87)  // Height 2: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
KAI_ASM_LABEL(label_88)  // Height 2: setup done
    ldr x5, [x0, #0x28]
    tbnz x23, #3, label_89
    ldr x16, [x0, #0x20]
    ldr x15, [x0, #0x10]
    madd x16, x25, x5, x16
    add x14, x16, x5
    b label_91
KAI_ASM_LABEL(label_89)  // Height 2: setup indirect input
    mov x22, #0
KAI_ASM_LABEL(label_90)  // Height 2: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x22, LSL #0x3]
    ldr x15, [x2, x22, LSL #0x3]
    add x1, x1, x25, LSL #3
    ldr x16, [x1, #0]
    ldr x14, [x1, #0x8]
    cbnz x22, label_91
    add x16, x16, x5, LSL #1
    add x14, x14, x5, LSL #1
KAI_ASM_LABEL(label_91)  // Height 2: input setup done
    cmp x15, #0x8
    blt label_94
    ldr q0, [x16, #0]
    cmp x15, #0x10
    ldr q1, [x14, #0]
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    blt label_93
KAI_ASM_LABEL(label_92)  // Height 2: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    ldr x1, [x19, #0x28]
    fmla v12.8h, v6.8h, v1.h[0]
    ldr d6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    ldr x2, [x19, #0x38]
    fmla v13.8h, v7.8h, v1.h[0]
    ldr d7, [x19, #0x30]
    mov v6.d[1], x1
    ldr x1, [x19, #0x48]
    add x16, x16, #0x10
    add x14, x14, #0x10
    mov v7.d[1], x2
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    ldr d6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    ldr x2, [x19, #0x58]
    fmla v15.8h, v7.8h, v1.h[0]
    ldr d7, [x19, #0x50]
    mov v6.d[1], x1
    ldr x1, [x19, #0x68]
    ldr x4, [x16, #0x8]
    sub x15, x15, #0x8
    mov v7.d[1], x2
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    ldr d6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    ldr x2, [x19, #0x78]
    fmla v13.8h, v7.8h, v1.h[1]
    ldr d7, [x19, #0x70]
    mov v6.d[1], x1
    ldr x1, [x19, #0x88]
    ldr x3, [x14, #0x8]
    cmp x15, #0x10
    mov v7.d[1], x2
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    ldr d6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    ldr x2, [x19, #0x98]
    fmla v15.8h, v7.8h, v1.h[1]
    ldr d7, [x19, #0x90]
    mov v6.d[1], x1
    ldr x1, [x19, #0xa8]
    prfm pldl1keep, [x16, #0x80]
    mov v7.d[1], x2
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    ldr d6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    ldr x2, [x19, #0xb8]
    fmla v13.8h, v7.8h, v1.h[2]
    ldr d7, [x19, #0xb0]
    mov v6.d[1], x1
    ldr x1, [x19, #0xc8]
    prfm pldl1keep, [x14, #0x80]
    mov v7.d[1], x2
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    ldr d6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    ldr x2, [x19, #0xd8]
    fmla v15.8h, v7.8h, v1.h[2]
    ldr d7, [x19, #0xd0]
    mov v6.d[1], x1
    ldr x1, [x19, #0xe8]
    mov v7.d[1], x2
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    ldr d6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    ldr x2, [x19, #0xf8]
    fmla v13.8h, v7.8h, v1.h[3]
    ldr d7, [x19, #0xf0]
    mov v6.d[1], x1
    ldr x1, [x19, #0x108]
    mov v7.d[1], x2
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    ldr d6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    ldr x2, [x19, #0x118]
    fmla v15.8h, v7.8h, v1.h[3]
    ldr d7, [x19, #0x110]
    mov v6.d[1], x1
    ldr x1, [x19, #0x128]
    mov v7.d[1], x2
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    ldr d6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    ldr x2, [x19, #0x138]
    fmla v13.8h, v7.8h, v1.h[4]
    ldr d7, [x19, #0x130]
    mov v6.d[1], x1
    ldr x1, [x19, #0x148]
    mov v7.d[1], x2
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    ldr d6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    ldr x2, [x19, #0x158]
    fmla v15.8h, v7.8h, v1.h[4]
    ldr d7, [x19, #0x150]
    mov v6.d[1], x1
    ldr x1, [x19, #0x168]
    mov v7.d[1], x2
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    ldr d6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    ldr x2, [x19, #0x178]
    fmla v13.8h, v7.8h, v1.h[5]
    ldr d7, [x19, #0x170]
    mov v6.d[1], x1
    ldr x1, [x19, #0x188]
    mov v7.d[1], x2
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    ldr d6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    ldr x2, [x19, #0x198]
    fmla v15.8h, v7.8h, v1.h[5]
    ldr d7, [x19, #0x190]
    mov v6.d[1], x1
    ldr x1, [x19, #0x1a8]
    mov v7.d[1], x2
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    ldr d6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    ldr x2, [x19, #0x1b8]
    fmla v13.8h, v7.8h, v1.h[6]
    ldr d7, [x19, #0x1b0]
    mov v6.d[1], x1
    ldr x1, [x19, #0x1c8]
    mov v7.d[1], x2
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    ldr d6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    ldr x2, [x19, #0x1d8]
    fmla v15.8h, v7.8h, v1.h[6]
    ldr d7, [x19, #0x1d0]
    mov v6.d[1], x1
    ldr x1, [x19, #0x1e8]
    mov v7.d[1], x2
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    ldr d6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    ldr x2, [x19, #0x1f8]
    fmla v13.8h, v7.8h, v1.h[7]
    ldr d7, [x19, #0x1f0]
    mov v6.d[1], x1
    add x19, x19, #0x200
    ldr x1, [x19, #0x8]
    mov v7.d[1], x2
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    ldr d6, [x19, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr d0, [x16, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr d1, [x14, #0]
    ldr d7, [x19, #0x10]
    mov v6.d[1], x1
    ldr x1, [x19, #0x18]
    mov v0.d[1], x4
    mov v1.d[1], x3
    mov v7.d[1], x1
    bge label_92
KAI_ASM_LABEL(label_93)  // Height 2: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    add x16, x16, #0x10
    fmla v12.8h, v6.8h, v1.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    add x14, x14, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    sub x15, x15, #0x8
    fmla v14.8h, v6.8h, v1.h[0]
    ldr q6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    prfm pldl1keep, [x16, #0x80]
    fmla v15.8h, v7.8h, v1.h[0]
    ldr q7, [x19, #0x50]
    fmla v8.8h, v6.8h, v0.h[1]
    prfm pldl1keep, [x14, #0x80]
    fmla v12.8h, v6.8h, v1.h[1]
    ldr q6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    ldr q7, [x19, #0x70]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    ldr q6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    ldr q7, [x19, #0x90]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    ldr q6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    ldr q7, [x19, #0xb0]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    ldr q6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    ldr q7, [x19, #0xd0]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    ldr q6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    ldr q7, [x19, #0xf0]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    ldr q6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    ldr q7, [x19, #0x110]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    ldr q6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    ldr q7, [x19, #0x130]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    ldr q6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    ldr q7, [x19, #0x150]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    ldr q6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    ldr q7, [x19, #0x170]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    ldr q6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    ldr q7, [x19, #0x190]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    ldr q6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    ldr q7, [x19, #0x1b0]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    ldr q6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    ldr q7, [x19, #0x1d0]
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    ldr q6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    ldr q7, [x19, #0x1f0]
    fmla v10.8h, v6.8h, v0.h[7]
    add x19, x19, #0x200
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
    fmla v15.8h, v7.8h, v1.h[7]
KAI_ASM_LABEL(label_94)  // Height 2: Multiply loop: Main loop skip
    cbz x15, label_96
KAI_ASM_LABEL(label_95)  // Height 2: Multiply loop: Odd block loop
    ldr h0, [x16], #0x2
    sub x15, x15, #0x1
    ldr h1, [x14], #0x2
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    add x19, x19, #0x40
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    cbnz x15, label_95
KAI_ASM_LABEL(label_96)  // Height 2: Multiply loop: No odd multiplies
    tbz x23, #3, label_97
    ldr x1, [x0, #0x10]
    add x22, x22, #0x1
    cmp x22, x1
    bne label_90
KAI_ASM_LABEL(label_97)  // Height 2: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x21, #0]
    add x7, x21, x1
    prfm pstl1keep, [x7, #0]
    tbz x23, #1, label_98
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v2.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v1.8h }, [x2]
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
KAI_ASM_LABEL(label_98)  // Height 2: No activation
    cmp x20, #0x20
    bge label_115
    tbz x20, #4, label_106
    st1 { v8.8h }, [x21], #0x10
    st1 { v9.8h }, [x21], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v13.8h }, [x7], #0x10
    tbz x20, #3, label_102
    st1 { v10.8h }, [x21], #0x10
    st1 { v14.8h }, [x7], #0x10
    tbz x20, #2, label_100
    str d11, [x21], #0x8
    str d15, [x7], #0x8
    tbz x20, #1, label_99
    st1 { v11.s }[2], [x21], #0x4
    st1 { v15.s }[2], [x7], #0x4
    tbz x20, #0, label_114
    st1 { v11.h }[6], [x21]
    st1 { v15.h }[6], [x7]
    b label_114
KAI_ASM_LABEL(label_99)  // Height 2: Partial direct writeback: partial_0_28
    tbz x20, #0, label_114
    st1 { v11.h }[4], [x21]
    st1 { v15.h }[4], [x7]
    b label_114
KAI_ASM_LABEL(label_100)  // Height 2: Partial direct writeback: partial_1_24
    tbz x20, #1, label_101
    str s11, [x21], #0x4
    str s15, [x7], #0x4
    tbz x20, #0, label_114
    st1 { v11.h }[2], [x21]
    st1 { v15.h }[2], [x7]
    b label_114
KAI_ASM_LABEL(label_101)  // Height 2: Partial direct writeback: partial_0_24
    tbz x20, #0, label_114
    str h11, [x21, #0]
    str h15, [x7, #0]
    b label_114
KAI_ASM_LABEL(label_102)  // Height 2: Partial direct writeback: partial_2_16
    tbz x20, #2, label_104
    str d10, [x21], #0x8
    str d14, [x7], #0x8
    tbz x20, #1, label_103
    st1 { v10.s }[2], [x21], #0x4
    st1 { v14.s }[2], [x7], #0x4
    tbz x20, #0, label_114
    st1 { v10.h }[6], [x21]
    st1 { v14.h }[6], [x7]
    b label_114
KAI_ASM_LABEL(label_103)  // Height 2: Partial direct writeback: partial_0_20
    tbz x20, #0, label_114
    st1 { v10.h }[4], [x21]
    st1 { v14.h }[4], [x7]
    b label_114
KAI_ASM_LABEL(label_104)  // Height 2: Partial direct writeback: partial_1_16
    tbz x20, #1, label_105
    str s10, [x21], #0x4
    str s14, [x7], #0x4
    tbz x20, #0, label_114
    st1 { v10.h }[2], [x21]
    st1 { v14.h }[2], [x7]
    b label_114
KAI_ASM_LABEL(label_105)  // Height 2: Partial direct writeback: partial_0_16
    tbz x20, #0, label_114
    str h10, [x21, #0]
    str h14, [x7, #0]
    b label_114
KAI_ASM_LABEL(label_106)  // Height 2: Partial direct writeback: partial_3_0
    tbz x20, #3, label_110
    st1 { v8.8h }, [x21], #0x10
    st1 { v12.8h }, [x7], #0x10
    tbz x20, #2, label_108
    str d9, [x21], #0x8
    str d13, [x7], #0x8
    tbz x20, #1, label_107
    st1 { v9.s }[2], [x21], #0x4
    st1 { v13.s }[2], [x7], #0x4
    tbz x20, #0, label_114
    st1 { v9.h }[6], [x21]
    st1 { v13.h }[6], [x7]
    b label_114
KAI_ASM_LABEL(label_107)  // Height 2: Partial direct writeback: partial_0_12
    tbz x20, #0, label_114
    st1 { v9.h }[4], [x21]
    st1 { v13.h }[4], [x7]
    b label_114
KAI_ASM_LABEL(label_108)  // Height 2: Partial direct writeback: partial_1_8
    tbz x20, #1, label_109
    str s9, [x21], #0x4
    str s13, [x7], #0x4
    tbz x20, #0, label_114
    st1 { v9.h }[2], [x21]
    st1 { v13.h }[2], [x7]
    b label_114
KAI_ASM_LABEL(label_109)  // Height 2: Partial direct writeback: partial_0_8
    tbz x20, #0, label_114
    str h9, [x21, #0]
    str h13, [x7, #0]
    b label_114
KAI_ASM_LABEL(label_110)  // Height 2: Partial direct writeback: partial_2_0
    tbz x20, #2, label_112
    str d8, [x21], #0x8
    str d12, [x7], #0x8
    tbz x20, #1, label_111
    st1 { v8.s }[2], [x21], #0x4
    st1 { v12.s }[2], [x7], #0x4
    tbz x20, #0, label_114
    st1 { v8.h }[6], [x21]
    st1 { v12.h }[6], [x7]
    b label_114
KAI_ASM_LABEL(label_111)  // Height 2: Partial direct writeback: partial_0_4
    tbz x20, #0, label_114
    st1 { v8.h }[4], [x21]
    st1 { v12.h }[4], [x7]
    b label_114
KAI_ASM_LABEL(label_112)  // Height 2: Partial direct writeback: partial_1_0
    tbz x20, #1, label_113
    str s8, [x21], #0x4
    str s12, [x7], #0x4
    tbz x20, #0, label_114
    st1 { v8.h }[2], [x21]
    st1 { v12.h }[2], [x7]
    b label_114
KAI_ASM_LABEL(label_113)  // Height 2: Partial direct writeback: partial_0_0
    str h8, [x21, #0]
    str h12, [x7, #0]
KAI_ASM_LABEL(label_114)  // Height 2: Partial direct writeback: Done
    b label_116
KAI_ASM_LABEL(label_115)  // Height 2: Full writeback
    str q8, [x21, #0]
    str q9, [x21, #0x10]
    str q10, [x21, #0x20]
    str q11, [x21, #0x30]
    add x21, x21, #0x40
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q14, [x7, #0x20]
    str q15, [x7, #0x30]
KAI_ASM_LABEL(label_116)  // Height 2: Writeback done
    subs x20, x20, #0x20
    bgt label_60
    b label_349
KAI_ASM_LABEL(label_117)  // Height 3
    ldr x1, [x0, #0x58]
    ldr x21, [x0, #0x50]
    ldr x20, [x0, #0x8]
    ldr x19, [x0, #0x30]
    ldr x17, [x0, #0x40]
    madd x21, x25, x1, x21
KAI_ASM_LABEL(label_118)  // Height 3: Column loop
    cbz x17, label_126
    cmp x20, #0x20
    bge label_124
    cbnz x25, label_123
    mov x2, x20
    mov x1, SP
    cmp x2, #0x8
    blt label_120
KAI_ASM_LABEL(label_119)  // Height 3: Partial bias load: vector loop
    ld1 { v16.8h }, [x17], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_119
KAI_ASM_LABEL(label_120)  // Height 3: Partial bias load: vector loop skip
    cbz x2, label_122
KAI_ASM_LABEL(label_121)  // Height 3: Partial bias load: element loop
    ldr h16, [x17], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_121
KAI_ASM_LABEL(label_122)  // Height 3: Partial bias load: element loop skip
KAI_ASM_LABEL(label_123)  // Height 3: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_125
KAI_ASM_LABEL(label_124)  // Height 3: full width bias
    ldr q8, [x17, #0]
    ldr q9, [x17, #0x10]
    ldr q10, [x17, #0x20]
    ldr q11, [x17, #0x30]
    add x17, x17, #0x40
KAI_ASM_LABEL(label_125)  // Height 3: bias load done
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
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    b label_146
KAI_ASM_LABEL(label_126)  // Height 3: no bias
    tbz x23, #0, label_145
    ldr x1, [x0, #0x58]
    cmp x20, #0x20
    add x7, x21, x1
    add x6, x7, x1
    bge label_143
    tbz x20, #4, label_134
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v9.8h }, [x21], #0x10
    ld1 { v13.8h }, [x7], #0x10
    ld1 { v17.8h }, [x6], #0x10
    tbz x20, #3, label_130
    ld1 { v10.8h }, [x21], #0x10
    ld1 { v14.8h }, [x7], #0x10
    ld1 { v18.8h }, [x6], #0x10
    tbz x20, #2, label_128
    ldr d11, [x21], #0x8
    ldr d15, [x7], #0x8
    ldr d19, [x6], #0x8
    tbz x20, #1, label_127
    ld1 { v11.s }[2], [x21], #0x4
    mov x1, #0x3c
    ld1 { v15.s }[2], [x7], #0x4
    ld1 { v19.s }[2], [x6], #0x4
    tbz x20, #0, label_142
    ld1 { v11.h }[6], [x21]
    ld1 { v15.h }[6], [x7]
    ld1 { v19.h }[6], [x6]
    b label_142
KAI_ASM_LABEL(label_127)  // Height 3: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x20, #0, label_142
    ld1 { v11.h }[4], [x21]
    ld1 { v15.h }[4], [x7]
    ld1 { v19.h }[4], [x6]
    b label_142
KAI_ASM_LABEL(label_128)  // Height 3: Partial accumulate: partial_1_24
    tbz x20, #1, label_129
    ldr s11, [x21], #0x4
    mov x1, #0x34
    ldr s15, [x7], #0x4
    ldr s19, [x6], #0x4
    tbz x20, #0, label_142
    ld1 { v11.h }[2], [x21]
    ld1 { v15.h }[2], [x7]
    ld1 { v19.h }[2], [x6]
    b label_142
KAI_ASM_LABEL(label_129)  // Height 3: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x20, #0, label_142
    ldr h11, [x21, #0]
    ldr h15, [x7, #0]
    ldr h19, [x6, #0]
    b label_142
KAI_ASM_LABEL(label_130)  // Height 3: Partial accumulate: partial_2_16
    tbz x20, #2, label_132
    ldr d10, [x21], #0x8
    ldr d14, [x7], #0x8
    ldr d18, [x6], #0x8
    tbz x20, #1, label_131
    ld1 { v10.s }[2], [x21], #0x4
    mov x1, #0x2c
    ld1 { v14.s }[2], [x7], #0x4
    ld1 { v18.s }[2], [x6], #0x4
    tbz x20, #0, label_142
    ld1 { v10.h }[6], [x21]
    ld1 { v14.h }[6], [x7]
    ld1 { v18.h }[6], [x6]
    b label_142
KAI_ASM_LABEL(label_131)  // Height 3: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x20, #0, label_142
    ld1 { v10.h }[4], [x21]
    ld1 { v14.h }[4], [x7]
    ld1 { v18.h }[4], [x6]
    b label_142
KAI_ASM_LABEL(label_132)  // Height 3: Partial accumulate: partial_1_16
    tbz x20, #1, label_133
    ldr s10, [x21], #0x4
    mov x1, #0x24
    ldr s14, [x7], #0x4
    ldr s18, [x6], #0x4
    tbz x20, #0, label_142
    ld1 { v10.h }[2], [x21]
    ld1 { v14.h }[2], [x7]
    ld1 { v18.h }[2], [x6]
    b label_142
KAI_ASM_LABEL(label_133)  // Height 3: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x20, #0, label_142
    ldr h10, [x21, #0]
    ldr h14, [x7, #0]
    ldr h18, [x6, #0]
    b label_142
KAI_ASM_LABEL(label_134)  // Height 3: Partial accumulate: partial_3_0
    tbz x20, #3, label_138
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    tbz x20, #2, label_136
    ldr d9, [x21], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    tbz x20, #1, label_135
    ld1 { v9.s }[2], [x21], #0x4
    mov x1, #0x1c
    ld1 { v13.s }[2], [x7], #0x4
    ld1 { v17.s }[2], [x6], #0x4
    tbz x20, #0, label_142
    ld1 { v9.h }[6], [x21]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    b label_142
KAI_ASM_LABEL(label_135)  // Height 3: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x20, #0, label_142
    ld1 { v9.h }[4], [x21]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    b label_142
KAI_ASM_LABEL(label_136)  // Height 3: Partial accumulate: partial_1_8
    tbz x20, #1, label_137
    ldr s9, [x21], #0x4
    mov x1, #0x14
    ldr s13, [x7], #0x4
    ldr s17, [x6], #0x4
    tbz x20, #0, label_142
    ld1 { v9.h }[2], [x21]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    b label_142
KAI_ASM_LABEL(label_137)  // Height 3: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x20, #0, label_142
    ldr h9, [x21, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    b label_142
KAI_ASM_LABEL(label_138)  // Height 3: Partial accumulate: partial_2_0
    tbz x20, #2, label_140
    ldr d8, [x21], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    tbz x20, #1, label_139
    ld1 { v8.s }[2], [x21], #0x4
    mov x1, #0xc
    ld1 { v12.s }[2], [x7], #0x4
    ld1 { v16.s }[2], [x6], #0x4
    tbz x20, #0, label_142
    ld1 { v8.h }[6], [x21]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    b label_142
KAI_ASM_LABEL(label_139)  // Height 3: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x20, #0, label_142
    ld1 { v8.h }[4], [x21]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    b label_142
KAI_ASM_LABEL(label_140)  // Height 3: Partial accumulate: partial_1_0
    tbz x20, #1, label_141
    ldr s8, [x21], #0x4
    mov x1, #0x4
    ldr s12, [x7], #0x4
    ldr s16, [x6], #0x4
    tbz x20, #0, label_142
    ld1 { v8.h }[2], [x21]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    b label_142
KAI_ASM_LABEL(label_141)  // Height 3: Partial accumulate: partial_0_0
    ldr h8, [x21, #0]
    mov x1, #0
    ldr h12, [x7, #0]
    ldr h16, [x6, #0]
KAI_ASM_LABEL(label_142)  // Height 3: Partial accumulate: Done
    sub x21, x21, x1
    b label_144
KAI_ASM_LABEL(label_143)  // Height 3: full accumulate
    ldr q8, [x21, #0]
    ldr q9, [x21, #0x10]
    ldr q10, [x21, #0x20]
    ldr q11, [x21, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q16, [x6, #0]
    ldr q17, [x6, #0x10]
    ldr q18, [x6, #0x20]
    ldr q19, [x6, #0x30]
KAI_ASM_LABEL(label_144)  // Height 3: Apply scale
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
    b label_146
KAI_ASM_LABEL(label_145)  // Height 3: no accumulate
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
KAI_ASM_LABEL(label_146)  // Height 3: setup done
    ldr x6, [x0, #0x28]
    tbnz x23, #3, label_147
    ldr x16, [x0, #0x20]
    ldr x15, [x0, #0x10]
    madd x16, x25, x6, x16
    add x14, x16, x6
    add x13, x14, x6
    b label_149
KAI_ASM_LABEL(label_147)  // Height 3: setup indirect input
    mov x22, #0
KAI_ASM_LABEL(label_148)  // Height 3: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x22, LSL #0x3]
    ldr x15, [x2, x22, LSL #0x3]
    add x1, x1, x25, LSL #3
    ldr x16, [x1, #0]
    ldr x14, [x1, #0x8]
    ldr x13, [x1, #0x10]
    cbnz x22, label_149
    add x16, x16, x6, LSL #1
    add x14, x14, x6, LSL #1
    add x13, x13, x6, LSL #1
KAI_ASM_LABEL(label_149)  // Height 3: input setup done
    cmp x15, #0x8
    blt label_152
    ldr q0, [x16, #0]
    cmp x15, #0x10
    ldr q1, [x14, #0]
    ldr q2, [x13, #0]
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    blt label_151
KAI_ASM_LABEL(label_150)  // Height 3: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    ldr x2, [x19, #0x28]
    fmla v12.8h, v6.8h, v1.h[0]
    ldr x1, [x19, #0x38]
    fmla v16.8h, v6.8h, v2.h[0]
    ldr d6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    add x16, x16, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    add x14, x14, #0x10
    fmla v17.8h, v7.8h, v2.h[0]
    ldr d7, [x19, #0x30]
    mov v6.d[1], x2
    ldr x2, [x19, #0x48]
    add x13, x13, #0x10
    ldr x5, [x16, #0x8]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[0]
    fmla v14.8h, v6.8h, v1.h[0]
    ldr x1, [x19, #0x58]
    fmla v18.8h, v6.8h, v2.h[0]
    ldr d6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    ldr x4, [x14, #0x8]
    fmla v15.8h, v7.8h, v1.h[0]
    ldr x3, [x13, #0x8]
    fmla v19.8h, v7.8h, v2.h[0]
    ldr d7, [x19, #0x50]
    mov v6.d[1], x2
    ldr x2, [x19, #0x68]
    sub x15, x15, #0x8
    prfm pldl1keep, [x16, #0x80]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    ldr x1, [x19, #0x78]
    fmla v16.8h, v6.8h, v2.h[1]
    ldr d6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    cmp x15, #0x10
    fmla v13.8h, v7.8h, v1.h[1]
    prfm pldl1keep, [x14, #0x80]
    fmla v17.8h, v7.8h, v2.h[1]
    ldr d7, [x19, #0x70]
    mov v6.d[1], x2
    ldr x2, [x19, #0x88]
    prfm pldl1keep, [x13, #0x80]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    ldr x1, [x19, #0x98]
    fmla v18.8h, v6.8h, v2.h[1]
    ldr d6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    ldr d7, [x19, #0x90]
    mov v6.d[1], x2
    ldr x2, [x19, #0xa8]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    ldr x1, [x19, #0xb8]
    fmla v16.8h, v6.8h, v2.h[2]
    ldr d6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    ldr d7, [x19, #0xb0]
    mov v6.d[1], x2
    ldr x2, [x19, #0xc8]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    ldr x1, [x19, #0xd8]
    fmla v18.8h, v6.8h, v2.h[2]
    ldr d6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    ldr d7, [x19, #0xd0]
    mov v6.d[1], x2
    ldr x2, [x19, #0xe8]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    ldr x1, [x19, #0xf8]
    fmla v16.8h, v6.8h, v2.h[3]
    ldr d6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    ldr d7, [x19, #0xf0]
    mov v6.d[1], x2
    ldr x2, [x19, #0x108]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    ldr x1, [x19, #0x118]
    fmla v18.8h, v6.8h, v2.h[3]
    ldr d6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    ldr d7, [x19, #0x110]
    mov v6.d[1], x2
    ldr x2, [x19, #0x128]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    ldr x1, [x19, #0x138]
    fmla v16.8h, v6.8h, v2.h[4]
    ldr d6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    ldr d7, [x19, #0x130]
    mov v6.d[1], x2
    ldr x2, [x19, #0x148]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    ldr x1, [x19, #0x158]
    fmla v18.8h, v6.8h, v2.h[4]
    ldr d6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    ldr d7, [x19, #0x150]
    mov v6.d[1], x2
    ldr x2, [x19, #0x168]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    ldr x1, [x19, #0x178]
    fmla v16.8h, v6.8h, v2.h[5]
    ldr d6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    ldr d7, [x19, #0x170]
    mov v6.d[1], x2
    ldr x2, [x19, #0x188]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    ldr x1, [x19, #0x198]
    fmla v18.8h, v6.8h, v2.h[5]
    ldr d6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    ldr d7, [x19, #0x190]
    mov v6.d[1], x2
    ldr x2, [x19, #0x1a8]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    ldr x1, [x19, #0x1b8]
    fmla v16.8h, v6.8h, v2.h[6]
    ldr d6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    ldr d7, [x19, #0x1b0]
    mov v6.d[1], x2
    ldr x2, [x19, #0x1c8]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    ldr x1, [x19, #0x1d8]
    fmla v18.8h, v6.8h, v2.h[6]
    ldr d6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    ldr d7, [x19, #0x1d0]
    mov v6.d[1], x2
    ldr x2, [x19, #0x1e8]
    mov v7.d[1], x1
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    ldr x1, [x19, #0x1f8]
    fmla v16.8h, v6.8h, v2.h[7]
    ldr d6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    ldr d7, [x19, #0x1f0]
    mov v6.d[1], x2
    add x19, x19, #0x200
    ldr x2, [x19, #0x8]
    mov v7.d[1], x1
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    ldr x1, [x19, #0x18]
    fmla v18.8h, v6.8h, v2.h[7]
    ldr d6, [x19, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr d0, [x16, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr d1, [x14, #0]
    fmla v19.8h, v7.8h, v2.h[7]
    ldr d2, [x13, #0]
    ldr d7, [x19, #0x10]
    mov v6.d[1], x2
    mov v0.d[1], x5
    mov v1.d[1], x4
    mov v2.d[1], x3
    mov v7.d[1], x1
    bge label_150
KAI_ASM_LABEL(label_151)  // Height 3: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    add x16, x16, #0x10
    fmla v12.8h, v6.8h, v1.h[0]
    add x14, x14, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    add x13, x13, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    sub x15, x15, #0x8
    fmla v17.8h, v7.8h, v2.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    prfm pldl1keep, [x16, #0x80]
    fmla v14.8h, v6.8h, v1.h[0]
    prfm pldl1keep, [x14, #0x80]
    fmla v18.8h, v6.8h, v2.h[0]
    ldr q6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    prfm pldl1keep, [x13, #0x80]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    ldr q7, [x19, #0x50]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    ldr q6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    ldr q7, [x19, #0x70]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    ldr q6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    ldr q7, [x19, #0x90]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    ldr q6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    ldr q7, [x19, #0xb0]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    ldr q6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    ldr q7, [x19, #0xd0]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    ldr q6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    ldr q7, [x19, #0xf0]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    ldr q6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    ldr q7, [x19, #0x110]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    ldr q6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    ldr q7, [x19, #0x130]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    ldr q6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    ldr q7, [x19, #0x150]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    ldr q6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    ldr q7, [x19, #0x170]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    ldr q6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    ldr q7, [x19, #0x190]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    ldr q6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    ldr q7, [x19, #0x1b0]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    ldr q6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    ldr q7, [x19, #0x1d0]
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    ldr q6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    ldr q7, [x19, #0x1f0]
    fmla v10.8h, v6.8h, v0.h[7]
    add x19, x19, #0x200
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
    fmla v15.8h, v7.8h, v1.h[7]
    fmla v19.8h, v7.8h, v2.h[7]
KAI_ASM_LABEL(label_152)  // Height 3: Multiply loop: Main loop skip
    cbz x15, label_154
KAI_ASM_LABEL(label_153)  // Height 3: Multiply loop: Odd block loop
    ldr h0, [x16], #0x2
    sub x15, x15, #0x1
    ldr h1, [x14], #0x2
    ldr h2, [x13], #0x2
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    fmla v16.8h, v6.8h, v2.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    add x19, x19, #0x40
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    cbnz x15, label_153
KAI_ASM_LABEL(label_154)  // Height 3: Multiply loop: No odd multiplies
    tbz x23, #3, label_155
    ldr x1, [x0, #0x10]
    add x22, x22, #0x1
    cmp x22, x1
    bne label_148
KAI_ASM_LABEL(label_155)  // Height 3: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x21, #0]
    add x7, x21, x1
    add x6, x7, x1
    prfm pstl1keep, [x7, #0]
    prfm pstl1keep, [x6, #0]
    tbz x23, #1, label_156
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v2.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v1.8h }, [x2]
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
KAI_ASM_LABEL(label_156)  // Height 3: No activation
    cmp x20, #0x20
    bge label_173
    tbz x20, #4, label_164
    st1 { v8.8h }, [x21], #0x10
    st1 { v9.8h }, [x21], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v13.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v17.8h }, [x6], #0x10
    tbz x20, #3, label_160
    st1 { v10.8h }, [x21], #0x10
    st1 { v14.8h }, [x7], #0x10
    st1 { v18.8h }, [x6], #0x10
    tbz x20, #2, label_158
    str d11, [x21], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    tbz x20, #1, label_157
    st1 { v11.s }[2], [x21], #0x4
    st1 { v15.s }[2], [x7], #0x4
    st1 { v19.s }[2], [x6], #0x4
    tbz x20, #0, label_172
    st1 { v11.h }[6], [x21]
    st1 { v15.h }[6], [x7]
    st1 { v19.h }[6], [x6]
    b label_172
KAI_ASM_LABEL(label_157)  // Height 3: Partial direct writeback: partial_0_28
    tbz x20, #0, label_172
    st1 { v11.h }[4], [x21]
    st1 { v15.h }[4], [x7]
    st1 { v19.h }[4], [x6]
    b label_172
KAI_ASM_LABEL(label_158)  // Height 3: Partial direct writeback: partial_1_24
    tbz x20, #1, label_159
    str s11, [x21], #0x4
    str s15, [x7], #0x4
    str s19, [x6], #0x4
    tbz x20, #0, label_172
    st1 { v11.h }[2], [x21]
    st1 { v15.h }[2], [x7]
    st1 { v19.h }[2], [x6]
    b label_172
KAI_ASM_LABEL(label_159)  // Height 3: Partial direct writeback: partial_0_24
    tbz x20, #0, label_172
    str h11, [x21, #0]
    str h15, [x7, #0]
    str h19, [x6, #0]
    b label_172
KAI_ASM_LABEL(label_160)  // Height 3: Partial direct writeback: partial_2_16
    tbz x20, #2, label_162
    str d10, [x21], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    tbz x20, #1, label_161
    st1 { v10.s }[2], [x21], #0x4
    st1 { v14.s }[2], [x7], #0x4
    st1 { v18.s }[2], [x6], #0x4
    tbz x20, #0, label_172
    st1 { v10.h }[6], [x21]
    st1 { v14.h }[6], [x7]
    st1 { v18.h }[6], [x6]
    b label_172
KAI_ASM_LABEL(label_161)  // Height 3: Partial direct writeback: partial_0_20
    tbz x20, #0, label_172
    st1 { v10.h }[4], [x21]
    st1 { v14.h }[4], [x7]
    st1 { v18.h }[4], [x6]
    b label_172
KAI_ASM_LABEL(label_162)  // Height 3: Partial direct writeback: partial_1_16
    tbz x20, #1, label_163
    str s10, [x21], #0x4
    str s14, [x7], #0x4
    str s18, [x6], #0x4
    tbz x20, #0, label_172
    st1 { v10.h }[2], [x21]
    st1 { v14.h }[2], [x7]
    st1 { v18.h }[2], [x6]
    b label_172
KAI_ASM_LABEL(label_163)  // Height 3: Partial direct writeback: partial_0_16
    tbz x20, #0, label_172
    str h10, [x21, #0]
    str h14, [x7, #0]
    str h18, [x6, #0]
    b label_172
KAI_ASM_LABEL(label_164)  // Height 3: Partial direct writeback: partial_3_0
    tbz x20, #3, label_168
    st1 { v8.8h }, [x21], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    tbz x20, #2, label_166
    str d9, [x21], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    tbz x20, #1, label_165
    st1 { v9.s }[2], [x21], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    tbz x20, #0, label_172
    st1 { v9.h }[6], [x21]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    b label_172
KAI_ASM_LABEL(label_165)  // Height 3: Partial direct writeback: partial_0_12
    tbz x20, #0, label_172
    st1 { v9.h }[4], [x21]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    b label_172
KAI_ASM_LABEL(label_166)  // Height 3: Partial direct writeback: partial_1_8
    tbz x20, #1, label_167
    str s9, [x21], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    tbz x20, #0, label_172
    st1 { v9.h }[2], [x21]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    b label_172
KAI_ASM_LABEL(label_167)  // Height 3: Partial direct writeback: partial_0_8
    tbz x20, #0, label_172
    str h9, [x21, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    b label_172
KAI_ASM_LABEL(label_168)  // Height 3: Partial direct writeback: partial_2_0
    tbz x20, #2, label_170
    str d8, [x21], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    tbz x20, #1, label_169
    st1 { v8.s }[2], [x21], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    tbz x20, #0, label_172
    st1 { v8.h }[6], [x21]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    b label_172
KAI_ASM_LABEL(label_169)  // Height 3: Partial direct writeback: partial_0_4
    tbz x20, #0, label_172
    st1 { v8.h }[4], [x21]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    b label_172
KAI_ASM_LABEL(label_170)  // Height 3: Partial direct writeback: partial_1_0
    tbz x20, #1, label_171
    str s8, [x21], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    tbz x20, #0, label_172
    st1 { v8.h }[2], [x21]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    b label_172
KAI_ASM_LABEL(label_171)  // Height 3: Partial direct writeback: partial_0_0
    str h8, [x21, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
KAI_ASM_LABEL(label_172)  // Height 3: Partial direct writeback: Done
    b label_174
KAI_ASM_LABEL(label_173)  // Height 3: Full writeback
    str q8, [x21, #0]
    str q9, [x21, #0x10]
    str q10, [x21, #0x20]
    str q11, [x21, #0x30]
    add x21, x21, #0x40
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q14, [x7, #0x20]
    str q15, [x7, #0x30]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q18, [x6, #0x20]
    str q19, [x6, #0x30]
KAI_ASM_LABEL(label_174)  // Height 3: Writeback done
    subs x20, x20, #0x20
    bgt label_118
    b label_349
KAI_ASM_LABEL(label_175)  // Height 4
    ldr x1, [x0, #0x58]
    ldr x21, [x0, #0x50]
    ldr x20, [x0, #0x8]
    ldr x19, [x0, #0x30]
    ldr x17, [x0, #0x40]
    madd x21, x25, x1, x21
KAI_ASM_LABEL(label_176)  // Height 4: Column loop
    cbz x17, label_184
    cmp x20, #0x20
    bge label_182
    cbnz x25, label_181
    mov x2, x20
    mov x1, SP
    cmp x2, #0x8
    blt label_178
KAI_ASM_LABEL(label_177)  // Height 4: Partial bias load: vector loop
    ld1 { v16.8h }, [x17], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_177
KAI_ASM_LABEL(label_178)  // Height 4: Partial bias load: vector loop skip
    cbz x2, label_180
KAI_ASM_LABEL(label_179)  // Height 4: Partial bias load: element loop
    ldr h16, [x17], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_179
KAI_ASM_LABEL(label_180)  // Height 4: Partial bias load: element loop skip
KAI_ASM_LABEL(label_181)  // Height 4: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_183
KAI_ASM_LABEL(label_182)  // Height 4: full width bias
    ldr q8, [x17, #0]
    ldr q9, [x17, #0x10]
    ldr q10, [x17, #0x20]
    ldr q11, [x17, #0x30]
    add x17, x17, #0x40
KAI_ASM_LABEL(label_183)  // Height 4: bias load done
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
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    mov v20.16b, v8.16b
    mov v21.16b, v9.16b
    mov v22.16b, v10.16b
    mov v23.16b, v11.16b
    b label_204
KAI_ASM_LABEL(label_184)  // Height 4: no bias
    tbz x23, #0, label_203
    ldr x1, [x0, #0x58]
    cmp x20, #0x20
    add x7, x21, x1
    add x6, x7, x1
    add x5, x6, x1
    bge label_201
    tbz x20, #4, label_192
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v9.8h }, [x21], #0x10
    ld1 { v13.8h }, [x7], #0x10
    ld1 { v17.8h }, [x6], #0x10
    ld1 { v21.8h }, [x5], #0x10
    tbz x20, #3, label_188
    ld1 { v10.8h }, [x21], #0x10
    ld1 { v14.8h }, [x7], #0x10
    ld1 { v18.8h }, [x6], #0x10
    ld1 { v22.8h }, [x5], #0x10
    tbz x20, #2, label_186
    ldr d11, [x21], #0x8
    ldr d15, [x7], #0x8
    ldr d19, [x6], #0x8
    ldr d23, [x5], #0x8
    tbz x20, #1, label_185
    ld1 { v11.s }[2], [x21], #0x4
    mov x1, #0x3c
    ld1 { v15.s }[2], [x7], #0x4
    ld1 { v19.s }[2], [x6], #0x4
    ld1 { v23.s }[2], [x5], #0x4
    tbz x20, #0, label_200
    ld1 { v11.h }[6], [x21]
    ld1 { v15.h }[6], [x7]
    ld1 { v19.h }[6], [x6]
    ld1 { v23.h }[6], [x5]
    b label_200
KAI_ASM_LABEL(label_185)  // Height 4: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x20, #0, label_200
    ld1 { v11.h }[4], [x21]
    ld1 { v15.h }[4], [x7]
    ld1 { v19.h }[4], [x6]
    ld1 { v23.h }[4], [x5]
    b label_200
KAI_ASM_LABEL(label_186)  // Height 4: Partial accumulate: partial_1_24
    tbz x20, #1, label_187
    ldr s11, [x21], #0x4
    mov x1, #0x34
    ldr s15, [x7], #0x4
    ldr s19, [x6], #0x4
    ldr s23, [x5], #0x4
    tbz x20, #0, label_200
    ld1 { v11.h }[2], [x21]
    ld1 { v15.h }[2], [x7]
    ld1 { v19.h }[2], [x6]
    ld1 { v23.h }[2], [x5]
    b label_200
KAI_ASM_LABEL(label_187)  // Height 4: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x20, #0, label_200
    ldr h11, [x21, #0]
    ldr h15, [x7, #0]
    ldr h19, [x6, #0]
    ldr h23, [x5, #0]
    b label_200
KAI_ASM_LABEL(label_188)  // Height 4: Partial accumulate: partial_2_16
    tbz x20, #2, label_190
    ldr d10, [x21], #0x8
    ldr d14, [x7], #0x8
    ldr d18, [x6], #0x8
    ldr d22, [x5], #0x8
    tbz x20, #1, label_189
    ld1 { v10.s }[2], [x21], #0x4
    mov x1, #0x2c
    ld1 { v14.s }[2], [x7], #0x4
    ld1 { v18.s }[2], [x6], #0x4
    ld1 { v22.s }[2], [x5], #0x4
    tbz x20, #0, label_200
    ld1 { v10.h }[6], [x21]
    ld1 { v14.h }[6], [x7]
    ld1 { v18.h }[6], [x6]
    ld1 { v22.h }[6], [x5]
    b label_200
KAI_ASM_LABEL(label_189)  // Height 4: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x20, #0, label_200
    ld1 { v10.h }[4], [x21]
    ld1 { v14.h }[4], [x7]
    ld1 { v18.h }[4], [x6]
    ld1 { v22.h }[4], [x5]
    b label_200
KAI_ASM_LABEL(label_190)  // Height 4: Partial accumulate: partial_1_16
    tbz x20, #1, label_191
    ldr s10, [x21], #0x4
    mov x1, #0x24
    ldr s14, [x7], #0x4
    ldr s18, [x6], #0x4
    ldr s22, [x5], #0x4
    tbz x20, #0, label_200
    ld1 { v10.h }[2], [x21]
    ld1 { v14.h }[2], [x7]
    ld1 { v18.h }[2], [x6]
    ld1 { v22.h }[2], [x5]
    b label_200
KAI_ASM_LABEL(label_191)  // Height 4: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x20, #0, label_200
    ldr h10, [x21, #0]
    ldr h14, [x7, #0]
    ldr h18, [x6, #0]
    ldr h22, [x5, #0]
    b label_200
KAI_ASM_LABEL(label_192)  // Height 4: Partial accumulate: partial_3_0
    tbz x20, #3, label_196
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    tbz x20, #2, label_194
    ldr d9, [x21], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    tbz x20, #1, label_193
    ld1 { v9.s }[2], [x21], #0x4
    mov x1, #0x1c
    ld1 { v13.s }[2], [x7], #0x4
    ld1 { v17.s }[2], [x6], #0x4
    ld1 { v21.s }[2], [x5], #0x4
    tbz x20, #0, label_200
    ld1 { v9.h }[6], [x21]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    ld1 { v21.h }[6], [x5]
    b label_200
KAI_ASM_LABEL(label_193)  // Height 4: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x20, #0, label_200
    ld1 { v9.h }[4], [x21]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    ld1 { v21.h }[4], [x5]
    b label_200
KAI_ASM_LABEL(label_194)  // Height 4: Partial accumulate: partial_1_8
    tbz x20, #1, label_195
    ldr s9, [x21], #0x4
    mov x1, #0x14
    ldr s13, [x7], #0x4
    ldr s17, [x6], #0x4
    ldr s21, [x5], #0x4
    tbz x20, #0, label_200
    ld1 { v9.h }[2], [x21]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    ld1 { v21.h }[2], [x5]
    b label_200
KAI_ASM_LABEL(label_195)  // Height 4: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x20, #0, label_200
    ldr h9, [x21, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    ldr h21, [x5, #0]
    b label_200
KAI_ASM_LABEL(label_196)  // Height 4: Partial accumulate: partial_2_0
    tbz x20, #2, label_198
    ldr d8, [x21], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    tbz x20, #1, label_197
    ld1 { v8.s }[2], [x21], #0x4
    mov x1, #0xc
    ld1 { v12.s }[2], [x7], #0x4
    ld1 { v16.s }[2], [x6], #0x4
    ld1 { v20.s }[2], [x5], #0x4
    tbz x20, #0, label_200
    ld1 { v8.h }[6], [x21]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    ld1 { v20.h }[6], [x5]
    b label_200
KAI_ASM_LABEL(label_197)  // Height 4: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x20, #0, label_200
    ld1 { v8.h }[4], [x21]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    ld1 { v20.h }[4], [x5]
    b label_200
KAI_ASM_LABEL(label_198)  // Height 4: Partial accumulate: partial_1_0
    tbz x20, #1, label_199
    ldr s8, [x21], #0x4
    mov x1, #0x4
    ldr s12, [x7], #0x4
    ldr s16, [x6], #0x4
    ldr s20, [x5], #0x4
    tbz x20, #0, label_200
    ld1 { v8.h }[2], [x21]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    ld1 { v20.h }[2], [x5]
    b label_200
KAI_ASM_LABEL(label_199)  // Height 4: Partial accumulate: partial_0_0
    ldr h8, [x21, #0]
    mov x1, #0
    ldr h12, [x7, #0]
    ldr h16, [x6, #0]
    ldr h20, [x5, #0]
KAI_ASM_LABEL(label_200)  // Height 4: Partial accumulate: Done
    sub x21, x21, x1
    b label_202
KAI_ASM_LABEL(label_201)  // Height 4: full accumulate
    ldr q8, [x21, #0]
    ldr q9, [x21, #0x10]
    ldr q10, [x21, #0x20]
    ldr q11, [x21, #0x30]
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
KAI_ASM_LABEL(label_202)  // Height 4: Apply scale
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
    b label_204
KAI_ASM_LABEL(label_203)  // Height 4: no accumulate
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
KAI_ASM_LABEL(label_204)  // Height 4: setup done
    ldr x7, [x0, #0x28]
    tbnz x23, #3, label_205
    ldr x16, [x0, #0x20]
    ldr x15, [x0, #0x10]
    madd x16, x25, x7, x16
    add x14, x16, x7
    add x13, x14, x7
    add x12, x13, x7
    b label_207
KAI_ASM_LABEL(label_205)  // Height 4: setup indirect input
    mov x22, #0
KAI_ASM_LABEL(label_206)  // Height 4: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x22, LSL #0x3]
    ldr x15, [x2, x22, LSL #0x3]
    add x1, x1, x25, LSL #3
    ldr x16, [x1, #0]
    ldr x14, [x1, #0x8]
    ldr x13, [x1, #0x10]
    ldr x12, [x1, #0x18]
    cbnz x22, label_207
    add x16, x16, x7, LSL #1
    add x14, x14, x7, LSL #1
    add x13, x13, x7, LSL #1
    add x12, x12, x7, LSL #1
KAI_ASM_LABEL(label_207)  // Height 4: input setup done
    cmp x15, #0x8
    blt label_210
    ldr q0, [x16, #0]
    cmp x15, #0x10
    ldr q1, [x14, #0]
    ldr q2, [x13, #0]
    ldr q3, [x12, #0]
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    blt label_209
KAI_ASM_LABEL(label_208)  // Height 4: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    ldr x1, [x19, #0x28]
    fmla v12.8h, v6.8h, v1.h[0]
    ldr x2, [x19, #0x38]
    fmla v16.8h, v6.8h, v2.h[0]
    add x16, x16, #0x10
    fmla v20.8h, v6.8h, v3.h[0]
    ldr d6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    add x14, x14, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    add x13, x13, #0x10
    fmla v17.8h, v7.8h, v2.h[0]
    mov v6.d[1], x1
    fmla v21.8h, v7.8h, v3.h[0]
    ldr d7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    ldr x1, [x19, #0x48]
    fmla v14.8h, v6.8h, v1.h[0]
    add x12, x12, #0x10
    mov v7.d[1], x2
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    ldr d6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    ldr x2, [x19, #0x58]
    fmla v15.8h, v7.8h, v1.h[0]
    ldr x6, [x16, #0x8]
    fmla v19.8h, v7.8h, v2.h[0]
    mov v6.d[1], x1
    fmla v23.8h, v7.8h, v3.h[0]
    ldr d7, [x19, #0x50]
    fmla v8.8h, v6.8h, v0.h[1]
    ldr x1, [x19, #0x68]
    fmla v12.8h, v6.8h, v1.h[1]
    ldr x5, [x14, #0x8]
    mov v7.d[1], x2
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    ldr d6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    ldr x2, [x19, #0x78]
    fmla v13.8h, v7.8h, v1.h[1]
    ldr x4, [x13, #0x8]
    fmla v17.8h, v7.8h, v2.h[1]
    mov v6.d[1], x1
    fmla v21.8h, v7.8h, v3.h[1]
    ldr d7, [x19, #0x70]
    fmla v10.8h, v6.8h, v0.h[1]
    ldr x1, [x19, #0x88]
    fmla v14.8h, v6.8h, v1.h[1]
    ldr x3, [x12, #0x8]
    mov v7.d[1], x2
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    ldr d6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    ldr x2, [x19, #0x98]
    fmla v15.8h, v7.8h, v1.h[1]
    sub x15, x15, #0x8
    fmla v19.8h, v7.8h, v2.h[1]
    mov v6.d[1], x1
    fmla v23.8h, v7.8h, v3.h[1]
    ldr d7, [x19, #0x90]
    fmla v8.8h, v6.8h, v0.h[2]
    ldr x1, [x19, #0xa8]
    fmla v12.8h, v6.8h, v1.h[2]
    cmp x15, #0x10
    mov v7.d[1], x2
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    ldr d6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    ldr x2, [x19, #0xb8]
    fmla v13.8h, v7.8h, v1.h[2]
    prfm pldl1keep, [x16, #0x80]
    fmla v17.8h, v7.8h, v2.h[2]
    mov v6.d[1], x1
    fmla v21.8h, v7.8h, v3.h[2]
    ldr d7, [x19, #0xb0]
    fmla v10.8h, v6.8h, v0.h[2]
    ldr x1, [x19, #0xc8]
    fmla v14.8h, v6.8h, v1.h[2]
    prfm pldl1keep, [x14, #0x80]
    mov v7.d[1], x2
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    ldr d6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    ldr x2, [x19, #0xd8]
    fmla v15.8h, v7.8h, v1.h[2]
    prfm pldl1keep, [x13, #0x80]
    fmla v19.8h, v7.8h, v2.h[2]
    mov v6.d[1], x1
    fmla v23.8h, v7.8h, v3.h[2]
    ldr d7, [x19, #0xd0]
    fmla v8.8h, v6.8h, v0.h[3]
    ldr x1, [x19, #0xe8]
    fmla v12.8h, v6.8h, v1.h[3]
    prfm pldl1keep, [x12, #0x80]
    mov v7.d[1], x2
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    ldr d6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    ldr x2, [x19, #0xf8]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    mov v6.d[1], x1
    fmla v21.8h, v7.8h, v3.h[3]
    ldr d7, [x19, #0xf0]
    fmla v10.8h, v6.8h, v0.h[3]
    ldr x1, [x19, #0x108]
    fmla v14.8h, v6.8h, v1.h[3]
    mov v7.d[1], x2
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    ldr d6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    ldr x2, [x19, #0x118]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    mov v6.d[1], x1
    fmla v23.8h, v7.8h, v3.h[3]
    ldr d7, [x19, #0x110]
    fmla v8.8h, v6.8h, v0.h[4]
    ldr x1, [x19, #0x128]
    fmla v12.8h, v6.8h, v1.h[4]
    mov v7.d[1], x2
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    ldr d6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    ldr x2, [x19, #0x138]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    mov v6.d[1], x1
    fmla v21.8h, v7.8h, v3.h[4]
    ldr d7, [x19, #0x130]
    fmla v10.8h, v6.8h, v0.h[4]
    ldr x1, [x19, #0x148]
    fmla v14.8h, v6.8h, v1.h[4]
    mov v7.d[1], x2
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    ldr d6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    ldr x2, [x19, #0x158]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    mov v6.d[1], x1
    fmla v23.8h, v7.8h, v3.h[4]
    ldr d7, [x19, #0x150]
    fmla v8.8h, v6.8h, v0.h[5]
    ldr x1, [x19, #0x168]
    fmla v12.8h, v6.8h, v1.h[5]
    mov v7.d[1], x2
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    ldr d6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    ldr x2, [x19, #0x178]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    mov v6.d[1], x1
    fmla v21.8h, v7.8h, v3.h[5]
    ldr d7, [x19, #0x170]
    fmla v10.8h, v6.8h, v0.h[5]
    ldr x1, [x19, #0x188]
    fmla v14.8h, v6.8h, v1.h[5]
    mov v7.d[1], x2
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    ldr d6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    ldr x2, [x19, #0x198]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    mov v6.d[1], x1
    fmla v23.8h, v7.8h, v3.h[5]
    ldr d7, [x19, #0x190]
    fmla v8.8h, v6.8h, v0.h[6]
    ldr x1, [x19, #0x1a8]
    fmla v12.8h, v6.8h, v1.h[6]
    mov v7.d[1], x2
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    ldr d6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    ldr x2, [x19, #0x1b8]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    mov v6.d[1], x1
    fmla v21.8h, v7.8h, v3.h[6]
    ldr d7, [x19, #0x1b0]
    fmla v10.8h, v6.8h, v0.h[6]
    ldr x1, [x19, #0x1c8]
    fmla v14.8h, v6.8h, v1.h[6]
    mov v7.d[1], x2
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    ldr d6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    ldr x2, [x19, #0x1d8]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    mov v6.d[1], x1
    fmla v23.8h, v7.8h, v3.h[6]
    ldr d7, [x19, #0x1d0]
    fmla v8.8h, v6.8h, v0.h[7]
    ldr x1, [x19, #0x1e8]
    fmla v12.8h, v6.8h, v1.h[7]
    mov v7.d[1], x2
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    ldr d6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    ldr x2, [x19, #0x1f8]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    mov v6.d[1], x1
    fmla v21.8h, v7.8h, v3.h[7]
    ldr d7, [x19, #0x1f0]
    add x19, x19, #0x200
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    ldr x1, [x19, #0x8]
    mov v7.d[1], x2
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    ldr d6, [x19, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr d0, [x16, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr d1, [x14, #0]
    fmla v19.8h, v7.8h, v2.h[7]
    ldr d2, [x13, #0]
    fmla v23.8h, v7.8h, v3.h[7]
    ldr d3, [x12, #0]
    ldr d7, [x19, #0x10]
    mov v6.d[1], x1
    ldr x1, [x19, #0x18]
    mov v0.d[1], x6
    mov v1.d[1], x5
    mov v2.d[1], x4
    mov v3.d[1], x3
    mov v7.d[1], x1
    bge label_208
KAI_ASM_LABEL(label_209)  // Height 4: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    add x16, x16, #0x10
    fmla v12.8h, v6.8h, v1.h[0]
    add x14, x14, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    add x13, x13, #0x10
    fmla v20.8h, v6.8h, v3.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    add x12, x12, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    sub x15, x15, #0x8
    fmla v17.8h, v7.8h, v2.h[0]
    prfm pldl1keep, [x16, #0x80]
    fmla v21.8h, v7.8h, v3.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    prfm pldl1keep, [x14, #0x80]
    fmla v14.8h, v6.8h, v1.h[0]
    prfm pldl1keep, [x13, #0x80]
    fmla v18.8h, v6.8h, v2.h[0]
    prfm pldl1keep, [x12, #0x80]
    fmla v22.8h, v6.8h, v3.h[0]
    ldr q6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    ldr q7, [x19, #0x50]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    ldr q6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    fmla v21.8h, v7.8h, v3.h[1]
    ldr q7, [x19, #0x70]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    ldr q6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    fmla v23.8h, v7.8h, v3.h[1]
    ldr q7, [x19, #0x90]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    ldr q6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    fmla v21.8h, v7.8h, v3.h[2]
    ldr q7, [x19, #0xb0]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    ldr q6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    fmla v23.8h, v7.8h, v3.h[2]
    ldr q7, [x19, #0xd0]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    ldr q6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    fmla v21.8h, v7.8h, v3.h[3]
    ldr q7, [x19, #0xf0]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    ldr q6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    fmla v23.8h, v7.8h, v3.h[3]
    ldr q7, [x19, #0x110]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    ldr q6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    fmla v21.8h, v7.8h, v3.h[4]
    ldr q7, [x19, #0x130]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    ldr q6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    fmla v23.8h, v7.8h, v3.h[4]
    ldr q7, [x19, #0x150]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    ldr q6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    fmla v21.8h, v7.8h, v3.h[5]
    ldr q7, [x19, #0x170]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    ldr q6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    fmla v23.8h, v7.8h, v3.h[5]
    ldr q7, [x19, #0x190]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    ldr q6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    fmla v21.8h, v7.8h, v3.h[6]
    ldr q7, [x19, #0x1b0]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    ldr q6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    fmla v23.8h, v7.8h, v3.h[6]
    ldr q7, [x19, #0x1d0]
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    ldr q6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    fmla v21.8h, v7.8h, v3.h[7]
    ldr q7, [x19, #0x1f0]
    fmla v10.8h, v6.8h, v0.h[7]
    add x19, x19, #0x200
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
    fmla v15.8h, v7.8h, v1.h[7]
    fmla v19.8h, v7.8h, v2.h[7]
    fmla v23.8h, v7.8h, v3.h[7]
KAI_ASM_LABEL(label_210)  // Height 4: Multiply loop: Main loop skip
    cbz x15, label_212
KAI_ASM_LABEL(label_211)  // Height 4: Multiply loop: Odd block loop
    ldr h0, [x16], #0x2
    sub x15, x15, #0x1
    ldr h1, [x14], #0x2
    ldr h2, [x13], #0x2
    ldr h3, [x12], #0x2
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    add x19, x19, #0x40
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    cbnz x15, label_211
KAI_ASM_LABEL(label_212)  // Height 4: Multiply loop: No odd multiplies
    tbz x23, #3, label_213
    ldr x1, [x0, #0x10]
    add x22, x22, #0x1
    cmp x22, x1
    bne label_206
KAI_ASM_LABEL(label_213)  // Height 4: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x21, #0]
    add x7, x21, x1
    add x6, x7, x1
    prfm pstl1keep, [x7, #0]
    add x5, x6, x1
    prfm pstl1keep, [x6, #0]
    prfm pstl1keep, [x5, #0]
    tbz x23, #1, label_214
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v2.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v1.8h }, [x2]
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
KAI_ASM_LABEL(label_214)  // Height 4: No activation
    cmp x20, #0x20
    bge label_231
    tbz x20, #4, label_222
    st1 { v8.8h }, [x21], #0x10
    st1 { v9.8h }, [x21], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v13.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v17.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    st1 { v21.8h }, [x5], #0x10
    tbz x20, #3, label_218
    st1 { v10.8h }, [x21], #0x10
    st1 { v14.8h }, [x7], #0x10
    st1 { v18.8h }, [x6], #0x10
    st1 { v22.8h }, [x5], #0x10
    tbz x20, #2, label_216
    str d11, [x21], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    str d23, [x5], #0x8
    tbz x20, #1, label_215
    st1 { v11.s }[2], [x21], #0x4
    st1 { v15.s }[2], [x7], #0x4
    st1 { v19.s }[2], [x6], #0x4
    st1 { v23.s }[2], [x5], #0x4
    tbz x20, #0, label_230
    st1 { v11.h }[6], [x21]
    st1 { v15.h }[6], [x7]
    st1 { v19.h }[6], [x6]
    st1 { v23.h }[6], [x5]
    b label_230
KAI_ASM_LABEL(label_215)  // Height 4: Partial direct writeback: partial_0_28
    tbz x20, #0, label_230
    st1 { v11.h }[4], [x21]
    st1 { v15.h }[4], [x7]
    st1 { v19.h }[4], [x6]
    st1 { v23.h }[4], [x5]
    b label_230
KAI_ASM_LABEL(label_216)  // Height 4: Partial direct writeback: partial_1_24
    tbz x20, #1, label_217
    str s11, [x21], #0x4
    str s15, [x7], #0x4
    str s19, [x6], #0x4
    str s23, [x5], #0x4
    tbz x20, #0, label_230
    st1 { v11.h }[2], [x21]
    st1 { v15.h }[2], [x7]
    st1 { v19.h }[2], [x6]
    st1 { v23.h }[2], [x5]
    b label_230
KAI_ASM_LABEL(label_217)  // Height 4: Partial direct writeback: partial_0_24
    tbz x20, #0, label_230
    str h11, [x21, #0]
    str h15, [x7, #0]
    str h19, [x6, #0]
    str h23, [x5, #0]
    b label_230
KAI_ASM_LABEL(label_218)  // Height 4: Partial direct writeback: partial_2_16
    tbz x20, #2, label_220
    str d10, [x21], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    str d22, [x5], #0x8
    tbz x20, #1, label_219
    st1 { v10.s }[2], [x21], #0x4
    st1 { v14.s }[2], [x7], #0x4
    st1 { v18.s }[2], [x6], #0x4
    st1 { v22.s }[2], [x5], #0x4
    tbz x20, #0, label_230
    st1 { v10.h }[6], [x21]
    st1 { v14.h }[6], [x7]
    st1 { v18.h }[6], [x6]
    st1 { v22.h }[6], [x5]
    b label_230
KAI_ASM_LABEL(label_219)  // Height 4: Partial direct writeback: partial_0_20
    tbz x20, #0, label_230
    st1 { v10.h }[4], [x21]
    st1 { v14.h }[4], [x7]
    st1 { v18.h }[4], [x6]
    st1 { v22.h }[4], [x5]
    b label_230
KAI_ASM_LABEL(label_220)  // Height 4: Partial direct writeback: partial_1_16
    tbz x20, #1, label_221
    str s10, [x21], #0x4
    str s14, [x7], #0x4
    str s18, [x6], #0x4
    str s22, [x5], #0x4
    tbz x20, #0, label_230
    st1 { v10.h }[2], [x21]
    st1 { v14.h }[2], [x7]
    st1 { v18.h }[2], [x6]
    st1 { v22.h }[2], [x5]
    b label_230
KAI_ASM_LABEL(label_221)  // Height 4: Partial direct writeback: partial_0_16
    tbz x20, #0, label_230
    str h10, [x21, #0]
    str h14, [x7, #0]
    str h18, [x6, #0]
    str h22, [x5, #0]
    b label_230
KAI_ASM_LABEL(label_222)  // Height 4: Partial direct writeback: partial_3_0
    tbz x20, #3, label_226
    st1 { v8.8h }, [x21], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    tbz x20, #2, label_224
    str d9, [x21], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    tbz x20, #1, label_223
    st1 { v9.s }[2], [x21], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    st1 { v21.s }[2], [x5], #0x4
    tbz x20, #0, label_230
    st1 { v9.h }[6], [x21]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    st1 { v21.h }[6], [x5]
    b label_230
KAI_ASM_LABEL(label_223)  // Height 4: Partial direct writeback: partial_0_12
    tbz x20, #0, label_230
    st1 { v9.h }[4], [x21]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    st1 { v21.h }[4], [x5]
    b label_230
KAI_ASM_LABEL(label_224)  // Height 4: Partial direct writeback: partial_1_8
    tbz x20, #1, label_225
    str s9, [x21], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    str s21, [x5], #0x4
    tbz x20, #0, label_230
    st1 { v9.h }[2], [x21]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    st1 { v21.h }[2], [x5]
    b label_230
KAI_ASM_LABEL(label_225)  // Height 4: Partial direct writeback: partial_0_8
    tbz x20, #0, label_230
    str h9, [x21, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    str h21, [x5, #0]
    b label_230
KAI_ASM_LABEL(label_226)  // Height 4: Partial direct writeback: partial_2_0
    tbz x20, #2, label_228
    str d8, [x21], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    tbz x20, #1, label_227
    st1 { v8.s }[2], [x21], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    st1 { v20.s }[2], [x5], #0x4
    tbz x20, #0, label_230
    st1 { v8.h }[6], [x21]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    st1 { v20.h }[6], [x5]
    b label_230
KAI_ASM_LABEL(label_227)  // Height 4: Partial direct writeback: partial_0_4
    tbz x20, #0, label_230
    st1 { v8.h }[4], [x21]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    st1 { v20.h }[4], [x5]
    b label_230
KAI_ASM_LABEL(label_228)  // Height 4: Partial direct writeback: partial_1_0
    tbz x20, #1, label_229
    str s8, [x21], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    str s20, [x5], #0x4
    tbz x20, #0, label_230
    st1 { v8.h }[2], [x21]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    st1 { v20.h }[2], [x5]
    b label_230
KAI_ASM_LABEL(label_229)  // Height 4: Partial direct writeback: partial_0_0
    str h8, [x21, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
    str h20, [x5, #0]
KAI_ASM_LABEL(label_230)  // Height 4: Partial direct writeback: Done
    b label_232
KAI_ASM_LABEL(label_231)  // Height 4: Full writeback
    str q8, [x21, #0]
    str q9, [x21, #0x10]
    str q10, [x21, #0x20]
    str q11, [x21, #0x30]
    add x21, x21, #0x40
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
KAI_ASM_LABEL(label_232)  // Height 4: Writeback done
    subs x20, x20, #0x20
    bgt label_176
    b label_349
KAI_ASM_LABEL(label_233)  // Height 5
    ldr x1, [x0, #0x58]
    ldr x21, [x0, #0x50]
    ldr x20, [x0, #0x8]
    ldr x19, [x0, #0x30]
    ldr x17, [x0, #0x40]
    madd x21, x25, x1, x21
KAI_ASM_LABEL(label_234)  // Height 5: Column loop
    cbz x17, label_242
    cmp x20, #0x20
    bge label_240
    cbnz x25, label_239
    mov x2, x20
    mov x1, SP
    cmp x2, #0x8
    blt label_236
KAI_ASM_LABEL(label_235)  // Height 5: Partial bias load: vector loop
    ld1 { v16.8h }, [x17], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_235
KAI_ASM_LABEL(label_236)  // Height 5: Partial bias load: vector loop skip
    cbz x2, label_238
KAI_ASM_LABEL(label_237)  // Height 5: Partial bias load: element loop
    ldr h16, [x17], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_237
KAI_ASM_LABEL(label_238)  // Height 5: Partial bias load: element loop skip
KAI_ASM_LABEL(label_239)  // Height 5: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_241
KAI_ASM_LABEL(label_240)  // Height 5: full width bias
    ldr q8, [x17, #0]
    ldr q9, [x17, #0x10]
    ldr q10, [x17, #0x20]
    ldr q11, [x17, #0x30]
    add x17, x17, #0x40
KAI_ASM_LABEL(label_241)  // Height 5: bias load done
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
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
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
    b label_262
KAI_ASM_LABEL(label_242)  // Height 5: no bias
    tbz x23, #0, label_261
    ldr x1, [x0, #0x58]
    cmp x20, #0x20
    add x7, x21, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    bge label_259
    tbz x20, #4, label_250
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v24.8h }, [x4], #0x10
    ld1 { v9.8h }, [x21], #0x10
    ld1 { v13.8h }, [x7], #0x10
    ld1 { v17.8h }, [x6], #0x10
    ld1 { v21.8h }, [x5], #0x10
    ld1 { v25.8h }, [x4], #0x10
    tbz x20, #3, label_246
    ld1 { v10.8h }, [x21], #0x10
    ld1 { v14.8h }, [x7], #0x10
    ld1 { v18.8h }, [x6], #0x10
    ld1 { v22.8h }, [x5], #0x10
    ld1 { v26.8h }, [x4], #0x10
    tbz x20, #2, label_244
    ldr d11, [x21], #0x8
    ldr d15, [x7], #0x8
    ldr d19, [x6], #0x8
    ldr d23, [x5], #0x8
    ldr d27, [x4], #0x8
    tbz x20, #1, label_243
    ld1 { v11.s }[2], [x21], #0x4
    mov x1, #0x3c
    ld1 { v15.s }[2], [x7], #0x4
    ld1 { v19.s }[2], [x6], #0x4
    ld1 { v23.s }[2], [x5], #0x4
    ld1 { v27.s }[2], [x4], #0x4
    tbz x20, #0, label_258
    ld1 { v11.h }[6], [x21]
    ld1 { v15.h }[6], [x7]
    ld1 { v19.h }[6], [x6]
    ld1 { v23.h }[6], [x5]
    ld1 { v27.h }[6], [x4]
    b label_258
KAI_ASM_LABEL(label_243)  // Height 5: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x20, #0, label_258
    ld1 { v11.h }[4], [x21]
    ld1 { v15.h }[4], [x7]
    ld1 { v19.h }[4], [x6]
    ld1 { v23.h }[4], [x5]
    ld1 { v27.h }[4], [x4]
    b label_258
KAI_ASM_LABEL(label_244)  // Height 5: Partial accumulate: partial_1_24
    tbz x20, #1, label_245
    ldr s11, [x21], #0x4
    mov x1, #0x34
    ldr s15, [x7], #0x4
    ldr s19, [x6], #0x4
    ldr s23, [x5], #0x4
    ldr s27, [x4], #0x4
    tbz x20, #0, label_258
    ld1 { v11.h }[2], [x21]
    ld1 { v15.h }[2], [x7]
    ld1 { v19.h }[2], [x6]
    ld1 { v23.h }[2], [x5]
    ld1 { v27.h }[2], [x4]
    b label_258
KAI_ASM_LABEL(label_245)  // Height 5: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x20, #0, label_258
    ldr h11, [x21, #0]
    ldr h15, [x7, #0]
    ldr h19, [x6, #0]
    ldr h23, [x5, #0]
    ldr h27, [x4, #0]
    b label_258
KAI_ASM_LABEL(label_246)  // Height 5: Partial accumulate: partial_2_16
    tbz x20, #2, label_248
    ldr d10, [x21], #0x8
    ldr d14, [x7], #0x8
    ldr d18, [x6], #0x8
    ldr d22, [x5], #0x8
    ldr d26, [x4], #0x8
    tbz x20, #1, label_247
    ld1 { v10.s }[2], [x21], #0x4
    mov x1, #0x2c
    ld1 { v14.s }[2], [x7], #0x4
    ld1 { v18.s }[2], [x6], #0x4
    ld1 { v22.s }[2], [x5], #0x4
    ld1 { v26.s }[2], [x4], #0x4
    tbz x20, #0, label_258
    ld1 { v10.h }[6], [x21]
    ld1 { v14.h }[6], [x7]
    ld1 { v18.h }[6], [x6]
    ld1 { v22.h }[6], [x5]
    ld1 { v26.h }[6], [x4]
    b label_258
KAI_ASM_LABEL(label_247)  // Height 5: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x20, #0, label_258
    ld1 { v10.h }[4], [x21]
    ld1 { v14.h }[4], [x7]
    ld1 { v18.h }[4], [x6]
    ld1 { v22.h }[4], [x5]
    ld1 { v26.h }[4], [x4]
    b label_258
KAI_ASM_LABEL(label_248)  // Height 5: Partial accumulate: partial_1_16
    tbz x20, #1, label_249
    ldr s10, [x21], #0x4
    mov x1, #0x24
    ldr s14, [x7], #0x4
    ldr s18, [x6], #0x4
    ldr s22, [x5], #0x4
    ldr s26, [x4], #0x4
    tbz x20, #0, label_258
    ld1 { v10.h }[2], [x21]
    ld1 { v14.h }[2], [x7]
    ld1 { v18.h }[2], [x6]
    ld1 { v22.h }[2], [x5]
    ld1 { v26.h }[2], [x4]
    b label_258
KAI_ASM_LABEL(label_249)  // Height 5: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x20, #0, label_258
    ldr h10, [x21, #0]
    ldr h14, [x7, #0]
    ldr h18, [x6, #0]
    ldr h22, [x5, #0]
    ldr h26, [x4, #0]
    b label_258
KAI_ASM_LABEL(label_250)  // Height 5: Partial accumulate: partial_3_0
    tbz x20, #3, label_254
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v24.8h }, [x4], #0x10
    tbz x20, #2, label_252
    ldr d9, [x21], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d25, [x4], #0x8
    tbz x20, #1, label_251
    ld1 { v9.s }[2], [x21], #0x4
    mov x1, #0x1c
    ld1 { v13.s }[2], [x7], #0x4
    ld1 { v17.s }[2], [x6], #0x4
    ld1 { v21.s }[2], [x5], #0x4
    ld1 { v25.s }[2], [x4], #0x4
    tbz x20, #0, label_258
    ld1 { v9.h }[6], [x21]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    ld1 { v21.h }[6], [x5]
    ld1 { v25.h }[6], [x4]
    b label_258
KAI_ASM_LABEL(label_251)  // Height 5: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x20, #0, label_258
    ld1 { v9.h }[4], [x21]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    ld1 { v21.h }[4], [x5]
    ld1 { v25.h }[4], [x4]
    b label_258
KAI_ASM_LABEL(label_252)  // Height 5: Partial accumulate: partial_1_8
    tbz x20, #1, label_253
    ldr s9, [x21], #0x4
    mov x1, #0x14
    ldr s13, [x7], #0x4
    ldr s17, [x6], #0x4
    ldr s21, [x5], #0x4
    ldr s25, [x4], #0x4
    tbz x20, #0, label_258
    ld1 { v9.h }[2], [x21]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    ld1 { v21.h }[2], [x5]
    ld1 { v25.h }[2], [x4]
    b label_258
KAI_ASM_LABEL(label_253)  // Height 5: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x20, #0, label_258
    ldr h9, [x21, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    ldr h21, [x5, #0]
    ldr h25, [x4, #0]
    b label_258
KAI_ASM_LABEL(label_254)  // Height 5: Partial accumulate: partial_2_0
    tbz x20, #2, label_256
    ldr d8, [x21], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d24, [x4], #0x8
    tbz x20, #1, label_255
    ld1 { v8.s }[2], [x21], #0x4
    mov x1, #0xc
    ld1 { v12.s }[2], [x7], #0x4
    ld1 { v16.s }[2], [x6], #0x4
    ld1 { v20.s }[2], [x5], #0x4
    ld1 { v24.s }[2], [x4], #0x4
    tbz x20, #0, label_258
    ld1 { v8.h }[6], [x21]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    ld1 { v20.h }[6], [x5]
    ld1 { v24.h }[6], [x4]
    b label_258
KAI_ASM_LABEL(label_255)  // Height 5: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x20, #0, label_258
    ld1 { v8.h }[4], [x21]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    ld1 { v20.h }[4], [x5]
    ld1 { v24.h }[4], [x4]
    b label_258
KAI_ASM_LABEL(label_256)  // Height 5: Partial accumulate: partial_1_0
    tbz x20, #1, label_257
    ldr s8, [x21], #0x4
    mov x1, #0x4
    ldr s12, [x7], #0x4
    ldr s16, [x6], #0x4
    ldr s20, [x5], #0x4
    ldr s24, [x4], #0x4
    tbz x20, #0, label_258
    ld1 { v8.h }[2], [x21]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    ld1 { v20.h }[2], [x5]
    ld1 { v24.h }[2], [x4]
    b label_258
KAI_ASM_LABEL(label_257)  // Height 5: Partial accumulate: partial_0_0
    ldr h8, [x21, #0]
    mov x1, #0
    ldr h12, [x7, #0]
    ldr h16, [x6, #0]
    ldr h20, [x5, #0]
    ldr h24, [x4, #0]
KAI_ASM_LABEL(label_258)  // Height 5: Partial accumulate: Done
    sub x21, x21, x1
    b label_260
KAI_ASM_LABEL(label_259)  // Height 5: full accumulate
    ldr q8, [x21, #0]
    ldr q9, [x21, #0x10]
    ldr q10, [x21, #0x20]
    ldr q11, [x21, #0x30]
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
KAI_ASM_LABEL(label_260)  // Height 5: Apply scale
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
    b label_262
KAI_ASM_LABEL(label_261)  // Height 5: no accumulate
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
KAI_ASM_LABEL(label_262)  // Height 5: setup done
    ldr x8, [x0, #0x28]
    tbnz x23, #3, label_263
    ldr x16, [x0, #0x20]
    ldr x15, [x0, #0x10]
    madd x16, x25, x8, x16
    add x14, x16, x8
    add x13, x14, x8
    add x12, x13, x8
    add x11, x12, x8
    b label_265
KAI_ASM_LABEL(label_263)  // Height 5: setup indirect input
    mov x22, #0
KAI_ASM_LABEL(label_264)  // Height 5: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x22, LSL #0x3]
    ldr x15, [x2, x22, LSL #0x3]
    add x1, x1, x25, LSL #3
    ldr x16, [x1, #0]
    ldr x14, [x1, #0x8]
    ldr x13, [x1, #0x10]
    ldr x12, [x1, #0x18]
    ldr x11, [x1, #0x20]
    cbnz x22, label_265
    add x16, x16, x8, LSL #1
    add x14, x14, x8, LSL #1
    add x13, x13, x8, LSL #1
    add x12, x12, x8, LSL #1
    add x11, x11, x8, LSL #1
KAI_ASM_LABEL(label_265)  // Height 5: input setup done
    cmp x15, #0x8
    blt label_268
    ldr q0, [x16, #0]
    cmp x15, #0x10
    ldr q1, [x14, #0]
    ldr q2, [x13, #0]
    ldr q3, [x12, #0]
    ldr q4, [x11, #0]
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    blt label_267
KAI_ASM_LABEL(label_266)  // Height 5: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    ldr x2, [x19, #0x28]
    fmla v12.8h, v6.8h, v1.h[0]
    ldr x1, [x19, #0x38]
    fmla v16.8h, v6.8h, v2.h[0]
    add x16, x16, #0x10
    fmla v20.8h, v6.8h, v3.h[0]
    add x14, x14, #0x10
    fmla v24.8h, v6.8h, v4.h[0]
    ldr d6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    add x13, x13, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    add x12, x12, #0x10
    fmla v17.8h, v7.8h, v2.h[0]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[0]
    ldr x2, [x19, #0x48]
    fmla v25.8h, v7.8h, v4.h[0]
    ldr d7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    add x11, x11, #0x10
    fmla v14.8h, v6.8h, v1.h[0]
    ldr x7, [x16, #0x8]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    ldr x1, [x19, #0x58]
    fmla v26.8h, v6.8h, v4.h[0]
    ldr d6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    ldr x6, [x14, #0x8]
    fmla v15.8h, v7.8h, v1.h[0]
    ldr x5, [x13, #0x8]
    fmla v19.8h, v7.8h, v2.h[0]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[0]
    ldr x2, [x19, #0x68]
    fmla v27.8h, v7.8h, v4.h[0]
    ldr d7, [x19, #0x50]
    fmla v8.8h, v6.8h, v0.h[1]
    ldr x4, [x12, #0x8]
    fmla v12.8h, v6.8h, v1.h[1]
    ldr x3, [x11, #0x8]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    ldr x1, [x19, #0x78]
    fmla v24.8h, v6.8h, v4.h[1]
    ldr d6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    sub x15, x15, #0x8
    fmla v13.8h, v7.8h, v1.h[1]
    cmp x15, #0x10
    fmla v17.8h, v7.8h, v2.h[1]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[1]
    ldr x2, [x19, #0x88]
    fmla v25.8h, v7.8h, v4.h[1]
    ldr d7, [x19, #0x70]
    fmla v10.8h, v6.8h, v0.h[1]
    prfm pldl1keep, [x16, #0x80]
    fmla v14.8h, v6.8h, v1.h[1]
    prfm pldl1keep, [x14, #0x80]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    ldr x1, [x19, #0x98]
    fmla v26.8h, v6.8h, v4.h[1]
    ldr d6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    prfm pldl1keep, [x13, #0x80]
    fmla v15.8h, v7.8h, v1.h[1]
    prfm pldl1keep, [x12, #0x80]
    fmla v19.8h, v7.8h, v2.h[1]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[1]
    ldr x2, [x19, #0xa8]
    fmla v27.8h, v7.8h, v4.h[1]
    ldr d7, [x19, #0x90]
    fmla v8.8h, v6.8h, v0.h[2]
    prfm pldl1keep, [x11, #0x80]
    fmla v12.8h, v6.8h, v1.h[2]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    ldr x1, [x19, #0xb8]
    fmla v24.8h, v6.8h, v4.h[2]
    ldr d6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[2]
    ldr x2, [x19, #0xc8]
    fmla v25.8h, v7.8h, v4.h[2]
    ldr d7, [x19, #0xb0]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    ldr x1, [x19, #0xd8]
    fmla v26.8h, v6.8h, v4.h[2]
    ldr d6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[2]
    ldr x2, [x19, #0xe8]
    fmla v27.8h, v7.8h, v4.h[2]
    ldr d7, [x19, #0xd0]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    ldr x1, [x19, #0xf8]
    fmla v24.8h, v6.8h, v4.h[3]
    ldr d6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[3]
    ldr x2, [x19, #0x108]
    fmla v25.8h, v7.8h, v4.h[3]
    ldr d7, [x19, #0xf0]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    ldr x1, [x19, #0x118]
    fmla v26.8h, v6.8h, v4.h[3]
    ldr d6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[3]
    ldr x2, [x19, #0x128]
    fmla v27.8h, v7.8h, v4.h[3]
    ldr d7, [x19, #0x110]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    ldr x1, [x19, #0x138]
    fmla v24.8h, v6.8h, v4.h[4]
    ldr d6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[4]
    ldr x2, [x19, #0x148]
    fmla v25.8h, v7.8h, v4.h[4]
    ldr d7, [x19, #0x130]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    ldr x1, [x19, #0x158]
    fmla v26.8h, v6.8h, v4.h[4]
    ldr d6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[4]
    ldr x2, [x19, #0x168]
    fmla v27.8h, v7.8h, v4.h[4]
    ldr d7, [x19, #0x150]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    ldr x1, [x19, #0x178]
    fmla v24.8h, v6.8h, v4.h[5]
    ldr d6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[5]
    ldr x2, [x19, #0x188]
    fmla v25.8h, v7.8h, v4.h[5]
    ldr d7, [x19, #0x170]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    ldr x1, [x19, #0x198]
    fmla v26.8h, v6.8h, v4.h[5]
    ldr d6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[5]
    ldr x2, [x19, #0x1a8]
    fmla v27.8h, v7.8h, v4.h[5]
    ldr d7, [x19, #0x190]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    ldr x1, [x19, #0x1b8]
    fmla v24.8h, v6.8h, v4.h[6]
    ldr d6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[6]
    ldr x2, [x19, #0x1c8]
    fmla v25.8h, v7.8h, v4.h[6]
    ldr d7, [x19, #0x1b0]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    ldr x1, [x19, #0x1d8]
    fmla v26.8h, v6.8h, v4.h[6]
    ldr d6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[6]
    ldr x2, [x19, #0x1e8]
    fmla v27.8h, v7.8h, v4.h[6]
    ldr d7, [x19, #0x1d0]
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    ldr x1, [x19, #0x1f8]
    fmla v24.8h, v6.8h, v4.h[7]
    ldr d6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[7]
    fmla v25.8h, v7.8h, v4.h[7]
    ldr d7, [x19, #0x1f0]
    add x19, x19, #0x200
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    ldr x2, [x19, #0x8]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    ldr x1, [x19, #0x18]
    fmla v26.8h, v6.8h, v4.h[7]
    ldr d6, [x19, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr d0, [x16, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr d1, [x14, #0]
    fmla v19.8h, v7.8h, v2.h[7]
    ldr d2, [x13, #0]
    fmla v23.8h, v7.8h, v3.h[7]
    ldr d3, [x12, #0]
    fmla v27.8h, v7.8h, v4.h[7]
    ldr d4, [x11, #0]
    ldr d7, [x19, #0x10]
    mov v6.d[1], x2
    mov v0.d[1], x7
    mov v1.d[1], x6
    mov v2.d[1], x5
    mov v3.d[1], x4
    mov v4.d[1], x3
    mov v7.d[1], x1
    bge label_266
KAI_ASM_LABEL(label_267)  // Height 5: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    add x16, x16, #0x10
    fmla v12.8h, v6.8h, v1.h[0]
    add x14, x14, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    add x13, x13, #0x10
    fmla v20.8h, v6.8h, v3.h[0]
    add x12, x12, #0x10
    fmla v24.8h, v6.8h, v4.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    add x11, x11, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    sub x15, x15, #0x8
    fmla v17.8h, v7.8h, v2.h[0]
    prfm pldl1keep, [x16, #0x80]
    fmla v21.8h, v7.8h, v3.h[0]
    prfm pldl1keep, [x14, #0x80]
    fmla v25.8h, v7.8h, v4.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    prfm pldl1keep, [x13, #0x80]
    fmla v14.8h, v6.8h, v1.h[0]
    prfm pldl1keep, [x12, #0x80]
    fmla v18.8h, v6.8h, v2.h[0]
    prfm pldl1keep, [x11, #0x80]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v26.8h, v6.8h, v4.h[0]
    ldr q6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    fmla v27.8h, v7.8h, v4.h[0]
    ldr q7, [x19, #0x50]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    fmla v24.8h, v6.8h, v4.h[1]
    ldr q6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    fmla v21.8h, v7.8h, v3.h[1]
    fmla v25.8h, v7.8h, v4.h[1]
    ldr q7, [x19, #0x70]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    fmla v26.8h, v6.8h, v4.h[1]
    ldr q6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    fmla v23.8h, v7.8h, v3.h[1]
    fmla v27.8h, v7.8h, v4.h[1]
    ldr q7, [x19, #0x90]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    fmla v24.8h, v6.8h, v4.h[2]
    ldr q6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    fmla v21.8h, v7.8h, v3.h[2]
    fmla v25.8h, v7.8h, v4.h[2]
    ldr q7, [x19, #0xb0]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    fmla v26.8h, v6.8h, v4.h[2]
    ldr q6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    fmla v23.8h, v7.8h, v3.h[2]
    fmla v27.8h, v7.8h, v4.h[2]
    ldr q7, [x19, #0xd0]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    fmla v24.8h, v6.8h, v4.h[3]
    ldr q6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    fmla v21.8h, v7.8h, v3.h[3]
    fmla v25.8h, v7.8h, v4.h[3]
    ldr q7, [x19, #0xf0]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    fmla v26.8h, v6.8h, v4.h[3]
    ldr q6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    fmla v23.8h, v7.8h, v3.h[3]
    fmla v27.8h, v7.8h, v4.h[3]
    ldr q7, [x19, #0x110]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    fmla v24.8h, v6.8h, v4.h[4]
    ldr q6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    fmla v21.8h, v7.8h, v3.h[4]
    fmla v25.8h, v7.8h, v4.h[4]
    ldr q7, [x19, #0x130]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    fmla v26.8h, v6.8h, v4.h[4]
    ldr q6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    fmla v23.8h, v7.8h, v3.h[4]
    fmla v27.8h, v7.8h, v4.h[4]
    ldr q7, [x19, #0x150]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    fmla v24.8h, v6.8h, v4.h[5]
    ldr q6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    fmla v21.8h, v7.8h, v3.h[5]
    fmla v25.8h, v7.8h, v4.h[5]
    ldr q7, [x19, #0x170]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    fmla v26.8h, v6.8h, v4.h[5]
    ldr q6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    fmla v23.8h, v7.8h, v3.h[5]
    fmla v27.8h, v7.8h, v4.h[5]
    ldr q7, [x19, #0x190]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    fmla v24.8h, v6.8h, v4.h[6]
    ldr q6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    fmla v21.8h, v7.8h, v3.h[6]
    fmla v25.8h, v7.8h, v4.h[6]
    ldr q7, [x19, #0x1b0]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    fmla v26.8h, v6.8h, v4.h[6]
    ldr q6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    fmla v23.8h, v7.8h, v3.h[6]
    fmla v27.8h, v7.8h, v4.h[6]
    ldr q7, [x19, #0x1d0]
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    fmla v24.8h, v6.8h, v4.h[7]
    ldr q6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    fmla v21.8h, v7.8h, v3.h[7]
    fmla v25.8h, v7.8h, v4.h[7]
    ldr q7, [x19, #0x1f0]
    fmla v10.8h, v6.8h, v0.h[7]
    add x19, x19, #0x200
    fmla v14.8h, v6.8h, v1.h[7]
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    fmla v26.8h, v6.8h, v4.h[7]
    fmla v11.8h, v7.8h, v0.h[7]
    fmla v15.8h, v7.8h, v1.h[7]
    fmla v19.8h, v7.8h, v2.h[7]
    fmla v23.8h, v7.8h, v3.h[7]
    fmla v27.8h, v7.8h, v4.h[7]
KAI_ASM_LABEL(label_268)  // Height 5: Multiply loop: Main loop skip
    cbz x15, label_270
KAI_ASM_LABEL(label_269)  // Height 5: Multiply loop: Odd block loop
    ldr h0, [x16], #0x2
    sub x15, x15, #0x1
    ldr h1, [x14], #0x2
    ldr h2, [x13], #0x2
    ldr h3, [x12], #0x2
    ldr h4, [x11], #0x2
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    fmla v24.8h, v6.8h, v4.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    fmla v25.8h, v7.8h, v4.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    add x19, x19, #0x40
    fmla v14.8h, v6.8h, v1.h[0]
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v26.8h, v6.8h, v4.h[0]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    fmla v27.8h, v7.8h, v4.h[0]
    cbnz x15, label_269
KAI_ASM_LABEL(label_270)  // Height 5: Multiply loop: No odd multiplies
    tbz x23, #3, label_271
    ldr x1, [x0, #0x10]
    add x22, x22, #0x1
    cmp x22, x1
    bne label_264
KAI_ASM_LABEL(label_271)  // Height 5: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x21, #0]
    add x7, x21, x1
    add x6, x7, x1
    prfm pstl1keep, [x7, #0]
    add x5, x6, x1
    prfm pstl1keep, [x6, #0]
    add x4, x5, x1
    prfm pstl1keep, [x5, #0]
    prfm pstl1keep, [x4, #0]
    tbz x23, #1, label_272
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v2.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v1.8h }, [x2]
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
KAI_ASM_LABEL(label_272)  // Height 5: No activation
    cmp x20, #0x20
    bge label_289
    tbz x20, #4, label_280
    st1 { v8.8h }, [x21], #0x10
    st1 { v9.8h }, [x21], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v13.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v17.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    st1 { v21.8h }, [x5], #0x10
    st1 { v24.8h }, [x4], #0x10
    st1 { v25.8h }, [x4], #0x10
    tbz x20, #3, label_276
    st1 { v10.8h }, [x21], #0x10
    st1 { v14.8h }, [x7], #0x10
    st1 { v18.8h }, [x6], #0x10
    st1 { v22.8h }, [x5], #0x10
    st1 { v26.8h }, [x4], #0x10
    tbz x20, #2, label_274
    str d11, [x21], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    str d23, [x5], #0x8
    str d27, [x4], #0x8
    tbz x20, #1, label_273
    st1 { v11.s }[2], [x21], #0x4
    st1 { v15.s }[2], [x7], #0x4
    st1 { v19.s }[2], [x6], #0x4
    st1 { v23.s }[2], [x5], #0x4
    st1 { v27.s }[2], [x4], #0x4
    tbz x20, #0, label_288
    st1 { v11.h }[6], [x21]
    st1 { v15.h }[6], [x7]
    st1 { v19.h }[6], [x6]
    st1 { v23.h }[6], [x5]
    st1 { v27.h }[6], [x4]
    b label_288
KAI_ASM_LABEL(label_273)  // Height 5: Partial direct writeback: partial_0_28
    tbz x20, #0, label_288
    st1 { v11.h }[4], [x21]
    st1 { v15.h }[4], [x7]
    st1 { v19.h }[4], [x6]
    st1 { v23.h }[4], [x5]
    st1 { v27.h }[4], [x4]
    b label_288
KAI_ASM_LABEL(label_274)  // Height 5: Partial direct writeback: partial_1_24
    tbz x20, #1, label_275
    str s11, [x21], #0x4
    str s15, [x7], #0x4
    str s19, [x6], #0x4
    str s23, [x5], #0x4
    str s27, [x4], #0x4
    tbz x20, #0, label_288
    st1 { v11.h }[2], [x21]
    st1 { v15.h }[2], [x7]
    st1 { v19.h }[2], [x6]
    st1 { v23.h }[2], [x5]
    st1 { v27.h }[2], [x4]
    b label_288
KAI_ASM_LABEL(label_275)  // Height 5: Partial direct writeback: partial_0_24
    tbz x20, #0, label_288
    str h11, [x21, #0]
    str h15, [x7, #0]
    str h19, [x6, #0]
    str h23, [x5, #0]
    str h27, [x4, #0]
    b label_288
KAI_ASM_LABEL(label_276)  // Height 5: Partial direct writeback: partial_2_16
    tbz x20, #2, label_278
    str d10, [x21], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    str d22, [x5], #0x8
    str d26, [x4], #0x8
    tbz x20, #1, label_277
    st1 { v10.s }[2], [x21], #0x4
    st1 { v14.s }[2], [x7], #0x4
    st1 { v18.s }[2], [x6], #0x4
    st1 { v22.s }[2], [x5], #0x4
    st1 { v26.s }[2], [x4], #0x4
    tbz x20, #0, label_288
    st1 { v10.h }[6], [x21]
    st1 { v14.h }[6], [x7]
    st1 { v18.h }[6], [x6]
    st1 { v22.h }[6], [x5]
    st1 { v26.h }[6], [x4]
    b label_288
KAI_ASM_LABEL(label_277)  // Height 5: Partial direct writeback: partial_0_20
    tbz x20, #0, label_288
    st1 { v10.h }[4], [x21]
    st1 { v14.h }[4], [x7]
    st1 { v18.h }[4], [x6]
    st1 { v22.h }[4], [x5]
    st1 { v26.h }[4], [x4]
    b label_288
KAI_ASM_LABEL(label_278)  // Height 5: Partial direct writeback: partial_1_16
    tbz x20, #1, label_279
    str s10, [x21], #0x4
    str s14, [x7], #0x4
    str s18, [x6], #0x4
    str s22, [x5], #0x4
    str s26, [x4], #0x4
    tbz x20, #0, label_288
    st1 { v10.h }[2], [x21]
    st1 { v14.h }[2], [x7]
    st1 { v18.h }[2], [x6]
    st1 { v22.h }[2], [x5]
    st1 { v26.h }[2], [x4]
    b label_288
KAI_ASM_LABEL(label_279)  // Height 5: Partial direct writeback: partial_0_16
    tbz x20, #0, label_288
    str h10, [x21, #0]
    str h14, [x7, #0]
    str h18, [x6, #0]
    str h22, [x5, #0]
    str h26, [x4, #0]
    b label_288
KAI_ASM_LABEL(label_280)  // Height 5: Partial direct writeback: partial_3_0
    tbz x20, #3, label_284
    st1 { v8.8h }, [x21], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    st1 { v24.8h }, [x4], #0x10
    tbz x20, #2, label_282
    str d9, [x21], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    str d25, [x4], #0x8
    tbz x20, #1, label_281
    st1 { v9.s }[2], [x21], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    st1 { v21.s }[2], [x5], #0x4
    st1 { v25.s }[2], [x4], #0x4
    tbz x20, #0, label_288
    st1 { v9.h }[6], [x21]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    st1 { v21.h }[6], [x5]
    st1 { v25.h }[6], [x4]
    b label_288
KAI_ASM_LABEL(label_281)  // Height 5: Partial direct writeback: partial_0_12
    tbz x20, #0, label_288
    st1 { v9.h }[4], [x21]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    st1 { v21.h }[4], [x5]
    st1 { v25.h }[4], [x4]
    b label_288
KAI_ASM_LABEL(label_282)  // Height 5: Partial direct writeback: partial_1_8
    tbz x20, #1, label_283
    str s9, [x21], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    str s21, [x5], #0x4
    str s25, [x4], #0x4
    tbz x20, #0, label_288
    st1 { v9.h }[2], [x21]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    st1 { v21.h }[2], [x5]
    st1 { v25.h }[2], [x4]
    b label_288
KAI_ASM_LABEL(label_283)  // Height 5: Partial direct writeback: partial_0_8
    tbz x20, #0, label_288
    str h9, [x21, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    str h21, [x5, #0]
    str h25, [x4, #0]
    b label_288
KAI_ASM_LABEL(label_284)  // Height 5: Partial direct writeback: partial_2_0
    tbz x20, #2, label_286
    str d8, [x21], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    str d24, [x4], #0x8
    tbz x20, #1, label_285
    st1 { v8.s }[2], [x21], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    st1 { v20.s }[2], [x5], #0x4
    st1 { v24.s }[2], [x4], #0x4
    tbz x20, #0, label_288
    st1 { v8.h }[6], [x21]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    st1 { v20.h }[6], [x5]
    st1 { v24.h }[6], [x4]
    b label_288
KAI_ASM_LABEL(label_285)  // Height 5: Partial direct writeback: partial_0_4
    tbz x20, #0, label_288
    st1 { v8.h }[4], [x21]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    st1 { v20.h }[4], [x5]
    st1 { v24.h }[4], [x4]
    b label_288
KAI_ASM_LABEL(label_286)  // Height 5: Partial direct writeback: partial_1_0
    tbz x20, #1, label_287
    str s8, [x21], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    str s20, [x5], #0x4
    str s24, [x4], #0x4
    tbz x20, #0, label_288
    st1 { v8.h }[2], [x21]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    st1 { v20.h }[2], [x5]
    st1 { v24.h }[2], [x4]
    b label_288
KAI_ASM_LABEL(label_287)  // Height 5: Partial direct writeback: partial_0_0
    str h8, [x21, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
    str h20, [x5, #0]
    str h24, [x4, #0]
KAI_ASM_LABEL(label_288)  // Height 5: Partial direct writeback: Done
    b label_290
KAI_ASM_LABEL(label_289)  // Height 5: Full writeback
    str q8, [x21, #0]
    str q9, [x21, #0x10]
    str q10, [x21, #0x20]
    str q11, [x21, #0x30]
    add x21, x21, #0x40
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
KAI_ASM_LABEL(label_290)  // Height 5: Writeback done
    subs x20, x20, #0x20
    bgt label_234
    b label_349
KAI_ASM_LABEL(label_291)  // Height 6
    ldr x1, [x0, #0x58]
    ldr x21, [x0, #0x50]
    ldr x20, [x0, #0x8]
    ldr x19, [x0, #0x30]
    ldr x17, [x0, #0x40]
    madd x21, x25, x1, x21
KAI_ASM_LABEL(label_292)  // Height 6: Column loop
    cbz x17, label_300
    cmp x20, #0x20
    bge label_298
    cbnz x25, label_297
    mov x2, x20
    mov x1, SP
    cmp x2, #0x8
    blt label_294
KAI_ASM_LABEL(label_293)  // Height 6: Partial bias load: vector loop
    ld1 { v16.8h }, [x17], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_293
KAI_ASM_LABEL(label_294)  // Height 6: Partial bias load: vector loop skip
    cbz x2, label_296
KAI_ASM_LABEL(label_295)  // Height 6: Partial bias load: element loop
    ldr h16, [x17], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_295
KAI_ASM_LABEL(label_296)  // Height 6: Partial bias load: element loop skip
KAI_ASM_LABEL(label_297)  // Height 6: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_299
KAI_ASM_LABEL(label_298)  // Height 6: full width bias
    ldr q8, [x17, #0]
    ldr q9, [x17, #0x10]
    ldr q10, [x17, #0x20]
    ldr q11, [x17, #0x30]
    add x17, x17, #0x40
KAI_ASM_LABEL(label_299)  // Height 6: bias load done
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
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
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
    b label_320
KAI_ASM_LABEL(label_300)  // Height 6: no bias
    tbz x23, #0, label_319
    ldr x1, [x0, #0x58]
    cmp x20, #0x20
    add x7, x21, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    bge label_317
    tbz x20, #4, label_308
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v24.8h }, [x4], #0x10
    ld1 { v28.8h }, [x3], #0x10
    ld1 { v9.8h }, [x21], #0x10
    ld1 { v13.8h }, [x7], #0x10
    ld1 { v17.8h }, [x6], #0x10
    ld1 { v21.8h }, [x5], #0x10
    ld1 { v25.8h }, [x4], #0x10
    ld1 { v29.8h }, [x3], #0x10
    tbz x20, #3, label_304
    ld1 { v10.8h }, [x21], #0x10
    ld1 { v14.8h }, [x7], #0x10
    ld1 { v18.8h }, [x6], #0x10
    ld1 { v22.8h }, [x5], #0x10
    ld1 { v26.8h }, [x4], #0x10
    ld1 { v30.8h }, [x3], #0x10
    tbz x20, #2, label_302
    ldr d11, [x21], #0x8
    ldr d15, [x7], #0x8
    ldr d19, [x6], #0x8
    ldr d23, [x5], #0x8
    ldr d27, [x4], #0x8
    ldr d31, [x3], #0x8
    tbz x20, #1, label_301
    ld1 { v11.s }[2], [x21], #0x4
    mov x1, #0x3c
    ld1 { v15.s }[2], [x7], #0x4
    ld1 { v19.s }[2], [x6], #0x4
    ld1 { v23.s }[2], [x5], #0x4
    ld1 { v27.s }[2], [x4], #0x4
    ld1 { v31.s }[2], [x3], #0x4
    tbz x20, #0, label_316
    ld1 { v11.h }[6], [x21]
    ld1 { v15.h }[6], [x7]
    ld1 { v19.h }[6], [x6]
    ld1 { v23.h }[6], [x5]
    ld1 { v27.h }[6], [x4]
    ld1 { v31.h }[6], [x3]
    b label_316
KAI_ASM_LABEL(label_301)  // Height 6: Partial accumulate: partial_0_28
    mov x1, #0x38
    tbz x20, #0, label_316
    ld1 { v11.h }[4], [x21]
    ld1 { v15.h }[4], [x7]
    ld1 { v19.h }[4], [x6]
    ld1 { v23.h }[4], [x5]
    ld1 { v27.h }[4], [x4]
    ld1 { v31.h }[4], [x3]
    b label_316
KAI_ASM_LABEL(label_302)  // Height 6: Partial accumulate: partial_1_24
    tbz x20, #1, label_303
    ldr s11, [x21], #0x4
    mov x1, #0x34
    ldr s15, [x7], #0x4
    ldr s19, [x6], #0x4
    ldr s23, [x5], #0x4
    ldr s27, [x4], #0x4
    ldr s31, [x3], #0x4
    tbz x20, #0, label_316
    ld1 { v11.h }[2], [x21]
    ld1 { v15.h }[2], [x7]
    ld1 { v19.h }[2], [x6]
    ld1 { v23.h }[2], [x5]
    ld1 { v27.h }[2], [x4]
    ld1 { v31.h }[2], [x3]
    b label_316
KAI_ASM_LABEL(label_303)  // Height 6: Partial accumulate: partial_0_24
    mov x1, #0x30
    tbz x20, #0, label_316
    ldr h11, [x21, #0]
    ldr h15, [x7, #0]
    ldr h19, [x6, #0]
    ldr h23, [x5, #0]
    ldr h27, [x4, #0]
    ldr h31, [x3, #0]
    b label_316
KAI_ASM_LABEL(label_304)  // Height 6: Partial accumulate: partial_2_16
    tbz x20, #2, label_306
    ldr d10, [x21], #0x8
    ldr d14, [x7], #0x8
    ldr d18, [x6], #0x8
    ldr d22, [x5], #0x8
    ldr d26, [x4], #0x8
    ldr d30, [x3], #0x8
    tbz x20, #1, label_305
    ld1 { v10.s }[2], [x21], #0x4
    mov x1, #0x2c
    ld1 { v14.s }[2], [x7], #0x4
    ld1 { v18.s }[2], [x6], #0x4
    ld1 { v22.s }[2], [x5], #0x4
    ld1 { v26.s }[2], [x4], #0x4
    ld1 { v30.s }[2], [x3], #0x4
    tbz x20, #0, label_316
    ld1 { v10.h }[6], [x21]
    ld1 { v14.h }[6], [x7]
    ld1 { v18.h }[6], [x6]
    ld1 { v22.h }[6], [x5]
    ld1 { v26.h }[6], [x4]
    ld1 { v30.h }[6], [x3]
    b label_316
KAI_ASM_LABEL(label_305)  // Height 6: Partial accumulate: partial_0_20
    mov x1, #0x28
    tbz x20, #0, label_316
    ld1 { v10.h }[4], [x21]
    ld1 { v14.h }[4], [x7]
    ld1 { v18.h }[4], [x6]
    ld1 { v22.h }[4], [x5]
    ld1 { v26.h }[4], [x4]
    ld1 { v30.h }[4], [x3]
    b label_316
KAI_ASM_LABEL(label_306)  // Height 6: Partial accumulate: partial_1_16
    tbz x20, #1, label_307
    ldr s10, [x21], #0x4
    mov x1, #0x24
    ldr s14, [x7], #0x4
    ldr s18, [x6], #0x4
    ldr s22, [x5], #0x4
    ldr s26, [x4], #0x4
    ldr s30, [x3], #0x4
    tbz x20, #0, label_316
    ld1 { v10.h }[2], [x21]
    ld1 { v14.h }[2], [x7]
    ld1 { v18.h }[2], [x6]
    ld1 { v22.h }[2], [x5]
    ld1 { v26.h }[2], [x4]
    ld1 { v30.h }[2], [x3]
    b label_316
KAI_ASM_LABEL(label_307)  // Height 6: Partial accumulate: partial_0_16
    mov x1, #0x20
    tbz x20, #0, label_316
    ldr h10, [x21, #0]
    ldr h14, [x7, #0]
    ldr h18, [x6, #0]
    ldr h22, [x5, #0]
    ldr h26, [x4, #0]
    ldr h30, [x3, #0]
    b label_316
KAI_ASM_LABEL(label_308)  // Height 6: Partial accumulate: partial_3_0
    tbz x20, #3, label_312
    ld1 { v8.8h }, [x21], #0x10
    ld1 { v12.8h }, [x7], #0x10
    ld1 { v16.8h }, [x6], #0x10
    ld1 { v20.8h }, [x5], #0x10
    ld1 { v24.8h }, [x4], #0x10
    ld1 { v28.8h }, [x3], #0x10
    tbz x20, #2, label_310
    ldr d9, [x21], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d25, [x4], #0x8
    ldr d29, [x3], #0x8
    tbz x20, #1, label_309
    ld1 { v9.s }[2], [x21], #0x4
    mov x1, #0x1c
    ld1 { v13.s }[2], [x7], #0x4
    ld1 { v17.s }[2], [x6], #0x4
    ld1 { v21.s }[2], [x5], #0x4
    ld1 { v25.s }[2], [x4], #0x4
    ld1 { v29.s }[2], [x3], #0x4
    tbz x20, #0, label_316
    ld1 { v9.h }[6], [x21]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    ld1 { v21.h }[6], [x5]
    ld1 { v25.h }[6], [x4]
    ld1 { v29.h }[6], [x3]
    b label_316
KAI_ASM_LABEL(label_309)  // Height 6: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x20, #0, label_316
    ld1 { v9.h }[4], [x21]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    ld1 { v21.h }[4], [x5]
    ld1 { v25.h }[4], [x4]
    ld1 { v29.h }[4], [x3]
    b label_316
KAI_ASM_LABEL(label_310)  // Height 6: Partial accumulate: partial_1_8
    tbz x20, #1, label_311
    ldr s9, [x21], #0x4
    mov x1, #0x14
    ldr s13, [x7], #0x4
    ldr s17, [x6], #0x4
    ldr s21, [x5], #0x4
    ldr s25, [x4], #0x4
    ldr s29, [x3], #0x4
    tbz x20, #0, label_316
    ld1 { v9.h }[2], [x21]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    ld1 { v21.h }[2], [x5]
    ld1 { v25.h }[2], [x4]
    ld1 { v29.h }[2], [x3]
    b label_316
KAI_ASM_LABEL(label_311)  // Height 6: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x20, #0, label_316
    ldr h9, [x21, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    ldr h21, [x5, #0]
    ldr h25, [x4, #0]
    ldr h29, [x3, #0]
    b label_316
KAI_ASM_LABEL(label_312)  // Height 6: Partial accumulate: partial_2_0
    tbz x20, #2, label_314
    ldr d8, [x21], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d24, [x4], #0x8
    ldr d28, [x3], #0x8
    tbz x20, #1, label_313
    ld1 { v8.s }[2], [x21], #0x4
    mov x1, #0xc
    ld1 { v12.s }[2], [x7], #0x4
    ld1 { v16.s }[2], [x6], #0x4
    ld1 { v20.s }[2], [x5], #0x4
    ld1 { v24.s }[2], [x4], #0x4
    ld1 { v28.s }[2], [x3], #0x4
    tbz x20, #0, label_316
    ld1 { v8.h }[6], [x21]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    ld1 { v20.h }[6], [x5]
    ld1 { v24.h }[6], [x4]
    ld1 { v28.h }[6], [x3]
    b label_316
KAI_ASM_LABEL(label_313)  // Height 6: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x20, #0, label_316
    ld1 { v8.h }[4], [x21]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    ld1 { v20.h }[4], [x5]
    ld1 { v24.h }[4], [x4]
    ld1 { v28.h }[4], [x3]
    b label_316
KAI_ASM_LABEL(label_314)  // Height 6: Partial accumulate: partial_1_0
    tbz x20, #1, label_315
    ldr s8, [x21], #0x4
    mov x1, #0x4
    ldr s12, [x7], #0x4
    ldr s16, [x6], #0x4
    ldr s20, [x5], #0x4
    ldr s24, [x4], #0x4
    ldr s28, [x3], #0x4
    tbz x20, #0, label_316
    ld1 { v8.h }[2], [x21]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    ld1 { v20.h }[2], [x5]
    ld1 { v24.h }[2], [x4]
    ld1 { v28.h }[2], [x3]
    b label_316
KAI_ASM_LABEL(label_315)  // Height 6: Partial accumulate: partial_0_0
    ldr h8, [x21, #0]
    mov x1, #0
    ldr h12, [x7, #0]
    ldr h16, [x6, #0]
    ldr h20, [x5, #0]
    ldr h24, [x4, #0]
    ldr h28, [x3, #0]
KAI_ASM_LABEL(label_316)  // Height 6: Partial accumulate: Done
    sub x21, x21, x1
    b label_318
KAI_ASM_LABEL(label_317)  // Height 6: full accumulate
    ldr q8, [x21, #0]
    ldr q9, [x21, #0x10]
    ldr q10, [x21, #0x20]
    ldr q11, [x21, #0x30]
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
KAI_ASM_LABEL(label_318)  // Height 6: Apply scale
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
    b label_320
KAI_ASM_LABEL(label_319)  // Height 6: no accumulate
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
KAI_ASM_LABEL(label_320)  // Height 6: setup done
    ldr x10, [x0, #0x28]
    tbnz x23, #3, label_321
    ldr x16, [x0, #0x20]
    ldr x15, [x0, #0x10]
    madd x16, x25, x10, x16
    add x14, x16, x10
    add x13, x14, x10
    add x12, x13, x10
    add x11, x12, x10
    add x9, x11, x10
    b label_323
KAI_ASM_LABEL(label_321)  // Height 6: setup indirect input
    mov x22, #0
KAI_ASM_LABEL(label_322)  // Height 6: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x22, LSL #0x3]
    ldr x15, [x2, x22, LSL #0x3]
    add x1, x1, x25, LSL #3
    ldr x16, [x1, #0]
    ldr x14, [x1, #0x8]
    ldr x13, [x1, #0x10]
    ldr x12, [x1, #0x18]
    ldr x11, [x1, #0x20]
    ldr x9, [x1, #0x28]
    cbnz x22, label_323
    add x16, x16, x10, LSL #1
    add x14, x14, x10, LSL #1
    add x13, x13, x10, LSL #1
    add x12, x12, x10, LSL #1
    add x11, x11, x10, LSL #1
    add x9, x9, x10, LSL #1
KAI_ASM_LABEL(label_323)  // Height 6: input setup done
    cmp x15, #0x8
    blt label_326
    ldr q0, [x16, #0]
    cmp x15, #0x10
    ldr q1, [x14, #0]
    ldr q2, [x13, #0]
    ldr q3, [x12, #0]
    ldr q4, [x11, #0]
    ldr q5, [x9, #0]
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    blt label_325
KAI_ASM_LABEL(label_324)  // Height 6: Multiply loop: Main loop head
    fmla v8.8h, v6.8h, v0.h[0]
    ldr x2, [x19, #0x28]
    fmla v12.8h, v6.8h, v1.h[0]
    ldr x1, [x19, #0x38]
    fmla v16.8h, v6.8h, v2.h[0]
    add x16, x16, #0x10
    fmla v20.8h, v6.8h, v3.h[0]
    add x14, x14, #0x10
    fmla v24.8h, v6.8h, v4.h[0]
    add x13, x13, #0x10
    fmla v28.8h, v6.8h, v5.h[0]
    ldr d6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    add x12, x12, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    add x11, x11, #0x10
    fmla v17.8h, v7.8h, v2.h[0]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[0]
    ldr x2, [x19, #0x48]
    fmla v25.8h, v7.8h, v4.h[0]
    add x9, x9, #0x10
    fmla v29.8h, v7.8h, v5.h[0]
    ldr d7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    ldr x8, [x16, #0x8]
    fmla v14.8h, v6.8h, v1.h[0]
    ldr x7, [x14, #0x8]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[0]
    fmla v22.8h, v6.8h, v3.h[0]
    ldr x1, [x19, #0x58]
    fmla v26.8h, v6.8h, v4.h[0]
    ldr x6, [x13, #0x8]
    fmla v30.8h, v6.8h, v5.h[0]
    ldr d6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    ldr x5, [x12, #0x8]
    fmla v15.8h, v7.8h, v1.h[0]
    ldr x4, [x11, #0x8]
    fmla v19.8h, v7.8h, v2.h[0]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[0]
    ldr x2, [x19, #0x68]
    fmla v27.8h, v7.8h, v4.h[0]
    ldr x3, [x9, #0x8]
    fmla v31.8h, v7.8h, v5.h[0]
    ldr d7, [x19, #0x50]
    fmla v8.8h, v6.8h, v0.h[1]
    sub x15, x15, #0x8
    fmla v12.8h, v6.8h, v1.h[1]
    cmp x15, #0x10
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    ldr x1, [x19, #0x78]
    fmla v24.8h, v6.8h, v4.h[1]
    prfm pldl1keep, [x16, #0x80]
    fmla v28.8h, v6.8h, v5.h[1]
    ldr d6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    prfm pldl1keep, [x14, #0x80]
    fmla v13.8h, v7.8h, v1.h[1]
    prfm pldl1keep, [x13, #0x80]
    fmla v17.8h, v7.8h, v2.h[1]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[1]
    ldr x2, [x19, #0x88]
    fmla v25.8h, v7.8h, v4.h[1]
    prfm pldl1keep, [x12, #0x80]
    fmla v29.8h, v7.8h, v5.h[1]
    ldr d7, [x19, #0x70]
    fmla v10.8h, v6.8h, v0.h[1]
    prfm pldl1keep, [x11, #0x80]
    fmla v14.8h, v6.8h, v1.h[1]
    prfm pldl1keep, [x9, #0x80]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    ldr x1, [x19, #0x98]
    fmla v26.8h, v6.8h, v4.h[1]
    fmla v30.8h, v6.8h, v5.h[1]
    ldr d6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[1]
    ldr x2, [x19, #0xa8]
    fmla v27.8h, v7.8h, v4.h[1]
    fmla v31.8h, v7.8h, v5.h[1]
    ldr d7, [x19, #0x90]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    ldr x1, [x19, #0xb8]
    fmla v24.8h, v6.8h, v4.h[2]
    fmla v28.8h, v6.8h, v5.h[2]
    ldr d6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[2]
    ldr x2, [x19, #0xc8]
    fmla v25.8h, v7.8h, v4.h[2]
    fmla v29.8h, v7.8h, v5.h[2]
    ldr d7, [x19, #0xb0]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    ldr x1, [x19, #0xd8]
    fmla v26.8h, v6.8h, v4.h[2]
    fmla v30.8h, v6.8h, v5.h[2]
    ldr d6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[2]
    ldr x2, [x19, #0xe8]
    fmla v27.8h, v7.8h, v4.h[2]
    fmla v31.8h, v7.8h, v5.h[2]
    ldr d7, [x19, #0xd0]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    ldr x1, [x19, #0xf8]
    fmla v24.8h, v6.8h, v4.h[3]
    fmla v28.8h, v6.8h, v5.h[3]
    ldr d6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[3]
    ldr x2, [x19, #0x108]
    fmla v25.8h, v7.8h, v4.h[3]
    fmla v29.8h, v7.8h, v5.h[3]
    ldr d7, [x19, #0xf0]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    ldr x1, [x19, #0x118]
    fmla v26.8h, v6.8h, v4.h[3]
    fmla v30.8h, v6.8h, v5.h[3]
    ldr d6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[3]
    ldr x2, [x19, #0x128]
    fmla v27.8h, v7.8h, v4.h[3]
    fmla v31.8h, v7.8h, v5.h[3]
    ldr d7, [x19, #0x110]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    ldr x1, [x19, #0x138]
    fmla v24.8h, v6.8h, v4.h[4]
    fmla v28.8h, v6.8h, v5.h[4]
    ldr d6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[4]
    ldr x2, [x19, #0x148]
    fmla v25.8h, v7.8h, v4.h[4]
    fmla v29.8h, v7.8h, v5.h[4]
    ldr d7, [x19, #0x130]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    ldr x1, [x19, #0x158]
    fmla v26.8h, v6.8h, v4.h[4]
    fmla v30.8h, v6.8h, v5.h[4]
    ldr d6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[4]
    ldr x2, [x19, #0x168]
    fmla v27.8h, v7.8h, v4.h[4]
    fmla v31.8h, v7.8h, v5.h[4]
    ldr d7, [x19, #0x150]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    ldr x1, [x19, #0x178]
    fmla v24.8h, v6.8h, v4.h[5]
    fmla v28.8h, v6.8h, v5.h[5]
    ldr d6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[5]
    ldr x2, [x19, #0x188]
    fmla v25.8h, v7.8h, v4.h[5]
    fmla v29.8h, v7.8h, v5.h[5]
    ldr d7, [x19, #0x170]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    ldr x1, [x19, #0x198]
    fmla v26.8h, v6.8h, v4.h[5]
    fmla v30.8h, v6.8h, v5.h[5]
    ldr d6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[5]
    ldr x2, [x19, #0x1a8]
    fmla v27.8h, v7.8h, v4.h[5]
    fmla v31.8h, v7.8h, v5.h[5]
    ldr d7, [x19, #0x190]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    ldr x1, [x19, #0x1b8]
    fmla v24.8h, v6.8h, v4.h[6]
    fmla v28.8h, v6.8h, v5.h[6]
    ldr d6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[6]
    ldr x2, [x19, #0x1c8]
    fmla v25.8h, v7.8h, v4.h[6]
    fmla v29.8h, v7.8h, v5.h[6]
    ldr d7, [x19, #0x1b0]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    ldr x1, [x19, #0x1d8]
    fmla v26.8h, v6.8h, v4.h[6]
    fmla v30.8h, v6.8h, v5.h[6]
    ldr d6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    mov v6.d[1], x2
    fmla v23.8h, v7.8h, v3.h[6]
    ldr x2, [x19, #0x1e8]
    fmla v27.8h, v7.8h, v4.h[6]
    fmla v31.8h, v7.8h, v5.h[6]
    ldr d7, [x19, #0x1d0]
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    mov v7.d[1], x1
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    ldr x1, [x19, #0x1f8]
    fmla v24.8h, v6.8h, v4.h[7]
    fmla v28.8h, v6.8h, v5.h[7]
    ldr d6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    mov v6.d[1], x2
    fmla v21.8h, v7.8h, v3.h[7]
    fmla v25.8h, v7.8h, v4.h[7]
    fmla v29.8h, v7.8h, v5.h[7]
    ldr d7, [x19, #0x1f0]
    add x19, x19, #0x200
    fmla v10.8h, v6.8h, v0.h[7]
    fmla v14.8h, v6.8h, v1.h[7]
    ldr x2, [x19, #0x8]
    mov v7.d[1], x1
    fmla v18.8h, v6.8h, v2.h[7]
    fmla v22.8h, v6.8h, v3.h[7]
    ldr x1, [x19, #0x18]
    fmla v26.8h, v6.8h, v4.h[7]
    fmla v30.8h, v6.8h, v5.h[7]
    ldr d6, [x19, #0]
    fmla v11.8h, v7.8h, v0.h[7]
    ldr d0, [x16, #0]
    fmla v15.8h, v7.8h, v1.h[7]
    ldr d1, [x14, #0]
    fmla v19.8h, v7.8h, v2.h[7]
    ldr d2, [x13, #0]
    fmla v23.8h, v7.8h, v3.h[7]
    ldr d3, [x12, #0]
    fmla v27.8h, v7.8h, v4.h[7]
    ldr d4, [x11, #0]
    fmla v31.8h, v7.8h, v5.h[7]
    ldr d5, [x9, #0]
    ldr d7, [x19, #0x10]
    mov v6.d[1], x2
    mov v0.d[1], x8
    mov v1.d[1], x7
    mov v2.d[1], x6
    mov v3.d[1], x5
    mov v4.d[1], x4
    mov v5.d[1], x3
    mov v7.d[1], x1
    bge label_324
KAI_ASM_LABEL(label_325)  // Height 6: Multiply loop: Single iteration only
    fmla v8.8h, v6.8h, v0.h[0]
    add x16, x16, #0x10
    fmla v12.8h, v6.8h, v1.h[0]
    add x14, x14, #0x10
    fmla v16.8h, v6.8h, v2.h[0]
    add x13, x13, #0x10
    fmla v20.8h, v6.8h, v3.h[0]
    add x12, x12, #0x10
    fmla v24.8h, v6.8h, v4.h[0]
    add x11, x11, #0x10
    fmla v28.8h, v6.8h, v5.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    add x9, x9, #0x10
    fmla v13.8h, v7.8h, v1.h[0]
    sub x15, x15, #0x8
    fmla v17.8h, v7.8h, v2.h[0]
    prfm pldl1keep, [x16, #0x80]
    fmla v21.8h, v7.8h, v3.h[0]
    prfm pldl1keep, [x14, #0x80]
    fmla v25.8h, v7.8h, v4.h[0]
    prfm pldl1keep, [x13, #0x80]
    fmla v29.8h, v7.8h, v5.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    prfm pldl1keep, [x12, #0x80]
    fmla v14.8h, v6.8h, v1.h[0]
    prfm pldl1keep, [x11, #0x80]
    fmla v18.8h, v6.8h, v2.h[0]
    prfm pldl1keep, [x9, #0x80]
    fmla v22.8h, v6.8h, v3.h[0]
    fmla v26.8h, v6.8h, v4.h[0]
    fmla v30.8h, v6.8h, v5.h[0]
    ldr q6, [x19, #0x40]
    fmla v11.8h, v7.8h, v0.h[0]
    fmla v15.8h, v7.8h, v1.h[0]
    fmla v19.8h, v7.8h, v2.h[0]
    fmla v23.8h, v7.8h, v3.h[0]
    fmla v27.8h, v7.8h, v4.h[0]
    fmla v31.8h, v7.8h, v5.h[0]
    ldr q7, [x19, #0x50]
    fmla v8.8h, v6.8h, v0.h[1]
    fmla v12.8h, v6.8h, v1.h[1]
    fmla v16.8h, v6.8h, v2.h[1]
    fmla v20.8h, v6.8h, v3.h[1]
    fmla v24.8h, v6.8h, v4.h[1]
    fmla v28.8h, v6.8h, v5.h[1]
    ldr q6, [x19, #0x60]
    fmla v9.8h, v7.8h, v0.h[1]
    fmla v13.8h, v7.8h, v1.h[1]
    fmla v17.8h, v7.8h, v2.h[1]
    fmla v21.8h, v7.8h, v3.h[1]
    fmla v25.8h, v7.8h, v4.h[1]
    fmla v29.8h, v7.8h, v5.h[1]
    ldr q7, [x19, #0x70]
    fmla v10.8h, v6.8h, v0.h[1]
    fmla v14.8h, v6.8h, v1.h[1]
    fmla v18.8h, v6.8h, v2.h[1]
    fmla v22.8h, v6.8h, v3.h[1]
    fmla v26.8h, v6.8h, v4.h[1]
    fmla v30.8h, v6.8h, v5.h[1]
    ldr q6, [x19, #0x80]
    fmla v11.8h, v7.8h, v0.h[1]
    fmla v15.8h, v7.8h, v1.h[1]
    fmla v19.8h, v7.8h, v2.h[1]
    fmla v23.8h, v7.8h, v3.h[1]
    fmla v27.8h, v7.8h, v4.h[1]
    fmla v31.8h, v7.8h, v5.h[1]
    ldr q7, [x19, #0x90]
    fmla v8.8h, v6.8h, v0.h[2]
    fmla v12.8h, v6.8h, v1.h[2]
    fmla v16.8h, v6.8h, v2.h[2]
    fmla v20.8h, v6.8h, v3.h[2]
    fmla v24.8h, v6.8h, v4.h[2]
    fmla v28.8h, v6.8h, v5.h[2]
    ldr q6, [x19, #0xa0]
    fmla v9.8h, v7.8h, v0.h[2]
    fmla v13.8h, v7.8h, v1.h[2]
    fmla v17.8h, v7.8h, v2.h[2]
    fmla v21.8h, v7.8h, v3.h[2]
    fmla v25.8h, v7.8h, v4.h[2]
    fmla v29.8h, v7.8h, v5.h[2]
    ldr q7, [x19, #0xb0]
    fmla v10.8h, v6.8h, v0.h[2]
    fmla v14.8h, v6.8h, v1.h[2]
    fmla v18.8h, v6.8h, v2.h[2]
    fmla v22.8h, v6.8h, v3.h[2]
    fmla v26.8h, v6.8h, v4.h[2]
    fmla v30.8h, v6.8h, v5.h[2]
    ldr q6, [x19, #0xc0]
    fmla v11.8h, v7.8h, v0.h[2]
    fmla v15.8h, v7.8h, v1.h[2]
    fmla v19.8h, v7.8h, v2.h[2]
    fmla v23.8h, v7.8h, v3.h[2]
    fmla v27.8h, v7.8h, v4.h[2]
    fmla v31.8h, v7.8h, v5.h[2]
    ldr q7, [x19, #0xd0]
    fmla v8.8h, v6.8h, v0.h[3]
    fmla v12.8h, v6.8h, v1.h[3]
    fmla v16.8h, v6.8h, v2.h[3]
    fmla v20.8h, v6.8h, v3.h[3]
    fmla v24.8h, v6.8h, v4.h[3]
    fmla v28.8h, v6.8h, v5.h[3]
    ldr q6, [x19, #0xe0]
    fmla v9.8h, v7.8h, v0.h[3]
    fmla v13.8h, v7.8h, v1.h[3]
    fmla v17.8h, v7.8h, v2.h[3]
    fmla v21.8h, v7.8h, v3.h[3]
    fmla v25.8h, v7.8h, v4.h[3]
    fmla v29.8h, v7.8h, v5.h[3]
    ldr q7, [x19, #0xf0]
    fmla v10.8h, v6.8h, v0.h[3]
    fmla v14.8h, v6.8h, v1.h[3]
    fmla v18.8h, v6.8h, v2.h[3]
    fmla v22.8h, v6.8h, v3.h[3]
    fmla v26.8h, v6.8h, v4.h[3]
    fmla v30.8h, v6.8h, v5.h[3]
    ldr q6, [x19, #0x100]
    fmla v11.8h, v7.8h, v0.h[3]
    fmla v15.8h, v7.8h, v1.h[3]
    fmla v19.8h, v7.8h, v2.h[3]
    fmla v23.8h, v7.8h, v3.h[3]
    fmla v27.8h, v7.8h, v4.h[3]
    fmla v31.8h, v7.8h, v5.h[3]
    ldr q7, [x19, #0x110]
    fmla v8.8h, v6.8h, v0.h[4]
    fmla v12.8h, v6.8h, v1.h[4]
    fmla v16.8h, v6.8h, v2.h[4]
    fmla v20.8h, v6.8h, v3.h[4]
    fmla v24.8h, v6.8h, v4.h[4]
    fmla v28.8h, v6.8h, v5.h[4]
    ldr q6, [x19, #0x120]
    fmla v9.8h, v7.8h, v0.h[4]
    fmla v13.8h, v7.8h, v1.h[4]
    fmla v17.8h, v7.8h, v2.h[4]
    fmla v21.8h, v7.8h, v3.h[4]
    fmla v25.8h, v7.8h, v4.h[4]
    fmla v29.8h, v7.8h, v5.h[4]
    ldr q7, [x19, #0x130]
    fmla v10.8h, v6.8h, v0.h[4]
    fmla v14.8h, v6.8h, v1.h[4]
    fmla v18.8h, v6.8h, v2.h[4]
    fmla v22.8h, v6.8h, v3.h[4]
    fmla v26.8h, v6.8h, v4.h[4]
    fmla v30.8h, v6.8h, v5.h[4]
    ldr q6, [x19, #0x140]
    fmla v11.8h, v7.8h, v0.h[4]
    fmla v15.8h, v7.8h, v1.h[4]
    fmla v19.8h, v7.8h, v2.h[4]
    fmla v23.8h, v7.8h, v3.h[4]
    fmla v27.8h, v7.8h, v4.h[4]
    fmla v31.8h, v7.8h, v5.h[4]
    ldr q7, [x19, #0x150]
    fmla v8.8h, v6.8h, v0.h[5]
    fmla v12.8h, v6.8h, v1.h[5]
    fmla v16.8h, v6.8h, v2.h[5]
    fmla v20.8h, v6.8h, v3.h[5]
    fmla v24.8h, v6.8h, v4.h[5]
    fmla v28.8h, v6.8h, v5.h[5]
    ldr q6, [x19, #0x160]
    fmla v9.8h, v7.8h, v0.h[5]
    fmla v13.8h, v7.8h, v1.h[5]
    fmla v17.8h, v7.8h, v2.h[5]
    fmla v21.8h, v7.8h, v3.h[5]
    fmla v25.8h, v7.8h, v4.h[5]
    fmla v29.8h, v7.8h, v5.h[5]
    ldr q7, [x19, #0x170]
    fmla v10.8h, v6.8h, v0.h[5]
    fmla v14.8h, v6.8h, v1.h[5]
    fmla v18.8h, v6.8h, v2.h[5]
    fmla v22.8h, v6.8h, v3.h[5]
    fmla v26.8h, v6.8h, v4.h[5]
    fmla v30.8h, v6.8h, v5.h[5]
    ldr q6, [x19, #0x180]
    fmla v11.8h, v7.8h, v0.h[5]
    fmla v15.8h, v7.8h, v1.h[5]
    fmla v19.8h, v7.8h, v2.h[5]
    fmla v23.8h, v7.8h, v3.h[5]
    fmla v27.8h, v7.8h, v4.h[5]
    fmla v31.8h, v7.8h, v5.h[5]
    ldr q7, [x19, #0x190]
    fmla v8.8h, v6.8h, v0.h[6]
    fmla v12.8h, v6.8h, v1.h[6]
    fmla v16.8h, v6.8h, v2.h[6]
    fmla v20.8h, v6.8h, v3.h[6]
    fmla v24.8h, v6.8h, v4.h[6]
    fmla v28.8h, v6.8h, v5.h[6]
    ldr q6, [x19, #0x1a0]
    fmla v9.8h, v7.8h, v0.h[6]
    fmla v13.8h, v7.8h, v1.h[6]
    fmla v17.8h, v7.8h, v2.h[6]
    fmla v21.8h, v7.8h, v3.h[6]
    fmla v25.8h, v7.8h, v4.h[6]
    fmla v29.8h, v7.8h, v5.h[6]
    ldr q7, [x19, #0x1b0]
    fmla v10.8h, v6.8h, v0.h[6]
    fmla v14.8h, v6.8h, v1.h[6]
    fmla v18.8h, v6.8h, v2.h[6]
    fmla v22.8h, v6.8h, v3.h[6]
    fmla v26.8h, v6.8h, v4.h[6]
    fmla v30.8h, v6.8h, v5.h[6]
    ldr q6, [x19, #0x1c0]
    fmla v11.8h, v7.8h, v0.h[6]
    fmla v15.8h, v7.8h, v1.h[6]
    fmla v19.8h, v7.8h, v2.h[6]
    fmla v23.8h, v7.8h, v3.h[6]
    fmla v27.8h, v7.8h, v4.h[6]
    fmla v31.8h, v7.8h, v5.h[6]
    ldr q7, [x19, #0x1d0]
    fmla v8.8h, v6.8h, v0.h[7]
    fmla v12.8h, v6.8h, v1.h[7]
    fmla v16.8h, v6.8h, v2.h[7]
    fmla v20.8h, v6.8h, v3.h[7]
    fmla v24.8h, v6.8h, v4.h[7]
    fmla v28.8h, v6.8h, v5.h[7]
    ldr q6, [x19, #0x1e0]
    fmla v9.8h, v7.8h, v0.h[7]
    fmla v13.8h, v7.8h, v1.h[7]
    fmla v17.8h, v7.8h, v2.h[7]
    fmla v21.8h, v7.8h, v3.h[7]
    fmla v25.8h, v7.8h, v4.h[7]
    fmla v29.8h, v7.8h, v5.h[7]
    ldr q7, [x19, #0x1f0]
    fmla v10.8h, v6.8h, v0.h[7]
    add x19, x19, #0x200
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
KAI_ASM_LABEL(label_326)  // Height 6: Multiply loop: Main loop skip
    cbz x15, label_328
KAI_ASM_LABEL(label_327)  // Height 6: Multiply loop: Odd block loop
    ldr h0, [x16], #0x2
    sub x15, x15, #0x1
    ldr h1, [x14], #0x2
    ldr h2, [x13], #0x2
    ldr h3, [x12], #0x2
    ldr h4, [x11], #0x2
    ldr h5, [x9], #0x2
    ldr q6, [x19, #0]
    ldr q7, [x19, #0x10]
    fmla v8.8h, v6.8h, v0.h[0]
    fmla v12.8h, v6.8h, v1.h[0]
    fmla v16.8h, v6.8h, v2.h[0]
    fmla v20.8h, v6.8h, v3.h[0]
    fmla v24.8h, v6.8h, v4.h[0]
    fmla v28.8h, v6.8h, v5.h[0]
    ldr q6, [x19, #0x20]
    fmla v9.8h, v7.8h, v0.h[0]
    fmla v13.8h, v7.8h, v1.h[0]
    fmla v17.8h, v7.8h, v2.h[0]
    fmla v21.8h, v7.8h, v3.h[0]
    fmla v25.8h, v7.8h, v4.h[0]
    fmla v29.8h, v7.8h, v5.h[0]
    ldr q7, [x19, #0x30]
    fmla v10.8h, v6.8h, v0.h[0]
    add x19, x19, #0x40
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
    cbnz x15, label_327
KAI_ASM_LABEL(label_328)  // Height 6: Multiply loop: No odd multiplies
    tbz x23, #3, label_329
    ldr x1, [x0, #0x10]
    add x22, x22, #0x1
    cmp x22, x1
    bne label_322
KAI_ASM_LABEL(label_329)  // Height 6: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x21, #0]
    add x7, x21, x1
    add x6, x7, x1
    prfm pstl1keep, [x7, #0]
    add x5, x6, x1
    prfm pstl1keep, [x6, #0]
    add x4, x5, x1
    prfm pstl1keep, [x5, #0]
    add x3, x4, x1
    prfm pstl1keep, [x4, #0]
    prfm pstl1keep, [x3, #0]
    tbz x23, #1, label_330
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v2.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v1.8h }, [x2]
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
KAI_ASM_LABEL(label_330)  // Height 6: No activation
    cmp x20, #0x20
    bge label_347
    tbz x20, #4, label_338
    st1 { v8.8h }, [x21], #0x10
    st1 { v9.8h }, [x21], #0x10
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
    tbz x20, #3, label_334
    st1 { v10.8h }, [x21], #0x10
    st1 { v14.8h }, [x7], #0x10
    st1 { v18.8h }, [x6], #0x10
    st1 { v22.8h }, [x5], #0x10
    st1 { v26.8h }, [x4], #0x10
    st1 { v30.8h }, [x3], #0x10
    tbz x20, #2, label_332
    str d11, [x21], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    str d23, [x5], #0x8
    str d27, [x4], #0x8
    str d31, [x3], #0x8
    tbz x20, #1, label_331
    st1 { v11.s }[2], [x21], #0x4
    st1 { v15.s }[2], [x7], #0x4
    st1 { v19.s }[2], [x6], #0x4
    st1 { v23.s }[2], [x5], #0x4
    st1 { v27.s }[2], [x4], #0x4
    st1 { v31.s }[2], [x3], #0x4
    tbz x20, #0, label_346
    st1 { v11.h }[6], [x21]
    st1 { v15.h }[6], [x7]
    st1 { v19.h }[6], [x6]
    st1 { v23.h }[6], [x5]
    st1 { v27.h }[6], [x4]
    st1 { v31.h }[6], [x3]
    b label_346
KAI_ASM_LABEL(label_331)  // Height 6: Partial direct writeback: partial_0_28
    tbz x20, #0, label_346
    st1 { v11.h }[4], [x21]
    st1 { v15.h }[4], [x7]
    st1 { v19.h }[4], [x6]
    st1 { v23.h }[4], [x5]
    st1 { v27.h }[4], [x4]
    st1 { v31.h }[4], [x3]
    b label_346
KAI_ASM_LABEL(label_332)  // Height 6: Partial direct writeback: partial_1_24
    tbz x20, #1, label_333
    str s11, [x21], #0x4
    str s15, [x7], #0x4
    str s19, [x6], #0x4
    str s23, [x5], #0x4
    str s27, [x4], #0x4
    str s31, [x3], #0x4
    tbz x20, #0, label_346
    st1 { v11.h }[2], [x21]
    st1 { v15.h }[2], [x7]
    st1 { v19.h }[2], [x6]
    st1 { v23.h }[2], [x5]
    st1 { v27.h }[2], [x4]
    st1 { v31.h }[2], [x3]
    b label_346
KAI_ASM_LABEL(label_333)  // Height 6: Partial direct writeback: partial_0_24
    tbz x20, #0, label_346
    str h11, [x21, #0]
    str h15, [x7, #0]
    str h19, [x6, #0]
    str h23, [x5, #0]
    str h27, [x4, #0]
    str h31, [x3, #0]
    b label_346
KAI_ASM_LABEL(label_334)  // Height 6: Partial direct writeback: partial_2_16
    tbz x20, #2, label_336
    str d10, [x21], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    str d22, [x5], #0x8
    str d26, [x4], #0x8
    str d30, [x3], #0x8
    tbz x20, #1, label_335
    st1 { v10.s }[2], [x21], #0x4
    st1 { v14.s }[2], [x7], #0x4
    st1 { v18.s }[2], [x6], #0x4
    st1 { v22.s }[2], [x5], #0x4
    st1 { v26.s }[2], [x4], #0x4
    st1 { v30.s }[2], [x3], #0x4
    tbz x20, #0, label_346
    st1 { v10.h }[6], [x21]
    st1 { v14.h }[6], [x7]
    st1 { v18.h }[6], [x6]
    st1 { v22.h }[6], [x5]
    st1 { v26.h }[6], [x4]
    st1 { v30.h }[6], [x3]
    b label_346
KAI_ASM_LABEL(label_335)  // Height 6: Partial direct writeback: partial_0_20
    tbz x20, #0, label_346
    st1 { v10.h }[4], [x21]
    st1 { v14.h }[4], [x7]
    st1 { v18.h }[4], [x6]
    st1 { v22.h }[4], [x5]
    st1 { v26.h }[4], [x4]
    st1 { v30.h }[4], [x3]
    b label_346
KAI_ASM_LABEL(label_336)  // Height 6: Partial direct writeback: partial_1_16
    tbz x20, #1, label_337
    str s10, [x21], #0x4
    str s14, [x7], #0x4
    str s18, [x6], #0x4
    str s22, [x5], #0x4
    str s26, [x4], #0x4
    str s30, [x3], #0x4
    tbz x20, #0, label_346
    st1 { v10.h }[2], [x21]
    st1 { v14.h }[2], [x7]
    st1 { v18.h }[2], [x6]
    st1 { v22.h }[2], [x5]
    st1 { v26.h }[2], [x4]
    st1 { v30.h }[2], [x3]
    b label_346
KAI_ASM_LABEL(label_337)  // Height 6: Partial direct writeback: partial_0_16
    tbz x20, #0, label_346
    str h10, [x21, #0]
    str h14, [x7, #0]
    str h18, [x6, #0]
    str h22, [x5, #0]
    str h26, [x4, #0]
    str h30, [x3, #0]
    b label_346
KAI_ASM_LABEL(label_338)  // Height 6: Partial direct writeback: partial_3_0
    tbz x20, #3, label_342
    st1 { v8.8h }, [x21], #0x10
    st1 { v12.8h }, [x7], #0x10
    st1 { v16.8h }, [x6], #0x10
    st1 { v20.8h }, [x5], #0x10
    st1 { v24.8h }, [x4], #0x10
    st1 { v28.8h }, [x3], #0x10
    tbz x20, #2, label_340
    str d9, [x21], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    str d25, [x4], #0x8
    str d29, [x3], #0x8
    tbz x20, #1, label_339
    st1 { v9.s }[2], [x21], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    st1 { v21.s }[2], [x5], #0x4
    st1 { v25.s }[2], [x4], #0x4
    st1 { v29.s }[2], [x3], #0x4
    tbz x20, #0, label_346
    st1 { v9.h }[6], [x21]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    st1 { v21.h }[6], [x5]
    st1 { v25.h }[6], [x4]
    st1 { v29.h }[6], [x3]
    b label_346
KAI_ASM_LABEL(label_339)  // Height 6: Partial direct writeback: partial_0_12
    tbz x20, #0, label_346
    st1 { v9.h }[4], [x21]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    st1 { v21.h }[4], [x5]
    st1 { v25.h }[4], [x4]
    st1 { v29.h }[4], [x3]
    b label_346
KAI_ASM_LABEL(label_340)  // Height 6: Partial direct writeback: partial_1_8
    tbz x20, #1, label_341
    str s9, [x21], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    str s21, [x5], #0x4
    str s25, [x4], #0x4
    str s29, [x3], #0x4
    tbz x20, #0, label_346
    st1 { v9.h }[2], [x21]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    st1 { v21.h }[2], [x5]
    st1 { v25.h }[2], [x4]
    st1 { v29.h }[2], [x3]
    b label_346
KAI_ASM_LABEL(label_341)  // Height 6: Partial direct writeback: partial_0_8
    tbz x20, #0, label_346
    str h9, [x21, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    str h21, [x5, #0]
    str h25, [x4, #0]
    str h29, [x3, #0]
    b label_346
KAI_ASM_LABEL(label_342)  // Height 6: Partial direct writeback: partial_2_0
    tbz x20, #2, label_344
    str d8, [x21], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    str d24, [x4], #0x8
    str d28, [x3], #0x8
    tbz x20, #1, label_343
    st1 { v8.s }[2], [x21], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    st1 { v20.s }[2], [x5], #0x4
    st1 { v24.s }[2], [x4], #0x4
    st1 { v28.s }[2], [x3], #0x4
    tbz x20, #0, label_346
    st1 { v8.h }[6], [x21]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    st1 { v20.h }[6], [x5]
    st1 { v24.h }[6], [x4]
    st1 { v28.h }[6], [x3]
    b label_346
KAI_ASM_LABEL(label_343)  // Height 6: Partial direct writeback: partial_0_4
    tbz x20, #0, label_346
    st1 { v8.h }[4], [x21]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    st1 { v20.h }[4], [x5]
    st1 { v24.h }[4], [x4]
    st1 { v28.h }[4], [x3]
    b label_346
KAI_ASM_LABEL(label_344)  // Height 6: Partial direct writeback: partial_1_0
    tbz x20, #1, label_345
    str s8, [x21], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    str s20, [x5], #0x4
    str s24, [x4], #0x4
    str s28, [x3], #0x4
    tbz x20, #0, label_346
    st1 { v8.h }[2], [x21]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    st1 { v20.h }[2], [x5]
    st1 { v24.h }[2], [x4]
    st1 { v28.h }[2], [x3]
    b label_346
KAI_ASM_LABEL(label_345)  // Height 6: Partial direct writeback: partial_0_0
    str h8, [x21, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
    str h20, [x5, #0]
    str h24, [x4, #0]
    str h28, [x3, #0]
KAI_ASM_LABEL(label_346)  // Height 6: Partial direct writeback: Done
    b label_348
KAI_ASM_LABEL(label_347)  // Height 6: Full writeback
    str q8, [x21, #0]
    str q9, [x21, #0x10]
    str q10, [x21, #0x20]
    str q11, [x21, #0x30]
    add x21, x21, #0x40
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
KAI_ASM_LABEL(label_348)  // Height 6: Writeback done
    subs x20, x20, #0x20
    bgt label_292
    add x25, x25, #0x6
    cmp x25, x24
    blt label_1
KAI_ASM_LABEL(label_349)  // Exit
    add SP, SP, #0x40
    ldp x21, x22, [sp, 16]
    ldp x23, x24, [sp, 32]
    ldr x25, [sp, 48]
    ldp d8, d9, [sp, 56]
    ldp d10, d11, [sp, 72]
    ldp d12, d13, [sp, 88]
    ldp d14, d15, [sp, 104]
    ldp x19, x20, [sp], 128
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_hybrid_fp16_mla_6x32_a55)

    KAI_ASM_END
