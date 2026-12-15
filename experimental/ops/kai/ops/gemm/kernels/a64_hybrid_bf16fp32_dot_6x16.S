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

    KAI_ASM_CODE(a64_hybrid_bf16fp32_dot_6x16)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_hybrid_bf16fp32_dot_6x16)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_hybrid_bf16fp32_dot_6x16)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_hybrid_bf16fp32_dot_6x16)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    mov x9, #0xff800000
    mov x8, #0x7f800000
    mov x7, #0x3f800000
    sub SP, SP, #0x40
    mov x16, #0
    ldr x6, [x0, #0x40]
    ldr w5, [x0, #0x94]
    ldr w1, [x0, #0xa8]
    ldr w3, [x0, #0xac]
    ldr w2, [x0, #0x90]
    ldr x4, [x0, #0x18]
    cmp x6, #0
    csel x5, x5, XZR, EQ
    ldr x15, [x0, #0]
    tst w5, #0x7fffffff
    cset x14, NE
    cmp x1, x9
    cset x1, NE
    cmp x3, x8
    cset x3, NE
    cmp x2, x7
    orr x14, x14, x1, LSL #1
    cset x2, NE
    cmp x4, #0
    cset x1, NE
    orr x14, x14, x3, LSL #1
    orr x14, x14, x2, LSL #1
    orr x14, x14, x1, LSL #3
KAI_ASM_LABEL(label_1)  // Row loop
    sub x1, x15, x16
    cmp x1, #0x6
    bge label_221
    cmp x1, #0x4
    bgt label_177
    beq label_133
    cmp x1, #0x2
    bgt label_89
    beq label_45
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
    ld1 { v0.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q0, [x1, #0]
    add x1, x1, #0x10
    bge label_3
KAI_ASM_LABEL(label_4)  // Height 1: Partial bias load: vector loop skip
    cbz x2, label_6
KAI_ASM_LABEL(label_5)  // Height 1: Partial bias load: element loop
    ldr s0, [x9], #0x4
    subs x2, x2, #0x1
    str s0, [x1, #0]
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
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    b label_22
KAI_ASM_LABEL(label_10)  // Height 1: no bias
    tbz x14, #0, label_21
    cmp x11, #0x10
    bge label_19
    tbz x11, #3, label_14
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v9.4s }, [x12], #0x10
    tbz x11, #2, label_12
    ld1 { v10.4s }, [x12], #0x10
    tbz x11, #1, label_11
    ldr d11, [x12], #0x8
    mov x1, #0x38
    tbz x11, #0, label_18
    ld1 { v11.s }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_11)  // Height 1: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_18
    ldr s11, [x12, #0]
    b label_18
KAI_ASM_LABEL(label_12)  // Height 1: Partial accumulate: partial_1_8
    tbz x11, #1, label_13
    ldr d10, [x12], #0x8
    mov x1, #0x28
    tbz x11, #0, label_18
    ld1 { v10.s }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_13)  // Height 1: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_18
    ldr s10, [x12, #0]
    b label_18
KAI_ASM_LABEL(label_14)  // Height 1: Partial accumulate: partial_2_0
    tbz x11, #2, label_16
    ld1 { v8.4s }, [x12], #0x10
    tbz x11, #1, label_15
    ldr d9, [x12], #0x8
    mov x1, #0x18
    tbz x11, #0, label_18
    ld1 { v9.s }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_15)  // Height 1: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_18
    ldr s9, [x12, #0]
    b label_18
KAI_ASM_LABEL(label_16)  // Height 1: Partial accumulate: partial_1_0
    tbz x11, #1, label_17
    ldr d8, [x12], #0x8
    mov x1, #0x8
    tbz x11, #0, label_18
    ld1 { v8.s }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_17)  // Height 1: Partial accumulate: partial_0_0
    ldr s8, [x12, #0]
    mov x1, #0
KAI_ASM_LABEL(label_18)  // Height 1: Partial accumulate: Done
    sub x12, x12, x1
    b label_20
KAI_ASM_LABEL(label_19)  // Height 1: full accumulate
    ldr q8, [x12, #0]
    ldr q9, [x12, #0x10]
    ldr q10, [x12, #0x20]
    ldr q11, [x12, #0x30]
KAI_ASM_LABEL(label_20)  // Height 1: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    b label_22
KAI_ASM_LABEL(label_21)  // Height 1: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
KAI_ASM_LABEL(label_22)  // Height 1: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_23
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    b label_25
KAI_ASM_LABEL(label_23)  // Height 1: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_24)  // Height 1: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    cbnz x13, label_25
    add x8, x8, x3, LSL #1
KAI_ASM_LABEL(label_25)  // Height 1: input setup done
    cmp x7, #0x8
    blt label_28
    ldr q0, [x8, #0]
    ldr q6, [x10, #0]
    cmp x7, #0x10
    ldr q7, [x10, #0x10]
    blt label_27
KAI_ASM_LABEL(label_26)  // Height 1: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    ldr q7, [x10, #0x30]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    cmp x7, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    ldr q0, [x8, #0]
    ldr q7, [x10, #0x10]
    bge label_26
KAI_ASM_LABEL(label_27)  // Height 1: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    ldr q7, [x10, #0x30]
    add x8, x8, #0x10
    sub x7, x7, #0x8
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
KAI_ASM_LABEL(label_28)  // Height 1: Multiply loop: Main loop skip
    cbz x7, label_32
    cmp x7, #0x2
    blt label_30
KAI_ASM_LABEL(label_29)  // Height 1: Multiply loop: Odd block loop
    ldr s0, [x8], #0x4
    ldr q6, [x10, #0]
    sub x7, x7, #0x2
    ldr q7, [x10, #0x10]
    cmp x7, #0x2
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    bge label_29
KAI_ASM_LABEL(label_30)  // Height 1: Multiply loop: Skip odd blocks
    cbz x7, label_32
    ldr h0, [x8, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
KAI_ASM_LABEL(label_32)  // Height 1: Multiply loop: No odd multiplies
    tbz x14, #3, label_33
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_24
KAI_ASM_LABEL(label_33)  // Height 1: no string loop
    prfm pstl1keep, [x12, #0]
    tbz x14, #1, label_34
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v2.4s
    fmul v9.4s, v9.4s, v2.4s
    fmul v10.4s, v10.4s, v2.4s
    fmul v11.4s, v11.4s, v2.4s
    fmin v8.4s, v8.4s, v1.4s
    fmin v9.4s, v9.4s, v1.4s
    fmin v10.4s, v10.4s, v1.4s
    fmin v11.4s, v11.4s, v1.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
KAI_ASM_LABEL(label_34)  // Height 1: No activation
    cmp x11, #0x10
    bge label_43
    tbz x11, #3, label_38
    st1 { v8.4s }, [x12], #0x10
    st1 { v9.4s }, [x12], #0x10
    tbz x11, #2, label_36
    st1 { v10.4s }, [x12], #0x10
    tbz x11, #1, label_35
    str d11, [x12], #0x8
    tbz x11, #0, label_42
    st1 { v11.s }[2], [x12]
    b label_42
KAI_ASM_LABEL(label_35)  // Height 1: Partial direct writeback: partial_0_12
    tbz x11, #0, label_42
    str s11, [x12, #0]
    b label_42
KAI_ASM_LABEL(label_36)  // Height 1: Partial direct writeback: partial_1_8
    tbz x11, #1, label_37
    str d10, [x12], #0x8
    tbz x11, #0, label_42
    st1 { v10.s }[2], [x12]
    b label_42
KAI_ASM_LABEL(label_37)  // Height 1: Partial direct writeback: partial_0_8
    tbz x11, #0, label_42
    str s10, [x12, #0]
    b label_42
KAI_ASM_LABEL(label_38)  // Height 1: Partial direct writeback: partial_2_0
    tbz x11, #2, label_40
    st1 { v8.4s }, [x12], #0x10
    tbz x11, #1, label_39
    str d9, [x12], #0x8
    tbz x11, #0, label_42
    st1 { v9.s }[2], [x12]
    b label_42
KAI_ASM_LABEL(label_39)  // Height 1: Partial direct writeback: partial_0_4
    tbz x11, #0, label_42
    str s9, [x12, #0]
    b label_42
KAI_ASM_LABEL(label_40)  // Height 1: Partial direct writeback: partial_1_0
    tbz x11, #1, label_41
    str d8, [x12], #0x8
    tbz x11, #0, label_42
    st1 { v8.s }[2], [x12]
    b label_42
KAI_ASM_LABEL(label_41)  // Height 1: Partial direct writeback: partial_0_0
    str s8, [x12, #0]
KAI_ASM_LABEL(label_42)  // Height 1: Partial direct writeback: Done
    b label_44
KAI_ASM_LABEL(label_43)  // Height 1: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    str q10, [x12, #0x20]
    str q11, [x12, #0x30]
    add x12, x12, #0x40
KAI_ASM_LABEL(label_44)  // Height 1: Writeback done
    subs x11, x11, #0x10
    bgt label_2
    b label_265
KAI_ASM_LABEL(label_45)  // Height 2
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_46)  // Height 2: Column loop
    cbz x9, label_54
    cmp x11, #0x10
    bge label_52
    cbnz x16, label_51
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_48
KAI_ASM_LABEL(label_47)  // Height 2: Partial bias load: vector loop
    ld1 { v0.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q0, [x1, #0]
    add x1, x1, #0x10
    bge label_47
KAI_ASM_LABEL(label_48)  // Height 2: Partial bias load: vector loop skip
    cbz x2, label_50
KAI_ASM_LABEL(label_49)  // Height 2: Partial bias load: element loop
    ldr s0, [x9], #0x4
    subs x2, x2, #0x1
    str s0, [x1, #0]
    add x1, x1, #0x4
    bgt label_49
KAI_ASM_LABEL(label_50)  // Height 2: Partial bias load: element loop skip
KAI_ASM_LABEL(label_51)  // Height 2: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_53
KAI_ASM_LABEL(label_52)  // Height 2: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_53)  // Height 2: bias load done
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    b label_66
KAI_ASM_LABEL(label_54)  // Height 2: no bias
    tbz x14, #0, label_65
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    bge label_63
    tbz x11, #3, label_58
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v13.4s }, [x7], #0x10
    tbz x11, #2, label_56
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v14.4s }, [x7], #0x10
    tbz x11, #1, label_55
    ldr d11, [x12], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    tbz x11, #0, label_62
    ld1 { v11.s }[2], [x12]
    ld1 { v15.s }[2], [x7]
    b label_62
KAI_ASM_LABEL(label_55)  // Height 2: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_62
    ldr s11, [x12, #0]
    ldr s15, [x7, #0]
    b label_62
KAI_ASM_LABEL(label_56)  // Height 2: Partial accumulate: partial_1_8
    tbz x11, #1, label_57
    ldr d10, [x12], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    tbz x11, #0, label_62
    ld1 { v10.s }[2], [x12]
    ld1 { v14.s }[2], [x7]
    b label_62
KAI_ASM_LABEL(label_57)  // Height 2: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_62
    ldr s10, [x12, #0]
    ldr s14, [x7, #0]
    b label_62
KAI_ASM_LABEL(label_58)  // Height 2: Partial accumulate: partial_2_0
    tbz x11, #2, label_60
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    tbz x11, #1, label_59
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    tbz x11, #0, label_62
    ld1 { v9.s }[2], [x12]
    ld1 { v13.s }[2], [x7]
    b label_62
KAI_ASM_LABEL(label_59)  // Height 2: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_62
    ldr s9, [x12, #0]
    ldr s13, [x7, #0]
    b label_62
KAI_ASM_LABEL(label_60)  // Height 2: Partial accumulate: partial_1_0
    tbz x11, #1, label_61
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    tbz x11, #0, label_62
    ld1 { v8.s }[2], [x12]
    ld1 { v12.s }[2], [x7]
    b label_62
KAI_ASM_LABEL(label_61)  // Height 2: Partial accumulate: partial_0_0
    ldr s8, [x12, #0]
    ldr s12, [x7, #0]
    mov x1, #0
KAI_ASM_LABEL(label_62)  // Height 2: Partial accumulate: Done
    sub x12, x12, x1
    b label_64
KAI_ASM_LABEL(label_63)  // Height 2: full accumulate
    ldr q8, [x12, #0]
    ldr q9, [x12, #0x10]
    ldr q10, [x12, #0x20]
    ldr q11, [x12, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
KAI_ASM_LABEL(label_64)  // Height 2: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    b label_66
KAI_ASM_LABEL(label_65)  // Height 2: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
KAI_ASM_LABEL(label_66)  // Height 2: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_67
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    b label_69
KAI_ASM_LABEL(label_67)  // Height 2: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_68)  // Height 2: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    cbnz x13, label_69
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
KAI_ASM_LABEL(label_69)  // Height 2: input setup done
    cmp x7, #0x8
    blt label_72
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_71
KAI_ASM_LABEL(label_70)  // Height 2: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    ldr q6, [x10, #0x20]
    sub x7, x7, #0x8
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    ldr q7, [x10, #0x30]
    add x8, x8, #0x10
    add x6, x6, #0x10
    cmp x7, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    ldr q6, [x10, #0x40]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
    ldr q1, [x6, #0]
    ldr q7, [x10, #0x10]
    bge label_70
KAI_ASM_LABEL(label_71)  // Height 2: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    ldr q6, [x10, #0x20]
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    ldr q7, [x10, #0x30]
    add x6, x6, #0x10
    sub x7, x7, #0x8
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
KAI_ASM_LABEL(label_72)  // Height 2: Multiply loop: Main loop skip
    cbz x7, label_76
    cmp x7, #0x2
    blt label_74
KAI_ASM_LABEL(label_73)  // Height 2: Multiply loop: Odd block loop
    ldr s0, [x8], #0x4
    ldr s1, [x6], #0x4
    sub x7, x7, #0x2
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    cmp x7, #0x2
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    bge label_73
KAI_ASM_LABEL(label_74)  // Height 2: Multiply loop: Skip odd blocks
    cbz x7, label_76
    ldr h0, [x8, #0]
    ldr h1, [x6, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
KAI_ASM_LABEL(label_76)  // Height 2: Multiply loop: No odd multiplies
    tbz x14, #3, label_77
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_68
KAI_ASM_LABEL(label_77)  // Height 2: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x12, #0]
    add x7, x12, x1
    prfm pstl1keep, [x7, #0]
    tbz x14, #1, label_78
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v2.4s
    fmul v9.4s, v9.4s, v2.4s
    fmul v10.4s, v10.4s, v2.4s
    fmul v11.4s, v11.4s, v2.4s
    fmul v12.4s, v12.4s, v2.4s
    fmul v13.4s, v13.4s, v2.4s
    fmul v14.4s, v14.4s, v2.4s
    fmul v15.4s, v15.4s, v2.4s
    fmin v8.4s, v8.4s, v1.4s
    fmin v9.4s, v9.4s, v1.4s
    fmin v10.4s, v10.4s, v1.4s
    fmin v11.4s, v11.4s, v1.4s
    fmin v12.4s, v12.4s, v1.4s
    fmin v13.4s, v13.4s, v1.4s
    fmin v14.4s, v14.4s, v1.4s
    fmin v15.4s, v15.4s, v1.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
    fmax v12.4s, v12.4s, v0.4s
    fmax v13.4s, v13.4s, v0.4s
    fmax v14.4s, v14.4s, v0.4s
    fmax v15.4s, v15.4s, v0.4s
KAI_ASM_LABEL(label_78)  // Height 2: No activation
    cmp x11, #0x10
    bge label_87
    tbz x11, #3, label_82
    st1 { v8.4s }, [x12], #0x10
    st1 { v9.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v13.4s }, [x7], #0x10
    tbz x11, #2, label_80
    st1 { v10.4s }, [x12], #0x10
    st1 { v14.4s }, [x7], #0x10
    tbz x11, #1, label_79
    str d11, [x12], #0x8
    str d15, [x7], #0x8
    tbz x11, #0, label_86
    st1 { v11.s }[2], [x12]
    st1 { v15.s }[2], [x7]
    b label_86
KAI_ASM_LABEL(label_79)  // Height 2: Partial direct writeback: partial_0_12
    tbz x11, #0, label_86
    str s11, [x12, #0]
    str s15, [x7, #0]
    b label_86
KAI_ASM_LABEL(label_80)  // Height 2: Partial direct writeback: partial_1_8
    tbz x11, #1, label_81
    str d10, [x12], #0x8
    str d14, [x7], #0x8
    tbz x11, #0, label_86
    st1 { v10.s }[2], [x12]
    st1 { v14.s }[2], [x7]
    b label_86
KAI_ASM_LABEL(label_81)  // Height 2: Partial direct writeback: partial_0_8
    tbz x11, #0, label_86
    str s10, [x12, #0]
    str s14, [x7, #0]
    b label_86
KAI_ASM_LABEL(label_82)  // Height 2: Partial direct writeback: partial_2_0
    tbz x11, #2, label_84
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    tbz x11, #1, label_83
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    tbz x11, #0, label_86
    st1 { v9.s }[2], [x12]
    st1 { v13.s }[2], [x7]
    b label_86
KAI_ASM_LABEL(label_83)  // Height 2: Partial direct writeback: partial_0_4
    tbz x11, #0, label_86
    str s9, [x12, #0]
    str s13, [x7, #0]
    b label_86
KAI_ASM_LABEL(label_84)  // Height 2: Partial direct writeback: partial_1_0
    tbz x11, #1, label_85
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    tbz x11, #0, label_86
    st1 { v8.s }[2], [x12]
    st1 { v12.s }[2], [x7]
    b label_86
KAI_ASM_LABEL(label_85)  // Height 2: Partial direct writeback: partial_0_0
    str s8, [x12, #0]
    str s12, [x7, #0]
KAI_ASM_LABEL(label_86)  // Height 2: Partial direct writeback: Done
    b label_88
KAI_ASM_LABEL(label_87)  // Height 2: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    str q10, [x12, #0x20]
    str q11, [x12, #0x30]
    add x12, x12, #0x40
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q14, [x7, #0x20]
    str q15, [x7, #0x30]
KAI_ASM_LABEL(label_88)  // Height 2: Writeback done
    subs x11, x11, #0x10
    bgt label_46
    b label_265
KAI_ASM_LABEL(label_89)  // Height 3
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_90)  // Height 3: Column loop
    cbz x9, label_98
    cmp x11, #0x10
    bge label_96
    cbnz x16, label_95
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_92
KAI_ASM_LABEL(label_91)  // Height 3: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_91
KAI_ASM_LABEL(label_92)  // Height 3: Partial bias load: vector loop skip
    cbz x2, label_94
KAI_ASM_LABEL(label_93)  // Height 3: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_93
KAI_ASM_LABEL(label_94)  // Height 3: Partial bias load: element loop skip
KAI_ASM_LABEL(label_95)  // Height 3: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_97
KAI_ASM_LABEL(label_96)  // Height 3: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_97)  // Height 3: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    b label_110
KAI_ASM_LABEL(label_98)  // Height 3: no bias
    tbz x14, #0, label_109
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    add x6, x7, x1
    bge label_107
    tbz x11, #3, label_102
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v13.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    tbz x11, #2, label_100
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v14.4s }, [x7], #0x10
    ld1 { v18.4s }, [x6], #0x10
    tbz x11, #1, label_99
    ldr d11, [x12], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    ldr d19, [x6], #0x8
    tbz x11, #0, label_106
    ld1 { v11.s }[2], [x12]
    ld1 { v15.s }[2], [x7]
    ld1 { v19.s }[2], [x6]
    b label_106
KAI_ASM_LABEL(label_99)  // Height 3: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_106
    ldr s11, [x12, #0]
    ldr s15, [x7, #0]
    ldr s19, [x6, #0]
    b label_106
KAI_ASM_LABEL(label_100)  // Height 3: Partial accumulate: partial_1_8
    tbz x11, #1, label_101
    ldr d10, [x12], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    ldr d18, [x6], #0x8
    tbz x11, #0, label_106
    ld1 { v10.s }[2], [x12]
    ld1 { v14.s }[2], [x7]
    ld1 { v18.s }[2], [x6]
    b label_106
KAI_ASM_LABEL(label_101)  // Height 3: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_106
    ldr s10, [x12, #0]
    ldr s14, [x7, #0]
    ldr s18, [x6, #0]
    b label_106
KAI_ASM_LABEL(label_102)  // Height 3: Partial accumulate: partial_2_0
    tbz x11, #2, label_104
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    tbz x11, #1, label_103
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    ldr d17, [x6], #0x8
    tbz x11, #0, label_106
    ld1 { v9.s }[2], [x12]
    ld1 { v13.s }[2], [x7]
    ld1 { v17.s }[2], [x6]
    b label_106
KAI_ASM_LABEL(label_103)  // Height 3: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_106
    ldr s9, [x12, #0]
    ldr s13, [x7, #0]
    ldr s17, [x6, #0]
    b label_106
KAI_ASM_LABEL(label_104)  // Height 3: Partial accumulate: partial_1_0
    tbz x11, #1, label_105
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    ldr d16, [x6], #0x8
    tbz x11, #0, label_106
    ld1 { v8.s }[2], [x12]
    ld1 { v12.s }[2], [x7]
    ld1 { v16.s }[2], [x6]
    b label_106
KAI_ASM_LABEL(label_105)  // Height 3: Partial accumulate: partial_0_0
    ldr s8, [x12, #0]
    ldr s12, [x7, #0]
    mov x1, #0
    ldr s16, [x6, #0]
KAI_ASM_LABEL(label_106)  // Height 3: Partial accumulate: Done
    sub x12, x12, x1
    b label_108
KAI_ASM_LABEL(label_107)  // Height 3: full accumulate
    ldr q8, [x12, #0]
    ldr q9, [x12, #0x10]
    ldr q10, [x12, #0x20]
    ldr q11, [x12, #0x30]
    ldr q12, [x7, #0]
    ldr q13, [x7, #0x10]
    ldr q14, [x7, #0x20]
    ldr q15, [x7, #0x30]
    ldr q16, [x6, #0]
    ldr q17, [x6, #0x10]
    ldr q18, [x6, #0x20]
    ldr q19, [x6, #0x30]
KAI_ASM_LABEL(label_108)  // Height 3: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    b label_110
KAI_ASM_LABEL(label_109)  // Height 3: no accumulate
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
KAI_ASM_LABEL(label_110)  // Height 3: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_111
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    b label_113
KAI_ASM_LABEL(label_111)  // Height 3: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_112)  // Height 3: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    cbnz x13, label_113
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
KAI_ASM_LABEL(label_113)  // Height 3: input setup done
    cmp x7, #0x8
    blt label_116
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_115
KAI_ASM_LABEL(label_114)  // Height 3: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    ldr q7, [x10, #0x30]
    add x5, x5, #0x10
    cmp x7, #0x10
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    ldr q6, [x10, #0x40]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d0)  // bfdot v16.4s, v6.8h, v2.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f1)  // bfdot v17.4s, v7.8h, v2.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d2)  // bfdot v18.4s, v6.8h, v2.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f3)  // bfdot v19.4s, v7.8h, v2.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d0)  // bfdot v16.4s, v6.8h, v2.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f1)  // bfdot v17.4s, v7.8h, v2.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d2)  // bfdot v18.4s, v6.8h, v2.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f3)  // bfdot v19.4s, v7.8h, v2.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d0)  // bfdot v16.4s, v6.8h, v2.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f1)  // bfdot v17.4s, v7.8h, v2.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d2)  // bfdot v18.4s, v6.8h, v2.h[3]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
    ldr q1, [x6, #0]
    KAI_ASM_INST(0x4f62f8f3)  // bfdot v19.4s, v7.8h, v2.h[3]
    ldr q2, [x5, #0]
    ldr q7, [x10, #0x10]
    bge label_114
KAI_ASM_LABEL(label_115)  // Height 3: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    add x5, x5, #0x10
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    ldr q7, [x10, #0x30]
    sub x7, x7, #0x8
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    ldr q6, [x10, #0x40]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d0)  // bfdot v16.4s, v6.8h, v2.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f1)  // bfdot v17.4s, v7.8h, v2.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d2)  // bfdot v18.4s, v6.8h, v2.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f3)  // bfdot v19.4s, v7.8h, v2.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d0)  // bfdot v16.4s, v6.8h, v2.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f1)  // bfdot v17.4s, v7.8h, v2.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d2)  // bfdot v18.4s, v6.8h, v2.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f3)  // bfdot v19.4s, v7.8h, v2.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d0)  // bfdot v16.4s, v6.8h, v2.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f1)  // bfdot v17.4s, v7.8h, v2.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d2)  // bfdot v18.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f3)  // bfdot v19.4s, v7.8h, v2.h[3]
KAI_ASM_LABEL(label_116)  // Height 3: Multiply loop: Main loop skip
    cbz x7, label_120
    cmp x7, #0x2
    blt label_118
KAI_ASM_LABEL(label_117)  // Height 3: Multiply loop: Odd block loop
    ldr s0, [x8], #0x4
    ldr s1, [x6], #0x4
    sub x7, x7, #0x2
    ldr s2, [x5], #0x4
    ldr q6, [x10, #0]
    cmp x7, #0x2
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    bge label_117
KAI_ASM_LABEL(label_118)  // Height 3: Multiply loop: Skip odd blocks
    cbz x7, label_120
    ldr h0, [x8, #0]
    ldr h1, [x6, #0]
    ldr h2, [x5, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
KAI_ASM_LABEL(label_120)  // Height 3: Multiply loop: No odd multiplies
    tbz x14, #3, label_121
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_112
KAI_ASM_LABEL(label_121)  // Height 3: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x12, #0]
    add x7, x12, x1
    prfm pstl1keep, [x7, #0]
    add x6, x7, x1
    prfm pstl1keep, [x6, #0]
    tbz x14, #1, label_122
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v2.4s
    fmul v9.4s, v9.4s, v2.4s
    fmul v10.4s, v10.4s, v2.4s
    fmul v11.4s, v11.4s, v2.4s
    fmul v12.4s, v12.4s, v2.4s
    fmul v13.4s, v13.4s, v2.4s
    fmul v14.4s, v14.4s, v2.4s
    fmul v15.4s, v15.4s, v2.4s
    fmul v16.4s, v16.4s, v2.4s
    fmul v17.4s, v17.4s, v2.4s
    fmul v18.4s, v18.4s, v2.4s
    fmul v19.4s, v19.4s, v2.4s
    fmin v8.4s, v8.4s, v1.4s
    fmin v9.4s, v9.4s, v1.4s
    fmin v10.4s, v10.4s, v1.4s
    fmin v11.4s, v11.4s, v1.4s
    fmin v12.4s, v12.4s, v1.4s
    fmin v13.4s, v13.4s, v1.4s
    fmin v14.4s, v14.4s, v1.4s
    fmin v15.4s, v15.4s, v1.4s
    fmin v16.4s, v16.4s, v1.4s
    fmin v17.4s, v17.4s, v1.4s
    fmin v18.4s, v18.4s, v1.4s
    fmin v19.4s, v19.4s, v1.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
    fmax v12.4s, v12.4s, v0.4s
    fmax v13.4s, v13.4s, v0.4s
    fmax v14.4s, v14.4s, v0.4s
    fmax v15.4s, v15.4s, v0.4s
    fmax v16.4s, v16.4s, v0.4s
    fmax v17.4s, v17.4s, v0.4s
    fmax v18.4s, v18.4s, v0.4s
    fmax v19.4s, v19.4s, v0.4s
KAI_ASM_LABEL(label_122)  // Height 3: No activation
    cmp x11, #0x10
    bge label_131
    tbz x11, #3, label_126
    st1 { v8.4s }, [x12], #0x10
    st1 { v9.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v13.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v17.4s }, [x6], #0x10
    tbz x11, #2, label_124
    st1 { v10.4s }, [x12], #0x10
    st1 { v14.4s }, [x7], #0x10
    st1 { v18.4s }, [x6], #0x10
    tbz x11, #1, label_123
    str d11, [x12], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    tbz x11, #0, label_130
    st1 { v11.s }[2], [x12]
    st1 { v15.s }[2], [x7]
    st1 { v19.s }[2], [x6]
    b label_130
KAI_ASM_LABEL(label_123)  // Height 3: Partial direct writeback: partial_0_12
    tbz x11, #0, label_130
    str s11, [x12, #0]
    str s15, [x7, #0]
    str s19, [x6, #0]
    b label_130
KAI_ASM_LABEL(label_124)  // Height 3: Partial direct writeback: partial_1_8
    tbz x11, #1, label_125
    str d10, [x12], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    tbz x11, #0, label_130
    st1 { v10.s }[2], [x12]
    st1 { v14.s }[2], [x7]
    st1 { v18.s }[2], [x6]
    b label_130
KAI_ASM_LABEL(label_125)  // Height 3: Partial direct writeback: partial_0_8
    tbz x11, #0, label_130
    str s10, [x12, #0]
    str s14, [x7, #0]
    str s18, [x6, #0]
    b label_130
KAI_ASM_LABEL(label_126)  // Height 3: Partial direct writeback: partial_2_0
    tbz x11, #2, label_128
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    tbz x11, #1, label_127
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    tbz x11, #0, label_130
    st1 { v9.s }[2], [x12]
    st1 { v13.s }[2], [x7]
    st1 { v17.s }[2], [x6]
    b label_130
KAI_ASM_LABEL(label_127)  // Height 3: Partial direct writeback: partial_0_4
    tbz x11, #0, label_130
    str s9, [x12, #0]
    str s13, [x7, #0]
    str s17, [x6, #0]
    b label_130
KAI_ASM_LABEL(label_128)  // Height 3: Partial direct writeback: partial_1_0
    tbz x11, #1, label_129
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    tbz x11, #0, label_130
    st1 { v8.s }[2], [x12]
    st1 { v12.s }[2], [x7]
    st1 { v16.s }[2], [x6]
    b label_130
KAI_ASM_LABEL(label_129)  // Height 3: Partial direct writeback: partial_0_0
    str s8, [x12, #0]
    str s12, [x7, #0]
    str s16, [x6, #0]
KAI_ASM_LABEL(label_130)  // Height 3: Partial direct writeback: Done
    b label_132
KAI_ASM_LABEL(label_131)  // Height 3: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    str q10, [x12, #0x20]
    str q11, [x12, #0x30]
    add x12, x12, #0x40
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q14, [x7, #0x20]
    str q15, [x7, #0x30]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q18, [x6, #0x20]
    str q19, [x6, #0x30]
KAI_ASM_LABEL(label_132)  // Height 3: Writeback done
    subs x11, x11, #0x10
    bgt label_90
    b label_265
KAI_ASM_LABEL(label_133)  // Height 4
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_134)  // Height 4: Column loop
    cbz x9, label_142
    cmp x11, #0x10
    bge label_140
    cbnz x16, label_139
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_136
KAI_ASM_LABEL(label_135)  // Height 4: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_135
KAI_ASM_LABEL(label_136)  // Height 4: Partial bias load: vector loop skip
    cbz x2, label_138
KAI_ASM_LABEL(label_137)  // Height 4: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_137
KAI_ASM_LABEL(label_138)  // Height 4: Partial bias load: element loop skip
KAI_ASM_LABEL(label_139)  // Height 4: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_141
KAI_ASM_LABEL(label_140)  // Height 4: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_141)  // Height 4: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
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
    b label_154
KAI_ASM_LABEL(label_142)  // Height 4: no bias
    tbz x14, #0, label_153
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    add x6, x7, x1
    add x5, x6, x1
    bge label_151
    tbz x11, #3, label_146
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v13.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v21.4s }, [x5], #0x10
    tbz x11, #2, label_144
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v14.4s }, [x7], #0x10
    ld1 { v18.4s }, [x6], #0x10
    ld1 { v22.4s }, [x5], #0x10
    tbz x11, #1, label_143
    ldr d11, [x12], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    ldr d19, [x6], #0x8
    ldr d23, [x5], #0x8
    tbz x11, #0, label_150
    ld1 { v11.s }[2], [x12]
    ld1 { v15.s }[2], [x7]
    ld1 { v19.s }[2], [x6]
    ld1 { v23.s }[2], [x5]
    b label_150
KAI_ASM_LABEL(label_143)  // Height 4: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_150
    ldr s11, [x12, #0]
    ldr s15, [x7, #0]
    ldr s19, [x6, #0]
    ldr s23, [x5, #0]
    b label_150
KAI_ASM_LABEL(label_144)  // Height 4: Partial accumulate: partial_1_8
    tbz x11, #1, label_145
    ldr d10, [x12], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    ldr d18, [x6], #0x8
    ldr d22, [x5], #0x8
    tbz x11, #0, label_150
    ld1 { v10.s }[2], [x12]
    ld1 { v14.s }[2], [x7]
    ld1 { v18.s }[2], [x6]
    ld1 { v22.s }[2], [x5]
    b label_150
KAI_ASM_LABEL(label_145)  // Height 4: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_150
    ldr s10, [x12, #0]
    ldr s14, [x7, #0]
    ldr s18, [x6, #0]
    ldr s22, [x5, #0]
    b label_150
KAI_ASM_LABEL(label_146)  // Height 4: Partial accumulate: partial_2_0
    tbz x11, #2, label_148
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    tbz x11, #1, label_147
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    tbz x11, #0, label_150
    ld1 { v9.s }[2], [x12]
    ld1 { v13.s }[2], [x7]
    ld1 { v17.s }[2], [x6]
    ld1 { v21.s }[2], [x5]
    b label_150
KAI_ASM_LABEL(label_147)  // Height 4: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_150
    ldr s9, [x12, #0]
    ldr s13, [x7, #0]
    ldr s17, [x6, #0]
    ldr s21, [x5, #0]
    b label_150
KAI_ASM_LABEL(label_148)  // Height 4: Partial accumulate: partial_1_0
    tbz x11, #1, label_149
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    tbz x11, #0, label_150
    ld1 { v8.s }[2], [x12]
    ld1 { v12.s }[2], [x7]
    ld1 { v16.s }[2], [x6]
    ld1 { v20.s }[2], [x5]
    b label_150
KAI_ASM_LABEL(label_149)  // Height 4: Partial accumulate: partial_0_0
    ldr s8, [x12, #0]
    ldr s12, [x7, #0]
    mov x1, #0
    ldr s16, [x6, #0]
    ldr s20, [x5, #0]
KAI_ASM_LABEL(label_150)  // Height 4: Partial accumulate: Done
    sub x12, x12, x1
    b label_152
KAI_ASM_LABEL(label_151)  // Height 4: full accumulate
    ldr q8, [x12, #0]
    ldr q9, [x12, #0x10]
    ldr q10, [x12, #0x20]
    ldr q11, [x12, #0x30]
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
KAI_ASM_LABEL(label_152)  // Height 4: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    b label_154
KAI_ASM_LABEL(label_153)  // Height 4: no accumulate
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
KAI_ASM_LABEL(label_154)  // Height 4: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_155
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    b label_157
KAI_ASM_LABEL(label_155)  // Height 4: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_156)  // Height 4: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    cbnz x13, label_157
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
    add x4, x4, x3, LSL #1
KAI_ASM_LABEL(label_157)  // Height 4: input setup done
    cmp x7, #0x8
    blt label_160
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q3, [x4, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_159
KAI_ASM_LABEL(label_158)  // Height 4: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    ldr q6, [x10, #0x20]
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    add x5, x5, #0x10
    add x4, x4, #0x10
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    ldr q7, [x10, #0x30]
    cmp x7, #0x10
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    ldr q6, [x10, #0x40]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d0)  // bfdot v16.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d4)  // bfdot v20.4s, v6.8h, v3.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f1)  // bfdot v17.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f5)  // bfdot v21.4s, v7.8h, v3.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d2)  // bfdot v18.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d6)  // bfdot v22.4s, v6.8h, v3.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f3)  // bfdot v19.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f7)  // bfdot v23.4s, v7.8h, v3.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d0)  // bfdot v16.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d4)  // bfdot v20.4s, v6.8h, v3.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f1)  // bfdot v17.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f5)  // bfdot v21.4s, v7.8h, v3.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d2)  // bfdot v18.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d6)  // bfdot v22.4s, v6.8h, v3.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f3)  // bfdot v19.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f7)  // bfdot v23.4s, v7.8h, v3.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d0)  // bfdot v16.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d4)  // bfdot v20.4s, v6.8h, v3.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f1)  // bfdot v17.4s, v7.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8f5)  // bfdot v21.4s, v7.8h, v3.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d2)  // bfdot v18.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d6)  // bfdot v22.4s, v6.8h, v3.h[3]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
    ldr q1, [x6, #0]
    KAI_ASM_INST(0x4f62f8f3)  // bfdot v19.4s, v7.8h, v2.h[3]
    ldr q2, [x5, #0]
    KAI_ASM_INST(0x4f63f8f7)  // bfdot v23.4s, v7.8h, v3.h[3]
    ldr q3, [x4, #0]
    ldr q7, [x10, #0x10]
    bge label_158
KAI_ASM_LABEL(label_159)  // Height 4: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    ldr q6, [x10, #0x20]
    add x5, x5, #0x10
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    add x4, x4, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    ldr q7, [x10, #0x30]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    ldr q6, [x10, #0x40]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d0)  // bfdot v16.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d4)  // bfdot v20.4s, v6.8h, v3.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f1)  // bfdot v17.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f5)  // bfdot v21.4s, v7.8h, v3.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d2)  // bfdot v18.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d6)  // bfdot v22.4s, v6.8h, v3.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f3)  // bfdot v19.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f7)  // bfdot v23.4s, v7.8h, v3.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d0)  // bfdot v16.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d4)  // bfdot v20.4s, v6.8h, v3.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f1)  // bfdot v17.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f5)  // bfdot v21.4s, v7.8h, v3.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d2)  // bfdot v18.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d6)  // bfdot v22.4s, v6.8h, v3.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f3)  // bfdot v19.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f7)  // bfdot v23.4s, v7.8h, v3.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d0)  // bfdot v16.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d4)  // bfdot v20.4s, v6.8h, v3.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f1)  // bfdot v17.4s, v7.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8f5)  // bfdot v21.4s, v7.8h, v3.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d2)  // bfdot v18.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d6)  // bfdot v22.4s, v6.8h, v3.h[3]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f3)  // bfdot v19.4s, v7.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8f7)  // bfdot v23.4s, v7.8h, v3.h[3]
KAI_ASM_LABEL(label_160)  // Height 4: Multiply loop: Main loop skip
    cbz x7, label_164
    cmp x7, #0x2
    blt label_162
KAI_ASM_LABEL(label_161)  // Height 4: Multiply loop: Odd block loop
    ldr s0, [x8], #0x4
    ldr s1, [x6], #0x4
    sub x7, x7, #0x2
    ldr s2, [x5], #0x4
    ldr s3, [x4], #0x4
    cmp x7, #0x2
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    bge label_161
KAI_ASM_LABEL(label_162)  // Height 4: Multiply loop: Skip odd blocks
    cbz x7, label_164
    ldr h0, [x8, #0]
    ldr h1, [x6, #0]
    ldr h2, [x5, #0]
    ldr h3, [x4, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
KAI_ASM_LABEL(label_164)  // Height 4: Multiply loop: No odd multiplies
    tbz x14, #3, label_165
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_156
KAI_ASM_LABEL(label_165)  // Height 4: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x12, #0]
    add x7, x12, x1
    prfm pstl1keep, [x7, #0]
    add x6, x7, x1
    prfm pstl1keep, [x6, #0]
    add x5, x6, x1
    prfm pstl1keep, [x5, #0]
    tbz x14, #1, label_166
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v2.4s
    fmul v9.4s, v9.4s, v2.4s
    fmul v10.4s, v10.4s, v2.4s
    fmul v11.4s, v11.4s, v2.4s
    fmul v12.4s, v12.4s, v2.4s
    fmul v13.4s, v13.4s, v2.4s
    fmul v14.4s, v14.4s, v2.4s
    fmul v15.4s, v15.4s, v2.4s
    fmul v16.4s, v16.4s, v2.4s
    fmul v17.4s, v17.4s, v2.4s
    fmul v18.4s, v18.4s, v2.4s
    fmul v19.4s, v19.4s, v2.4s
    fmul v20.4s, v20.4s, v2.4s
    fmul v21.4s, v21.4s, v2.4s
    fmul v22.4s, v22.4s, v2.4s
    fmul v23.4s, v23.4s, v2.4s
    fmin v8.4s, v8.4s, v1.4s
    fmin v9.4s, v9.4s, v1.4s
    fmin v10.4s, v10.4s, v1.4s
    fmin v11.4s, v11.4s, v1.4s
    fmin v12.4s, v12.4s, v1.4s
    fmin v13.4s, v13.4s, v1.4s
    fmin v14.4s, v14.4s, v1.4s
    fmin v15.4s, v15.4s, v1.4s
    fmin v16.4s, v16.4s, v1.4s
    fmin v17.4s, v17.4s, v1.4s
    fmin v18.4s, v18.4s, v1.4s
    fmin v19.4s, v19.4s, v1.4s
    fmin v20.4s, v20.4s, v1.4s
    fmin v21.4s, v21.4s, v1.4s
    fmin v22.4s, v22.4s, v1.4s
    fmin v23.4s, v23.4s, v1.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
    fmax v12.4s, v12.4s, v0.4s
    fmax v13.4s, v13.4s, v0.4s
    fmax v14.4s, v14.4s, v0.4s
    fmax v15.4s, v15.4s, v0.4s
    fmax v16.4s, v16.4s, v0.4s
    fmax v17.4s, v17.4s, v0.4s
    fmax v18.4s, v18.4s, v0.4s
    fmax v19.4s, v19.4s, v0.4s
    fmax v20.4s, v20.4s, v0.4s
    fmax v21.4s, v21.4s, v0.4s
    fmax v22.4s, v22.4s, v0.4s
    fmax v23.4s, v23.4s, v0.4s
KAI_ASM_LABEL(label_166)  // Height 4: No activation
    cmp x11, #0x10
    bge label_175
    tbz x11, #3, label_170
    st1 { v8.4s }, [x12], #0x10
    st1 { v9.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v13.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v17.4s }, [x6], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v21.4s }, [x5], #0x10
    tbz x11, #2, label_168
    st1 { v10.4s }, [x12], #0x10
    st1 { v14.4s }, [x7], #0x10
    st1 { v18.4s }, [x6], #0x10
    st1 { v22.4s }, [x5], #0x10
    tbz x11, #1, label_167
    str d11, [x12], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    str d23, [x5], #0x8
    tbz x11, #0, label_174
    st1 { v11.s }[2], [x12]
    st1 { v15.s }[2], [x7]
    st1 { v19.s }[2], [x6]
    st1 { v23.s }[2], [x5]
    b label_174
KAI_ASM_LABEL(label_167)  // Height 4: Partial direct writeback: partial_0_12
    tbz x11, #0, label_174
    str s11, [x12, #0]
    str s15, [x7, #0]
    str s19, [x6, #0]
    str s23, [x5, #0]
    b label_174
KAI_ASM_LABEL(label_168)  // Height 4: Partial direct writeback: partial_1_8
    tbz x11, #1, label_169
    str d10, [x12], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    str d22, [x5], #0x8
    tbz x11, #0, label_174
    st1 { v10.s }[2], [x12]
    st1 { v14.s }[2], [x7]
    st1 { v18.s }[2], [x6]
    st1 { v22.s }[2], [x5]
    b label_174
KAI_ASM_LABEL(label_169)  // Height 4: Partial direct writeback: partial_0_8
    tbz x11, #0, label_174
    str s10, [x12, #0]
    str s14, [x7, #0]
    str s18, [x6, #0]
    str s22, [x5, #0]
    b label_174
KAI_ASM_LABEL(label_170)  // Height 4: Partial direct writeback: partial_2_0
    tbz x11, #2, label_172
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v20.4s }, [x5], #0x10
    tbz x11, #1, label_171
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    tbz x11, #0, label_174
    st1 { v9.s }[2], [x12]
    st1 { v13.s }[2], [x7]
    st1 { v17.s }[2], [x6]
    st1 { v21.s }[2], [x5]
    b label_174
KAI_ASM_LABEL(label_171)  // Height 4: Partial direct writeback: partial_0_4
    tbz x11, #0, label_174
    str s9, [x12, #0]
    str s13, [x7, #0]
    str s17, [x6, #0]
    str s21, [x5, #0]
    b label_174
KAI_ASM_LABEL(label_172)  // Height 4: Partial direct writeback: partial_1_0
    tbz x11, #1, label_173
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    tbz x11, #0, label_174
    st1 { v8.s }[2], [x12]
    st1 { v12.s }[2], [x7]
    st1 { v16.s }[2], [x6]
    st1 { v20.s }[2], [x5]
    b label_174
KAI_ASM_LABEL(label_173)  // Height 4: Partial direct writeback: partial_0_0
    str s8, [x12, #0]
    str s12, [x7, #0]
    str s16, [x6, #0]
    str s20, [x5, #0]
KAI_ASM_LABEL(label_174)  // Height 4: Partial direct writeback: Done
    b label_176
KAI_ASM_LABEL(label_175)  // Height 4: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    str q10, [x12, #0x20]
    str q11, [x12, #0x30]
    add x12, x12, #0x40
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
KAI_ASM_LABEL(label_176)  // Height 4: Writeback done
    subs x11, x11, #0x10
    bgt label_134
    b label_265
KAI_ASM_LABEL(label_177)  // Height 5
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_178)  // Height 5: Column loop
    cbz x9, label_186
    cmp x11, #0x10
    bge label_184
    cbnz x16, label_183
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_180
KAI_ASM_LABEL(label_179)  // Height 5: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_179
KAI_ASM_LABEL(label_180)  // Height 5: Partial bias load: vector loop skip
    cbz x2, label_182
KAI_ASM_LABEL(label_181)  // Height 5: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_181
KAI_ASM_LABEL(label_182)  // Height 5: Partial bias load: element loop skip
KAI_ASM_LABEL(label_183)  // Height 5: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_185
KAI_ASM_LABEL(label_184)  // Height 5: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_185)  // Height 5: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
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
    b label_198
KAI_ASM_LABEL(label_186)  // Height 5: no bias
    tbz x14, #0, label_197
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    bge label_195
    tbz x11, #3, label_190
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v24.4s }, [x4], #0x10
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v13.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v21.4s }, [x5], #0x10
    ld1 { v25.4s }, [x4], #0x10
    tbz x11, #2, label_188
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v14.4s }, [x7], #0x10
    ld1 { v18.4s }, [x6], #0x10
    ld1 { v22.4s }, [x5], #0x10
    ld1 { v26.4s }, [x4], #0x10
    tbz x11, #1, label_187
    ldr d11, [x12], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    ldr d19, [x6], #0x8
    ldr d23, [x5], #0x8
    ldr d27, [x4], #0x8
    tbz x11, #0, label_194
    ld1 { v11.s }[2], [x12]
    ld1 { v15.s }[2], [x7]
    ld1 { v19.s }[2], [x6]
    ld1 { v23.s }[2], [x5]
    ld1 { v27.s }[2], [x4]
    b label_194
KAI_ASM_LABEL(label_187)  // Height 5: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_194
    ldr s11, [x12, #0]
    ldr s15, [x7, #0]
    ldr s19, [x6, #0]
    ldr s23, [x5, #0]
    ldr s27, [x4, #0]
    b label_194
KAI_ASM_LABEL(label_188)  // Height 5: Partial accumulate: partial_1_8
    tbz x11, #1, label_189
    ldr d10, [x12], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    ldr d18, [x6], #0x8
    ldr d22, [x5], #0x8
    ldr d26, [x4], #0x8
    tbz x11, #0, label_194
    ld1 { v10.s }[2], [x12]
    ld1 { v14.s }[2], [x7]
    ld1 { v18.s }[2], [x6]
    ld1 { v22.s }[2], [x5]
    ld1 { v26.s }[2], [x4]
    b label_194
KAI_ASM_LABEL(label_189)  // Height 5: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_194
    ldr s10, [x12, #0]
    ldr s14, [x7, #0]
    ldr s18, [x6, #0]
    ldr s22, [x5, #0]
    ldr s26, [x4, #0]
    b label_194
KAI_ASM_LABEL(label_190)  // Height 5: Partial accumulate: partial_2_0
    tbz x11, #2, label_192
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v24.4s }, [x4], #0x10
    tbz x11, #1, label_191
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d25, [x4], #0x8
    tbz x11, #0, label_194
    ld1 { v9.s }[2], [x12]
    ld1 { v13.s }[2], [x7]
    ld1 { v17.s }[2], [x6]
    ld1 { v21.s }[2], [x5]
    ld1 { v25.s }[2], [x4]
    b label_194
KAI_ASM_LABEL(label_191)  // Height 5: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_194
    ldr s9, [x12, #0]
    ldr s13, [x7, #0]
    ldr s17, [x6, #0]
    ldr s21, [x5, #0]
    ldr s25, [x4, #0]
    b label_194
KAI_ASM_LABEL(label_192)  // Height 5: Partial accumulate: partial_1_0
    tbz x11, #1, label_193
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d24, [x4], #0x8
    tbz x11, #0, label_194
    ld1 { v8.s }[2], [x12]
    ld1 { v12.s }[2], [x7]
    ld1 { v16.s }[2], [x6]
    ld1 { v20.s }[2], [x5]
    ld1 { v24.s }[2], [x4]
    b label_194
KAI_ASM_LABEL(label_193)  // Height 5: Partial accumulate: partial_0_0
    ldr s8, [x12, #0]
    ldr s12, [x7, #0]
    mov x1, #0
    ldr s16, [x6, #0]
    ldr s20, [x5, #0]
    ldr s24, [x4, #0]
KAI_ASM_LABEL(label_194)  // Height 5: Partial accumulate: Done
    sub x12, x12, x1
    b label_196
KAI_ASM_LABEL(label_195)  // Height 5: full accumulate
    ldr q8, [x12, #0]
    ldr q9, [x12, #0x10]
    ldr q10, [x12, #0x20]
    ldr q11, [x12, #0x30]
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
KAI_ASM_LABEL(label_196)  // Height 5: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    b label_198
KAI_ASM_LABEL(label_197)  // Height 5: no accumulate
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
KAI_ASM_LABEL(label_198)  // Height 5: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_199
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    b label_201
KAI_ASM_LABEL(label_199)  // Height 5: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_200)  // Height 5: String loop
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
    cbnz x13, label_201
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
    add x4, x4, x3, LSL #1
    add x2, x2, x3, LSL #1
KAI_ASM_LABEL(label_201)  // Height 5: input setup done
    cmp x7, #0x8
    blt label_204
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q3, [x4, #0]
    ldr q4, [x2, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_203
KAI_ASM_LABEL(label_202)  // Height 5: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    KAI_ASM_INST(0x4f44f0d8)  // bfdot v24.4s, v6.8h, v4.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    add x4, x4, #0x10
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    add x2, x2, #0x10
    cmp x7, #0x10
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0f9)  // bfdot v25.4s, v7.8h, v4.h[0]
    ldr q7, [x10, #0x30]
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    prfm pldl1keep, [x6, #0x80]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    prfm pldl1keep, [x4, #0x80]
    prfm pldl1keep, [x2, #0x80]
    KAI_ASM_INST(0x4f44f0da)  // bfdot v26.4s, v6.8h, v4.h[0]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0fb)  // bfdot v27.4s, v7.8h, v4.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d0)  // bfdot v16.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d4)  // bfdot v20.4s, v6.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0d8)  // bfdot v24.4s, v6.8h, v4.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f1)  // bfdot v17.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f5)  // bfdot v21.4s, v7.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0f9)  // bfdot v25.4s, v7.8h, v4.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d2)  // bfdot v18.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d6)  // bfdot v22.4s, v6.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0da)  // bfdot v26.4s, v6.8h, v4.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f3)  // bfdot v19.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f7)  // bfdot v23.4s, v7.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0fb)  // bfdot v27.4s, v7.8h, v4.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d0)  // bfdot v16.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d4)  // bfdot v20.4s, v6.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8d8)  // bfdot v24.4s, v6.8h, v4.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f1)  // bfdot v17.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f5)  // bfdot v21.4s, v7.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8f9)  // bfdot v25.4s, v7.8h, v4.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d2)  // bfdot v18.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d6)  // bfdot v22.4s, v6.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8da)  // bfdot v26.4s, v6.8h, v4.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f3)  // bfdot v19.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f7)  // bfdot v23.4s, v7.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8fb)  // bfdot v27.4s, v7.8h, v4.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d0)  // bfdot v16.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d4)  // bfdot v20.4s, v6.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8d8)  // bfdot v24.4s, v6.8h, v4.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f1)  // bfdot v17.4s, v7.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8f5)  // bfdot v21.4s, v7.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8f9)  // bfdot v25.4s, v7.8h, v4.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d2)  // bfdot v18.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d6)  // bfdot v22.4s, v6.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8da)  // bfdot v26.4s, v6.8h, v4.h[3]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
    ldr q1, [x6, #0]
    KAI_ASM_INST(0x4f62f8f3)  // bfdot v19.4s, v7.8h, v2.h[3]
    ldr q2, [x5, #0]
    KAI_ASM_INST(0x4f63f8f7)  // bfdot v23.4s, v7.8h, v3.h[3]
    ldr q3, [x4, #0]
    KAI_ASM_INST(0x4f64f8fb)  // bfdot v27.4s, v7.8h, v4.h[3]
    ldr q4, [x2, #0]
    ldr q7, [x10, #0x10]
    bge label_202
KAI_ASM_LABEL(label_203)  // Height 5: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    add x5, x5, #0x10
    add x4, x4, #0x10
    KAI_ASM_INST(0x4f44f0d8)  // bfdot v24.4s, v6.8h, v4.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    add x2, x2, #0x10
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0f9)  // bfdot v25.4s, v7.8h, v4.h[0]
    ldr q7, [x10, #0x30]
    sub x7, x7, #0x8
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    prfm pldl1keep, [x5, #0x80]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    prfm pldl1keep, [x2, #0x80]
    KAI_ASM_INST(0x4f44f0da)  // bfdot v26.4s, v6.8h, v4.h[0]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0fb)  // bfdot v27.4s, v7.8h, v4.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d0)  // bfdot v16.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d4)  // bfdot v20.4s, v6.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0d8)  // bfdot v24.4s, v6.8h, v4.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f1)  // bfdot v17.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f5)  // bfdot v21.4s, v7.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0f9)  // bfdot v25.4s, v7.8h, v4.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d2)  // bfdot v18.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d6)  // bfdot v22.4s, v6.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0da)  // bfdot v26.4s, v6.8h, v4.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f3)  // bfdot v19.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f7)  // bfdot v23.4s, v7.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0fb)  // bfdot v27.4s, v7.8h, v4.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d0)  // bfdot v16.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d4)  // bfdot v20.4s, v6.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8d8)  // bfdot v24.4s, v6.8h, v4.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f1)  // bfdot v17.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f5)  // bfdot v21.4s, v7.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8f9)  // bfdot v25.4s, v7.8h, v4.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d2)  // bfdot v18.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d6)  // bfdot v22.4s, v6.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8da)  // bfdot v26.4s, v6.8h, v4.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f3)  // bfdot v19.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f7)  // bfdot v23.4s, v7.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8fb)  // bfdot v27.4s, v7.8h, v4.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d0)  // bfdot v16.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d4)  // bfdot v20.4s, v6.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8d8)  // bfdot v24.4s, v6.8h, v4.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f1)  // bfdot v17.4s, v7.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8f5)  // bfdot v21.4s, v7.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8f9)  // bfdot v25.4s, v7.8h, v4.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d2)  // bfdot v18.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d6)  // bfdot v22.4s, v6.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8da)  // bfdot v26.4s, v6.8h, v4.h[3]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f3)  // bfdot v19.4s, v7.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8f7)  // bfdot v23.4s, v7.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8fb)  // bfdot v27.4s, v7.8h, v4.h[3]
KAI_ASM_LABEL(label_204)  // Height 5: Multiply loop: Main loop skip
    cbz x7, label_208
    cmp x7, #0x2
    blt label_206
KAI_ASM_LABEL(label_205)  // Height 5: Multiply loop: Odd block loop
    ldr s0, [x8], #0x4
    ldr s1, [x6], #0x4
    sub x7, x7, #0x2
    ldr s2, [x5], #0x4
    ldr s3, [x4], #0x4
    cmp x7, #0x2
    ldr s4, [x2], #0x4
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0d8)  // bfdot v24.4s, v6.8h, v4.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0f9)  // bfdot v25.4s, v7.8h, v4.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0da)  // bfdot v26.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0fb)  // bfdot v27.4s, v7.8h, v4.h[0]
    bge label_205
KAI_ASM_LABEL(label_206)  // Height 5: Multiply loop: Skip odd blocks
    cbz x7, label_208
    ldr h0, [x8, #0]
    ldr h1, [x6, #0]
    ldr h2, [x5, #0]
    ldr h3, [x4, #0]
    ldr h4, [x2, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0d8)  // bfdot v24.4s, v6.8h, v4.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0f9)  // bfdot v25.4s, v7.8h, v4.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0da)  // bfdot v26.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0fb)  // bfdot v27.4s, v7.8h, v4.h[0]
KAI_ASM_LABEL(label_208)  // Height 5: Multiply loop: No odd multiplies
    tbz x14, #3, label_209
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_200
KAI_ASM_LABEL(label_209)  // Height 5: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x12, #0]
    add x7, x12, x1
    prfm pstl1keep, [x7, #0]
    add x6, x7, x1
    prfm pstl1keep, [x6, #0]
    add x5, x6, x1
    prfm pstl1keep, [x5, #0]
    add x4, x5, x1
    prfm pstl1keep, [x4, #0]
    tbz x14, #1, label_210
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v2.4s
    fmul v9.4s, v9.4s, v2.4s
    fmul v10.4s, v10.4s, v2.4s
    fmul v11.4s, v11.4s, v2.4s
    fmul v12.4s, v12.4s, v2.4s
    fmul v13.4s, v13.4s, v2.4s
    fmul v14.4s, v14.4s, v2.4s
    fmul v15.4s, v15.4s, v2.4s
    fmul v16.4s, v16.4s, v2.4s
    fmul v17.4s, v17.4s, v2.4s
    fmul v18.4s, v18.4s, v2.4s
    fmul v19.4s, v19.4s, v2.4s
    fmul v20.4s, v20.4s, v2.4s
    fmul v21.4s, v21.4s, v2.4s
    fmul v22.4s, v22.4s, v2.4s
    fmul v23.4s, v23.4s, v2.4s
    fmul v24.4s, v24.4s, v2.4s
    fmul v25.4s, v25.4s, v2.4s
    fmul v26.4s, v26.4s, v2.4s
    fmul v27.4s, v27.4s, v2.4s
    fmin v8.4s, v8.4s, v1.4s
    fmin v9.4s, v9.4s, v1.4s
    fmin v10.4s, v10.4s, v1.4s
    fmin v11.4s, v11.4s, v1.4s
    fmin v12.4s, v12.4s, v1.4s
    fmin v13.4s, v13.4s, v1.4s
    fmin v14.4s, v14.4s, v1.4s
    fmin v15.4s, v15.4s, v1.4s
    fmin v16.4s, v16.4s, v1.4s
    fmin v17.4s, v17.4s, v1.4s
    fmin v18.4s, v18.4s, v1.4s
    fmin v19.4s, v19.4s, v1.4s
    fmin v20.4s, v20.4s, v1.4s
    fmin v21.4s, v21.4s, v1.4s
    fmin v22.4s, v22.4s, v1.4s
    fmin v23.4s, v23.4s, v1.4s
    fmin v24.4s, v24.4s, v1.4s
    fmin v25.4s, v25.4s, v1.4s
    fmin v26.4s, v26.4s, v1.4s
    fmin v27.4s, v27.4s, v1.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
    fmax v12.4s, v12.4s, v0.4s
    fmax v13.4s, v13.4s, v0.4s
    fmax v14.4s, v14.4s, v0.4s
    fmax v15.4s, v15.4s, v0.4s
    fmax v16.4s, v16.4s, v0.4s
    fmax v17.4s, v17.4s, v0.4s
    fmax v18.4s, v18.4s, v0.4s
    fmax v19.4s, v19.4s, v0.4s
    fmax v20.4s, v20.4s, v0.4s
    fmax v21.4s, v21.4s, v0.4s
    fmax v22.4s, v22.4s, v0.4s
    fmax v23.4s, v23.4s, v0.4s
    fmax v24.4s, v24.4s, v0.4s
    fmax v25.4s, v25.4s, v0.4s
    fmax v26.4s, v26.4s, v0.4s
    fmax v27.4s, v27.4s, v0.4s
KAI_ASM_LABEL(label_210)  // Height 5: No activation
    cmp x11, #0x10
    bge label_219
    tbz x11, #3, label_214
    st1 { v8.4s }, [x12], #0x10
    st1 { v9.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v13.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v17.4s }, [x6], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v21.4s }, [x5], #0x10
    st1 { v24.4s }, [x4], #0x10
    st1 { v25.4s }, [x4], #0x10
    tbz x11, #2, label_212
    st1 { v10.4s }, [x12], #0x10
    st1 { v14.4s }, [x7], #0x10
    st1 { v18.4s }, [x6], #0x10
    st1 { v22.4s }, [x5], #0x10
    st1 { v26.4s }, [x4], #0x10
    tbz x11, #1, label_211
    str d11, [x12], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    str d23, [x5], #0x8
    str d27, [x4], #0x8
    tbz x11, #0, label_218
    st1 { v11.s }[2], [x12]
    st1 { v15.s }[2], [x7]
    st1 { v19.s }[2], [x6]
    st1 { v23.s }[2], [x5]
    st1 { v27.s }[2], [x4]
    b label_218
KAI_ASM_LABEL(label_211)  // Height 5: Partial direct writeback: partial_0_12
    tbz x11, #0, label_218
    str s11, [x12, #0]
    str s15, [x7, #0]
    str s19, [x6, #0]
    str s23, [x5, #0]
    str s27, [x4, #0]
    b label_218
KAI_ASM_LABEL(label_212)  // Height 5: Partial direct writeback: partial_1_8
    tbz x11, #1, label_213
    str d10, [x12], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    str d22, [x5], #0x8
    str d26, [x4], #0x8
    tbz x11, #0, label_218
    st1 { v10.s }[2], [x12]
    st1 { v14.s }[2], [x7]
    st1 { v18.s }[2], [x6]
    st1 { v22.s }[2], [x5]
    st1 { v26.s }[2], [x4]
    b label_218
KAI_ASM_LABEL(label_213)  // Height 5: Partial direct writeback: partial_0_8
    tbz x11, #0, label_218
    str s10, [x12, #0]
    str s14, [x7, #0]
    str s18, [x6, #0]
    str s22, [x5, #0]
    str s26, [x4, #0]
    b label_218
KAI_ASM_LABEL(label_214)  // Height 5: Partial direct writeback: partial_2_0
    tbz x11, #2, label_216
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v24.4s }, [x4], #0x10
    tbz x11, #1, label_215
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    str d25, [x4], #0x8
    tbz x11, #0, label_218
    st1 { v9.s }[2], [x12]
    st1 { v13.s }[2], [x7]
    st1 { v17.s }[2], [x6]
    st1 { v21.s }[2], [x5]
    st1 { v25.s }[2], [x4]
    b label_218
KAI_ASM_LABEL(label_215)  // Height 5: Partial direct writeback: partial_0_4
    tbz x11, #0, label_218
    str s9, [x12, #0]
    str s13, [x7, #0]
    str s17, [x6, #0]
    str s21, [x5, #0]
    str s25, [x4, #0]
    b label_218
KAI_ASM_LABEL(label_216)  // Height 5: Partial direct writeback: partial_1_0
    tbz x11, #1, label_217
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    str d24, [x4], #0x8
    tbz x11, #0, label_218
    st1 { v8.s }[2], [x12]
    st1 { v12.s }[2], [x7]
    st1 { v16.s }[2], [x6]
    st1 { v20.s }[2], [x5]
    st1 { v24.s }[2], [x4]
    b label_218
KAI_ASM_LABEL(label_217)  // Height 5: Partial direct writeback: partial_0_0
    str s8, [x12, #0]
    str s12, [x7, #0]
    str s16, [x6, #0]
    str s20, [x5, #0]
    str s24, [x4, #0]
KAI_ASM_LABEL(label_218)  // Height 5: Partial direct writeback: Done
    b label_220
KAI_ASM_LABEL(label_219)  // Height 5: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    str q10, [x12, #0x20]
    str q11, [x12, #0x30]
    add x12, x12, #0x40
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
KAI_ASM_LABEL(label_220)  // Height 5: Writeback done
    subs x11, x11, #0x10
    bgt label_178
    b label_265
KAI_ASM_LABEL(label_221)  // Height 6
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_222)  // Height 6: Column loop
    cbz x9, label_230
    cmp x11, #0x10
    bge label_228
    cbnz x16, label_227
    mov x2, x11
    mov x1, SP
    cmp x2, #0x4
    blt label_224
KAI_ASM_LABEL(label_223)  // Height 6: Partial bias load: vector loop
    ld1 { v16.4s }, [x9], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_223
KAI_ASM_LABEL(label_224)  // Height 6: Partial bias load: vector loop skip
    cbz x2, label_226
KAI_ASM_LABEL(label_225)  // Height 6: Partial bias load: element loop
    ldr s16, [x9], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_225
KAI_ASM_LABEL(label_226)  // Height 6: Partial bias load: element loop skip
KAI_ASM_LABEL(label_227)  // Height 6: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    ldr q11, [x1, #0x30]
    b label_229
KAI_ASM_LABEL(label_228)  // Height 6: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    ldr q10, [x9, #0x20]
    ldr q11, [x9, #0x30]
    add x9, x9, #0x40
KAI_ASM_LABEL(label_229)  // Height 6: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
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
    b label_242
KAI_ASM_LABEL(label_230)  // Height 6: no bias
    tbz x14, #0, label_241
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    bge label_239
    tbz x11, #3, label_234
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v24.4s }, [x4], #0x10
    ld1 { v28.4s }, [x3], #0x10
    ld1 { v9.4s }, [x12], #0x10
    ld1 { v13.4s }, [x7], #0x10
    ld1 { v17.4s }, [x6], #0x10
    ld1 { v21.4s }, [x5], #0x10
    ld1 { v25.4s }, [x4], #0x10
    ld1 { v29.4s }, [x3], #0x10
    tbz x11, #2, label_232
    ld1 { v10.4s }, [x12], #0x10
    ld1 { v14.4s }, [x7], #0x10
    ld1 { v18.4s }, [x6], #0x10
    ld1 { v22.4s }, [x5], #0x10
    ld1 { v26.4s }, [x4], #0x10
    ld1 { v30.4s }, [x3], #0x10
    tbz x11, #1, label_231
    ldr d11, [x12], #0x8
    ldr d15, [x7], #0x8
    mov x1, #0x38
    ldr d19, [x6], #0x8
    ldr d23, [x5], #0x8
    ldr d27, [x4], #0x8
    ldr d31, [x3], #0x8
    tbz x11, #0, label_238
    ld1 { v11.s }[2], [x12]
    ld1 { v15.s }[2], [x7]
    ld1 { v19.s }[2], [x6]
    ld1 { v23.s }[2], [x5]
    ld1 { v27.s }[2], [x4]
    ld1 { v31.s }[2], [x3]
    b label_238
KAI_ASM_LABEL(label_231)  // Height 6: Partial accumulate: partial_0_12
    mov x1, #0x30
    tbz x11, #0, label_238
    ldr s11, [x12, #0]
    ldr s15, [x7, #0]
    ldr s19, [x6, #0]
    ldr s23, [x5, #0]
    ldr s27, [x4, #0]
    ldr s31, [x3, #0]
    b label_238
KAI_ASM_LABEL(label_232)  // Height 6: Partial accumulate: partial_1_8
    tbz x11, #1, label_233
    ldr d10, [x12], #0x8
    ldr d14, [x7], #0x8
    mov x1, #0x28
    ldr d18, [x6], #0x8
    ldr d22, [x5], #0x8
    ldr d26, [x4], #0x8
    ldr d30, [x3], #0x8
    tbz x11, #0, label_238
    ld1 { v10.s }[2], [x12]
    ld1 { v14.s }[2], [x7]
    ld1 { v18.s }[2], [x6]
    ld1 { v22.s }[2], [x5]
    ld1 { v26.s }[2], [x4]
    ld1 { v30.s }[2], [x3]
    b label_238
KAI_ASM_LABEL(label_233)  // Height 6: Partial accumulate: partial_0_8
    mov x1, #0x20
    tbz x11, #0, label_238
    ldr s10, [x12, #0]
    ldr s14, [x7, #0]
    ldr s18, [x6, #0]
    ldr s22, [x5, #0]
    ldr s26, [x4, #0]
    ldr s30, [x3, #0]
    b label_238
KAI_ASM_LABEL(label_234)  // Height 6: Partial accumulate: partial_2_0
    tbz x11, #2, label_236
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v24.4s }, [x4], #0x10
    ld1 { v28.4s }, [x3], #0x10
    tbz x11, #1, label_235
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    mov x1, #0x18
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d25, [x4], #0x8
    ldr d29, [x3], #0x8
    tbz x11, #0, label_238
    ld1 { v9.s }[2], [x12]
    ld1 { v13.s }[2], [x7]
    ld1 { v17.s }[2], [x6]
    ld1 { v21.s }[2], [x5]
    ld1 { v25.s }[2], [x4]
    ld1 { v29.s }[2], [x3]
    b label_238
KAI_ASM_LABEL(label_235)  // Height 6: Partial accumulate: partial_0_4
    mov x1, #0x10
    tbz x11, #0, label_238
    ldr s9, [x12, #0]
    ldr s13, [x7, #0]
    ldr s17, [x6, #0]
    ldr s21, [x5, #0]
    ldr s25, [x4, #0]
    ldr s29, [x3, #0]
    b label_238
KAI_ASM_LABEL(label_236)  // Height 6: Partial accumulate: partial_1_0
    tbz x11, #1, label_237
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    mov x1, #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d24, [x4], #0x8
    ldr d28, [x3], #0x8
    tbz x11, #0, label_238
    ld1 { v8.s }[2], [x12]
    ld1 { v12.s }[2], [x7]
    ld1 { v16.s }[2], [x6]
    ld1 { v20.s }[2], [x5]
    ld1 { v24.s }[2], [x4]
    ld1 { v28.s }[2], [x3]
    b label_238
KAI_ASM_LABEL(label_237)  // Height 6: Partial accumulate: partial_0_0
    ldr s8, [x12, #0]
    ldr s12, [x7, #0]
    mov x1, #0
    ldr s16, [x6, #0]
    ldr s20, [x5, #0]
    ldr s24, [x4, #0]
    ldr s28, [x3, #0]
KAI_ASM_LABEL(label_238)  // Height 6: Partial accumulate: Done
    sub x12, x12, x1
    b label_240
KAI_ASM_LABEL(label_239)  // Height 6: full accumulate
    ldr q8, [x12, #0]
    ldr q9, [x12, #0x10]
    ldr q10, [x12, #0x20]
    ldr q11, [x12, #0x30]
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
KAI_ASM_LABEL(label_240)  // Height 6: Apply scale
    add x1, x0, #0x94
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v13.4s, v13.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    b label_242
KAI_ASM_LABEL(label_241)  // Height 6: no accumulate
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
KAI_ASM_LABEL(label_242)  // Height 6: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_243
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    add x1, x2, x3
    b label_245
KAI_ASM_LABEL(label_243)  // Height 6: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_244)  // Height 6: String loop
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
    cbnz x13, label_245
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
    add x4, x4, x3, LSL #1
    add x2, x2, x3, LSL #1
    add x1, x1, x3, LSL #1
KAI_ASM_LABEL(label_245)  // Height 6: input setup done
    cmp x7, #0x8
    blt label_248
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q3, [x4, #0]
    ldr q4, [x2, #0]
    ldr q5, [x1, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_247
KAI_ASM_LABEL(label_246)  // Height 6: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    KAI_ASM_INST(0x4f44f0d8)  // bfdot v24.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0dc)  // bfdot v28.4s, v6.8h, v5.h[0]
    ldr q6, [x10, #0x20]
    add x4, x4, #0x10
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    add x2, x2, #0x10
    add x1, x1, #0x10
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    cmp x7, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f44f0f9)  // bfdot v25.4s, v7.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0fd)  // bfdot v29.4s, v7.8h, v5.h[0]
    ldr q7, [x10, #0x30]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    prfm pldl1keep, [x5, #0x80]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    prfm pldl1keep, [x2, #0x80]
    prfm pldl1keep, [x1, #0x80]
    KAI_ASM_INST(0x4f44f0da)  // bfdot v26.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0de)  // bfdot v30.4s, v6.8h, v5.h[0]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0fb)  // bfdot v27.4s, v7.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0ff)  // bfdot v31.4s, v7.8h, v5.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d0)  // bfdot v16.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d4)  // bfdot v20.4s, v6.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0d8)  // bfdot v24.4s, v6.8h, v4.h[1]
    KAI_ASM_INST(0x4f65f0dc)  // bfdot v28.4s, v6.8h, v5.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f1)  // bfdot v17.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f5)  // bfdot v21.4s, v7.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0f9)  // bfdot v25.4s, v7.8h, v4.h[1]
    KAI_ASM_INST(0x4f65f0fd)  // bfdot v29.4s, v7.8h, v5.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d2)  // bfdot v18.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d6)  // bfdot v22.4s, v6.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0da)  // bfdot v26.4s, v6.8h, v4.h[1]
    KAI_ASM_INST(0x4f65f0de)  // bfdot v30.4s, v6.8h, v5.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f3)  // bfdot v19.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f7)  // bfdot v23.4s, v7.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0fb)  // bfdot v27.4s, v7.8h, v4.h[1]
    KAI_ASM_INST(0x4f65f0ff)  // bfdot v31.4s, v7.8h, v5.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d0)  // bfdot v16.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d4)  // bfdot v20.4s, v6.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8d8)  // bfdot v24.4s, v6.8h, v4.h[2]
    KAI_ASM_INST(0x4f45f8dc)  // bfdot v28.4s, v6.8h, v5.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f1)  // bfdot v17.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f5)  // bfdot v21.4s, v7.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8f9)  // bfdot v25.4s, v7.8h, v4.h[2]
    KAI_ASM_INST(0x4f45f8fd)  // bfdot v29.4s, v7.8h, v5.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d2)  // bfdot v18.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d6)  // bfdot v22.4s, v6.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8da)  // bfdot v26.4s, v6.8h, v4.h[2]
    KAI_ASM_INST(0x4f45f8de)  // bfdot v30.4s, v6.8h, v5.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f3)  // bfdot v19.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f7)  // bfdot v23.4s, v7.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8fb)  // bfdot v27.4s, v7.8h, v4.h[2]
    KAI_ASM_INST(0x4f45f8ff)  // bfdot v31.4s, v7.8h, v5.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d0)  // bfdot v16.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d4)  // bfdot v20.4s, v6.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8d8)  // bfdot v24.4s, v6.8h, v4.h[3]
    KAI_ASM_INST(0x4f65f8dc)  // bfdot v28.4s, v6.8h, v5.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f1)  // bfdot v17.4s, v7.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8f5)  // bfdot v21.4s, v7.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8f9)  // bfdot v25.4s, v7.8h, v4.h[3]
    KAI_ASM_INST(0x4f65f8fd)  // bfdot v29.4s, v7.8h, v5.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d2)  // bfdot v18.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d6)  // bfdot v22.4s, v6.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8da)  // bfdot v26.4s, v6.8h, v4.h[3]
    KAI_ASM_INST(0x4f65f8de)  // bfdot v30.4s, v6.8h, v5.h[3]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
    ldr q1, [x6, #0]
    KAI_ASM_INST(0x4f62f8f3)  // bfdot v19.4s, v7.8h, v2.h[3]
    ldr q2, [x5, #0]
    KAI_ASM_INST(0x4f63f8f7)  // bfdot v23.4s, v7.8h, v3.h[3]
    ldr q3, [x4, #0]
    KAI_ASM_INST(0x4f64f8fb)  // bfdot v27.4s, v7.8h, v4.h[3]
    ldr q4, [x2, #0]
    KAI_ASM_INST(0x4f65f8ff)  // bfdot v31.4s, v7.8h, v5.h[3]
    ldr q5, [x1, #0]
    ldr q7, [x10, #0x10]
    bge label_246
KAI_ASM_LABEL(label_247)  // Height 6: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    add x5, x5, #0x10
    add x4, x4, #0x10
    KAI_ASM_INST(0x4f44f0d8)  // bfdot v24.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0dc)  // bfdot v28.4s, v6.8h, v5.h[0]
    ldr q6, [x10, #0x20]
    add x2, x2, #0x10
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    add x1, x1, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    prfm pldl1keep, [x6, #0x80]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f44f0f9)  // bfdot v25.4s, v7.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0fd)  // bfdot v29.4s, v7.8h, v5.h[0]
    ldr q7, [x10, #0x30]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    sub x7, x7, #0x8
    prfm pldl1keep, [x2, #0x80]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    prfm pldl1keep, [x1, #0x80]
    KAI_ASM_INST(0x4f44f0da)  // bfdot v26.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0de)  // bfdot v30.4s, v6.8h, v5.h[0]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0fb)  // bfdot v27.4s, v7.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0ff)  // bfdot v31.4s, v7.8h, v5.h[0]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4f60f0c8)  // bfdot v8.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0cc)  // bfdot v12.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d0)  // bfdot v16.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d4)  // bfdot v20.4s, v6.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0d8)  // bfdot v24.4s, v6.8h, v4.h[1]
    KAI_ASM_INST(0x4f65f0dc)  // bfdot v28.4s, v6.8h, v5.h[1]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4f60f0e9)  // bfdot v9.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ed)  // bfdot v13.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f1)  // bfdot v17.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f5)  // bfdot v21.4s, v7.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0f9)  // bfdot v25.4s, v7.8h, v4.h[1]
    KAI_ASM_INST(0x4f65f0fd)  // bfdot v29.4s, v7.8h, v5.h[1]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4f60f0ca)  // bfdot v10.4s, v6.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ce)  // bfdot v14.4s, v6.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0d2)  // bfdot v18.4s, v6.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0d6)  // bfdot v22.4s, v6.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0da)  // bfdot v26.4s, v6.8h, v4.h[1]
    KAI_ASM_INST(0x4f65f0de)  // bfdot v30.4s, v6.8h, v5.h[1]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4f60f0eb)  // bfdot v11.4s, v7.8h, v0.h[1]
    KAI_ASM_INST(0x4f61f0ef)  // bfdot v15.4s, v7.8h, v1.h[1]
    KAI_ASM_INST(0x4f62f0f3)  // bfdot v19.4s, v7.8h, v2.h[1]
    KAI_ASM_INST(0x4f63f0f7)  // bfdot v23.4s, v7.8h, v3.h[1]
    KAI_ASM_INST(0x4f64f0fb)  // bfdot v27.4s, v7.8h, v4.h[1]
    KAI_ASM_INST(0x4f65f0ff)  // bfdot v31.4s, v7.8h, v5.h[1]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f40f8c8)  // bfdot v8.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8cc)  // bfdot v12.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d0)  // bfdot v16.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d4)  // bfdot v20.4s, v6.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8d8)  // bfdot v24.4s, v6.8h, v4.h[2]
    KAI_ASM_INST(0x4f45f8dc)  // bfdot v28.4s, v6.8h, v5.h[2]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f40f8e9)  // bfdot v9.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ed)  // bfdot v13.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f1)  // bfdot v17.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f5)  // bfdot v21.4s, v7.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8f9)  // bfdot v25.4s, v7.8h, v4.h[2]
    KAI_ASM_INST(0x4f45f8fd)  // bfdot v29.4s, v7.8h, v5.h[2]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f40f8ca)  // bfdot v10.4s, v6.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ce)  // bfdot v14.4s, v6.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8d2)  // bfdot v18.4s, v6.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8d6)  // bfdot v22.4s, v6.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8da)  // bfdot v26.4s, v6.8h, v4.h[2]
    KAI_ASM_INST(0x4f45f8de)  // bfdot v30.4s, v6.8h, v5.h[2]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f40f8eb)  // bfdot v11.4s, v7.8h, v0.h[2]
    KAI_ASM_INST(0x4f41f8ef)  // bfdot v15.4s, v7.8h, v1.h[2]
    KAI_ASM_INST(0x4f42f8f3)  // bfdot v19.4s, v7.8h, v2.h[2]
    KAI_ASM_INST(0x4f43f8f7)  // bfdot v23.4s, v7.8h, v3.h[2]
    KAI_ASM_INST(0x4f44f8fb)  // bfdot v27.4s, v7.8h, v4.h[2]
    KAI_ASM_INST(0x4f45f8ff)  // bfdot v31.4s, v7.8h, v5.h[2]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4f60f8c8)  // bfdot v8.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8cc)  // bfdot v12.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d0)  // bfdot v16.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d4)  // bfdot v20.4s, v6.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8d8)  // bfdot v24.4s, v6.8h, v4.h[3]
    KAI_ASM_INST(0x4f65f8dc)  // bfdot v28.4s, v6.8h, v5.h[3]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4f60f8e9)  // bfdot v9.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ed)  // bfdot v13.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f1)  // bfdot v17.4s, v7.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8f5)  // bfdot v21.4s, v7.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8f9)  // bfdot v25.4s, v7.8h, v4.h[3]
    KAI_ASM_INST(0x4f65f8fd)  // bfdot v29.4s, v7.8h, v5.h[3]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4f60f8ca)  // bfdot v10.4s, v6.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ce)  // bfdot v14.4s, v6.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8d2)  // bfdot v18.4s, v6.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8d6)  // bfdot v22.4s, v6.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8da)  // bfdot v26.4s, v6.8h, v4.h[3]
    KAI_ASM_INST(0x4f65f8de)  // bfdot v30.4s, v6.8h, v5.h[3]
    KAI_ASM_INST(0x4f60f8eb)  // bfdot v11.4s, v7.8h, v0.h[3]
    KAI_ASM_INST(0x4f61f8ef)  // bfdot v15.4s, v7.8h, v1.h[3]
    KAI_ASM_INST(0x4f62f8f3)  // bfdot v19.4s, v7.8h, v2.h[3]
    KAI_ASM_INST(0x4f63f8f7)  // bfdot v23.4s, v7.8h, v3.h[3]
    KAI_ASM_INST(0x4f64f8fb)  // bfdot v27.4s, v7.8h, v4.h[3]
    KAI_ASM_INST(0x4f65f8ff)  // bfdot v31.4s, v7.8h, v5.h[3]
KAI_ASM_LABEL(label_248)  // Height 6: Multiply loop: Main loop skip
    cbz x7, label_252
    cmp x7, #0x2
    blt label_250
KAI_ASM_LABEL(label_249)  // Height 6: Multiply loop: Odd block loop
    ldr s0, [x8], #0x4
    ldr s1, [x6], #0x4
    sub x7, x7, #0x2
    ldr s2, [x5], #0x4
    ldr s3, [x4], #0x4
    cmp x7, #0x2
    ldr s4, [x2], #0x4
    ldr s5, [x1], #0x4
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0d8)  // bfdot v24.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0dc)  // bfdot v28.4s, v6.8h, v5.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0f9)  // bfdot v25.4s, v7.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0fd)  // bfdot v29.4s, v7.8h, v5.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0da)  // bfdot v26.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0de)  // bfdot v30.4s, v6.8h, v5.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0fb)  // bfdot v27.4s, v7.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0ff)  // bfdot v31.4s, v7.8h, v5.h[0]
    bge label_249
KAI_ASM_LABEL(label_250)  // Height 6: Multiply loop: Skip odd blocks
    cbz x7, label_252
    ldr h0, [x8, #0]
    ldr h1, [x6, #0]
    ldr h2, [x5, #0]
    ldr h3, [x4, #0]
    ldr h4, [x2, #0]
    ldr h5, [x1, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    KAI_ASM_INST(0x4f40f0c8)  // bfdot v8.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0cc)  // bfdot v12.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d0)  // bfdot v16.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d4)  // bfdot v20.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0d8)  // bfdot v24.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0dc)  // bfdot v28.4s, v6.8h, v5.h[0]
    ldr q6, [x10, #0x20]
    KAI_ASM_INST(0x4f40f0e9)  // bfdot v9.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ed)  // bfdot v13.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f1)  // bfdot v17.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f5)  // bfdot v21.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0f9)  // bfdot v25.4s, v7.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0fd)  // bfdot v29.4s, v7.8h, v5.h[0]
    ldr q7, [x10, #0x30]
    add x10, x10, #0x40
    KAI_ASM_INST(0x4f40f0ca)  // bfdot v10.4s, v6.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ce)  // bfdot v14.4s, v6.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0d2)  // bfdot v18.4s, v6.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0d6)  // bfdot v22.4s, v6.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0da)  // bfdot v26.4s, v6.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0de)  // bfdot v30.4s, v6.8h, v5.h[0]
    KAI_ASM_INST(0x4f40f0eb)  // bfdot v11.4s, v7.8h, v0.h[0]
    KAI_ASM_INST(0x4f41f0ef)  // bfdot v15.4s, v7.8h, v1.h[0]
    KAI_ASM_INST(0x4f42f0f3)  // bfdot v19.4s, v7.8h, v2.h[0]
    KAI_ASM_INST(0x4f43f0f7)  // bfdot v23.4s, v7.8h, v3.h[0]
    KAI_ASM_INST(0x4f44f0fb)  // bfdot v27.4s, v7.8h, v4.h[0]
    KAI_ASM_INST(0x4f45f0ff)  // bfdot v31.4s, v7.8h, v5.h[0]
KAI_ASM_LABEL(label_252)  // Height 6: Multiply loop: No odd multiplies
    tbz x14, #3, label_253
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_244
KAI_ASM_LABEL(label_253)  // Height 6: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x12, #0]
    add x7, x12, x1
    prfm pstl1keep, [x7, #0]
    add x6, x7, x1
    prfm pstl1keep, [x6, #0]
    add x5, x6, x1
    prfm pstl1keep, [x5, #0]
    add x4, x5, x1
    add x3, x4, x1
    prfm pstl1keep, [x4, #0]
    prfm pstl1keep, [x3, #0]
    tbz x14, #1, label_254
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v2.4s
    fmul v9.4s, v9.4s, v2.4s
    fmul v10.4s, v10.4s, v2.4s
    fmul v11.4s, v11.4s, v2.4s
    fmul v12.4s, v12.4s, v2.4s
    fmul v13.4s, v13.4s, v2.4s
    fmul v14.4s, v14.4s, v2.4s
    fmul v15.4s, v15.4s, v2.4s
    fmul v16.4s, v16.4s, v2.4s
    fmul v17.4s, v17.4s, v2.4s
    fmul v18.4s, v18.4s, v2.4s
    fmul v19.4s, v19.4s, v2.4s
    fmul v20.4s, v20.4s, v2.4s
    fmul v21.4s, v21.4s, v2.4s
    fmul v22.4s, v22.4s, v2.4s
    fmul v23.4s, v23.4s, v2.4s
    fmul v24.4s, v24.4s, v2.4s
    fmul v25.4s, v25.4s, v2.4s
    fmul v26.4s, v26.4s, v2.4s
    fmul v27.4s, v27.4s, v2.4s
    fmul v28.4s, v28.4s, v2.4s
    fmul v29.4s, v29.4s, v2.4s
    fmul v30.4s, v30.4s, v2.4s
    fmul v31.4s, v31.4s, v2.4s
    fmin v8.4s, v8.4s, v1.4s
    fmin v9.4s, v9.4s, v1.4s
    fmin v10.4s, v10.4s, v1.4s
    fmin v11.4s, v11.4s, v1.4s
    fmin v12.4s, v12.4s, v1.4s
    fmin v13.4s, v13.4s, v1.4s
    fmin v14.4s, v14.4s, v1.4s
    fmin v15.4s, v15.4s, v1.4s
    fmin v16.4s, v16.4s, v1.4s
    fmin v17.4s, v17.4s, v1.4s
    fmin v18.4s, v18.4s, v1.4s
    fmin v19.4s, v19.4s, v1.4s
    fmin v20.4s, v20.4s, v1.4s
    fmin v21.4s, v21.4s, v1.4s
    fmin v22.4s, v22.4s, v1.4s
    fmin v23.4s, v23.4s, v1.4s
    fmin v24.4s, v24.4s, v1.4s
    fmin v25.4s, v25.4s, v1.4s
    fmin v26.4s, v26.4s, v1.4s
    fmin v27.4s, v27.4s, v1.4s
    fmin v28.4s, v28.4s, v1.4s
    fmin v29.4s, v29.4s, v1.4s
    fmin v30.4s, v30.4s, v1.4s
    fmin v31.4s, v31.4s, v1.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
    fmax v12.4s, v12.4s, v0.4s
    fmax v13.4s, v13.4s, v0.4s
    fmax v14.4s, v14.4s, v0.4s
    fmax v15.4s, v15.4s, v0.4s
    fmax v16.4s, v16.4s, v0.4s
    fmax v17.4s, v17.4s, v0.4s
    fmax v18.4s, v18.4s, v0.4s
    fmax v19.4s, v19.4s, v0.4s
    fmax v20.4s, v20.4s, v0.4s
    fmax v21.4s, v21.4s, v0.4s
    fmax v22.4s, v22.4s, v0.4s
    fmax v23.4s, v23.4s, v0.4s
    fmax v24.4s, v24.4s, v0.4s
    fmax v25.4s, v25.4s, v0.4s
    fmax v26.4s, v26.4s, v0.4s
    fmax v27.4s, v27.4s, v0.4s
    fmax v28.4s, v28.4s, v0.4s
    fmax v29.4s, v29.4s, v0.4s
    fmax v30.4s, v30.4s, v0.4s
    fmax v31.4s, v31.4s, v0.4s
KAI_ASM_LABEL(label_254)  // Height 6: No activation
    cmp x11, #0x10
    bge label_263
    tbz x11, #3, label_258
    st1 { v8.4s }, [x12], #0x10
    st1 { v9.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v13.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v17.4s }, [x6], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v21.4s }, [x5], #0x10
    st1 { v24.4s }, [x4], #0x10
    st1 { v25.4s }, [x4], #0x10
    st1 { v28.4s }, [x3], #0x10
    st1 { v29.4s }, [x3], #0x10
    tbz x11, #2, label_256
    st1 { v10.4s }, [x12], #0x10
    st1 { v14.4s }, [x7], #0x10
    st1 { v18.4s }, [x6], #0x10
    st1 { v22.4s }, [x5], #0x10
    st1 { v26.4s }, [x4], #0x10
    st1 { v30.4s }, [x3], #0x10
    tbz x11, #1, label_255
    str d11, [x12], #0x8
    str d15, [x7], #0x8
    str d19, [x6], #0x8
    str d23, [x5], #0x8
    str d27, [x4], #0x8
    str d31, [x3], #0x8
    tbz x11, #0, label_262
    st1 { v11.s }[2], [x12]
    st1 { v15.s }[2], [x7]
    st1 { v19.s }[2], [x6]
    st1 { v23.s }[2], [x5]
    st1 { v27.s }[2], [x4]
    st1 { v31.s }[2], [x3]
    b label_262
KAI_ASM_LABEL(label_255)  // Height 6: Partial direct writeback: partial_0_12
    tbz x11, #0, label_262
    str s11, [x12, #0]
    str s15, [x7, #0]
    str s19, [x6, #0]
    str s23, [x5, #0]
    str s27, [x4, #0]
    str s31, [x3, #0]
    b label_262
KAI_ASM_LABEL(label_256)  // Height 6: Partial direct writeback: partial_1_8
    tbz x11, #1, label_257
    str d10, [x12], #0x8
    str d14, [x7], #0x8
    str d18, [x6], #0x8
    str d22, [x5], #0x8
    str d26, [x4], #0x8
    str d30, [x3], #0x8
    tbz x11, #0, label_262
    st1 { v10.s }[2], [x12]
    st1 { v14.s }[2], [x7]
    st1 { v18.s }[2], [x6]
    st1 { v22.s }[2], [x5]
    st1 { v26.s }[2], [x4]
    st1 { v30.s }[2], [x3]
    b label_262
KAI_ASM_LABEL(label_257)  // Height 6: Partial direct writeback: partial_0_8
    tbz x11, #0, label_262
    str s10, [x12, #0]
    str s14, [x7, #0]
    str s18, [x6, #0]
    str s22, [x5, #0]
    str s26, [x4, #0]
    str s30, [x3, #0]
    b label_262
KAI_ASM_LABEL(label_258)  // Height 6: Partial direct writeback: partial_2_0
    tbz x11, #2, label_260
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v24.4s }, [x4], #0x10
    st1 { v28.4s }, [x3], #0x10
    tbz x11, #1, label_259
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    str d25, [x4], #0x8
    str d29, [x3], #0x8
    tbz x11, #0, label_262
    st1 { v9.s }[2], [x12]
    st1 { v13.s }[2], [x7]
    st1 { v17.s }[2], [x6]
    st1 { v21.s }[2], [x5]
    st1 { v25.s }[2], [x4]
    st1 { v29.s }[2], [x3]
    b label_262
KAI_ASM_LABEL(label_259)  // Height 6: Partial direct writeback: partial_0_4
    tbz x11, #0, label_262
    str s9, [x12, #0]
    str s13, [x7, #0]
    str s17, [x6, #0]
    str s21, [x5, #0]
    str s25, [x4, #0]
    str s29, [x3, #0]
    b label_262
KAI_ASM_LABEL(label_260)  // Height 6: Partial direct writeback: partial_1_0
    tbz x11, #1, label_261
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    str d24, [x4], #0x8
    str d28, [x3], #0x8
    tbz x11, #0, label_262
    st1 { v8.s }[2], [x12]
    st1 { v12.s }[2], [x7]
    st1 { v16.s }[2], [x6]
    st1 { v20.s }[2], [x5]
    st1 { v24.s }[2], [x4]
    st1 { v28.s }[2], [x3]
    b label_262
KAI_ASM_LABEL(label_261)  // Height 6: Partial direct writeback: partial_0_0
    str s8, [x12, #0]
    str s12, [x7, #0]
    str s16, [x6, #0]
    str s20, [x5, #0]
    str s24, [x4, #0]
    str s28, [x3, #0]
KAI_ASM_LABEL(label_262)  // Height 6: Partial direct writeback: Done
    b label_264
KAI_ASM_LABEL(label_263)  // Height 6: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    str q10, [x12, #0x20]
    str q11, [x12, #0x30]
    add x12, x12, #0x40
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
KAI_ASM_LABEL(label_264)  // Height 6: Writeback done
    subs x11, x11, #0x10
    bgt label_222
    add x16, x16, #0x6
    cmp x16, x15
    blt label_1
KAI_ASM_LABEL(label_265)  // Exit
    add SP, SP, #0x40
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_hybrid_bf16fp32_dot_6x16)

    KAI_ASM_END
