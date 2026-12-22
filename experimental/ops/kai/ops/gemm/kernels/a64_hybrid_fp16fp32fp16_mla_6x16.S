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

    KAI_ASM_CODE(a64_hybrid_fp16fp32fp16_mla_6x16)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_hybrid_fp16fp32fp16_mla_6x16)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_hybrid_fp16fp32fp16_mla_6x16)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_hybrid_fp16fp32fp16_mla_6x16)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    mov x9, #0xfc00
    mov x8, #0x7c00
    mov x7, #0x3f800000
    sub SP, SP, #0x20
    mov x16, #0
    ldr x6, [x0, #0x40]
    ldr w5, [x0, #0x94]
    ldrh w1, [x0, #0xa8]
    ldrh w3, [x0, #0xac]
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
    bge label_211
    cmp x1, #0x4
    bgt label_169
    beq label_127
    cmp x1, #0x2
    bgt label_85
    beq label_43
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
    cmp x2, #0x8
    blt label_4
KAI_ASM_LABEL(label_3)  // Height 1: Partial bias load: vector loop
    ld1 { v0.8h }, [x9], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q0, [x1, #0]
    add x1, x1, #0x10
    bge label_3
KAI_ASM_LABEL(label_4)  // Height 1: Partial bias load: vector loop skip
    cbz x2, label_6
KAI_ASM_LABEL(label_5)  // Height 1: Partial bias load: element loop
    ldr h0, [x9], #0x2
    subs x2, x2, #0x1
    str h0, [x1, #0]
    add x1, x1, #0x2
    bgt label_5
KAI_ASM_LABEL(label_6)  // Height 1: Partial bias load: element loop skip
KAI_ASM_LABEL(label_7)  // Height 1: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    b label_9
KAI_ASM_LABEL(label_8)  // Height 1: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    add x9, x9, #0x20
KAI_ASM_LABEL(label_9)  // Height 1: bias load done
    add x1, x0, #0x94
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    ld1r { v0.4s }, [x1]
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    b label_22
KAI_ASM_LABEL(label_10)  // Height 1: no bias
    tbz x14, #0, label_21
    cmp x11, #0x10
    bge label_19
    tbz x11, #3, label_14
    ld1 { v8.4s }, [x12], #0x10
    tbz x11, #2, label_12
    ldr d9, [x12], #0x8
    tbz x11, #1, label_11
    ld1 { v9.s }[2], [x12], #0x4
    mov x1, #0x1c
    tbz x11, #0, label_18
    ld1 { v9.h }[6], [x12]
    b label_18
KAI_ASM_LABEL(label_11)  // Height 1: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x11, #0, label_18
    ld1 { v9.h }[4], [x12]
    b label_18
KAI_ASM_LABEL(label_12)  // Height 1: Partial accumulate: partial_1_8
    tbz x11, #1, label_13
    ldr s9, [x12], #0x4
    mov x1, #0x14
    tbz x11, #0, label_18
    ld1 { v9.h }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_13)  // Height 1: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x11, #0, label_18
    ldr h9, [x12, #0]
    b label_18
KAI_ASM_LABEL(label_14)  // Height 1: Partial accumulate: partial_2_0
    tbz x11, #2, label_16
    ldr d8, [x12], #0x8
    tbz x11, #1, label_15
    ld1 { v8.s }[2], [x12], #0x4
    mov x1, #0xc
    tbz x11, #0, label_18
    ld1 { v8.h }[6], [x12]
    b label_18
KAI_ASM_LABEL(label_15)  // Height 1: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x11, #0, label_18
    ld1 { v8.h }[4], [x12]
    b label_18
KAI_ASM_LABEL(label_16)  // Height 1: Partial accumulate: partial_1_0
    tbz x11, #1, label_17
    ldr s8, [x12], #0x4
    mov x1, #0x4
    tbz x11, #0, label_18
    ld1 { v8.h }[2], [x12]
    b label_18
KAI_ASM_LABEL(label_17)  // Height 1: Partial accumulate: partial_0_0
    ldr h8, [x12, #0]
    mov x1, #0
KAI_ASM_LABEL(label_18)  // Height 1: Partial accumulate: Done
    sub x12, x12, x1
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    b label_20
KAI_ASM_LABEL(label_19)  // Height 1: full accumulate
    ldr q1, [x12, #0]
    ldr q0, [x12, #0x10]
    fcvtl v8.4s, v1.4h
    fcvtl2 v9.4s, v1.8h
    fcvtl v10.4s, v0.4h
    fcvtl2 v11.4s, v0.8h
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
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    ldr q6, [x10, #0x20]
    sub x7, x7, #0x8
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    ldr q7, [x10, #0x30]
    add x8, x8, #0x10
    cmp x7, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    ldr q0, [x8, #0]
    ldr q7, [x10, #0x10]
    bge label_26
KAI_ASM_LABEL(label_27)  // Height 1: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    ldr q6, [x10, #0x20]
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    ldr q7, [x10, #0x30]
    sub x7, x7, #0x8
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
KAI_ASM_LABEL(label_28)  // Height 1: Multiply loop: Main loop skip
    cbz x7, label_30
KAI_ASM_LABEL(label_29)  // Height 1: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr q6, [x10, #0]
    sub x7, x7, #0x1
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    cbnz x7, label_29
KAI_ASM_LABEL(label_30)  // Height 1: Multiply loop: No odd multiplies
    tbz x14, #3, label_31
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_24
KAI_ASM_LABEL(label_31)  // Height 1: no string loop
    prfm pstl1keep, [x12, #0]
    tbz x14, #1, label_32
    add x2, x0, #0xac
    add x1, x0, #0x90
    ld1r { v2.8h }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtl v2.4s, v2.4h
    fmul v8.4s, v8.4s, v1.4s
    fmul v9.4s, v9.4s, v1.4s
    fmul v10.4s, v10.4s, v1.4s
    fmul v11.4s, v11.4s, v1.4s
    fcvtl v0.4s, v0.4h
    fmin v8.4s, v8.4s, v2.4s
    fmin v9.4s, v9.4s, v2.4s
    fmin v10.4s, v10.4s, v2.4s
    fmin v11.4s, v11.4s, v2.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
KAI_ASM_LABEL(label_32)  // Height 1: No activation
    fcvtn v8.4h, v8.4s
    cmp x11, #0x10
    fcvtn2 v8.8h, v9.4s
    fcvtn v9.4h, v10.4s
    fcvtn2 v9.8h, v11.4s
    bge label_41
    tbz x11, #3, label_36
    st1 { v8.4s }, [x12], #0x10
    tbz x11, #2, label_34
    str d9, [x12], #0x8
    tbz x11, #1, label_33
    st1 { v9.s }[2], [x12], #0x4
    tbz x11, #0, label_40
    st1 { v9.h }[6], [x12]
    b label_40
KAI_ASM_LABEL(label_33)  // Height 1: Partial direct writeback: partial_0_12
    tbz x11, #0, label_40
    st1 { v9.h }[4], [x12]
    b label_40
KAI_ASM_LABEL(label_34)  // Height 1: Partial direct writeback: partial_1_8
    tbz x11, #1, label_35
    str s9, [x12], #0x4
    tbz x11, #0, label_40
    st1 { v9.h }[2], [x12]
    b label_40
KAI_ASM_LABEL(label_35)  // Height 1: Partial direct writeback: partial_0_8
    tbz x11, #0, label_40
    str h9, [x12, #0]
    b label_40
KAI_ASM_LABEL(label_36)  // Height 1: Partial direct writeback: partial_2_0
    tbz x11, #2, label_38
    str d8, [x12], #0x8
    tbz x11, #1, label_37
    st1 { v8.s }[2], [x12], #0x4
    tbz x11, #0, label_40
    st1 { v8.h }[6], [x12]
    b label_40
KAI_ASM_LABEL(label_37)  // Height 1: Partial direct writeback: partial_0_4
    tbz x11, #0, label_40
    st1 { v8.h }[4], [x12]
    b label_40
KAI_ASM_LABEL(label_38)  // Height 1: Partial direct writeback: partial_1_0
    tbz x11, #1, label_39
    str s8, [x12], #0x4
    tbz x11, #0, label_40
    st1 { v8.h }[2], [x12]
    b label_40
KAI_ASM_LABEL(label_39)  // Height 1: Partial direct writeback: partial_0_0
    str h8, [x12, #0]
KAI_ASM_LABEL(label_40)  // Height 1: Partial direct writeback: Done
    b label_42
KAI_ASM_LABEL(label_41)  // Height 1: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    add x12, x12, #0x20
KAI_ASM_LABEL(label_42)  // Height 1: Writeback done
    subs x11, x11, #0x10
    bgt label_2
    b label_253
KAI_ASM_LABEL(label_43)  // Height 2
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_44)  // Height 2: Column loop
    cbz x9, label_52
    cmp x11, #0x10
    bge label_50
    cbnz x16, label_49
    mov x2, x11
    mov x1, SP
    cmp x2, #0x8
    blt label_46
KAI_ASM_LABEL(label_45)  // Height 2: Partial bias load: vector loop
    ld1 { v0.8h }, [x9], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q0, [x1, #0]
    add x1, x1, #0x10
    bge label_45
KAI_ASM_LABEL(label_46)  // Height 2: Partial bias load: vector loop skip
    cbz x2, label_48
KAI_ASM_LABEL(label_47)  // Height 2: Partial bias load: element loop
    ldr h0, [x9], #0x2
    subs x2, x2, #0x1
    str h0, [x1, #0]
    add x1, x1, #0x2
    bgt label_47
KAI_ASM_LABEL(label_48)  // Height 2: Partial bias load: element loop skip
KAI_ASM_LABEL(label_49)  // Height 2: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    b label_51
KAI_ASM_LABEL(label_50)  // Height 2: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    add x9, x9, #0x20
KAI_ASM_LABEL(label_51)  // Height 2: bias load done
    add x1, x0, #0x94
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    ld1r { v0.4s }, [x1]
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fmul v10.4s, v10.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    b label_64
KAI_ASM_LABEL(label_52)  // Height 2: no bias
    tbz x14, #0, label_63
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    bge label_61
    tbz x11, #3, label_56
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    tbz x11, #2, label_54
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    tbz x11, #1, label_53
    ld1 { v9.s }[2], [x12], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    tbz x11, #0, label_60
    ld1 { v9.h }[6], [x12]
    ld1 { v13.h }[6], [x7]
    b label_60
KAI_ASM_LABEL(label_53)  // Height 2: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x11, #0, label_60
    ld1 { v9.h }[4], [x12]
    ld1 { v13.h }[4], [x7]
    b label_60
KAI_ASM_LABEL(label_54)  // Height 2: Partial accumulate: partial_1_8
    tbz x11, #1, label_55
    ldr s9, [x12], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    tbz x11, #0, label_60
    ld1 { v9.h }[2], [x12]
    ld1 { v13.h }[2], [x7]
    b label_60
KAI_ASM_LABEL(label_55)  // Height 2: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x11, #0, label_60
    ldr h9, [x12, #0]
    ldr h13, [x7, #0]
    b label_60
KAI_ASM_LABEL(label_56)  // Height 2: Partial accumulate: partial_2_0
    tbz x11, #2, label_58
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    tbz x11, #1, label_57
    ld1 { v8.s }[2], [x12], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    tbz x11, #0, label_60
    ld1 { v8.h }[6], [x12]
    ld1 { v12.h }[6], [x7]
    b label_60
KAI_ASM_LABEL(label_57)  // Height 2: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x11, #0, label_60
    ld1 { v8.h }[4], [x12]
    ld1 { v12.h }[4], [x7]
    b label_60
KAI_ASM_LABEL(label_58)  // Height 2: Partial accumulate: partial_1_0
    tbz x11, #1, label_59
    ldr s8, [x12], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    tbz x11, #0, label_60
    ld1 { v8.h }[2], [x12]
    ld1 { v12.h }[2], [x7]
    b label_60
KAI_ASM_LABEL(label_59)  // Height 2: Partial accumulate: partial_0_0
    ldr h8, [x12, #0]
    ldr h12, [x7, #0]
    mov x1, #0
KAI_ASM_LABEL(label_60)  // Height 2: Partial accumulate: Done
    sub x12, x12, x1
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fcvtl2 v15.4s, v13.8h
    fcvtl v14.4s, v13.4h
    fcvtl2 v13.4s, v12.8h
    fcvtl v12.4s, v12.4h
    b label_62
KAI_ASM_LABEL(label_61)  // Height 2: full accumulate
    ldr q3, [x12, #0]
    ldr q2, [x12, #0x10]
    ldr q1, [x7, #0]
    ldr q0, [x7, #0x10]
    fcvtl v8.4s, v3.4h
    fcvtl2 v9.4s, v3.8h
    fcvtl v10.4s, v2.4h
    fcvtl2 v11.4s, v2.8h
    fcvtl v12.4s, v1.4h
    fcvtl2 v13.4s, v1.8h
    fcvtl v14.4s, v0.4h
    fcvtl2 v15.4s, v0.8h
KAI_ASM_LABEL(label_62)  // Height 2: Apply scale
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
    b label_64
KAI_ASM_LABEL(label_63)  // Height 2: no accumulate
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
KAI_ASM_LABEL(label_64)  // Height 2: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_65
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    b label_67
KAI_ASM_LABEL(label_65)  // Height 2: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_66)  // Height 2: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    cbnz x13, label_67
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
KAI_ASM_LABEL(label_67)  // Height 2: input setup done
    cmp x7, #0x8
    blt label_70
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_69
KAI_ASM_LABEL(label_68)  // Height 2: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    ldr q6, [x10, #0x20]
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    cmp x7, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    ldr q7, [x10, #0x30]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
    ldr q1, [x6, #0]
    ldr q7, [x10, #0x10]
    bge label_68
KAI_ASM_LABEL(label_69)  // Height 2: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    ldr q6, [x10, #0x20]
    sub x7, x7, #0x8
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
KAI_ASM_LABEL(label_70)  // Height 2: Multiply loop: Main loop skip
    cbz x7, label_72
KAI_ASM_LABEL(label_71)  // Height 2: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    cbnz x7, label_71
KAI_ASM_LABEL(label_72)  // Height 2: Multiply loop: No odd multiplies
    tbz x14, #3, label_73
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_66
KAI_ASM_LABEL(label_73)  // Height 2: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x12, #0]
    add x7, x12, x1
    prfm pstl1keep, [x7, #0]
    tbz x14, #1, label_74
    add x2, x0, #0xac
    add x1, x0, #0x90
    ld1r { v2.8h }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtl v2.4s, v2.4h
    fmul v8.4s, v8.4s, v1.4s
    fmul v9.4s, v9.4s, v1.4s
    fmul v10.4s, v10.4s, v1.4s
    fmul v11.4s, v11.4s, v1.4s
    fmul v12.4s, v12.4s, v1.4s
    fmul v13.4s, v13.4s, v1.4s
    fmul v14.4s, v14.4s, v1.4s
    fmul v15.4s, v15.4s, v1.4s
    fcvtl v0.4s, v0.4h
    fmin v8.4s, v8.4s, v2.4s
    fmin v9.4s, v9.4s, v2.4s
    fmin v10.4s, v10.4s, v2.4s
    fmin v11.4s, v11.4s, v2.4s
    fmin v12.4s, v12.4s, v2.4s
    fmin v13.4s, v13.4s, v2.4s
    fmin v14.4s, v14.4s, v2.4s
    fmin v15.4s, v15.4s, v2.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
    fmax v12.4s, v12.4s, v0.4s
    fmax v13.4s, v13.4s, v0.4s
    fmax v14.4s, v14.4s, v0.4s
    fmax v15.4s, v15.4s, v0.4s
KAI_ASM_LABEL(label_74)  // Height 2: No activation
    fcvtn v8.4h, v8.4s
    fcvtn v12.4h, v12.4s
    cmp x11, #0x10
    fcvtn2 v8.8h, v9.4s
    fcvtn v9.4h, v10.4s
    fcvtn2 v12.8h, v13.4s
    fcvtn v13.4h, v14.4s
    fcvtn2 v9.8h, v11.4s
    fcvtn2 v13.8h, v15.4s
    bge label_83
    tbz x11, #3, label_78
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    tbz x11, #2, label_76
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    tbz x11, #1, label_75
    st1 { v9.s }[2], [x12], #0x4
    st1 { v13.s }[2], [x7], #0x4
    tbz x11, #0, label_82
    st1 { v9.h }[6], [x12]
    st1 { v13.h }[6], [x7]
    b label_82
KAI_ASM_LABEL(label_75)  // Height 2: Partial direct writeback: partial_0_12
    tbz x11, #0, label_82
    st1 { v9.h }[4], [x12]
    st1 { v13.h }[4], [x7]
    b label_82
KAI_ASM_LABEL(label_76)  // Height 2: Partial direct writeback: partial_1_8
    tbz x11, #1, label_77
    str s9, [x12], #0x4
    str s13, [x7], #0x4
    tbz x11, #0, label_82
    st1 { v9.h }[2], [x12]
    st1 { v13.h }[2], [x7]
    b label_82
KAI_ASM_LABEL(label_77)  // Height 2: Partial direct writeback: partial_0_8
    tbz x11, #0, label_82
    str h9, [x12, #0]
    str h13, [x7, #0]
    b label_82
KAI_ASM_LABEL(label_78)  // Height 2: Partial direct writeback: partial_2_0
    tbz x11, #2, label_80
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    tbz x11, #1, label_79
    st1 { v8.s }[2], [x12], #0x4
    st1 { v12.s }[2], [x7], #0x4
    tbz x11, #0, label_82
    st1 { v8.h }[6], [x12]
    st1 { v12.h }[6], [x7]
    b label_82
KAI_ASM_LABEL(label_79)  // Height 2: Partial direct writeback: partial_0_4
    tbz x11, #0, label_82
    st1 { v8.h }[4], [x12]
    st1 { v12.h }[4], [x7]
    b label_82
KAI_ASM_LABEL(label_80)  // Height 2: Partial direct writeback: partial_1_0
    tbz x11, #1, label_81
    str s8, [x12], #0x4
    str s12, [x7], #0x4
    tbz x11, #0, label_82
    st1 { v8.h }[2], [x12]
    st1 { v12.h }[2], [x7]
    b label_82
KAI_ASM_LABEL(label_81)  // Height 2: Partial direct writeback: partial_0_0
    str h8, [x12, #0]
    str h12, [x7, #0]
KAI_ASM_LABEL(label_82)  // Height 2: Partial direct writeback: Done
    b label_84
KAI_ASM_LABEL(label_83)  // Height 2: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    add x12, x12, #0x20
    str q12, [x7, #0]
    str q13, [x7, #0x10]
KAI_ASM_LABEL(label_84)  // Height 2: Writeback done
    subs x11, x11, #0x10
    bgt label_44
    b label_253
KAI_ASM_LABEL(label_85)  // Height 3
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_86)  // Height 3: Column loop
    cbz x9, label_94
    cmp x11, #0x10
    bge label_92
    cbnz x16, label_91
    mov x2, x11
    mov x1, SP
    cmp x2, #0x8
    blt label_88
KAI_ASM_LABEL(label_87)  // Height 3: Partial bias load: vector loop
    ld1 { v16.8h }, [x9], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_87
KAI_ASM_LABEL(label_88)  // Height 3: Partial bias load: vector loop skip
    cbz x2, label_90
KAI_ASM_LABEL(label_89)  // Height 3: Partial bias load: element loop
    ldr h16, [x9], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_89
KAI_ASM_LABEL(label_90)  // Height 3: Partial bias load: element loop skip
KAI_ASM_LABEL(label_91)  // Height 3: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    b label_93
KAI_ASM_LABEL(label_92)  // Height 3: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    add x9, x9, #0x20
KAI_ASM_LABEL(label_93)  // Height 3: bias load done
    add x1, x0, #0x94
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    ld1r { v16.4s }, [x1]
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    b label_106
KAI_ASM_LABEL(label_94)  // Height 3: no bias
    tbz x14, #0, label_105
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    add x6, x7, x1
    bge label_103
    tbz x11, #3, label_98
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    tbz x11, #2, label_96
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    tbz x11, #1, label_95
    ld1 { v9.s }[2], [x12], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    ld1 { v17.s }[2], [x6], #0x4
    tbz x11, #0, label_102
    ld1 { v9.h }[6], [x12]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    b label_102
KAI_ASM_LABEL(label_95)  // Height 3: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x11, #0, label_102
    ld1 { v9.h }[4], [x12]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    b label_102
KAI_ASM_LABEL(label_96)  // Height 3: Partial accumulate: partial_1_8
    tbz x11, #1, label_97
    ldr s9, [x12], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    ldr s17, [x6], #0x4
    tbz x11, #0, label_102
    ld1 { v9.h }[2], [x12]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    b label_102
KAI_ASM_LABEL(label_97)  // Height 3: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x11, #0, label_102
    ldr h9, [x12, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    b label_102
KAI_ASM_LABEL(label_98)  // Height 3: Partial accumulate: partial_2_0
    tbz x11, #2, label_100
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    tbz x11, #1, label_99
    ld1 { v8.s }[2], [x12], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    ld1 { v16.s }[2], [x6], #0x4
    tbz x11, #0, label_102
    ld1 { v8.h }[6], [x12]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    b label_102
KAI_ASM_LABEL(label_99)  // Height 3: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x11, #0, label_102
    ld1 { v8.h }[4], [x12]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    b label_102
KAI_ASM_LABEL(label_100)  // Height 3: Partial accumulate: partial_1_0
    tbz x11, #1, label_101
    ldr s8, [x12], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    ldr s16, [x6], #0x4
    tbz x11, #0, label_102
    ld1 { v8.h }[2], [x12]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    b label_102
KAI_ASM_LABEL(label_101)  // Height 3: Partial accumulate: partial_0_0
    ldr h8, [x12, #0]
    ldr h12, [x7, #0]
    mov x1, #0
    ldr h16, [x6, #0]
KAI_ASM_LABEL(label_102)  // Height 3: Partial accumulate: Done
    sub x12, x12, x1
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fcvtl2 v15.4s, v13.8h
    fcvtl v14.4s, v13.4h
    fcvtl2 v13.4s, v12.8h
    fcvtl v12.4s, v12.4h
    fcvtl2 v19.4s, v17.8h
    fcvtl v18.4s, v17.4h
    fcvtl2 v17.4s, v16.8h
    fcvtl v16.4s, v16.4h
    b label_104
KAI_ASM_LABEL(label_103)  // Height 3: full accumulate
    ldr q1, [x12, #0]
    ldr q0, [x12, #0x10]
    ldr q18, [x7, #0]
    ldr q16, [x7, #0x10]
    ldr q17, [x6, #0]
    ldr q19, [x6, #0x10]
    fcvtl v8.4s, v1.4h
    fcvtl2 v9.4s, v1.8h
    fcvtl v10.4s, v0.4h
    fcvtl2 v11.4s, v0.8h
    fcvtl v12.4s, v18.4h
    fcvtl2 v13.4s, v18.8h
    fcvtl v14.4s, v16.4h
    fcvtl2 v15.4s, v16.8h
    fcvtl v16.4s, v17.4h
    fcvtl2 v17.4s, v17.8h
    fcvtl v18.4s, v19.4h
    fcvtl2 v19.4s, v19.8h
KAI_ASM_LABEL(label_104)  // Height 3: Apply scale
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
    b label_106
KAI_ASM_LABEL(label_105)  // Height 3: no accumulate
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
KAI_ASM_LABEL(label_106)  // Height 3: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_107
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    b label_109
KAI_ASM_LABEL(label_107)  // Height 3: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_108)  // Height 3: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    cbnz x13, label_109
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
KAI_ASM_LABEL(label_109)  // Height 3: input setup done
    cmp x7, #0x8
    blt label_112
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_111
KAI_ASM_LABEL(label_110)  // Height 3: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    ldr q6, [x10, #0x20]
    cmp x7, #0x10
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200d0)  // fmlal v16.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280d1)  // fmlal2 v17.4s, v6.4h, v2.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200f2)  // fmlal v18.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280f3)  // fmlal2 v19.4s, v7.4h, v2.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200d0)  // fmlal v16.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280d1)  // fmlal2 v17.4s, v6.4h, v2.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200f2)  // fmlal v18.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280f3)  // fmlal2 v19.4s, v7.4h, v2.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200d0)  // fmlal v16.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280d1)  // fmlal2 v17.4s, v6.4h, v2.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200f2)  // fmlal v18.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280f3)  // fmlal2 v19.4s, v7.4h, v2.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208d0)  // fmlal v16.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288d1)  // fmlal2 v17.4s, v6.4h, v2.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208f2)  // fmlal v18.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288f3)  // fmlal2 v19.4s, v7.4h, v2.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208d0)  // fmlal v16.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288d1)  // fmlal2 v17.4s, v6.4h, v2.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208f2)  // fmlal v18.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288f3)  // fmlal2 v19.4s, v7.4h, v2.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208d0)  // fmlal v16.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288d1)  // fmlal2 v17.4s, v6.4h, v2.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208f2)  // fmlal v18.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288f3)  // fmlal2 v19.4s, v7.4h, v2.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208d0)  // fmlal v16.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288d1)  // fmlal2 v17.4s, v6.4h, v2.h[7]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208f2)  // fmlal v18.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
    ldr q1, [x6, #0]
    KAI_ASM_INST(0x6fb288f3)  // fmlal2 v19.4s, v7.4h, v2.h[7]
    ldr q2, [x5, #0]
    ldr q7, [x10, #0x10]
    bge label_110
KAI_ASM_LABEL(label_111)  // Height 3: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    add x5, x5, #0x10
    sub x7, x7, #0x8
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    ldr q6, [x10, #0x20]
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    prfm pldl1keep, [x6, #0x80]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200d0)  // fmlal v16.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280d1)  // fmlal2 v17.4s, v6.4h, v2.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200f2)  // fmlal v18.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280f3)  // fmlal2 v19.4s, v7.4h, v2.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200d0)  // fmlal v16.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280d1)  // fmlal2 v17.4s, v6.4h, v2.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200f2)  // fmlal v18.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280f3)  // fmlal2 v19.4s, v7.4h, v2.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200d0)  // fmlal v16.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280d1)  // fmlal2 v17.4s, v6.4h, v2.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200f2)  // fmlal v18.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280f3)  // fmlal2 v19.4s, v7.4h, v2.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208d0)  // fmlal v16.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288d1)  // fmlal2 v17.4s, v6.4h, v2.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208f2)  // fmlal v18.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288f3)  // fmlal2 v19.4s, v7.4h, v2.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208d0)  // fmlal v16.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288d1)  // fmlal2 v17.4s, v6.4h, v2.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208f2)  // fmlal v18.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288f3)  // fmlal2 v19.4s, v7.4h, v2.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208d0)  // fmlal v16.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288d1)  // fmlal2 v17.4s, v6.4h, v2.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208f2)  // fmlal v18.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288f3)  // fmlal2 v19.4s, v7.4h, v2.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208d0)  // fmlal v16.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288d1)  // fmlal2 v17.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208f2)  // fmlal v18.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288f3)  // fmlal2 v19.4s, v7.4h, v2.h[7]
KAI_ASM_LABEL(label_112)  // Height 3: Multiply loop: Main loop skip
    cbz x7, label_114
KAI_ASM_LABEL(label_113)  // Height 3: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr h2, [x5], #0x2
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    cbnz x7, label_113
KAI_ASM_LABEL(label_114)  // Height 3: Multiply loop: No odd multiplies
    tbz x14, #3, label_115
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_108
KAI_ASM_LABEL(label_115)  // Height 3: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x12, #0]
    add x7, x12, x1
    prfm pstl1keep, [x7, #0]
    add x6, x7, x1
    prfm pstl1keep, [x6, #0]
    tbz x14, #1, label_116
    add x2, x0, #0xac
    add x1, x0, #0x90
    ld1r { v2.8h }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtl v2.4s, v2.4h
    fmul v8.4s, v8.4s, v1.4s
    fmul v9.4s, v9.4s, v1.4s
    fmul v10.4s, v10.4s, v1.4s
    fmul v11.4s, v11.4s, v1.4s
    fmul v12.4s, v12.4s, v1.4s
    fmul v13.4s, v13.4s, v1.4s
    fmul v14.4s, v14.4s, v1.4s
    fmul v15.4s, v15.4s, v1.4s
    fmul v16.4s, v16.4s, v1.4s
    fmul v17.4s, v17.4s, v1.4s
    fmul v18.4s, v18.4s, v1.4s
    fmul v19.4s, v19.4s, v1.4s
    fcvtl v0.4s, v0.4h
    fmin v8.4s, v8.4s, v2.4s
    fmin v9.4s, v9.4s, v2.4s
    fmin v10.4s, v10.4s, v2.4s
    fmin v11.4s, v11.4s, v2.4s
    fmin v12.4s, v12.4s, v2.4s
    fmin v13.4s, v13.4s, v2.4s
    fmin v14.4s, v14.4s, v2.4s
    fmin v15.4s, v15.4s, v2.4s
    fmin v16.4s, v16.4s, v2.4s
    fmin v17.4s, v17.4s, v2.4s
    fmin v18.4s, v18.4s, v2.4s
    fmin v19.4s, v19.4s, v2.4s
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
KAI_ASM_LABEL(label_116)  // Height 3: No activation
    fcvtn v8.4h, v8.4s
    fcvtn v12.4h, v12.4s
    cmp x11, #0x10
    fcvtn v16.4h, v16.4s
    fcvtn2 v8.8h, v9.4s
    fcvtn v9.4h, v10.4s
    fcvtn2 v12.8h, v13.4s
    fcvtn v13.4h, v14.4s
    fcvtn2 v16.8h, v17.4s
    fcvtn v17.4h, v18.4s
    fcvtn2 v9.8h, v11.4s
    fcvtn2 v13.8h, v15.4s
    fcvtn2 v17.8h, v19.4s
    bge label_125
    tbz x11, #3, label_120
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    tbz x11, #2, label_118
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    tbz x11, #1, label_117
    st1 { v9.s }[2], [x12], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    tbz x11, #0, label_124
    st1 { v9.h }[6], [x12]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    b label_124
KAI_ASM_LABEL(label_117)  // Height 3: Partial direct writeback: partial_0_12
    tbz x11, #0, label_124
    st1 { v9.h }[4], [x12]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    b label_124
KAI_ASM_LABEL(label_118)  // Height 3: Partial direct writeback: partial_1_8
    tbz x11, #1, label_119
    str s9, [x12], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    tbz x11, #0, label_124
    st1 { v9.h }[2], [x12]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    b label_124
KAI_ASM_LABEL(label_119)  // Height 3: Partial direct writeback: partial_0_8
    tbz x11, #0, label_124
    str h9, [x12, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    b label_124
KAI_ASM_LABEL(label_120)  // Height 3: Partial direct writeback: partial_2_0
    tbz x11, #2, label_122
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    tbz x11, #1, label_121
    st1 { v8.s }[2], [x12], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    tbz x11, #0, label_124
    st1 { v8.h }[6], [x12]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    b label_124
KAI_ASM_LABEL(label_121)  // Height 3: Partial direct writeback: partial_0_4
    tbz x11, #0, label_124
    st1 { v8.h }[4], [x12]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    b label_124
KAI_ASM_LABEL(label_122)  // Height 3: Partial direct writeback: partial_1_0
    tbz x11, #1, label_123
    str s8, [x12], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    tbz x11, #0, label_124
    st1 { v8.h }[2], [x12]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    b label_124
KAI_ASM_LABEL(label_123)  // Height 3: Partial direct writeback: partial_0_0
    str h8, [x12, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
KAI_ASM_LABEL(label_124)  // Height 3: Partial direct writeback: Done
    b label_126
KAI_ASM_LABEL(label_125)  // Height 3: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    add x12, x12, #0x20
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
KAI_ASM_LABEL(label_126)  // Height 3: Writeback done
    subs x11, x11, #0x10
    bgt label_86
    b label_253
KAI_ASM_LABEL(label_127)  // Height 4
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_128)  // Height 4: Column loop
    cbz x9, label_136
    cmp x11, #0x10
    bge label_134
    cbnz x16, label_133
    mov x2, x11
    mov x1, SP
    cmp x2, #0x8
    blt label_130
KAI_ASM_LABEL(label_129)  // Height 4: Partial bias load: vector loop
    ld1 { v16.8h }, [x9], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_129
KAI_ASM_LABEL(label_130)  // Height 4: Partial bias load: vector loop skip
    cbz x2, label_132
KAI_ASM_LABEL(label_131)  // Height 4: Partial bias load: element loop
    ldr h16, [x9], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_131
KAI_ASM_LABEL(label_132)  // Height 4: Partial bias load: element loop skip
KAI_ASM_LABEL(label_133)  // Height 4: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    b label_135
KAI_ASM_LABEL(label_134)  // Height 4: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    add x9, x9, #0x20
KAI_ASM_LABEL(label_135)  // Height 4: bias load done
    add x1, x0, #0x94
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    ld1r { v16.4s }, [x1]
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    mov v20.16b, v8.16b
    mov v21.16b, v9.16b
    mov v22.16b, v10.16b
    mov v23.16b, v11.16b
    b label_148
KAI_ASM_LABEL(label_136)  // Height 4: no bias
    tbz x14, #0, label_147
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    add x6, x7, x1
    add x5, x6, x1
    bge label_145
    tbz x11, #3, label_140
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    tbz x11, #2, label_138
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    tbz x11, #1, label_137
    ld1 { v9.s }[2], [x12], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    ld1 { v17.s }[2], [x6], #0x4
    ld1 { v21.s }[2], [x5], #0x4
    tbz x11, #0, label_144
    ld1 { v9.h }[6], [x12]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    ld1 { v21.h }[6], [x5]
    b label_144
KAI_ASM_LABEL(label_137)  // Height 4: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x11, #0, label_144
    ld1 { v9.h }[4], [x12]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    ld1 { v21.h }[4], [x5]
    b label_144
KAI_ASM_LABEL(label_138)  // Height 4: Partial accumulate: partial_1_8
    tbz x11, #1, label_139
    ldr s9, [x12], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    ldr s17, [x6], #0x4
    ldr s21, [x5], #0x4
    tbz x11, #0, label_144
    ld1 { v9.h }[2], [x12]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    ld1 { v21.h }[2], [x5]
    b label_144
KAI_ASM_LABEL(label_139)  // Height 4: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x11, #0, label_144
    ldr h9, [x12, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    ldr h21, [x5, #0]
    b label_144
KAI_ASM_LABEL(label_140)  // Height 4: Partial accumulate: partial_2_0
    tbz x11, #2, label_142
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    tbz x11, #1, label_141
    ld1 { v8.s }[2], [x12], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    ld1 { v16.s }[2], [x6], #0x4
    ld1 { v20.s }[2], [x5], #0x4
    tbz x11, #0, label_144
    ld1 { v8.h }[6], [x12]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    ld1 { v20.h }[6], [x5]
    b label_144
KAI_ASM_LABEL(label_141)  // Height 4: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x11, #0, label_144
    ld1 { v8.h }[4], [x12]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    ld1 { v20.h }[4], [x5]
    b label_144
KAI_ASM_LABEL(label_142)  // Height 4: Partial accumulate: partial_1_0
    tbz x11, #1, label_143
    ldr s8, [x12], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    ldr s16, [x6], #0x4
    ldr s20, [x5], #0x4
    tbz x11, #0, label_144
    ld1 { v8.h }[2], [x12]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    ld1 { v20.h }[2], [x5]
    b label_144
KAI_ASM_LABEL(label_143)  // Height 4: Partial accumulate: partial_0_0
    ldr h8, [x12, #0]
    ldr h12, [x7, #0]
    mov x1, #0
    ldr h16, [x6, #0]
    ldr h20, [x5, #0]
KAI_ASM_LABEL(label_144)  // Height 4: Partial accumulate: Done
    sub x12, x12, x1
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fcvtl2 v15.4s, v13.8h
    fcvtl v14.4s, v13.4h
    fcvtl2 v13.4s, v12.8h
    fcvtl v12.4s, v12.4h
    fcvtl2 v19.4s, v17.8h
    fcvtl v18.4s, v17.4h
    fcvtl2 v17.4s, v16.8h
    fcvtl v16.4s, v16.4h
    fcvtl2 v23.4s, v21.8h
    fcvtl v22.4s, v21.4h
    fcvtl2 v21.4s, v20.8h
    fcvtl v20.4s, v20.4h
    b label_146
KAI_ASM_LABEL(label_145)  // Height 4: full accumulate
    ldr q22, [x12, #0]
    ldr q20, [x12, #0x10]
    ldr q18, [x7, #0]
    ldr q16, [x7, #0x10]
    ldr q17, [x6, #0]
    ldr q19, [x6, #0x10]
    ldr q21, [x5, #0]
    ldr q23, [x5, #0x10]
    fcvtl v8.4s, v22.4h
    fcvtl2 v9.4s, v22.8h
    fcvtl v10.4s, v20.4h
    fcvtl2 v11.4s, v20.8h
    fcvtl v12.4s, v18.4h
    fcvtl2 v13.4s, v18.8h
    fcvtl v14.4s, v16.4h
    fcvtl2 v15.4s, v16.8h
    fcvtl v16.4s, v17.4h
    fcvtl2 v17.4s, v17.8h
    fcvtl v18.4s, v19.4h
    fcvtl2 v19.4s, v19.8h
    fcvtl v20.4s, v21.4h
    fcvtl2 v21.4s, v21.8h
    fcvtl v22.4s, v23.4h
    fcvtl2 v23.4s, v23.8h
KAI_ASM_LABEL(label_146)  // Height 4: Apply scale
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
    b label_148
KAI_ASM_LABEL(label_147)  // Height 4: no accumulate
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
KAI_ASM_LABEL(label_148)  // Height 4: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_149
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    b label_151
KAI_ASM_LABEL(label_149)  // Height 4: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_150)  // Height 4: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x13, LSL #0x3]
    ldr x7, [x2, x13, LSL #0x3]
    add x1, x1, x16, LSL #3
    ldr x8, [x1, #0]
    ldr x6, [x1, #0x8]
    ldr x5, [x1, #0x10]
    ldr x4, [x1, #0x18]
    cbnz x13, label_151
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
    add x4, x4, x3, LSL #1
KAI_ASM_LABEL(label_151)  // Height 4: input setup done
    cmp x7, #0x8
    blt label_154
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q3, [x4, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_153
KAI_ASM_LABEL(label_152)  // Height 4: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300d4)  // fmlal v20.4s, v6.4h, v3.h[0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    add x4, x4, #0x10
    cmp x7, #0x10
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380d5)  // fmlal2 v21.4s, v6.4h, v3.h[0]
    ldr q6, [x10, #0x20]
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    prfm pldl1keep, [x6, #0x80]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300f6)  // fmlal v22.4s, v7.4h, v3.h[0]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380f7)  // fmlal2 v23.4s, v7.4h, v3.h[0]
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200d0)  // fmlal v16.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300d4)  // fmlal v20.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280d1)  // fmlal2 v17.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380d5)  // fmlal2 v21.4s, v6.4h, v3.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200f2)  // fmlal v18.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300f6)  // fmlal v22.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280f3)  // fmlal2 v19.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380f7)  // fmlal2 v23.4s, v7.4h, v3.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200d0)  // fmlal v16.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300d4)  // fmlal v20.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280d1)  // fmlal2 v17.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380d5)  // fmlal2 v21.4s, v6.4h, v3.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200f2)  // fmlal v18.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300f6)  // fmlal v22.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280f3)  // fmlal2 v19.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380f7)  // fmlal2 v23.4s, v7.4h, v3.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200d0)  // fmlal v16.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300d4)  // fmlal v20.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280d1)  // fmlal2 v17.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380d5)  // fmlal2 v21.4s, v6.4h, v3.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200f2)  // fmlal v18.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300f6)  // fmlal v22.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280f3)  // fmlal2 v19.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380f7)  // fmlal2 v23.4s, v7.4h, v3.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208d0)  // fmlal v16.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308d4)  // fmlal v20.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288d1)  // fmlal2 v17.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388d5)  // fmlal2 v21.4s, v6.4h, v3.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208f2)  // fmlal v18.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308f6)  // fmlal v22.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288f3)  // fmlal2 v19.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388f7)  // fmlal2 v23.4s, v7.4h, v3.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208d0)  // fmlal v16.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308d4)  // fmlal v20.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288d1)  // fmlal2 v17.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388d5)  // fmlal2 v21.4s, v6.4h, v3.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208f2)  // fmlal v18.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308f6)  // fmlal v22.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288f3)  // fmlal2 v19.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388f7)  // fmlal2 v23.4s, v7.4h, v3.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208d0)  // fmlal v16.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308d4)  // fmlal v20.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288d1)  // fmlal2 v17.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388d5)  // fmlal2 v21.4s, v6.4h, v3.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208f2)  // fmlal v18.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308f6)  // fmlal v22.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288f3)  // fmlal2 v19.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388f7)  // fmlal2 v23.4s, v7.4h, v3.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208d0)  // fmlal v16.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308d4)  // fmlal v20.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288d1)  // fmlal2 v17.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x6fb388d5)  // fmlal2 v21.4s, v6.4h, v3.h[7]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208f2)  // fmlal v18.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308f6)  // fmlal v22.4s, v7.4h, v3.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
    ldr q1, [x6, #0]
    KAI_ASM_INST(0x6fb288f3)  // fmlal2 v19.4s, v7.4h, v2.h[7]
    ldr q2, [x5, #0]
    KAI_ASM_INST(0x6fb388f7)  // fmlal2 v23.4s, v7.4h, v3.h[7]
    ldr q3, [x4, #0]
    ldr q7, [x10, #0x10]
    bge label_152
KAI_ASM_LABEL(label_153)  // Height 4: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300d4)  // fmlal v20.4s, v6.4h, v3.h[0]
    add x5, x5, #0x10
    add x4, x4, #0x10
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380d5)  // fmlal2 v21.4s, v6.4h, v3.h[0]
    ldr q6, [x10, #0x20]
    sub x7, x7, #0x8
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    prfm pldl1keep, [x5, #0x80]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300f6)  // fmlal v22.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380f7)  // fmlal2 v23.4s, v7.4h, v3.h[0]
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200d0)  // fmlal v16.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300d4)  // fmlal v20.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280d1)  // fmlal2 v17.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380d5)  // fmlal2 v21.4s, v6.4h, v3.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200f2)  // fmlal v18.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300f6)  // fmlal v22.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280f3)  // fmlal2 v19.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380f7)  // fmlal2 v23.4s, v7.4h, v3.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200d0)  // fmlal v16.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300d4)  // fmlal v20.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280d1)  // fmlal2 v17.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380d5)  // fmlal2 v21.4s, v6.4h, v3.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200f2)  // fmlal v18.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300f6)  // fmlal v22.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280f3)  // fmlal2 v19.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380f7)  // fmlal2 v23.4s, v7.4h, v3.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200d0)  // fmlal v16.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300d4)  // fmlal v20.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280d1)  // fmlal2 v17.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380d5)  // fmlal2 v21.4s, v6.4h, v3.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200f2)  // fmlal v18.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300f6)  // fmlal v22.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280f3)  // fmlal2 v19.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380f7)  // fmlal2 v23.4s, v7.4h, v3.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208d0)  // fmlal v16.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308d4)  // fmlal v20.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288d1)  // fmlal2 v17.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388d5)  // fmlal2 v21.4s, v6.4h, v3.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208f2)  // fmlal v18.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308f6)  // fmlal v22.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288f3)  // fmlal2 v19.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388f7)  // fmlal2 v23.4s, v7.4h, v3.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208d0)  // fmlal v16.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308d4)  // fmlal v20.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288d1)  // fmlal2 v17.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388d5)  // fmlal2 v21.4s, v6.4h, v3.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208f2)  // fmlal v18.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308f6)  // fmlal v22.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288f3)  // fmlal2 v19.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388f7)  // fmlal2 v23.4s, v7.4h, v3.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208d0)  // fmlal v16.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308d4)  // fmlal v20.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288d1)  // fmlal2 v17.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388d5)  // fmlal2 v21.4s, v6.4h, v3.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208f2)  // fmlal v18.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308f6)  // fmlal v22.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288f3)  // fmlal2 v19.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388f7)  // fmlal2 v23.4s, v7.4h, v3.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208d0)  // fmlal v16.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308d4)  // fmlal v20.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288d1)  // fmlal2 v17.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x6fb388d5)  // fmlal2 v21.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208f2)  // fmlal v18.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308f6)  // fmlal v22.4s, v7.4h, v3.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288f3)  // fmlal2 v19.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x6fb388f7)  // fmlal2 v23.4s, v7.4h, v3.h[7]
KAI_ASM_LABEL(label_154)  // Height 4: Multiply loop: Main loop skip
    cbz x7, label_156
KAI_ASM_LABEL(label_155)  // Height 4: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr h2, [x5], #0x2
    ldr h3, [x4], #0x2
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300d4)  // fmlal v20.4s, v6.4h, v3.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380d5)  // fmlal2 v21.4s, v6.4h, v3.h[0]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300f6)  // fmlal v22.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380f7)  // fmlal2 v23.4s, v7.4h, v3.h[0]
    cbnz x7, label_155
KAI_ASM_LABEL(label_156)  // Height 4: Multiply loop: No odd multiplies
    tbz x14, #3, label_157
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_150
KAI_ASM_LABEL(label_157)  // Height 4: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x12, #0]
    add x7, x12, x1
    prfm pstl1keep, [x7, #0]
    add x6, x7, x1
    prfm pstl1keep, [x6, #0]
    add x5, x6, x1
    prfm pstl1keep, [x5, #0]
    tbz x14, #1, label_158
    add x2, x0, #0xac
    add x1, x0, #0x90
    ld1r { v2.8h }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtl v2.4s, v2.4h
    fmul v8.4s, v8.4s, v1.4s
    fmul v9.4s, v9.4s, v1.4s
    fmul v10.4s, v10.4s, v1.4s
    fmul v11.4s, v11.4s, v1.4s
    fmul v12.4s, v12.4s, v1.4s
    fmul v13.4s, v13.4s, v1.4s
    fmul v14.4s, v14.4s, v1.4s
    fmul v15.4s, v15.4s, v1.4s
    fmul v16.4s, v16.4s, v1.4s
    fmul v17.4s, v17.4s, v1.4s
    fmul v18.4s, v18.4s, v1.4s
    fmul v19.4s, v19.4s, v1.4s
    fmul v20.4s, v20.4s, v1.4s
    fmul v21.4s, v21.4s, v1.4s
    fmul v22.4s, v22.4s, v1.4s
    fmul v23.4s, v23.4s, v1.4s
    fcvtl v0.4s, v0.4h
    fmin v8.4s, v8.4s, v2.4s
    fmin v9.4s, v9.4s, v2.4s
    fmin v10.4s, v10.4s, v2.4s
    fmin v11.4s, v11.4s, v2.4s
    fmin v12.4s, v12.4s, v2.4s
    fmin v13.4s, v13.4s, v2.4s
    fmin v14.4s, v14.4s, v2.4s
    fmin v15.4s, v15.4s, v2.4s
    fmin v16.4s, v16.4s, v2.4s
    fmin v17.4s, v17.4s, v2.4s
    fmin v18.4s, v18.4s, v2.4s
    fmin v19.4s, v19.4s, v2.4s
    fmin v20.4s, v20.4s, v2.4s
    fmin v21.4s, v21.4s, v2.4s
    fmin v22.4s, v22.4s, v2.4s
    fmin v23.4s, v23.4s, v2.4s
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
KAI_ASM_LABEL(label_158)  // Height 4: No activation
    fcvtn v8.4h, v8.4s
    fcvtn v12.4h, v12.4s
    cmp x11, #0x10
    fcvtn v16.4h, v16.4s
    fcvtn v20.4h, v20.4s
    fcvtn2 v8.8h, v9.4s
    fcvtn v9.4h, v10.4s
    fcvtn2 v12.8h, v13.4s
    fcvtn v13.4h, v14.4s
    fcvtn2 v16.8h, v17.4s
    fcvtn v17.4h, v18.4s
    fcvtn2 v20.8h, v21.4s
    fcvtn v21.4h, v22.4s
    fcvtn2 v9.8h, v11.4s
    fcvtn2 v13.8h, v15.4s
    fcvtn2 v17.8h, v19.4s
    fcvtn2 v21.8h, v23.4s
    bge label_167
    tbz x11, #3, label_162
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v20.4s }, [x5], #0x10
    tbz x11, #2, label_160
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    tbz x11, #1, label_159
    st1 { v9.s }[2], [x12], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    st1 { v21.s }[2], [x5], #0x4
    tbz x11, #0, label_166
    st1 { v9.h }[6], [x12]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    st1 { v21.h }[6], [x5]
    b label_166
KAI_ASM_LABEL(label_159)  // Height 4: Partial direct writeback: partial_0_12
    tbz x11, #0, label_166
    st1 { v9.h }[4], [x12]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    st1 { v21.h }[4], [x5]
    b label_166
KAI_ASM_LABEL(label_160)  // Height 4: Partial direct writeback: partial_1_8
    tbz x11, #1, label_161
    str s9, [x12], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    str s21, [x5], #0x4
    tbz x11, #0, label_166
    st1 { v9.h }[2], [x12]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    st1 { v21.h }[2], [x5]
    b label_166
KAI_ASM_LABEL(label_161)  // Height 4: Partial direct writeback: partial_0_8
    tbz x11, #0, label_166
    str h9, [x12, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    str h21, [x5, #0]
    b label_166
KAI_ASM_LABEL(label_162)  // Height 4: Partial direct writeback: partial_2_0
    tbz x11, #2, label_164
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    tbz x11, #1, label_163
    st1 { v8.s }[2], [x12], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    st1 { v20.s }[2], [x5], #0x4
    tbz x11, #0, label_166
    st1 { v8.h }[6], [x12]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    st1 { v20.h }[6], [x5]
    b label_166
KAI_ASM_LABEL(label_163)  // Height 4: Partial direct writeback: partial_0_4
    tbz x11, #0, label_166
    st1 { v8.h }[4], [x12]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    st1 { v20.h }[4], [x5]
    b label_166
KAI_ASM_LABEL(label_164)  // Height 4: Partial direct writeback: partial_1_0
    tbz x11, #1, label_165
    str s8, [x12], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    str s20, [x5], #0x4
    tbz x11, #0, label_166
    st1 { v8.h }[2], [x12]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    st1 { v20.h }[2], [x5]
    b label_166
KAI_ASM_LABEL(label_165)  // Height 4: Partial direct writeback: partial_0_0
    str h8, [x12, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
    str h20, [x5, #0]
KAI_ASM_LABEL(label_166)  // Height 4: Partial direct writeback: Done
    b label_168
KAI_ASM_LABEL(label_167)  // Height 4: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    add x12, x12, #0x20
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q20, [x5, #0]
    str q21, [x5, #0x10]
KAI_ASM_LABEL(label_168)  // Height 4: Writeback done
    subs x11, x11, #0x10
    bgt label_128
    b label_253
KAI_ASM_LABEL(label_169)  // Height 5
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_170)  // Height 5: Column loop
    cbz x9, label_178
    cmp x11, #0x10
    bge label_176
    cbnz x16, label_175
    mov x2, x11
    mov x1, SP
    cmp x2, #0x8
    blt label_172
KAI_ASM_LABEL(label_171)  // Height 5: Partial bias load: vector loop
    ld1 { v16.8h }, [x9], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_171
KAI_ASM_LABEL(label_172)  // Height 5: Partial bias load: vector loop skip
    cbz x2, label_174
KAI_ASM_LABEL(label_173)  // Height 5: Partial bias load: element loop
    ldr h16, [x9], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_173
KAI_ASM_LABEL(label_174)  // Height 5: Partial bias load: element loop skip
KAI_ASM_LABEL(label_175)  // Height 5: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    b label_177
KAI_ASM_LABEL(label_176)  // Height 5: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    add x9, x9, #0x20
KAI_ASM_LABEL(label_177)  // Height 5: bias load done
    add x1, x0, #0x94
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    ld1r { v16.4s }, [x1]
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
    mov v20.16b, v8.16b
    mov v21.16b, v9.16b
    mov v22.16b, v10.16b
    mov v23.16b, v11.16b
    mov v24.16b, v8.16b
    mov v25.16b, v9.16b
    mov v26.16b, v10.16b
    mov v27.16b, v11.16b
    b label_190
KAI_ASM_LABEL(label_178)  // Height 5: no bias
    tbz x14, #0, label_189
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    bge label_187
    tbz x11, #3, label_182
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v24.4s }, [x4], #0x10
    tbz x11, #2, label_180
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d25, [x4], #0x8
    tbz x11, #1, label_179
    ld1 { v9.s }[2], [x12], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    ld1 { v17.s }[2], [x6], #0x4
    ld1 { v21.s }[2], [x5], #0x4
    ld1 { v25.s }[2], [x4], #0x4
    tbz x11, #0, label_186
    ld1 { v9.h }[6], [x12]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    ld1 { v21.h }[6], [x5]
    ld1 { v25.h }[6], [x4]
    b label_186
KAI_ASM_LABEL(label_179)  // Height 5: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x11, #0, label_186
    ld1 { v9.h }[4], [x12]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    ld1 { v21.h }[4], [x5]
    ld1 { v25.h }[4], [x4]
    b label_186
KAI_ASM_LABEL(label_180)  // Height 5: Partial accumulate: partial_1_8
    tbz x11, #1, label_181
    ldr s9, [x12], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    ldr s17, [x6], #0x4
    ldr s21, [x5], #0x4
    ldr s25, [x4], #0x4
    tbz x11, #0, label_186
    ld1 { v9.h }[2], [x12]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    ld1 { v21.h }[2], [x5]
    ld1 { v25.h }[2], [x4]
    b label_186
KAI_ASM_LABEL(label_181)  // Height 5: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x11, #0, label_186
    ldr h9, [x12, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    ldr h21, [x5, #0]
    ldr h25, [x4, #0]
    b label_186
KAI_ASM_LABEL(label_182)  // Height 5: Partial accumulate: partial_2_0
    tbz x11, #2, label_184
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d24, [x4], #0x8
    tbz x11, #1, label_183
    ld1 { v8.s }[2], [x12], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    ld1 { v16.s }[2], [x6], #0x4
    ld1 { v20.s }[2], [x5], #0x4
    ld1 { v24.s }[2], [x4], #0x4
    tbz x11, #0, label_186
    ld1 { v8.h }[6], [x12]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    ld1 { v20.h }[6], [x5]
    ld1 { v24.h }[6], [x4]
    b label_186
KAI_ASM_LABEL(label_183)  // Height 5: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x11, #0, label_186
    ld1 { v8.h }[4], [x12]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    ld1 { v20.h }[4], [x5]
    ld1 { v24.h }[4], [x4]
    b label_186
KAI_ASM_LABEL(label_184)  // Height 5: Partial accumulate: partial_1_0
    tbz x11, #1, label_185
    ldr s8, [x12], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    ldr s16, [x6], #0x4
    ldr s20, [x5], #0x4
    ldr s24, [x4], #0x4
    tbz x11, #0, label_186
    ld1 { v8.h }[2], [x12]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    ld1 { v20.h }[2], [x5]
    ld1 { v24.h }[2], [x4]
    b label_186
KAI_ASM_LABEL(label_185)  // Height 5: Partial accumulate: partial_0_0
    ldr h8, [x12, #0]
    ldr h12, [x7, #0]
    mov x1, #0
    ldr h16, [x6, #0]
    ldr h20, [x5, #0]
    ldr h24, [x4, #0]
KAI_ASM_LABEL(label_186)  // Height 5: Partial accumulate: Done
    sub x12, x12, x1
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fcvtl2 v15.4s, v13.8h
    fcvtl v14.4s, v13.4h
    fcvtl2 v13.4s, v12.8h
    fcvtl v12.4s, v12.4h
    fcvtl2 v19.4s, v17.8h
    fcvtl v18.4s, v17.4h
    fcvtl2 v17.4s, v16.8h
    fcvtl v16.4s, v16.4h
    fcvtl2 v23.4s, v21.8h
    fcvtl v22.4s, v21.4h
    fcvtl2 v21.4s, v20.8h
    fcvtl v20.4s, v20.4h
    fcvtl2 v27.4s, v25.8h
    fcvtl v26.4s, v25.4h
    fcvtl2 v25.4s, v24.8h
    fcvtl v24.4s, v24.4h
    b label_188
KAI_ASM_LABEL(label_187)  // Height 5: full accumulate
    ldr q22, [x12, #0]
    ldr q20, [x12, #0x10]
    ldr q18, [x7, #0]
    ldr q16, [x7, #0x10]
    ldr q17, [x6, #0]
    ldr q19, [x6, #0x10]
    ldr q21, [x5, #0]
    ldr q23, [x5, #0x10]
    fcvtl v8.4s, v22.4h
    fcvtl2 v9.4s, v22.8h
    ldr q25, [x4, #0]
    ldr q27, [x4, #0x10]
    fcvtl v10.4s, v20.4h
    fcvtl2 v11.4s, v20.8h
    fcvtl v12.4s, v18.4h
    fcvtl2 v13.4s, v18.8h
    fcvtl v14.4s, v16.4h
    fcvtl2 v15.4s, v16.8h
    fcvtl v16.4s, v17.4h
    fcvtl2 v17.4s, v17.8h
    fcvtl v18.4s, v19.4h
    fcvtl2 v19.4s, v19.8h
    fcvtl v20.4s, v21.4h
    fcvtl2 v21.4s, v21.8h
    fcvtl v22.4s, v23.4h
    fcvtl2 v23.4s, v23.8h
    fcvtl v24.4s, v25.4h
    fcvtl2 v25.4s, v25.8h
    fcvtl v26.4s, v27.4h
    fcvtl2 v27.4s, v27.8h
KAI_ASM_LABEL(label_188)  // Height 5: Apply scale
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
    b label_190
KAI_ASM_LABEL(label_189)  // Height 5: no accumulate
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
KAI_ASM_LABEL(label_190)  // Height 5: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_191
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    b label_193
KAI_ASM_LABEL(label_191)  // Height 5: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_192)  // Height 5: String loop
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
    cbnz x13, label_193
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
    add x4, x4, x3, LSL #1
    add x2, x2, x3, LSL #1
KAI_ASM_LABEL(label_193)  // Height 5: input setup done
    cmp x7, #0x8
    blt label_196
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q3, [x4, #0]
    ldr q4, [x2, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_195
KAI_ASM_LABEL(label_194)  // Height 5: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300d4)  // fmlal v20.4s, v6.4h, v3.h[0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    KAI_ASM_INST(0x4f8400d8)  // fmlal v24.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    add x4, x4, #0x10
    add x2, x2, #0x10
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    cmp x7, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x6f8380d5)  // fmlal2 v21.4s, v6.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480d9)  // fmlal2 v25.4s, v6.4h, v4.h[0]
    ldr q6, [x10, #0x20]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    prfm pldl1keep, [x5, #0x80]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300f6)  // fmlal v22.4s, v7.4h, v3.h[0]
    prfm pldl1keep, [x2, #0x80]
    KAI_ASM_INST(0x4f8400fa)  // fmlal v26.4s, v7.4h, v4.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380f7)  // fmlal2 v23.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480fb)  // fmlal2 v27.4s, v7.4h, v4.h[0]
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200d0)  // fmlal v16.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300d4)  // fmlal v20.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x4f9400d8)  // fmlal v24.4s, v6.4h, v4.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280d1)  // fmlal2 v17.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380d5)  // fmlal2 v21.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x6f9480d9)  // fmlal2 v25.4s, v6.4h, v4.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200f2)  // fmlal v18.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300f6)  // fmlal v22.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x4f9400fa)  // fmlal v26.4s, v7.4h, v4.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280f3)  // fmlal2 v19.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380f7)  // fmlal2 v23.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x6f9480fb)  // fmlal2 v27.4s, v7.4h, v4.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200d0)  // fmlal v16.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300d4)  // fmlal v20.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x4fa400d8)  // fmlal v24.4s, v6.4h, v4.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280d1)  // fmlal2 v17.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380d5)  // fmlal2 v21.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x6fa480d9)  // fmlal2 v25.4s, v6.4h, v4.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200f2)  // fmlal v18.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300f6)  // fmlal v22.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x4fa400fa)  // fmlal v26.4s, v7.4h, v4.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280f3)  // fmlal2 v19.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380f7)  // fmlal2 v23.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x6fa480fb)  // fmlal2 v27.4s, v7.4h, v4.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200d0)  // fmlal v16.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300d4)  // fmlal v20.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x4fb400d8)  // fmlal v24.4s, v6.4h, v4.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280d1)  // fmlal2 v17.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380d5)  // fmlal2 v21.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x6fb480d9)  // fmlal2 v25.4s, v6.4h, v4.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200f2)  // fmlal v18.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300f6)  // fmlal v22.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x4fb400fa)  // fmlal v26.4s, v7.4h, v4.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280f3)  // fmlal2 v19.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380f7)  // fmlal2 v23.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x6fb480fb)  // fmlal2 v27.4s, v7.4h, v4.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208d0)  // fmlal v16.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308d4)  // fmlal v20.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x4f8408d8)  // fmlal v24.4s, v6.4h, v4.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288d1)  // fmlal2 v17.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388d5)  // fmlal2 v21.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x6f8488d9)  // fmlal2 v25.4s, v6.4h, v4.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208f2)  // fmlal v18.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308f6)  // fmlal v22.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x4f8408fa)  // fmlal v26.4s, v7.4h, v4.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288f3)  // fmlal2 v19.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388f7)  // fmlal2 v23.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x6f8488fb)  // fmlal2 v27.4s, v7.4h, v4.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208d0)  // fmlal v16.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308d4)  // fmlal v20.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x4f9408d8)  // fmlal v24.4s, v6.4h, v4.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288d1)  // fmlal2 v17.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388d5)  // fmlal2 v21.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x6f9488d9)  // fmlal2 v25.4s, v6.4h, v4.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208f2)  // fmlal v18.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308f6)  // fmlal v22.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x4f9408fa)  // fmlal v26.4s, v7.4h, v4.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288f3)  // fmlal2 v19.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388f7)  // fmlal2 v23.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x6f9488fb)  // fmlal2 v27.4s, v7.4h, v4.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208d0)  // fmlal v16.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308d4)  // fmlal v20.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x4fa408d8)  // fmlal v24.4s, v6.4h, v4.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288d1)  // fmlal2 v17.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388d5)  // fmlal2 v21.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x6fa488d9)  // fmlal2 v25.4s, v6.4h, v4.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208f2)  // fmlal v18.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308f6)  // fmlal v22.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x4fa408fa)  // fmlal v26.4s, v7.4h, v4.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288f3)  // fmlal2 v19.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388f7)  // fmlal2 v23.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x6fa488fb)  // fmlal2 v27.4s, v7.4h, v4.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208d0)  // fmlal v16.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308d4)  // fmlal v20.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x4fb408d8)  // fmlal v24.4s, v6.4h, v4.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288d1)  // fmlal2 v17.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x6fb388d5)  // fmlal2 v21.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x6fb488d9)  // fmlal2 v25.4s, v6.4h, v4.h[7]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208f2)  // fmlal v18.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308f6)  // fmlal v22.4s, v7.4h, v3.h[7]
    KAI_ASM_INST(0x4fb408fa)  // fmlal v26.4s, v7.4h, v4.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
    ldr q1, [x6, #0]
    KAI_ASM_INST(0x6fb288f3)  // fmlal2 v19.4s, v7.4h, v2.h[7]
    ldr q2, [x5, #0]
    KAI_ASM_INST(0x6fb388f7)  // fmlal2 v23.4s, v7.4h, v3.h[7]
    ldr q3, [x4, #0]
    KAI_ASM_INST(0x6fb488fb)  // fmlal2 v27.4s, v7.4h, v4.h[7]
    ldr q4, [x2, #0]
    ldr q7, [x10, #0x10]
    bge label_194
KAI_ASM_LABEL(label_195)  // Height 5: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300d4)  // fmlal v20.4s, v6.4h, v3.h[0]
    add x5, x5, #0x10
    add x4, x4, #0x10
    KAI_ASM_INST(0x4f8400d8)  // fmlal v24.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    add x2, x2, #0x10
    prfm pldl1keep, [x8, #0x80]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    prfm pldl1keep, [x6, #0x80]
    sub x7, x7, #0x8
    KAI_ASM_INST(0x6f8380d5)  // fmlal2 v21.4s, v6.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480d9)  // fmlal2 v25.4s, v6.4h, v4.h[0]
    ldr q6, [x10, #0x20]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    prfm pldl1keep, [x4, #0x80]
    prfm pldl1keep, [x2, #0x80]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300f6)  // fmlal v22.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x4f8400fa)  // fmlal v26.4s, v7.4h, v4.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380f7)  // fmlal2 v23.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480fb)  // fmlal2 v27.4s, v7.4h, v4.h[0]
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200d0)  // fmlal v16.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300d4)  // fmlal v20.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x4f9400d8)  // fmlal v24.4s, v6.4h, v4.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280d1)  // fmlal2 v17.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380d5)  // fmlal2 v21.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x6f9480d9)  // fmlal2 v25.4s, v6.4h, v4.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200f2)  // fmlal v18.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300f6)  // fmlal v22.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x4f9400fa)  // fmlal v26.4s, v7.4h, v4.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280f3)  // fmlal2 v19.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380f7)  // fmlal2 v23.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x6f9480fb)  // fmlal2 v27.4s, v7.4h, v4.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200d0)  // fmlal v16.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300d4)  // fmlal v20.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x4fa400d8)  // fmlal v24.4s, v6.4h, v4.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280d1)  // fmlal2 v17.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380d5)  // fmlal2 v21.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x6fa480d9)  // fmlal2 v25.4s, v6.4h, v4.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200f2)  // fmlal v18.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300f6)  // fmlal v22.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x4fa400fa)  // fmlal v26.4s, v7.4h, v4.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280f3)  // fmlal2 v19.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380f7)  // fmlal2 v23.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x6fa480fb)  // fmlal2 v27.4s, v7.4h, v4.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200d0)  // fmlal v16.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300d4)  // fmlal v20.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x4fb400d8)  // fmlal v24.4s, v6.4h, v4.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280d1)  // fmlal2 v17.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380d5)  // fmlal2 v21.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x6fb480d9)  // fmlal2 v25.4s, v6.4h, v4.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200f2)  // fmlal v18.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300f6)  // fmlal v22.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x4fb400fa)  // fmlal v26.4s, v7.4h, v4.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280f3)  // fmlal2 v19.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380f7)  // fmlal2 v23.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x6fb480fb)  // fmlal2 v27.4s, v7.4h, v4.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208d0)  // fmlal v16.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308d4)  // fmlal v20.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x4f8408d8)  // fmlal v24.4s, v6.4h, v4.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288d1)  // fmlal2 v17.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388d5)  // fmlal2 v21.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x6f8488d9)  // fmlal2 v25.4s, v6.4h, v4.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208f2)  // fmlal v18.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308f6)  // fmlal v22.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x4f8408fa)  // fmlal v26.4s, v7.4h, v4.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288f3)  // fmlal2 v19.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388f7)  // fmlal2 v23.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x6f8488fb)  // fmlal2 v27.4s, v7.4h, v4.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208d0)  // fmlal v16.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308d4)  // fmlal v20.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x4f9408d8)  // fmlal v24.4s, v6.4h, v4.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288d1)  // fmlal2 v17.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388d5)  // fmlal2 v21.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x6f9488d9)  // fmlal2 v25.4s, v6.4h, v4.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208f2)  // fmlal v18.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308f6)  // fmlal v22.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x4f9408fa)  // fmlal v26.4s, v7.4h, v4.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288f3)  // fmlal2 v19.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388f7)  // fmlal2 v23.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x6f9488fb)  // fmlal2 v27.4s, v7.4h, v4.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208d0)  // fmlal v16.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308d4)  // fmlal v20.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x4fa408d8)  // fmlal v24.4s, v6.4h, v4.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288d1)  // fmlal2 v17.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388d5)  // fmlal2 v21.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x6fa488d9)  // fmlal2 v25.4s, v6.4h, v4.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208f2)  // fmlal v18.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308f6)  // fmlal v22.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x4fa408fa)  // fmlal v26.4s, v7.4h, v4.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288f3)  // fmlal2 v19.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388f7)  // fmlal2 v23.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x6fa488fb)  // fmlal2 v27.4s, v7.4h, v4.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208d0)  // fmlal v16.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308d4)  // fmlal v20.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x4fb408d8)  // fmlal v24.4s, v6.4h, v4.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288d1)  // fmlal2 v17.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x6fb388d5)  // fmlal2 v21.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x6fb488d9)  // fmlal2 v25.4s, v6.4h, v4.h[7]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208f2)  // fmlal v18.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308f6)  // fmlal v22.4s, v7.4h, v3.h[7]
    KAI_ASM_INST(0x4fb408fa)  // fmlal v26.4s, v7.4h, v4.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288f3)  // fmlal2 v19.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x6fb388f7)  // fmlal2 v23.4s, v7.4h, v3.h[7]
    KAI_ASM_INST(0x6fb488fb)  // fmlal2 v27.4s, v7.4h, v4.h[7]
KAI_ASM_LABEL(label_196)  // Height 5: Multiply loop: Main loop skip
    cbz x7, label_198
KAI_ASM_LABEL(label_197)  // Height 5: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr h2, [x5], #0x2
    ldr h3, [x4], #0x2
    ldr h4, [x2], #0x2
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300d4)  // fmlal v20.4s, v6.4h, v3.h[0]
    KAI_ASM_INST(0x4f8400d8)  // fmlal v24.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380d5)  // fmlal2 v21.4s, v6.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480d9)  // fmlal2 v25.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300f6)  // fmlal v22.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x4f8400fa)  // fmlal v26.4s, v7.4h, v4.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380f7)  // fmlal2 v23.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480fb)  // fmlal2 v27.4s, v7.4h, v4.h[0]
    cbnz x7, label_197
KAI_ASM_LABEL(label_198)  // Height 5: Multiply loop: No odd multiplies
    tbz x14, #3, label_199
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_192
KAI_ASM_LABEL(label_199)  // Height 5: no string loop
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
    tbz x14, #1, label_200
    add x2, x0, #0xac
    add x1, x0, #0x90
    ld1r { v2.8h }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtl v2.4s, v2.4h
    fmul v8.4s, v8.4s, v1.4s
    fmul v9.4s, v9.4s, v1.4s
    fmul v10.4s, v10.4s, v1.4s
    fmul v11.4s, v11.4s, v1.4s
    fmul v12.4s, v12.4s, v1.4s
    fmul v13.4s, v13.4s, v1.4s
    fmul v14.4s, v14.4s, v1.4s
    fmul v15.4s, v15.4s, v1.4s
    fmul v16.4s, v16.4s, v1.4s
    fmul v17.4s, v17.4s, v1.4s
    fmul v18.4s, v18.4s, v1.4s
    fmul v19.4s, v19.4s, v1.4s
    fmul v20.4s, v20.4s, v1.4s
    fmul v21.4s, v21.4s, v1.4s
    fmul v22.4s, v22.4s, v1.4s
    fmul v23.4s, v23.4s, v1.4s
    fmul v24.4s, v24.4s, v1.4s
    fmul v25.4s, v25.4s, v1.4s
    fmul v26.4s, v26.4s, v1.4s
    fmul v27.4s, v27.4s, v1.4s
    fcvtl v0.4s, v0.4h
    fmin v8.4s, v8.4s, v2.4s
    fmin v9.4s, v9.4s, v2.4s
    fmin v10.4s, v10.4s, v2.4s
    fmin v11.4s, v11.4s, v2.4s
    fmin v12.4s, v12.4s, v2.4s
    fmin v13.4s, v13.4s, v2.4s
    fmin v14.4s, v14.4s, v2.4s
    fmin v15.4s, v15.4s, v2.4s
    fmin v16.4s, v16.4s, v2.4s
    fmin v17.4s, v17.4s, v2.4s
    fmin v18.4s, v18.4s, v2.4s
    fmin v19.4s, v19.4s, v2.4s
    fmin v20.4s, v20.4s, v2.4s
    fmin v21.4s, v21.4s, v2.4s
    fmin v22.4s, v22.4s, v2.4s
    fmin v23.4s, v23.4s, v2.4s
    fmin v24.4s, v24.4s, v2.4s
    fmin v25.4s, v25.4s, v2.4s
    fmin v26.4s, v26.4s, v2.4s
    fmin v27.4s, v27.4s, v2.4s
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
KAI_ASM_LABEL(label_200)  // Height 5: No activation
    fcvtn v8.4h, v8.4s
    fcvtn v12.4h, v12.4s
    cmp x11, #0x10
    fcvtn v16.4h, v16.4s
    fcvtn v20.4h, v20.4s
    fcvtn v24.4h, v24.4s
    fcvtn2 v8.8h, v9.4s
    fcvtn v9.4h, v10.4s
    fcvtn2 v12.8h, v13.4s
    fcvtn v13.4h, v14.4s
    fcvtn2 v16.8h, v17.4s
    fcvtn v17.4h, v18.4s
    fcvtn2 v20.8h, v21.4s
    fcvtn v21.4h, v22.4s
    fcvtn2 v24.8h, v25.4s
    fcvtn v25.4h, v26.4s
    fcvtn2 v9.8h, v11.4s
    fcvtn2 v13.8h, v15.4s
    fcvtn2 v17.8h, v19.4s
    fcvtn2 v21.8h, v23.4s
    fcvtn2 v25.8h, v27.4s
    bge label_209
    tbz x11, #3, label_204
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v24.4s }, [x4], #0x10
    tbz x11, #2, label_202
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    str d25, [x4], #0x8
    tbz x11, #1, label_201
    st1 { v9.s }[2], [x12], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    st1 { v21.s }[2], [x5], #0x4
    st1 { v25.s }[2], [x4], #0x4
    tbz x11, #0, label_208
    st1 { v9.h }[6], [x12]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    st1 { v21.h }[6], [x5]
    st1 { v25.h }[6], [x4]
    b label_208
KAI_ASM_LABEL(label_201)  // Height 5: Partial direct writeback: partial_0_12
    tbz x11, #0, label_208
    st1 { v9.h }[4], [x12]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    st1 { v21.h }[4], [x5]
    st1 { v25.h }[4], [x4]
    b label_208
KAI_ASM_LABEL(label_202)  // Height 5: Partial direct writeback: partial_1_8
    tbz x11, #1, label_203
    str s9, [x12], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    str s21, [x5], #0x4
    str s25, [x4], #0x4
    tbz x11, #0, label_208
    st1 { v9.h }[2], [x12]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    st1 { v21.h }[2], [x5]
    st1 { v25.h }[2], [x4]
    b label_208
KAI_ASM_LABEL(label_203)  // Height 5: Partial direct writeback: partial_0_8
    tbz x11, #0, label_208
    str h9, [x12, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    str h21, [x5, #0]
    str h25, [x4, #0]
    b label_208
KAI_ASM_LABEL(label_204)  // Height 5: Partial direct writeback: partial_2_0
    tbz x11, #2, label_206
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    str d24, [x4], #0x8
    tbz x11, #1, label_205
    st1 { v8.s }[2], [x12], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    st1 { v20.s }[2], [x5], #0x4
    st1 { v24.s }[2], [x4], #0x4
    tbz x11, #0, label_208
    st1 { v8.h }[6], [x12]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    st1 { v20.h }[6], [x5]
    st1 { v24.h }[6], [x4]
    b label_208
KAI_ASM_LABEL(label_205)  // Height 5: Partial direct writeback: partial_0_4
    tbz x11, #0, label_208
    st1 { v8.h }[4], [x12]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    st1 { v20.h }[4], [x5]
    st1 { v24.h }[4], [x4]
    b label_208
KAI_ASM_LABEL(label_206)  // Height 5: Partial direct writeback: partial_1_0
    tbz x11, #1, label_207
    str s8, [x12], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    str s20, [x5], #0x4
    str s24, [x4], #0x4
    tbz x11, #0, label_208
    st1 { v8.h }[2], [x12]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    st1 { v20.h }[2], [x5]
    st1 { v24.h }[2], [x4]
    b label_208
KAI_ASM_LABEL(label_207)  // Height 5: Partial direct writeback: partial_0_0
    str h8, [x12, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
    str h20, [x5, #0]
    str h24, [x4, #0]
KAI_ASM_LABEL(label_208)  // Height 5: Partial direct writeback: Done
    b label_210
KAI_ASM_LABEL(label_209)  // Height 5: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    add x12, x12, #0x20
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q20, [x5, #0]
    str q21, [x5, #0x10]
    str q24, [x4, #0]
    str q25, [x4, #0x10]
KAI_ASM_LABEL(label_210)  // Height 5: Writeback done
    subs x11, x11, #0x10
    bgt label_170
    b label_253
KAI_ASM_LABEL(label_211)  // Height 6
    ldr x1, [x0, #0x58]
    ldr x12, [x0, #0x50]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x30]
    ldr x9, [x0, #0x40]
    madd x12, x16, x1, x12
KAI_ASM_LABEL(label_212)  // Height 6: Column loop
    cbz x9, label_220
    cmp x11, #0x10
    bge label_218
    cbnz x16, label_217
    mov x2, x11
    mov x1, SP
    cmp x2, #0x8
    blt label_214
KAI_ASM_LABEL(label_213)  // Height 6: Partial bias load: vector loop
    ld1 { v16.8h }, [x9], #0x10
    sub x2, x2, #0x8
    cmp x2, #0x8
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_213
KAI_ASM_LABEL(label_214)  // Height 6: Partial bias load: vector loop skip
    cbz x2, label_216
KAI_ASM_LABEL(label_215)  // Height 6: Partial bias load: element loop
    ldr h16, [x9], #0x2
    subs x2, x2, #0x1
    str h16, [x1, #0]
    add x1, x1, #0x2
    bgt label_215
KAI_ASM_LABEL(label_216)  // Height 6: Partial bias load: element loop skip
KAI_ASM_LABEL(label_217)  // Height 6: Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    b label_219
KAI_ASM_LABEL(label_218)  // Height 6: full width bias
    ldr q8, [x9, #0]
    ldr q9, [x9, #0x10]
    add x9, x9, #0x20
KAI_ASM_LABEL(label_219)  // Height 6: bias load done
    add x1, x0, #0x94
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    ld1r { v16.4s }, [x1]
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fmul v10.4s, v10.4s, v16.4s
    fmul v11.4s, v11.4s, v16.4s
    fmul v8.4s, v8.4s, v16.4s
    fmul v9.4s, v9.4s, v16.4s
    mov v14.16b, v10.16b
    mov v15.16b, v11.16b
    mov v18.16b, v10.16b
    mov v19.16b, v11.16b
    mov v12.16b, v8.16b
    mov v13.16b, v9.16b
    mov v16.16b, v8.16b
    mov v17.16b, v9.16b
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
    b label_232
KAI_ASM_LABEL(label_220)  // Height 6: no bias
    tbz x14, #0, label_231
    ldr x1, [x0, #0x58]
    cmp x11, #0x10
    add x7, x12, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    bge label_229
    tbz x11, #3, label_224
    ld1 { v8.4s }, [x12], #0x10
    ld1 { v12.4s }, [x7], #0x10
    ld1 { v16.4s }, [x6], #0x10
    ld1 { v20.4s }, [x5], #0x10
    ld1 { v24.4s }, [x4], #0x10
    ld1 { v28.4s }, [x3], #0x10
    tbz x11, #2, label_222
    ldr d9, [x12], #0x8
    ldr d13, [x7], #0x8
    ldr d17, [x6], #0x8
    ldr d21, [x5], #0x8
    ldr d25, [x4], #0x8
    ldr d29, [x3], #0x8
    tbz x11, #1, label_221
    ld1 { v9.s }[2], [x12], #0x4
    ld1 { v13.s }[2], [x7], #0x4
    mov x1, #0x1c
    ld1 { v17.s }[2], [x6], #0x4
    ld1 { v21.s }[2], [x5], #0x4
    ld1 { v25.s }[2], [x4], #0x4
    ld1 { v29.s }[2], [x3], #0x4
    tbz x11, #0, label_228
    ld1 { v9.h }[6], [x12]
    ld1 { v13.h }[6], [x7]
    ld1 { v17.h }[6], [x6]
    ld1 { v21.h }[6], [x5]
    ld1 { v25.h }[6], [x4]
    ld1 { v29.h }[6], [x3]
    b label_228
KAI_ASM_LABEL(label_221)  // Height 6: Partial accumulate: partial_0_12
    mov x1, #0x18
    tbz x11, #0, label_228
    ld1 { v9.h }[4], [x12]
    ld1 { v13.h }[4], [x7]
    ld1 { v17.h }[4], [x6]
    ld1 { v21.h }[4], [x5]
    ld1 { v25.h }[4], [x4]
    ld1 { v29.h }[4], [x3]
    b label_228
KAI_ASM_LABEL(label_222)  // Height 6: Partial accumulate: partial_1_8
    tbz x11, #1, label_223
    ldr s9, [x12], #0x4
    ldr s13, [x7], #0x4
    mov x1, #0x14
    ldr s17, [x6], #0x4
    ldr s21, [x5], #0x4
    ldr s25, [x4], #0x4
    ldr s29, [x3], #0x4
    tbz x11, #0, label_228
    ld1 { v9.h }[2], [x12]
    ld1 { v13.h }[2], [x7]
    ld1 { v17.h }[2], [x6]
    ld1 { v21.h }[2], [x5]
    ld1 { v25.h }[2], [x4]
    ld1 { v29.h }[2], [x3]
    b label_228
KAI_ASM_LABEL(label_223)  // Height 6: Partial accumulate: partial_0_8
    mov x1, #0x10
    tbz x11, #0, label_228
    ldr h9, [x12, #0]
    ldr h13, [x7, #0]
    ldr h17, [x6, #0]
    ldr h21, [x5, #0]
    ldr h25, [x4, #0]
    ldr h29, [x3, #0]
    b label_228
KAI_ASM_LABEL(label_224)  // Height 6: Partial accumulate: partial_2_0
    tbz x11, #2, label_226
    ldr d8, [x12], #0x8
    ldr d12, [x7], #0x8
    ldr d16, [x6], #0x8
    ldr d20, [x5], #0x8
    ldr d24, [x4], #0x8
    ldr d28, [x3], #0x8
    tbz x11, #1, label_225
    ld1 { v8.s }[2], [x12], #0x4
    ld1 { v12.s }[2], [x7], #0x4
    mov x1, #0xc
    ld1 { v16.s }[2], [x6], #0x4
    ld1 { v20.s }[2], [x5], #0x4
    ld1 { v24.s }[2], [x4], #0x4
    ld1 { v28.s }[2], [x3], #0x4
    tbz x11, #0, label_228
    ld1 { v8.h }[6], [x12]
    ld1 { v12.h }[6], [x7]
    ld1 { v16.h }[6], [x6]
    ld1 { v20.h }[6], [x5]
    ld1 { v24.h }[6], [x4]
    ld1 { v28.h }[6], [x3]
    b label_228
KAI_ASM_LABEL(label_225)  // Height 6: Partial accumulate: partial_0_4
    mov x1, #0x8
    tbz x11, #0, label_228
    ld1 { v8.h }[4], [x12]
    ld1 { v12.h }[4], [x7]
    ld1 { v16.h }[4], [x6]
    ld1 { v20.h }[4], [x5]
    ld1 { v24.h }[4], [x4]
    ld1 { v28.h }[4], [x3]
    b label_228
KAI_ASM_LABEL(label_226)  // Height 6: Partial accumulate: partial_1_0
    tbz x11, #1, label_227
    ldr s8, [x12], #0x4
    ldr s12, [x7], #0x4
    mov x1, #0x4
    ldr s16, [x6], #0x4
    ldr s20, [x5], #0x4
    ldr s24, [x4], #0x4
    ldr s28, [x3], #0x4
    tbz x11, #0, label_228
    ld1 { v8.h }[2], [x12]
    ld1 { v12.h }[2], [x7]
    ld1 { v16.h }[2], [x6]
    ld1 { v20.h }[2], [x5]
    ld1 { v24.h }[2], [x4]
    ld1 { v28.h }[2], [x3]
    b label_228
KAI_ASM_LABEL(label_227)  // Height 6: Partial accumulate: partial_0_0
    ldr h8, [x12, #0]
    ldr h12, [x7, #0]
    mov x1, #0
    ldr h16, [x6, #0]
    ldr h20, [x5, #0]
    ldr h24, [x4, #0]
    ldr h28, [x3, #0]
KAI_ASM_LABEL(label_228)  // Height 6: Partial accumulate: Done
    sub x12, x12, x1
    fcvtl2 v11.4s, v9.8h
    fcvtl v10.4s, v9.4h
    fcvtl2 v9.4s, v8.8h
    fcvtl v8.4s, v8.4h
    fcvtl2 v15.4s, v13.8h
    fcvtl v14.4s, v13.4h
    fcvtl2 v13.4s, v12.8h
    fcvtl v12.4s, v12.4h
    fcvtl2 v19.4s, v17.8h
    fcvtl v18.4s, v17.4h
    fcvtl2 v17.4s, v16.8h
    fcvtl v16.4s, v16.4h
    fcvtl2 v23.4s, v21.8h
    fcvtl v22.4s, v21.4h
    fcvtl2 v21.4s, v20.8h
    fcvtl v20.4s, v20.4h
    fcvtl2 v27.4s, v25.8h
    fcvtl v26.4s, v25.4h
    fcvtl2 v25.4s, v24.8h
    fcvtl v24.4s, v24.4h
    fcvtl2 v31.4s, v29.8h
    fcvtl v30.4s, v29.4h
    fcvtl2 v29.4s, v28.8h
    fcvtl v28.4s, v28.4h
    b label_230
KAI_ASM_LABEL(label_229)  // Height 6: full accumulate
    ldr q22, [x12, #0]
    ldr q20, [x12, #0x10]
    ldr q18, [x7, #0]
    ldr q16, [x7, #0x10]
    ldr q17, [x6, #0]
    ldr q19, [x6, #0x10]
    ldr q21, [x5, #0]
    ldr q23, [x5, #0x10]
    fcvtl v8.4s, v22.4h
    fcvtl2 v9.4s, v22.8h
    ldr q25, [x4, #0]
    ldr q27, [x4, #0x10]
    fcvtl v10.4s, v20.4h
    fcvtl2 v11.4s, v20.8h
    ldr q29, [x3, #0]
    ldr q31, [x3, #0x10]
    fcvtl v12.4s, v18.4h
    fcvtl2 v13.4s, v18.8h
    fcvtl v14.4s, v16.4h
    fcvtl2 v15.4s, v16.8h
    fcvtl v16.4s, v17.4h
    fcvtl2 v17.4s, v17.8h
    fcvtl v18.4s, v19.4h
    fcvtl2 v19.4s, v19.8h
    fcvtl v20.4s, v21.4h
    fcvtl2 v21.4s, v21.8h
    fcvtl v22.4s, v23.4h
    fcvtl2 v23.4s, v23.8h
    fcvtl v24.4s, v25.4h
    fcvtl2 v25.4s, v25.8h
    fcvtl v26.4s, v27.4h
    fcvtl2 v27.4s, v27.8h
    fcvtl v28.4s, v29.4h
    fcvtl2 v29.4s, v29.8h
    fcvtl v30.4s, v31.4h
    fcvtl2 v31.4s, v31.8h
KAI_ASM_LABEL(label_230)  // Height 6: Apply scale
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
    b label_232
KAI_ASM_LABEL(label_231)  // Height 6: no accumulate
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
KAI_ASM_LABEL(label_232)  // Height 6: setup done
    ldr x3, [x0, #0x28]
    tbnz x14, #3, label_233
    ldr x8, [x0, #0x20]
    ldr x7, [x0, #0x10]
    madd x8, x16, x3, x8
    add x6, x8, x3
    add x5, x6, x3
    add x4, x5, x3
    add x2, x4, x3
    add x1, x2, x3
    b label_235
KAI_ASM_LABEL(label_233)  // Height 6: setup indirect input
    mov x13, #0
KAI_ASM_LABEL(label_234)  // Height 6: String loop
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
    cbnz x13, label_235
    add x8, x8, x3, LSL #1
    add x6, x6, x3, LSL #1
    add x5, x5, x3, LSL #1
    add x4, x4, x3, LSL #1
    add x2, x2, x3, LSL #1
    add x1, x1, x3, LSL #1
KAI_ASM_LABEL(label_235)  // Height 6: input setup done
    cmp x7, #0x8
    blt label_238
    ldr q0, [x8, #0]
    ldr q1, [x6, #0]
    cmp x7, #0x10
    ldr q2, [x5, #0]
    ldr q3, [x4, #0]
    ldr q4, [x2, #0]
    ldr q5, [x1, #0]
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    blt label_237
KAI_ASM_LABEL(label_236)  // Height 6: Multiply loop: Main loop head
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    sub x7, x7, #0x8
    add x8, x8, #0x10
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300d4)  // fmlal v20.4s, v6.4h, v3.h[0]
    add x6, x6, #0x10
    add x5, x5, #0x10
    KAI_ASM_INST(0x4f8400d8)  // fmlal v24.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x4f8500dc)  // fmlal v28.4s, v6.4h, v5.h[0]
    add x4, x4, #0x10
    add x2, x2, #0x10
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    add x1, x1, #0x10
    cmp x7, #0x10
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380d5)  // fmlal2 v21.4s, v6.4h, v3.h[0]
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x6f8480d9)  // fmlal2 v25.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x6f8580dd)  // fmlal2 v29.4s, v6.4h, v5.h[0]
    ldr q6, [x10, #0x20]
    prfm pldl1keep, [x5, #0x80]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    prfm pldl1keep, [x4, #0x80]
    prfm pldl1keep, [x2, #0x80]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300f6)  // fmlal v22.4s, v7.4h, v3.h[0]
    prfm pldl1keep, [x1, #0x80]
    KAI_ASM_INST(0x4f8400fa)  // fmlal v26.4s, v7.4h, v4.h[0]
    KAI_ASM_INST(0x4f8500fe)  // fmlal v30.4s, v7.4h, v5.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380f7)  // fmlal2 v23.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480fb)  // fmlal2 v27.4s, v7.4h, v4.h[0]
    KAI_ASM_INST(0x6f8580ff)  // fmlal2 v31.4s, v7.4h, v5.h[0]
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200d0)  // fmlal v16.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300d4)  // fmlal v20.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x4f9400d8)  // fmlal v24.4s, v6.4h, v4.h[1]
    KAI_ASM_INST(0x4f9500dc)  // fmlal v28.4s, v6.4h, v5.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280d1)  // fmlal2 v17.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380d5)  // fmlal2 v21.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x6f9480d9)  // fmlal2 v25.4s, v6.4h, v4.h[1]
    KAI_ASM_INST(0x6f9580dd)  // fmlal2 v29.4s, v6.4h, v5.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200f2)  // fmlal v18.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300f6)  // fmlal v22.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x4f9400fa)  // fmlal v26.4s, v7.4h, v4.h[1]
    KAI_ASM_INST(0x4f9500fe)  // fmlal v30.4s, v7.4h, v5.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280f3)  // fmlal2 v19.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380f7)  // fmlal2 v23.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x6f9480fb)  // fmlal2 v27.4s, v7.4h, v4.h[1]
    KAI_ASM_INST(0x6f9580ff)  // fmlal2 v31.4s, v7.4h, v5.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200d0)  // fmlal v16.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300d4)  // fmlal v20.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x4fa400d8)  // fmlal v24.4s, v6.4h, v4.h[2]
    KAI_ASM_INST(0x4fa500dc)  // fmlal v28.4s, v6.4h, v5.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280d1)  // fmlal2 v17.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380d5)  // fmlal2 v21.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x6fa480d9)  // fmlal2 v25.4s, v6.4h, v4.h[2]
    KAI_ASM_INST(0x6fa580dd)  // fmlal2 v29.4s, v6.4h, v5.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200f2)  // fmlal v18.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300f6)  // fmlal v22.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x4fa400fa)  // fmlal v26.4s, v7.4h, v4.h[2]
    KAI_ASM_INST(0x4fa500fe)  // fmlal v30.4s, v7.4h, v5.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280f3)  // fmlal2 v19.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380f7)  // fmlal2 v23.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x6fa480fb)  // fmlal2 v27.4s, v7.4h, v4.h[2]
    KAI_ASM_INST(0x6fa580ff)  // fmlal2 v31.4s, v7.4h, v5.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200d0)  // fmlal v16.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300d4)  // fmlal v20.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x4fb400d8)  // fmlal v24.4s, v6.4h, v4.h[3]
    KAI_ASM_INST(0x4fb500dc)  // fmlal v28.4s, v6.4h, v5.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280d1)  // fmlal2 v17.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380d5)  // fmlal2 v21.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x6fb480d9)  // fmlal2 v25.4s, v6.4h, v4.h[3]
    KAI_ASM_INST(0x6fb580dd)  // fmlal2 v29.4s, v6.4h, v5.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200f2)  // fmlal v18.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300f6)  // fmlal v22.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x4fb400fa)  // fmlal v26.4s, v7.4h, v4.h[3]
    KAI_ASM_INST(0x4fb500fe)  // fmlal v30.4s, v7.4h, v5.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280f3)  // fmlal2 v19.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380f7)  // fmlal2 v23.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x6fb480fb)  // fmlal2 v27.4s, v7.4h, v4.h[3]
    KAI_ASM_INST(0x6fb580ff)  // fmlal2 v31.4s, v7.4h, v5.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208d0)  // fmlal v16.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308d4)  // fmlal v20.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x4f8408d8)  // fmlal v24.4s, v6.4h, v4.h[4]
    KAI_ASM_INST(0x4f8508dc)  // fmlal v28.4s, v6.4h, v5.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288d1)  // fmlal2 v17.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388d5)  // fmlal2 v21.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x6f8488d9)  // fmlal2 v25.4s, v6.4h, v4.h[4]
    KAI_ASM_INST(0x6f8588dd)  // fmlal2 v29.4s, v6.4h, v5.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208f2)  // fmlal v18.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308f6)  // fmlal v22.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x4f8408fa)  // fmlal v26.4s, v7.4h, v4.h[4]
    KAI_ASM_INST(0x4f8508fe)  // fmlal v30.4s, v7.4h, v5.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288f3)  // fmlal2 v19.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388f7)  // fmlal2 v23.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x6f8488fb)  // fmlal2 v27.4s, v7.4h, v4.h[4]
    KAI_ASM_INST(0x6f8588ff)  // fmlal2 v31.4s, v7.4h, v5.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208d0)  // fmlal v16.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308d4)  // fmlal v20.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x4f9408d8)  // fmlal v24.4s, v6.4h, v4.h[5]
    KAI_ASM_INST(0x4f9508dc)  // fmlal v28.4s, v6.4h, v5.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288d1)  // fmlal2 v17.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388d5)  // fmlal2 v21.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x6f9488d9)  // fmlal2 v25.4s, v6.4h, v4.h[5]
    KAI_ASM_INST(0x6f9588dd)  // fmlal2 v29.4s, v6.4h, v5.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208f2)  // fmlal v18.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308f6)  // fmlal v22.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x4f9408fa)  // fmlal v26.4s, v7.4h, v4.h[5]
    KAI_ASM_INST(0x4f9508fe)  // fmlal v30.4s, v7.4h, v5.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288f3)  // fmlal2 v19.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388f7)  // fmlal2 v23.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x6f9488fb)  // fmlal2 v27.4s, v7.4h, v4.h[5]
    KAI_ASM_INST(0x6f9588ff)  // fmlal2 v31.4s, v7.4h, v5.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208d0)  // fmlal v16.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308d4)  // fmlal v20.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x4fa408d8)  // fmlal v24.4s, v6.4h, v4.h[6]
    KAI_ASM_INST(0x4fa508dc)  // fmlal v28.4s, v6.4h, v5.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288d1)  // fmlal2 v17.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388d5)  // fmlal2 v21.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x6fa488d9)  // fmlal2 v25.4s, v6.4h, v4.h[6]
    KAI_ASM_INST(0x6fa588dd)  // fmlal2 v29.4s, v6.4h, v5.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208f2)  // fmlal v18.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308f6)  // fmlal v22.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x4fa408fa)  // fmlal v26.4s, v7.4h, v4.h[6]
    KAI_ASM_INST(0x4fa508fe)  // fmlal v30.4s, v7.4h, v5.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288f3)  // fmlal2 v19.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388f7)  // fmlal2 v23.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x6fa488fb)  // fmlal2 v27.4s, v7.4h, v4.h[6]
    KAI_ASM_INST(0x6fa588ff)  // fmlal2 v31.4s, v7.4h, v5.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208d0)  // fmlal v16.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308d4)  // fmlal v20.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x4fb408d8)  // fmlal v24.4s, v6.4h, v4.h[7]
    KAI_ASM_INST(0x4fb508dc)  // fmlal v28.4s, v6.4h, v5.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288d1)  // fmlal2 v17.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x6fb388d5)  // fmlal2 v21.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x6fb488d9)  // fmlal2 v25.4s, v6.4h, v4.h[7]
    KAI_ASM_INST(0x6fb588dd)  // fmlal2 v29.4s, v6.4h, v5.h[7]
    ldr q6, [x10, #0]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208f2)  // fmlal v18.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308f6)  // fmlal v22.4s, v7.4h, v3.h[7]
    KAI_ASM_INST(0x4fb408fa)  // fmlal v26.4s, v7.4h, v4.h[7]
    KAI_ASM_INST(0x4fb508fe)  // fmlal v30.4s, v7.4h, v5.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    ldr q0, [x8, #0]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
    ldr q1, [x6, #0]
    KAI_ASM_INST(0x6fb288f3)  // fmlal2 v19.4s, v7.4h, v2.h[7]
    ldr q2, [x5, #0]
    KAI_ASM_INST(0x6fb388f7)  // fmlal2 v23.4s, v7.4h, v3.h[7]
    ldr q3, [x4, #0]
    KAI_ASM_INST(0x6fb488fb)  // fmlal2 v27.4s, v7.4h, v4.h[7]
    ldr q4, [x2, #0]
    KAI_ASM_INST(0x6fb588ff)  // fmlal2 v31.4s, v7.4h, v5.h[7]
    ldr q5, [x1, #0]
    ldr q7, [x10, #0x10]
    bge label_236
KAI_ASM_LABEL(label_237)  // Height 6: Multiply loop: Single iteration only
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    add x8, x8, #0x10
    add x6, x6, #0x10
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300d4)  // fmlal v20.4s, v6.4h, v3.h[0]
    add x5, x5, #0x10
    add x4, x4, #0x10
    KAI_ASM_INST(0x4f8400d8)  // fmlal v24.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x4f8500dc)  // fmlal v28.4s, v6.4h, v5.h[0]
    add x2, x2, #0x10
    add x1, x1, #0x10
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x6, #0x80]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380d5)  // fmlal2 v21.4s, v6.4h, v3.h[0]
    prfm pldl1keep, [x5, #0x80]
    prfm pldl1keep, [x4, #0x80]
    KAI_ASM_INST(0x6f8480d9)  // fmlal2 v25.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x6f8580dd)  // fmlal2 v29.4s, v6.4h, v5.h[0]
    ldr q6, [x10, #0x20]
    sub x7, x7, #0x8
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    prfm pldl1keep, [x2, #0x80]
    prfm pldl1keep, [x1, #0x80]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300f6)  // fmlal v22.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x4f8400fa)  // fmlal v26.4s, v7.4h, v4.h[0]
    KAI_ASM_INST(0x4f8500fe)  // fmlal v30.4s, v7.4h, v5.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380f7)  // fmlal2 v23.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480fb)  // fmlal2 v27.4s, v7.4h, v4.h[0]
    KAI_ASM_INST(0x6f8580ff)  // fmlal2 v31.4s, v7.4h, v5.h[0]
    ldr q7, [x10, #0x30]
    KAI_ASM_INST(0x4f9000c8)  // fmlal v8.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100cc)  // fmlal v12.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200d0)  // fmlal v16.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300d4)  // fmlal v20.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x4f9400d8)  // fmlal v24.4s, v6.4h, v4.h[1]
    KAI_ASM_INST(0x4f9500dc)  // fmlal v28.4s, v6.4h, v5.h[1]
    KAI_ASM_INST(0x6f9080c9)  // fmlal2 v9.4s, v6.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180cd)  // fmlal2 v13.4s, v6.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280d1)  // fmlal2 v17.4s, v6.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380d5)  // fmlal2 v21.4s, v6.4h, v3.h[1]
    KAI_ASM_INST(0x6f9480d9)  // fmlal2 v25.4s, v6.4h, v4.h[1]
    KAI_ASM_INST(0x6f9580dd)  // fmlal2 v29.4s, v6.4h, v5.h[1]
    ldr q6, [x10, #0x40]
    KAI_ASM_INST(0x4f9000ea)  // fmlal v10.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x4f9100ee)  // fmlal v14.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x4f9200f2)  // fmlal v18.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x4f9300f6)  // fmlal v22.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x4f9400fa)  // fmlal v26.4s, v7.4h, v4.h[1]
    KAI_ASM_INST(0x4f9500fe)  // fmlal v30.4s, v7.4h, v5.h[1]
    KAI_ASM_INST(0x6f9080eb)  // fmlal2 v11.4s, v7.4h, v0.h[1]
    KAI_ASM_INST(0x6f9180ef)  // fmlal2 v15.4s, v7.4h, v1.h[1]
    KAI_ASM_INST(0x6f9280f3)  // fmlal2 v19.4s, v7.4h, v2.h[1]
    KAI_ASM_INST(0x6f9380f7)  // fmlal2 v23.4s, v7.4h, v3.h[1]
    KAI_ASM_INST(0x6f9480fb)  // fmlal2 v27.4s, v7.4h, v4.h[1]
    KAI_ASM_INST(0x6f9580ff)  // fmlal2 v31.4s, v7.4h, v5.h[1]
    ldr q7, [x10, #0x50]
    KAI_ASM_INST(0x4fa000c8)  // fmlal v8.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100cc)  // fmlal v12.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200d0)  // fmlal v16.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300d4)  // fmlal v20.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x4fa400d8)  // fmlal v24.4s, v6.4h, v4.h[2]
    KAI_ASM_INST(0x4fa500dc)  // fmlal v28.4s, v6.4h, v5.h[2]
    KAI_ASM_INST(0x6fa080c9)  // fmlal2 v9.4s, v6.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180cd)  // fmlal2 v13.4s, v6.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280d1)  // fmlal2 v17.4s, v6.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380d5)  // fmlal2 v21.4s, v6.4h, v3.h[2]
    KAI_ASM_INST(0x6fa480d9)  // fmlal2 v25.4s, v6.4h, v4.h[2]
    KAI_ASM_INST(0x6fa580dd)  // fmlal2 v29.4s, v6.4h, v5.h[2]
    ldr q6, [x10, #0x60]
    KAI_ASM_INST(0x4fa000ea)  // fmlal v10.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x4fa100ee)  // fmlal v14.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x4fa200f2)  // fmlal v18.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x4fa300f6)  // fmlal v22.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x4fa400fa)  // fmlal v26.4s, v7.4h, v4.h[2]
    KAI_ASM_INST(0x4fa500fe)  // fmlal v30.4s, v7.4h, v5.h[2]
    KAI_ASM_INST(0x6fa080eb)  // fmlal2 v11.4s, v7.4h, v0.h[2]
    KAI_ASM_INST(0x6fa180ef)  // fmlal2 v15.4s, v7.4h, v1.h[2]
    KAI_ASM_INST(0x6fa280f3)  // fmlal2 v19.4s, v7.4h, v2.h[2]
    KAI_ASM_INST(0x6fa380f7)  // fmlal2 v23.4s, v7.4h, v3.h[2]
    KAI_ASM_INST(0x6fa480fb)  // fmlal2 v27.4s, v7.4h, v4.h[2]
    KAI_ASM_INST(0x6fa580ff)  // fmlal2 v31.4s, v7.4h, v5.h[2]
    ldr q7, [x10, #0x70]
    KAI_ASM_INST(0x4fb000c8)  // fmlal v8.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100cc)  // fmlal v12.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200d0)  // fmlal v16.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300d4)  // fmlal v20.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x4fb400d8)  // fmlal v24.4s, v6.4h, v4.h[3]
    KAI_ASM_INST(0x4fb500dc)  // fmlal v28.4s, v6.4h, v5.h[3]
    KAI_ASM_INST(0x6fb080c9)  // fmlal2 v9.4s, v6.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180cd)  // fmlal2 v13.4s, v6.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280d1)  // fmlal2 v17.4s, v6.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380d5)  // fmlal2 v21.4s, v6.4h, v3.h[3]
    KAI_ASM_INST(0x6fb480d9)  // fmlal2 v25.4s, v6.4h, v4.h[3]
    KAI_ASM_INST(0x6fb580dd)  // fmlal2 v29.4s, v6.4h, v5.h[3]
    ldr q6, [x10, #0x80]
    KAI_ASM_INST(0x4fb000ea)  // fmlal v10.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x4fb100ee)  // fmlal v14.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x4fb200f2)  // fmlal v18.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x4fb300f6)  // fmlal v22.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x4fb400fa)  // fmlal v26.4s, v7.4h, v4.h[3]
    KAI_ASM_INST(0x4fb500fe)  // fmlal v30.4s, v7.4h, v5.h[3]
    KAI_ASM_INST(0x6fb080eb)  // fmlal2 v11.4s, v7.4h, v0.h[3]
    KAI_ASM_INST(0x6fb180ef)  // fmlal2 v15.4s, v7.4h, v1.h[3]
    KAI_ASM_INST(0x6fb280f3)  // fmlal2 v19.4s, v7.4h, v2.h[3]
    KAI_ASM_INST(0x6fb380f7)  // fmlal2 v23.4s, v7.4h, v3.h[3]
    KAI_ASM_INST(0x6fb480fb)  // fmlal2 v27.4s, v7.4h, v4.h[3]
    KAI_ASM_INST(0x6fb580ff)  // fmlal2 v31.4s, v7.4h, v5.h[3]
    ldr q7, [x10, #0x90]
    KAI_ASM_INST(0x4f8008c8)  // fmlal v8.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108cc)  // fmlal v12.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208d0)  // fmlal v16.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308d4)  // fmlal v20.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x4f8408d8)  // fmlal v24.4s, v6.4h, v4.h[4]
    KAI_ASM_INST(0x4f8508dc)  // fmlal v28.4s, v6.4h, v5.h[4]
    KAI_ASM_INST(0x6f8088c9)  // fmlal2 v9.4s, v6.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188cd)  // fmlal2 v13.4s, v6.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288d1)  // fmlal2 v17.4s, v6.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388d5)  // fmlal2 v21.4s, v6.4h, v3.h[4]
    KAI_ASM_INST(0x6f8488d9)  // fmlal2 v25.4s, v6.4h, v4.h[4]
    KAI_ASM_INST(0x6f8588dd)  // fmlal2 v29.4s, v6.4h, v5.h[4]
    ldr q6, [x10, #0xa0]
    KAI_ASM_INST(0x4f8008ea)  // fmlal v10.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x4f8108ee)  // fmlal v14.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x4f8208f2)  // fmlal v18.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x4f8308f6)  // fmlal v22.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x4f8408fa)  // fmlal v26.4s, v7.4h, v4.h[4]
    KAI_ASM_INST(0x4f8508fe)  // fmlal v30.4s, v7.4h, v5.h[4]
    KAI_ASM_INST(0x6f8088eb)  // fmlal2 v11.4s, v7.4h, v0.h[4]
    KAI_ASM_INST(0x6f8188ef)  // fmlal2 v15.4s, v7.4h, v1.h[4]
    KAI_ASM_INST(0x6f8288f3)  // fmlal2 v19.4s, v7.4h, v2.h[4]
    KAI_ASM_INST(0x6f8388f7)  // fmlal2 v23.4s, v7.4h, v3.h[4]
    KAI_ASM_INST(0x6f8488fb)  // fmlal2 v27.4s, v7.4h, v4.h[4]
    KAI_ASM_INST(0x6f8588ff)  // fmlal2 v31.4s, v7.4h, v5.h[4]
    ldr q7, [x10, #0xb0]
    KAI_ASM_INST(0x4f9008c8)  // fmlal v8.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108cc)  // fmlal v12.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208d0)  // fmlal v16.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308d4)  // fmlal v20.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x4f9408d8)  // fmlal v24.4s, v6.4h, v4.h[5]
    KAI_ASM_INST(0x4f9508dc)  // fmlal v28.4s, v6.4h, v5.h[5]
    KAI_ASM_INST(0x6f9088c9)  // fmlal2 v9.4s, v6.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188cd)  // fmlal2 v13.4s, v6.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288d1)  // fmlal2 v17.4s, v6.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388d5)  // fmlal2 v21.4s, v6.4h, v3.h[5]
    KAI_ASM_INST(0x6f9488d9)  // fmlal2 v25.4s, v6.4h, v4.h[5]
    KAI_ASM_INST(0x6f9588dd)  // fmlal2 v29.4s, v6.4h, v5.h[5]
    ldr q6, [x10, #0xc0]
    KAI_ASM_INST(0x4f9008ea)  // fmlal v10.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x4f9108ee)  // fmlal v14.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x4f9208f2)  // fmlal v18.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x4f9308f6)  // fmlal v22.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x4f9408fa)  // fmlal v26.4s, v7.4h, v4.h[5]
    KAI_ASM_INST(0x4f9508fe)  // fmlal v30.4s, v7.4h, v5.h[5]
    KAI_ASM_INST(0x6f9088eb)  // fmlal2 v11.4s, v7.4h, v0.h[5]
    KAI_ASM_INST(0x6f9188ef)  // fmlal2 v15.4s, v7.4h, v1.h[5]
    KAI_ASM_INST(0x6f9288f3)  // fmlal2 v19.4s, v7.4h, v2.h[5]
    KAI_ASM_INST(0x6f9388f7)  // fmlal2 v23.4s, v7.4h, v3.h[5]
    KAI_ASM_INST(0x6f9488fb)  // fmlal2 v27.4s, v7.4h, v4.h[5]
    KAI_ASM_INST(0x6f9588ff)  // fmlal2 v31.4s, v7.4h, v5.h[5]
    ldr q7, [x10, #0xd0]
    KAI_ASM_INST(0x4fa008c8)  // fmlal v8.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108cc)  // fmlal v12.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208d0)  // fmlal v16.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308d4)  // fmlal v20.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x4fa408d8)  // fmlal v24.4s, v6.4h, v4.h[6]
    KAI_ASM_INST(0x4fa508dc)  // fmlal v28.4s, v6.4h, v5.h[6]
    KAI_ASM_INST(0x6fa088c9)  // fmlal2 v9.4s, v6.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188cd)  // fmlal2 v13.4s, v6.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288d1)  // fmlal2 v17.4s, v6.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388d5)  // fmlal2 v21.4s, v6.4h, v3.h[6]
    KAI_ASM_INST(0x6fa488d9)  // fmlal2 v25.4s, v6.4h, v4.h[6]
    KAI_ASM_INST(0x6fa588dd)  // fmlal2 v29.4s, v6.4h, v5.h[6]
    ldr q6, [x10, #0xe0]
    KAI_ASM_INST(0x4fa008ea)  // fmlal v10.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x4fa108ee)  // fmlal v14.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x4fa208f2)  // fmlal v18.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x4fa308f6)  // fmlal v22.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x4fa408fa)  // fmlal v26.4s, v7.4h, v4.h[6]
    KAI_ASM_INST(0x4fa508fe)  // fmlal v30.4s, v7.4h, v5.h[6]
    KAI_ASM_INST(0x6fa088eb)  // fmlal2 v11.4s, v7.4h, v0.h[6]
    KAI_ASM_INST(0x6fa188ef)  // fmlal2 v15.4s, v7.4h, v1.h[6]
    KAI_ASM_INST(0x6fa288f3)  // fmlal2 v19.4s, v7.4h, v2.h[6]
    KAI_ASM_INST(0x6fa388f7)  // fmlal2 v23.4s, v7.4h, v3.h[6]
    KAI_ASM_INST(0x6fa488fb)  // fmlal2 v27.4s, v7.4h, v4.h[6]
    KAI_ASM_INST(0x6fa588ff)  // fmlal2 v31.4s, v7.4h, v5.h[6]
    ldr q7, [x10, #0xf0]
    add x10, x10, #0x100
    KAI_ASM_INST(0x4fb008c8)  // fmlal v8.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108cc)  // fmlal v12.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208d0)  // fmlal v16.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308d4)  // fmlal v20.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x4fb408d8)  // fmlal v24.4s, v6.4h, v4.h[7]
    KAI_ASM_INST(0x4fb508dc)  // fmlal v28.4s, v6.4h, v5.h[7]
    KAI_ASM_INST(0x6fb088c9)  // fmlal2 v9.4s, v6.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188cd)  // fmlal2 v13.4s, v6.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288d1)  // fmlal2 v17.4s, v6.4h, v2.h[7]
    KAI_ASM_INST(0x6fb388d5)  // fmlal2 v21.4s, v6.4h, v3.h[7]
    KAI_ASM_INST(0x6fb488d9)  // fmlal2 v25.4s, v6.4h, v4.h[7]
    KAI_ASM_INST(0x6fb588dd)  // fmlal2 v29.4s, v6.4h, v5.h[7]
    KAI_ASM_INST(0x4fb008ea)  // fmlal v10.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x4fb108ee)  // fmlal v14.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x4fb208f2)  // fmlal v18.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x4fb308f6)  // fmlal v22.4s, v7.4h, v3.h[7]
    KAI_ASM_INST(0x4fb408fa)  // fmlal v26.4s, v7.4h, v4.h[7]
    KAI_ASM_INST(0x4fb508fe)  // fmlal v30.4s, v7.4h, v5.h[7]
    KAI_ASM_INST(0x6fb088eb)  // fmlal2 v11.4s, v7.4h, v0.h[7]
    KAI_ASM_INST(0x6fb188ef)  // fmlal2 v15.4s, v7.4h, v1.h[7]
    KAI_ASM_INST(0x6fb288f3)  // fmlal2 v19.4s, v7.4h, v2.h[7]
    KAI_ASM_INST(0x6fb388f7)  // fmlal2 v23.4s, v7.4h, v3.h[7]
    KAI_ASM_INST(0x6fb488fb)  // fmlal2 v27.4s, v7.4h, v4.h[7]
    KAI_ASM_INST(0x6fb588ff)  // fmlal2 v31.4s, v7.4h, v5.h[7]
KAI_ASM_LABEL(label_238)  // Height 6: Multiply loop: Main loop skip
    cbz x7, label_240
KAI_ASM_LABEL(label_239)  // Height 6: Multiply loop: Odd block loop
    ldr h0, [x8], #0x2
    ldr h1, [x6], #0x2
    sub x7, x7, #0x1
    ldr h2, [x5], #0x2
    ldr h3, [x4], #0x2
    ldr h4, [x2], #0x2
    ldr h5, [x1], #0x2
    ldr q6, [x10, #0]
    ldr q7, [x10, #0x10]
    add x10, x10, #0x20
    KAI_ASM_INST(0x4f8000c8)  // fmlal v8.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100cc)  // fmlal v12.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x4f8200d0)  // fmlal v16.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300d4)  // fmlal v20.4s, v6.4h, v3.h[0]
    KAI_ASM_INST(0x4f8400d8)  // fmlal v24.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x4f8500dc)  // fmlal v28.4s, v6.4h, v5.h[0]
    KAI_ASM_INST(0x6f8080c9)  // fmlal2 v9.4s, v6.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180cd)  // fmlal2 v13.4s, v6.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280d1)  // fmlal2 v17.4s, v6.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380d5)  // fmlal2 v21.4s, v6.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480d9)  // fmlal2 v25.4s, v6.4h, v4.h[0]
    KAI_ASM_INST(0x6f8580dd)  // fmlal2 v29.4s, v6.4h, v5.h[0]
    KAI_ASM_INST(0x4f8000ea)  // fmlal v10.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x4f8100ee)  // fmlal v14.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x4f8200f2)  // fmlal v18.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x4f8300f6)  // fmlal v22.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x4f8400fa)  // fmlal v26.4s, v7.4h, v4.h[0]
    KAI_ASM_INST(0x4f8500fe)  // fmlal v30.4s, v7.4h, v5.h[0]
    KAI_ASM_INST(0x6f8080eb)  // fmlal2 v11.4s, v7.4h, v0.h[0]
    KAI_ASM_INST(0x6f8180ef)  // fmlal2 v15.4s, v7.4h, v1.h[0]
    KAI_ASM_INST(0x6f8280f3)  // fmlal2 v19.4s, v7.4h, v2.h[0]
    KAI_ASM_INST(0x6f8380f7)  // fmlal2 v23.4s, v7.4h, v3.h[0]
    KAI_ASM_INST(0x6f8480fb)  // fmlal2 v27.4s, v7.4h, v4.h[0]
    KAI_ASM_INST(0x6f8580ff)  // fmlal2 v31.4s, v7.4h, v5.h[0]
    cbnz x7, label_239
KAI_ASM_LABEL(label_240)  // Height 6: Multiply loop: No odd multiplies
    tbz x14, #3, label_241
    ldr x1, [x0, #0x10]
    add x13, x13, #0x1
    cmp x13, x1
    bne label_234
KAI_ASM_LABEL(label_241)  // Height 6: no string loop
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
    tbz x14, #1, label_242
    add x2, x0, #0xac
    add x1, x0, #0x90
    ld1r { v2.8h }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.8h }, [x1]
    fcvtl v2.4s, v2.4h
    fmul v8.4s, v8.4s, v1.4s
    fmul v9.4s, v9.4s, v1.4s
    fmul v10.4s, v10.4s, v1.4s
    fmul v11.4s, v11.4s, v1.4s
    fmul v12.4s, v12.4s, v1.4s
    fmul v13.4s, v13.4s, v1.4s
    fmul v14.4s, v14.4s, v1.4s
    fmul v15.4s, v15.4s, v1.4s
    fmul v16.4s, v16.4s, v1.4s
    fmul v17.4s, v17.4s, v1.4s
    fmul v18.4s, v18.4s, v1.4s
    fmul v19.4s, v19.4s, v1.4s
    fmul v20.4s, v20.4s, v1.4s
    fmul v21.4s, v21.4s, v1.4s
    fmul v22.4s, v22.4s, v1.4s
    fmul v23.4s, v23.4s, v1.4s
    fmul v24.4s, v24.4s, v1.4s
    fmul v25.4s, v25.4s, v1.4s
    fmul v26.4s, v26.4s, v1.4s
    fmul v27.4s, v27.4s, v1.4s
    fmul v28.4s, v28.4s, v1.4s
    fmul v29.4s, v29.4s, v1.4s
    fmul v30.4s, v30.4s, v1.4s
    fmul v31.4s, v31.4s, v1.4s
    fcvtl v0.4s, v0.4h
    fmin v8.4s, v8.4s, v2.4s
    fmin v9.4s, v9.4s, v2.4s
    fmin v10.4s, v10.4s, v2.4s
    fmin v11.4s, v11.4s, v2.4s
    fmin v12.4s, v12.4s, v2.4s
    fmin v13.4s, v13.4s, v2.4s
    fmin v14.4s, v14.4s, v2.4s
    fmin v15.4s, v15.4s, v2.4s
    fmin v16.4s, v16.4s, v2.4s
    fmin v17.4s, v17.4s, v2.4s
    fmin v18.4s, v18.4s, v2.4s
    fmin v19.4s, v19.4s, v2.4s
    fmin v20.4s, v20.4s, v2.4s
    fmin v21.4s, v21.4s, v2.4s
    fmin v22.4s, v22.4s, v2.4s
    fmin v23.4s, v23.4s, v2.4s
    fmin v24.4s, v24.4s, v2.4s
    fmin v25.4s, v25.4s, v2.4s
    fmin v26.4s, v26.4s, v2.4s
    fmin v27.4s, v27.4s, v2.4s
    fmin v28.4s, v28.4s, v2.4s
    fmin v29.4s, v29.4s, v2.4s
    fmin v30.4s, v30.4s, v2.4s
    fmin v31.4s, v31.4s, v2.4s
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
KAI_ASM_LABEL(label_242)  // Height 6: No activation
    fcvtn v8.4h, v8.4s
    fcvtn v12.4h, v12.4s
    cmp x11, #0x10
    fcvtn v16.4h, v16.4s
    fcvtn v20.4h, v20.4s
    fcvtn v24.4h, v24.4s
    fcvtn v28.4h, v28.4s
    fcvtn2 v8.8h, v9.4s
    fcvtn v9.4h, v10.4s
    fcvtn2 v12.8h, v13.4s
    fcvtn v13.4h, v14.4s
    fcvtn2 v16.8h, v17.4s
    fcvtn v17.4h, v18.4s
    fcvtn2 v20.8h, v21.4s
    fcvtn v21.4h, v22.4s
    fcvtn2 v24.8h, v25.4s
    fcvtn v25.4h, v26.4s
    fcvtn2 v28.8h, v29.4s
    fcvtn v29.4h, v30.4s
    fcvtn2 v9.8h, v11.4s
    fcvtn2 v13.8h, v15.4s
    fcvtn2 v17.8h, v19.4s
    fcvtn2 v21.8h, v23.4s
    fcvtn2 v25.8h, v27.4s
    fcvtn2 v29.8h, v31.4s
    bge label_251
    tbz x11, #3, label_246
    st1 { v8.4s }, [x12], #0x10
    st1 { v12.4s }, [x7], #0x10
    st1 { v16.4s }, [x6], #0x10
    st1 { v20.4s }, [x5], #0x10
    st1 { v24.4s }, [x4], #0x10
    st1 { v28.4s }, [x3], #0x10
    tbz x11, #2, label_244
    str d9, [x12], #0x8
    str d13, [x7], #0x8
    str d17, [x6], #0x8
    str d21, [x5], #0x8
    str d25, [x4], #0x8
    str d29, [x3], #0x8
    tbz x11, #1, label_243
    st1 { v9.s }[2], [x12], #0x4
    st1 { v13.s }[2], [x7], #0x4
    st1 { v17.s }[2], [x6], #0x4
    st1 { v21.s }[2], [x5], #0x4
    st1 { v25.s }[2], [x4], #0x4
    st1 { v29.s }[2], [x3], #0x4
    tbz x11, #0, label_250
    st1 { v9.h }[6], [x12]
    st1 { v13.h }[6], [x7]
    st1 { v17.h }[6], [x6]
    st1 { v21.h }[6], [x5]
    st1 { v25.h }[6], [x4]
    st1 { v29.h }[6], [x3]
    b label_250
KAI_ASM_LABEL(label_243)  // Height 6: Partial direct writeback: partial_0_12
    tbz x11, #0, label_250
    st1 { v9.h }[4], [x12]
    st1 { v13.h }[4], [x7]
    st1 { v17.h }[4], [x6]
    st1 { v21.h }[4], [x5]
    st1 { v25.h }[4], [x4]
    st1 { v29.h }[4], [x3]
    b label_250
KAI_ASM_LABEL(label_244)  // Height 6: Partial direct writeback: partial_1_8
    tbz x11, #1, label_245
    str s9, [x12], #0x4
    str s13, [x7], #0x4
    str s17, [x6], #0x4
    str s21, [x5], #0x4
    str s25, [x4], #0x4
    str s29, [x3], #0x4
    tbz x11, #0, label_250
    st1 { v9.h }[2], [x12]
    st1 { v13.h }[2], [x7]
    st1 { v17.h }[2], [x6]
    st1 { v21.h }[2], [x5]
    st1 { v25.h }[2], [x4]
    st1 { v29.h }[2], [x3]
    b label_250
KAI_ASM_LABEL(label_245)  // Height 6: Partial direct writeback: partial_0_8
    tbz x11, #0, label_250
    str h9, [x12, #0]
    str h13, [x7, #0]
    str h17, [x6, #0]
    str h21, [x5, #0]
    str h25, [x4, #0]
    str h29, [x3, #0]
    b label_250
KAI_ASM_LABEL(label_246)  // Height 6: Partial direct writeback: partial_2_0
    tbz x11, #2, label_248
    str d8, [x12], #0x8
    str d12, [x7], #0x8
    str d16, [x6], #0x8
    str d20, [x5], #0x8
    str d24, [x4], #0x8
    str d28, [x3], #0x8
    tbz x11, #1, label_247
    st1 { v8.s }[2], [x12], #0x4
    st1 { v12.s }[2], [x7], #0x4
    st1 { v16.s }[2], [x6], #0x4
    st1 { v20.s }[2], [x5], #0x4
    st1 { v24.s }[2], [x4], #0x4
    st1 { v28.s }[2], [x3], #0x4
    tbz x11, #0, label_250
    st1 { v8.h }[6], [x12]
    st1 { v12.h }[6], [x7]
    st1 { v16.h }[6], [x6]
    st1 { v20.h }[6], [x5]
    st1 { v24.h }[6], [x4]
    st1 { v28.h }[6], [x3]
    b label_250
KAI_ASM_LABEL(label_247)  // Height 6: Partial direct writeback: partial_0_4
    tbz x11, #0, label_250
    st1 { v8.h }[4], [x12]
    st1 { v12.h }[4], [x7]
    st1 { v16.h }[4], [x6]
    st1 { v20.h }[4], [x5]
    st1 { v24.h }[4], [x4]
    st1 { v28.h }[4], [x3]
    b label_250
KAI_ASM_LABEL(label_248)  // Height 6: Partial direct writeback: partial_1_0
    tbz x11, #1, label_249
    str s8, [x12], #0x4
    str s12, [x7], #0x4
    str s16, [x6], #0x4
    str s20, [x5], #0x4
    str s24, [x4], #0x4
    str s28, [x3], #0x4
    tbz x11, #0, label_250
    st1 { v8.h }[2], [x12]
    st1 { v12.h }[2], [x7]
    st1 { v16.h }[2], [x6]
    st1 { v20.h }[2], [x5]
    st1 { v24.h }[2], [x4]
    st1 { v28.h }[2], [x3]
    b label_250
KAI_ASM_LABEL(label_249)  // Height 6: Partial direct writeback: partial_0_0
    str h8, [x12, #0]
    str h12, [x7, #0]
    str h16, [x6, #0]
    str h20, [x5, #0]
    str h24, [x4, #0]
    str h28, [x3, #0]
KAI_ASM_LABEL(label_250)  // Height 6: Partial direct writeback: Done
    b label_252
KAI_ASM_LABEL(label_251)  // Height 6: Full writeback
    str q8, [x12, #0]
    str q9, [x12, #0x10]
    add x12, x12, #0x20
    str q12, [x7, #0]
    str q13, [x7, #0x10]
    str q16, [x6, #0]
    str q17, [x6, #0x10]
    str q20, [x5, #0]
    str q21, [x5, #0x10]
    str q24, [x4, #0]
    str q25, [x4, #0x10]
    str q28, [x3, #0]
    str q29, [x3, #0x10]
KAI_ASM_LABEL(label_252)  // Height 6: Writeback done
    subs x11, x11, #0x10
    bgt label_212
    add x16, x16, #0x6
    cmp x16, x15
    blt label_1
KAI_ASM_LABEL(label_253)  // Exit
    add SP, SP, #0x20
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_hybrid_fp16fp32fp16_mla_6x16)

    KAI_ASM_END
