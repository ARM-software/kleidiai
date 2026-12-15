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

    KAI_ASM_CODE(sme_interleaved_nomerge_s8q_mopa_4VLx1VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_interleaved_nomerge_s8q_mopa_4VLx1VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_interleaved_nomerge_s8q_mopa_4VLx1VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_interleaved_nomerge_s8q_mopa_4VLx1VL)
    stp x19, x20, [sp, -112]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    stp d8, d9, [sp, 48]
    stp d10, d11, [sp, 64]
    stp d12, d13, [sp, 80]
    stp d14, d15, [sp, 96]
    mov x24, #0
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    ldr x1, [x0, #0x60]
    ptrue p2.b
    ldr x2, [x0, #0x50]
    ldr x3, [x0, #0x78]
    cmp x1, XZR
    ldr x23, [x0, #0x68]
    cset x1, NE
    cmp x2, XZR
    ldr x2, [x0, #0x70]
    orr x24, x24, x1
    cset x1, EQ
    cmp x3, XZR
    orr x24, x24, x1, LSL #1
    cset x1, NE
    mov x22, x23
    orr x24, x24, x1, LSL #2
    add x21, x23, x2
    tbz x24, #0, label_2
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    addvl x3, x23, #4
    addvl x2, x23, #8
    KAI_ASM_INST(0xe09f0ae0)  // ld1w { za0h.s[x12] }, p2/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f0864)  // ld1w { za1h.s[x12] }, p2/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0848)  // ld1w { za2h.s[x12] }, p2/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f082c)  // ld1w { za3h.s[x12] }, p2/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0860ae1)  // ld1w { za0h.s[x12, #1] }, p2/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0860865)  // ld1w { za1h.s[x12, #1] }, p2/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0860849)  // ld1w { za2h.s[x12, #1] }, p2/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086082d)  // ld1w { za3h.s[x12, #1] }, p2/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0850ae2)  // ld1w { za0h.s[x12, #2] }, p2/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0850866)  // ld1w { za1h.s[x12, #2] }, p2/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085084a)  // ld1w { za2h.s[x12, #2] }, p2/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085082e)  // ld1w { za3h.s[x12, #2] }, p2/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0840ae3)  // ld1w { za0h.s[x12, #3] }, p2/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0840867)  // ld1w { za1h.s[x12, #3] }, p2/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084084b)  // ld1w { za2h.s[x12, #3] }, p2/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084082f)  // ld1w { za3h.s[x12, #3] }, p2/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x20, [x0, #0x10]
    mov x19, #0
    ldr x17, [x0, #0]
    ldr x16, [x0, #0x8]
    add x20, x20, #0x3
    ldr x15, [x0, #0x20]
    lsr x20, x20, #0x2
KAI_ASM_LABEL(label_3)  // M loop
    ldr x14, [x0, #0x30]
    mov x13, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x11, x15
    whilelt p1.s, x13, x16
    tbnz x24, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    ld1w { z16.s }, p1/Z, [x1, x13, LSL #2]
    KAI_ASM_INST(0xc0904a00)  // addha za0.s, p2/M, p2/M, z16.s
    KAI_ASM_INST(0xc0904a01)  // addha za1.s, p2/M, p2/M, z16.s
    KAI_ASM_INST(0xc0904a02)  // addha za2.s, p2/M, p2/M, z16.s
    KAI_ASM_INST(0xc0904a03)  // addha za3.s, p2/M, p2/M, z16.s
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x13
    mov x2, x19
    incw x1
    incw x2, ALL, MUL #4
    cmp x1, x16
    mov x1, x24
    csel x2, x19, x2, LT
    bfm x24, XZR, #0, #0  // bfc x24, #0, #0x1
    csel x23, x23, x21, LT
    cmp x2, x17
    csel x24, x1, x24, LT
KAI_ASM_LABEL(label_6)  // Prepare accumulators: End
    lsr x4, x20, #0x2
    and x3, x20, #0x3
    cbz x4, label_9
    addvl x2, x11, #8
    addvl x1, x11, #12
    ld1b { z3.b }, p2/Z, [x11]
    subs x4, x4, #0x1
    ld1b { z2.b }, p2/Z, [x11, #1, MUL VL]
    ld1b { z1.b }, p2/Z, [x11, #2, MUL VL]
    ld1b { z0.b }, p2/Z, [x11, #3, MUL VL]
    ld1b { z31.b }, p2/Z, [x11, #4, MUL VL]
    ld1b { z30.b }, p2/Z, [x11, #5, MUL VL]
    ld1b { z29.b }, p2/Z, [x11, #6, MUL VL]
    ld1b { z28.b }, p2/Z, [x11, #7, MUL VL]
    addvl x11, x11, #16
    ld1b { z27.b }, p2/Z, [x2]
    ld1b { z26.b }, p2/Z, [x2, #1, MUL VL]
    ld1b { z25.b }, p2/Z, [x2, #2, MUL VL]
    ld1b { z24.b }, p2/Z, [x2, #3, MUL VL]
    ld1b { z23.b }, p2/Z, [x1]
    ld1b { z22.b }, p2/Z, [x1, #1, MUL VL]
    ld1b { z21.b }, p2/Z, [x1, #2, MUL VL]
    ld1b { z20.b }, p2/Z, [x1, #3, MUL VL]
    ld1b { z19.b }, p2/Z, [x14]
    ld1b { z18.b }, p2/Z, [x14, #1, MUL VL]
    ld1b { z17.b }, p2/Z, [x14, #2, MUL VL]
    ld1b { z16.b }, p2/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0934860)  // smopa za0.s, p2/M, p2/M, z3.b, z19.b
    addvl x2, x11, #8
    addvl x1, x11, #12
    ld1b { z3.b }, p2/Z, [x11]
    KAI_ASM_INST(0xa0934841)  // smopa za1.s, p2/M, p2/M, z2.b, z19.b
    subs x4, x4, #0x1
    ld1b { z2.b }, p2/Z, [x11, #1, MUL VL]
    KAI_ASM_INST(0xa0934822)  // smopa za2.s, p2/M, p2/M, z1.b, z19.b
    ld1b { z1.b }, p2/Z, [x11, #2, MUL VL]
    KAI_ASM_INST(0xa0934803)  // smopa za3.s, p2/M, p2/M, z0.b, z19.b
    ld1b { z0.b }, p2/Z, [x11, #3, MUL VL]
    KAI_ASM_INST(0xa0924be0)  // smopa za0.s, p2/M, p2/M, z31.b, z18.b
    ld1b { z31.b }, p2/Z, [x11, #4, MUL VL]
    KAI_ASM_INST(0xa0924bc1)  // smopa za1.s, p2/M, p2/M, z30.b, z18.b
    ld1b { z30.b }, p2/Z, [x11, #5, MUL VL]
    KAI_ASM_INST(0xa0924ba2)  // smopa za2.s, p2/M, p2/M, z29.b, z18.b
    ld1b { z29.b }, p2/Z, [x11, #6, MUL VL]
    KAI_ASM_INST(0xa0924b83)  // smopa za3.s, p2/M, p2/M, z28.b, z18.b
    ld1b { z28.b }, p2/Z, [x11, #7, MUL VL]
    addvl x11, x11, #16
    KAI_ASM_INST(0xa0914b60)  // smopa za0.s, p2/M, p2/M, z27.b, z17.b
    ld1b { z27.b }, p2/Z, [x2]
    KAI_ASM_INST(0xa0914b41)  // smopa za1.s, p2/M, p2/M, z26.b, z17.b
    ld1b { z26.b }, p2/Z, [x2, #1, MUL VL]
    KAI_ASM_INST(0xa0914b22)  // smopa za2.s, p2/M, p2/M, z25.b, z17.b
    ld1b { z25.b }, p2/Z, [x2, #2, MUL VL]
    KAI_ASM_INST(0xa0914b03)  // smopa za3.s, p2/M, p2/M, z24.b, z17.b
    ld1b { z24.b }, p2/Z, [x2, #3, MUL VL]
    KAI_ASM_INST(0xa0904ae0)  // smopa za0.s, p2/M, p2/M, z23.b, z16.b
    ld1b { z23.b }, p2/Z, [x1]
    KAI_ASM_INST(0xa0904ac1)  // smopa za1.s, p2/M, p2/M, z22.b, z16.b
    ld1b { z22.b }, p2/Z, [x1, #1, MUL VL]
    KAI_ASM_INST(0xa0904aa2)  // smopa za2.s, p2/M, p2/M, z21.b, z16.b
    ld1b { z21.b }, p2/Z, [x1, #2, MUL VL]
    KAI_ASM_INST(0xa0904a83)  // smopa za3.s, p2/M, p2/M, z20.b, z16.b
    ld1b { z20.b }, p2/Z, [x1, #3, MUL VL]
    ld1b { z19.b }, p2/Z, [x14]
    ld1b { z18.b }, p2/Z, [x14, #1, MUL VL]
    ld1b { z17.b }, p2/Z, [x14, #2, MUL VL]
    ld1b { z16.b }, p2/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0934860)  // smopa za0.s, p2/M, p2/M, z3.b, z19.b
    KAI_ASM_INST(0xa0934841)  // smopa za1.s, p2/M, p2/M, z2.b, z19.b
    KAI_ASM_INST(0xa0934822)  // smopa za2.s, p2/M, p2/M, z1.b, z19.b
    KAI_ASM_INST(0xa0934803)  // smopa za3.s, p2/M, p2/M, z0.b, z19.b
    KAI_ASM_INST(0xa0924be0)  // smopa za0.s, p2/M, p2/M, z31.b, z18.b
    KAI_ASM_INST(0xa0924bc1)  // smopa za1.s, p2/M, p2/M, z30.b, z18.b
    KAI_ASM_INST(0xa0924ba2)  // smopa za2.s, p2/M, p2/M, z29.b, z18.b
    KAI_ASM_INST(0xa0924b83)  // smopa za3.s, p2/M, p2/M, z28.b, z18.b
    KAI_ASM_INST(0xa0914b60)  // smopa za0.s, p2/M, p2/M, z27.b, z17.b
    KAI_ASM_INST(0xa0914b41)  // smopa za1.s, p2/M, p2/M, z26.b, z17.b
    KAI_ASM_INST(0xa0914b22)  // smopa za2.s, p2/M, p2/M, z25.b, z17.b
    KAI_ASM_INST(0xa0914b03)  // smopa za3.s, p2/M, p2/M, z24.b, z17.b
    KAI_ASM_INST(0xa0904ae0)  // smopa za0.s, p2/M, p2/M, z23.b, z16.b
    KAI_ASM_INST(0xa0904ac1)  // smopa za1.s, p2/M, p2/M, z22.b, z16.b
    KAI_ASM_INST(0xa0904aa2)  // smopa za2.s, p2/M, p2/M, z21.b, z16.b
    KAI_ASM_INST(0xa0904a83)  // smopa za3.s, p2/M, p2/M, z20.b, z16.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x3, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1b { z20.b }, p2/Z, [x11]
    subs x3, x3, #0x1
    ld1b { z19.b }, p2/Z, [x11, #1, MUL VL]
    ld1b { z18.b }, p2/Z, [x11, #2, MUL VL]
    ld1b { z17.b }, p2/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1b { z16.b }, p2/Z, [x14]
    addvl x14, x14, #1
    KAI_ASM_INST(0xa0904a80)  // smopa za0.s, p2/M, p2/M, z20.b, z16.b
    KAI_ASM_INST(0xa0904a61)  // smopa za1.s, p2/M, p2/M, z19.b, z16.b
    KAI_ASM_INST(0xa0904a42)  // smopa za2.s, p2/M, p2/M, z18.b, z16.b
    KAI_ASM_INST(0xa0904a23)  // smopa za3.s, p2/M, p2/M, z17.b, z16.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    ld1w { z19.s }, p2/Z, [x11]
    ld1w { z18.s }, p2/Z, [x11, #1, MUL VL]
    ld1w { z17.s }, p2/Z, [x11, #2, MUL VL]
    ld1w { z16.s }, p2/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    KAI_ASM_INST(0xc0914a60)  // addva za0.s, p2/M, p2/M, z19.s
    KAI_ASM_INST(0xc0914a41)  // addva za1.s, p2/M, p2/M, z18.s
    KAI_ASM_INST(0xc0914a22)  // addva za2.s, p2/M, p2/M, z17.s
    KAI_ASM_INST(0xc0914a03)  // addva za3.s, p2/M, p2/M, z16.s
    tbz x24, #1, label_15
    tbz x24, #0, label_13
    mov x12, #0
    cntw x10
    cntw x9
    cntw x8, ALL, MUL #2
    cntw x7, ALL, MUL #3
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xe0bf0ac0)  // st1w { za0h.s[x12] }, p2/Z, [x22, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0ae0)  // ld1w { za0h.s[x12] }, p2/Z, [x23, XZR, LSL #2]
    addvl x6, x22, #4
    addvl x5, x23, #4
    KAI_ASM_INST(0xe0a90ac1)  // st1w { za0h.s[x12, #1] }, p2/Z, [x22, x9, LSL #2]
    KAI_ASM_INST(0xe0890ae1)  // ld1w { za0h.s[x12, #1] }, p2/Z, [x23, x9, LSL #2]
    addvl x4, x22, #8
    addvl x3, x23, #8
    KAI_ASM_INST(0xe0a80ac2)  // st1w { za0h.s[x12, #2] }, p2/Z, [x22, x8, LSL #2]
    KAI_ASM_INST(0xe0880ae2)  // ld1w { za0h.s[x12, #2] }, p2/Z, [x23, x8, LSL #2]
    addvl x2, x22, #12
    addvl x1, x23, #12
    KAI_ASM_INST(0xe0a70ac3)  // st1w { za0h.s[x12, #3] }, p2/Z, [x22, x7, LSL #2]
    KAI_ASM_INST(0xe0870ae3)  // ld1w { za0h.s[x12, #3] }, p2/Z, [x23, x7, LSL #2]
    addvl x22, x22, #16
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0bf08c4)  // st1w { za1h.s[x12] }, p2/Z, [x6, XZR, LSL #2]
    KAI_ASM_INST(0xe09f08a4)  // ld1w { za1h.s[x12] }, p2/Z, [x5, XZR, LSL #2]
    KAI_ASM_INST(0xe0a908c5)  // st1w { za1h.s[x12, #1] }, p2/Z, [x6, x9, LSL #2]
    KAI_ASM_INST(0xe08908a5)  // ld1w { za1h.s[x12, #1] }, p2/Z, [x5, x9, LSL #2]
    KAI_ASM_INST(0xe0a808c6)  // st1w { za1h.s[x12, #2] }, p2/Z, [x6, x8, LSL #2]
    KAI_ASM_INST(0xe08808a6)  // ld1w { za1h.s[x12, #2] }, p2/Z, [x5, x8, LSL #2]
    KAI_ASM_INST(0xe0a708c7)  // st1w { za1h.s[x12, #3] }, p2/Z, [x6, x7, LSL #2]
    KAI_ASM_INST(0xe08708a7)  // ld1w { za1h.s[x12, #3] }, p2/Z, [x5, x7, LSL #2]
    KAI_ASM_INST(0xe0bf0888)  // st1w { za2h.s[x12] }, p2/Z, [x4, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0868)  // ld1w { za2h.s[x12] }, p2/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a90889)  // st1w { za2h.s[x12, #1] }, p2/Z, [x4, x9, LSL #2]
    KAI_ASM_INST(0xe0890869)  // ld1w { za2h.s[x12, #1] }, p2/Z, [x3, x9, LSL #2]
    KAI_ASM_INST(0xe0a8088a)  // st1w { za2h.s[x12, #2] }, p2/Z, [x4, x8, LSL #2]
    KAI_ASM_INST(0xe088086a)  // ld1w { za2h.s[x12, #2] }, p2/Z, [x3, x8, LSL #2]
    KAI_ASM_INST(0xe0a7088b)  // st1w { za2h.s[x12, #3] }, p2/Z, [x4, x7, LSL #2]
    KAI_ASM_INST(0xe087086b)  // ld1w { za2h.s[x12, #3] }, p2/Z, [x3, x7, LSL #2]
    KAI_ASM_INST(0xe0bf084c)  // st1w { za3h.s[x12] }, p2/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f082c)  // ld1w { za3h.s[x12] }, p2/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a9084d)  // st1w { za3h.s[x12, #1] }, p2/Z, [x2, x9, LSL #2]
    KAI_ASM_INST(0xe089082d)  // ld1w { za3h.s[x12, #1] }, p2/Z, [x1, x9, LSL #2]
    KAI_ASM_INST(0xe0a8084e)  // st1w { za3h.s[x12, #2] }, p2/Z, [x2, x8, LSL #2]
    KAI_ASM_INST(0xe088082e)  // ld1w { za3h.s[x12, #2] }, p2/Z, [x1, x8, LSL #2]
    KAI_ASM_INST(0xe0a7084f)  // st1w { za3h.s[x12, #3] }, p2/Z, [x2, x7, LSL #2]
    KAI_ASM_INST(0xe087082f)  // ld1w { za3h.s[x12, #3] }, p2/Z, [x1, x7, LSL #2]
    add x12, x12, #0x4
    cmp x12, x10
    blt label_12
    b label_37
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xe0bf0ac0)  // st1w { za0h.s[x12] }, p2/Z, [x22, XZR, LSL #2]
    addvl x3, x22, #4
    addvl x2, x22, #8
    KAI_ASM_INST(0xe0a60ac1)  // st1w { za0h.s[x12, #1] }, p2/Z, [x22, x6, LSL #2]
    addvl x1, x22, #12
    KAI_ASM_INST(0xe0a50ac2)  // st1w { za0h.s[x12, #2] }, p2/Z, [x22, x5, LSL #2]
    KAI_ASM_INST(0xe0a40ac3)  // st1w { za0h.s[x12, #3] }, p2/Z, [x22, x4, LSL #2]
    addvl x22, x22, #16
    KAI_ASM_INST(0xe0bf0864)  // st1w { za1h.s[x12] }, p2/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a60865)  // st1w { za1h.s[x12, #1] }, p2/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0a50866)  // st1w { za1h.s[x12, #2] }, p2/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe0a40867)  // st1w { za1h.s[x12, #3] }, p2/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe0bf0848)  // st1w { za2h.s[x12] }, p2/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe0a60849)  // st1w { za2h.s[x12, #1] }, p2/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe0a5084a)  // st1w { za2h.s[x12, #2] }, p2/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe0a4084b)  // st1w { za2h.s[x12, #3] }, p2/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe0bf082c)  // st1w { za3h.s[x12] }, p2/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a6082d)  // st1w { za3h.s[x12, #1] }, p2/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0a5082e)  // st1w { za3h.s[x12, #2] }, p2/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0a4082f)  // st1w { za3h.s[x12, #3] }, p2/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_14
    b label_37
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x17, x19
    cntw x6
    ldr x5, [x0, #0x58]
    whilelt p0.s, x13, x16
    add x8, x8, x13  // C += n
    madd x8, x19, x5, x8  // C += m * ldc
    tbz x24, #2, label_16
    ldr x2, [x0, #0x78]
    ldr x1, [x0, #0x88]
    add x2, x2, x13, LSL #2
    add x1, x1, x13, LSL #2
    ld1w { z24.s }, p1/Z, [x2]
    ld1w { z23.s }, p1/Z, [x1]
    b label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Load quantization parameters: Per tensor
    add x2, x0, #0xa0
    add x1, x0, #0xa4
    KAI_ASM_INST(0x8540c858)  // ld1rw { z24.s }, p2/Z, [x2]
    KAI_ASM_INST(0x8540c837)  // ld1rw { z23.s }, p2/Z, [x1]
KAI_ASM_LABEL(label_17)  // Store to output array: Load quantization parameters: Done
    cmp x7, x6
    add x1, x0, #0x9c
    csel x4, x7, x6, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c836)  // ld1rw { z22.s }, p2/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c875)  // ld1rw { z21.s }, p2/Z, [x3]
    KAI_ASM_INST(0x8540c834)  // ld1rw { z20.s }, p2/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_19
KAI_ASM_LABEL(label_18)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0820813)  // mova z19.s, p2/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820832)  // mova z18.s, p2/M, za0h.s[x12, #1]
    KAI_ASM_INST(0x04b87273)  // sqdmulh z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc0820851)  // mova z17.s, p2/M, za0h.s[x12, #2]
    KAI_ASM_INST(0x04b87252)  // sqdmulh z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820870)  // mova z16.s, p2/M, za0h.s[x12, #3]
    KAI_ASM_INST(0x04b87231)  // sqdmulh z17.s, z17.s, z24.s
    add x12, x12, #0x4
    KAI_ASM_INST(0x04b87210)  // sqdmulh z16.s, z16.s, z24.s
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x44828af3)  // srshl z19.s, p2/M, z19.s, z23.s
    KAI_ASM_INST(0x44828af2)  // srshl z18.s, p2/M, z18.s, z23.s
    KAI_ASM_INST(0x44828af1)  // srshl z17.s, p2/M, z17.s, z23.s
    KAI_ASM_INST(0x44828af0)  // srshl z16.s, p2/M, z16.s, z23.s
    add z19.s, z19.s, z22.s
    add z18.s, z18.s, z22.s
    add z17.s, z17.s, z22.s
    add z16.s, z16.s, z22.s
    smin z19.s, p2/M, z19.s, z20.s
    smin z18.s, p2/M, z18.s, z20.s
    smin z17.s, p2/M, z17.s, z20.s
    smin z16.s, p2/M, z16.s, z20.s
    smax z19.s, p2/M, z19.s, z21.s
    smax z18.s, p2/M, z18.s, z21.s
    smax z17.s, p2/M, z17.s, z21.s
    smax z16.s, p2/M, z16.s, z21.s
    st1b { z19.s }, p0, [x8]
    add x8, x8, x5
    st1b { z18.s }, p0, [x8]
    add x8, x8, x5
    st1b { z17.s }, p0, [x8]
    add x8, x8, x5
    st1b { z16.s }, p0, [x8]
    add x8, x8, x5
    blt label_18
KAI_ASM_LABEL(label_19)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_21
    KAI_ASM_INST(0xc0820812)  // mova z18.s, p2/M, za0h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820831)  // mova z17.s, p2/M, za0h.s[x12, #1]
    KAI_ASM_INST(0x04b87252)  // sqdmulh z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820850)  // mova z16.s, p2/M, za0h.s[x12, #2]
    KAI_ASM_INST(0x04b87231)  // sqdmulh z17.s, z17.s, z24.s
    KAI_ASM_INST(0x04b87210)  // sqdmulh z16.s, z16.s, z24.s
    KAI_ASM_INST(0x44828af2)  // srshl z18.s, p2/M, z18.s, z23.s
    KAI_ASM_INST(0x44828af1)  // srshl z17.s, p2/M, z17.s, z23.s
    KAI_ASM_INST(0x44828af0)  // srshl z16.s, p2/M, z16.s, z23.s
    add z18.s, z18.s, z22.s
    add z17.s, z17.s, z22.s
    add z16.s, z16.s, z22.s
    smin z18.s, p2/M, z18.s, z20.s
    smin z17.s, p2/M, z17.s, z20.s
    smin z16.s, p2/M, z16.s, z20.s
    smax z18.s, p2/M, z18.s, z21.s
    smax z17.s, p2/M, z17.s, z21.s
    smax z16.s, p2/M, z16.s, z21.s
    st1b { z18.s }, p0, [x8]
    add x8, x8, x5
    beq label_21
    subs x1, x1, #0x1
    st1b { z17.s }, p0, [x8]
    add x8, x8, x5
    beq label_21
    st1b { z16.s }, p0, [x8]
    add x8, x8, x5
KAI_ASM_LABEL(label_21)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_34
    cmp x7, x6
    mov x12, #0
    csel x3, x7, x6, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_23
KAI_ASM_LABEL(label_22)  // Store to output array: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0820893)  // mova z19.s, p2/M, za1h.s[x12]
    KAI_ASM_INST(0xc08208b2)  // mova z18.s, p2/M, za1h.s[x12, #1]
    KAI_ASM_INST(0x04b87273)  // sqdmulh z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc08208d1)  // mova z17.s, p2/M, za1h.s[x12, #2]
    KAI_ASM_INST(0x04b87252)  // sqdmulh z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08208f0)  // mova z16.s, p2/M, za1h.s[x12, #3]
    KAI_ASM_INST(0x04b87231)  // sqdmulh z17.s, z17.s, z24.s
    add x12, x12, #0x4
    KAI_ASM_INST(0x04b87210)  // sqdmulh z16.s, z16.s, z24.s
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x44828af3)  // srshl z19.s, p2/M, z19.s, z23.s
    KAI_ASM_INST(0x44828af2)  // srshl z18.s, p2/M, z18.s, z23.s
    KAI_ASM_INST(0x44828af1)  // srshl z17.s, p2/M, z17.s, z23.s
    KAI_ASM_INST(0x44828af0)  // srshl z16.s, p2/M, z16.s, z23.s
    add z19.s, z19.s, z22.s
    add z18.s, z18.s, z22.s
    add z17.s, z17.s, z22.s
    add z16.s, z16.s, z22.s
    smin z19.s, p2/M, z19.s, z20.s
    smin z18.s, p2/M, z18.s, z20.s
    smin z17.s, p2/M, z17.s, z20.s
    smin z16.s, p2/M, z16.s, z20.s
    smax z19.s, p2/M, z19.s, z21.s
    smax z18.s, p2/M, z18.s, z21.s
    smax z17.s, p2/M, z17.s, z21.s
    smax z16.s, p2/M, z16.s, z21.s
    st1b { z19.s }, p0, [x8]
    add x8, x8, x5
    st1b { z18.s }, p0, [x8]
    add x8, x8, x5
    st1b { z17.s }, p0, [x8]
    add x8, x8, x5
    st1b { z16.s }, p0, [x8]
    add x8, x8, x5
    blt label_22
KAI_ASM_LABEL(label_23)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_25
    KAI_ASM_INST(0xc0820892)  // mova z18.s, p2/M, za1h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc08208b1)  // mova z17.s, p2/M, za1h.s[x12, #1]
    KAI_ASM_INST(0x04b87252)  // sqdmulh z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08208d0)  // mova z16.s, p2/M, za1h.s[x12, #2]
    KAI_ASM_INST(0x04b87231)  // sqdmulh z17.s, z17.s, z24.s
    KAI_ASM_INST(0x04b87210)  // sqdmulh z16.s, z16.s, z24.s
    KAI_ASM_INST(0x44828af2)  // srshl z18.s, p2/M, z18.s, z23.s
    KAI_ASM_INST(0x44828af1)  // srshl z17.s, p2/M, z17.s, z23.s
    KAI_ASM_INST(0x44828af0)  // srshl z16.s, p2/M, z16.s, z23.s
    add z18.s, z18.s, z22.s
    add z17.s, z17.s, z22.s
    add z16.s, z16.s, z22.s
    smin z18.s, p2/M, z18.s, z20.s
    smin z17.s, p2/M, z17.s, z20.s
    smin z16.s, p2/M, z16.s, z20.s
    smax z18.s, p2/M, z18.s, z21.s
    smax z17.s, p2/M, z17.s, z21.s
    smax z16.s, p2/M, z16.s, z21.s
    st1b { z18.s }, p0, [x8]
    add x8, x8, x5
    beq label_25
    subs x1, x1, #0x1
    st1b { z17.s }, p0, [x8]
    add x8, x8, x5
    beq label_25
    st1b { z16.s }, p0, [x8]
    add x8, x8, x5
KAI_ASM_LABEL(label_25)  // Store to output array: Accumulator row 1 Oddments: Skip
    subs x7, x7, x3
    beq label_34
    cmp x7, x6
    mov x12, #0
    csel x3, x7, x6, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_27
KAI_ASM_LABEL(label_26)  // Store to output array: Accumulator row 2 Loop: Repeat
    KAI_ASM_INST(0xc0820913)  // mova z19.s, p2/M, za2h.s[x12]
    KAI_ASM_INST(0xc0820932)  // mova z18.s, p2/M, za2h.s[x12, #1]
    KAI_ASM_INST(0x04b87273)  // sqdmulh z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc0820951)  // mova z17.s, p2/M, za2h.s[x12, #2]
    KAI_ASM_INST(0x04b87252)  // sqdmulh z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820970)  // mova z16.s, p2/M, za2h.s[x12, #3]
    KAI_ASM_INST(0x04b87231)  // sqdmulh z17.s, z17.s, z24.s
    add x12, x12, #0x4
    KAI_ASM_INST(0x04b87210)  // sqdmulh z16.s, z16.s, z24.s
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x44828af3)  // srshl z19.s, p2/M, z19.s, z23.s
    KAI_ASM_INST(0x44828af2)  // srshl z18.s, p2/M, z18.s, z23.s
    KAI_ASM_INST(0x44828af1)  // srshl z17.s, p2/M, z17.s, z23.s
    KAI_ASM_INST(0x44828af0)  // srshl z16.s, p2/M, z16.s, z23.s
    add z19.s, z19.s, z22.s
    add z18.s, z18.s, z22.s
    add z17.s, z17.s, z22.s
    add z16.s, z16.s, z22.s
    smin z19.s, p2/M, z19.s, z20.s
    smin z18.s, p2/M, z18.s, z20.s
    smin z17.s, p2/M, z17.s, z20.s
    smin z16.s, p2/M, z16.s, z20.s
    smax z19.s, p2/M, z19.s, z21.s
    smax z18.s, p2/M, z18.s, z21.s
    smax z17.s, p2/M, z17.s, z21.s
    smax z16.s, p2/M, z16.s, z21.s
    st1b { z19.s }, p0, [x8]
    add x8, x8, x5
    st1b { z18.s }, p0, [x8]
    add x8, x8, x5
    st1b { z17.s }, p0, [x8]
    add x8, x8, x5
    st1b { z16.s }, p0, [x8]
    add x8, x8, x5
    blt label_26
KAI_ASM_LABEL(label_27)  // Store to output array: Accumulator row 2 Loop: Skip
    cbz x1, label_29
    KAI_ASM_INST(0xc0820912)  // mova z18.s, p2/M, za2h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820931)  // mova z17.s, p2/M, za2h.s[x12, #1]
    KAI_ASM_INST(0x04b87252)  // sqdmulh z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820950)  // mova z16.s, p2/M, za2h.s[x12, #2]
    KAI_ASM_INST(0x04b87231)  // sqdmulh z17.s, z17.s, z24.s
    KAI_ASM_INST(0x04b87210)  // sqdmulh z16.s, z16.s, z24.s
    KAI_ASM_INST(0x44828af2)  // srshl z18.s, p2/M, z18.s, z23.s
    KAI_ASM_INST(0x44828af1)  // srshl z17.s, p2/M, z17.s, z23.s
    KAI_ASM_INST(0x44828af0)  // srshl z16.s, p2/M, z16.s, z23.s
    add z18.s, z18.s, z22.s
    add z17.s, z17.s, z22.s
    add z16.s, z16.s, z22.s
    smin z18.s, p2/M, z18.s, z20.s
    smin z17.s, p2/M, z17.s, z20.s
    smin z16.s, p2/M, z16.s, z20.s
    smax z18.s, p2/M, z18.s, z21.s
    smax z17.s, p2/M, z17.s, z21.s
    smax z16.s, p2/M, z16.s, z21.s
    st1b { z18.s }, p0, [x8]
    add x8, x8, x5
    beq label_29
    subs x1, x1, #0x1
    st1b { z17.s }, p0, [x8]
    add x8, x8, x5
    beq label_29
    st1b { z16.s }, p0, [x8]
    add x8, x8, x5
KAI_ASM_LABEL(label_29)  // Store to output array: Accumulator row 2 Oddments: Skip
    subs x7, x7, x3
    beq label_34
    cmp x7, x6
    mov x12, #0
    csel x1, x7, x6, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_31
KAI_ASM_LABEL(label_30)  // Store to output array: Accumulator row 3 Loop: Repeat
    KAI_ASM_INST(0xc0820993)  // mova z19.s, p2/M, za3h.s[x12]
    KAI_ASM_INST(0xc08209b2)  // mova z18.s, p2/M, za3h.s[x12, #1]
    KAI_ASM_INST(0x04b87273)  // sqdmulh z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc08209d1)  // mova z17.s, p2/M, za3h.s[x12, #2]
    KAI_ASM_INST(0x04b87252)  // sqdmulh z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08209f0)  // mova z16.s, p2/M, za3h.s[x12, #3]
    KAI_ASM_INST(0x04b87231)  // sqdmulh z17.s, z17.s, z24.s
    add x12, x12, #0x4
    KAI_ASM_INST(0x04b87210)  // sqdmulh z16.s, z16.s, z24.s
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x44828af3)  // srshl z19.s, p2/M, z19.s, z23.s
    KAI_ASM_INST(0x44828af2)  // srshl z18.s, p2/M, z18.s, z23.s
    KAI_ASM_INST(0x44828af1)  // srshl z17.s, p2/M, z17.s, z23.s
    KAI_ASM_INST(0x44828af0)  // srshl z16.s, p2/M, z16.s, z23.s
    add z19.s, z19.s, z22.s
    add z18.s, z18.s, z22.s
    add z17.s, z17.s, z22.s
    add z16.s, z16.s, z22.s
    smin z19.s, p2/M, z19.s, z20.s
    smin z18.s, p2/M, z18.s, z20.s
    smin z17.s, p2/M, z17.s, z20.s
    smin z16.s, p2/M, z16.s, z20.s
    smax z19.s, p2/M, z19.s, z21.s
    smax z18.s, p2/M, z18.s, z21.s
    smax z17.s, p2/M, z17.s, z21.s
    smax z16.s, p2/M, z16.s, z21.s
    st1b { z19.s }, p0, [x8]
    add x8, x8, x5
    st1b { z18.s }, p0, [x8]
    add x8, x8, x5
    st1b { z17.s }, p0, [x8]
    add x8, x8, x5
    st1b { z16.s }, p0, [x8]
    add x8, x8, x5
    blt label_30
KAI_ASM_LABEL(label_31)  // Store to output array: Accumulator row 3 Loop: Skip
    cbz x1, label_33
    KAI_ASM_INST(0xc0820992)  // mova z18.s, p2/M, za3h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc08209b1)  // mova z17.s, p2/M, za3h.s[x12, #1]
    KAI_ASM_INST(0x04b87252)  // sqdmulh z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08209d0)  // mova z16.s, p2/M, za3h.s[x12, #2]
    KAI_ASM_INST(0x04b87231)  // sqdmulh z17.s, z17.s, z24.s
    KAI_ASM_INST(0x04b87210)  // sqdmulh z16.s, z16.s, z24.s
    KAI_ASM_INST(0x44828af2)  // srshl z18.s, p2/M, z18.s, z23.s
    KAI_ASM_INST(0x44828af1)  // srshl z17.s, p2/M, z17.s, z23.s
    KAI_ASM_INST(0x44828af0)  // srshl z16.s, p2/M, z16.s, z23.s
    add z18.s, z18.s, z22.s
    add z17.s, z17.s, z22.s
    add z16.s, z16.s, z22.s
    smin z18.s, p2/M, z18.s, z20.s
    smin z17.s, p2/M, z17.s, z20.s
    smin z16.s, p2/M, z16.s, z20.s
    smax z18.s, p2/M, z18.s, z21.s
    smax z17.s, p2/M, z17.s, z21.s
    smax z16.s, p2/M, z16.s, z21.s
    st1b { z18.s }, p0, [x8]
    add x8, x8, x5
    beq label_33
    subs x1, x1, #0x1
    st1b { z17.s }, p0, [x8]
    add x8, x8, x5
    beq label_33
    st1b { z16.s }, p0, [x8]
KAI_ASM_LABEL(label_33)  // Store to output array: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_34)  // Store to output array: No more blocks
    tbz x24, #0, label_37
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_36)  // Store to output array: Refill accumulators: Loop
    addvl x3, x23, #4
    addvl x2, x23, #8
    KAI_ASM_INST(0xe09f0ae0)  // ld1w { za0h.s[x12] }, p2/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f0864)  // ld1w { za1h.s[x12] }, p2/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0848)  // ld1w { za2h.s[x12] }, p2/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f082c)  // ld1w { za3h.s[x12] }, p2/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0860ae1)  // ld1w { za0h.s[x12, #1] }, p2/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0860865)  // ld1w { za1h.s[x12, #1] }, p2/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0860849)  // ld1w { za2h.s[x12, #1] }, p2/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086082d)  // ld1w { za3h.s[x12, #1] }, p2/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0850ae2)  // ld1w { za0h.s[x12, #2] }, p2/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0850866)  // ld1w { za1h.s[x12, #2] }, p2/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085084a)  // ld1w { za2h.s[x12, #2] }, p2/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085082e)  // ld1w { za3h.s[x12, #2] }, p2/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0840ae3)  // ld1w { za0h.s[x12, #3] }, p2/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0840867)  // ld1w { za1h.s[x12, #3] }, p2/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084084b)  // ld1w { za2h.s[x12, #3] }, p2/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084082f)  // ld1w { za3h.s[x12, #3] }, p2/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_36
KAI_ASM_LABEL(label_37)  // End block
    incw x13
    cmp x13, x16
    blt label_4
    ldr x1, [x0, #0x70]
    incw x19, ALL, MUL #4
    mov x22, x21
    cmp x19, x17
    mov x15, x11
    add x21, x22, x1
    blt label_3
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldp x21, x22, [sp, 16]
    ldp x23, x24, [sp, 32]
    ldp d8, d9, [sp, 48]
    ldp d10, d11, [sp, 64]
    ldp d12, d13, [sp, 80]
    ldp d14, d15, [sp, 96]
    ldp x19, x20, [sp], 112
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sme_interleaved_nomerge_s8q_mopa_4VLx1VL)

    KAI_ASM_END
