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

    KAI_ASM_CODE(sme_interleaved_nomerge_s8q_mopa_1VLx4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_interleaved_nomerge_s8q_mopa_1VLx4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_interleaved_nomerge_s8q_mopa_1VLx4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_interleaved_nomerge_s8q_mopa_1VLx4VL)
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
    ptrue p5.b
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
    KAI_ASM_INST(0xe09f16e0)  // ld1w { za0h.s[x12] }, p5/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f1464)  // ld1w { za1h.s[x12] }, p5/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f1448)  // ld1w { za2h.s[x12] }, p5/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f142c)  // ld1w { za3h.s[x12] }, p5/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe08616e1)  // ld1w { za0h.s[x12, #1] }, p5/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0861465)  // ld1w { za1h.s[x12, #1] }, p5/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0861449)  // ld1w { za2h.s[x12, #1] }, p5/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086142d)  // ld1w { za3h.s[x12, #1] }, p5/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe08516e2)  // ld1w { za0h.s[x12, #2] }, p5/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0851466)  // ld1w { za1h.s[x12, #2] }, p5/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085144a)  // ld1w { za2h.s[x12, #2] }, p5/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085142e)  // ld1w { za3h.s[x12, #2] }, p5/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe08416e3)  // ld1w { za0h.s[x12, #3] }, p5/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0841467)  // ld1w { za1h.s[x12, #3] }, p5/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084144b)  // ld1w { za2h.s[x12, #3] }, p5/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084142f)  // ld1w { za3h.s[x12, #3] }, p5/Z, [x1, x4, LSL #2]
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
    mov x1, x13
    whilelt p4.s, x13, x16
    incw x1
    mov x11, x15
    whilelt p3.s, x1, x16
    incw x1
    whilelt p2.s, x1, x16
    incw x1
    whilelt p1.s, x1, x16
    tbnz x24, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    add x1, x1, x13, LSL #2
    ld1w { z19.s }, p4/Z, [x1]
    ld1w { z18.s }, p3/Z, [x1, #1, MUL VL]
    ld1w { z17.s }, p2/Z, [x1, #2, MUL VL]
    ld1w { z16.s }, p1/Z, [x1, #3, MUL VL]
    KAI_ASM_INST(0xc090b660)  // addha za0.s, p5/M, p5/M, z19.s
    KAI_ASM_INST(0xc090b641)  // addha za1.s, p5/M, p5/M, z18.s
    KAI_ASM_INST(0xc090b622)  // addha za2.s, p5/M, p5/M, z17.s
    KAI_ASM_INST(0xc090b603)  // addha za3.s, p5/M, p5/M, z16.s
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x13
    mov x2, x19
    incw x1, ALL, MUL #4
    incw x2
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
    addvl x2, x14, #8
    addvl x1, x14, #12
    ld1b { z3.b }, p5/Z, [x11]
    subs x4, x4, #0x1
    ld1b { z2.b }, p5/Z, [x11, #1, MUL VL]
    ld1b { z1.b }, p5/Z, [x11, #2, MUL VL]
    ld1b { z0.b }, p5/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1b { z31.b }, p5/Z, [x14]
    ld1b { z30.b }, p5/Z, [x14, #1, MUL VL]
    ld1b { z29.b }, p5/Z, [x14, #2, MUL VL]
    ld1b { z28.b }, p5/Z, [x14, #3, MUL VL]
    ld1b { z27.b }, p5/Z, [x14, #4, MUL VL]
    ld1b { z26.b }, p5/Z, [x14, #5, MUL VL]
    ld1b { z25.b }, p5/Z, [x14, #6, MUL VL]
    ld1b { z24.b }, p5/Z, [x14, #7, MUL VL]
    addvl x14, x14, #16
    ld1b { z23.b }, p5/Z, [x2]
    ld1b { z22.b }, p5/Z, [x2, #1, MUL VL]
    ld1b { z21.b }, p5/Z, [x2, #2, MUL VL]
    ld1b { z20.b }, p5/Z, [x2, #3, MUL VL]
    ld1b { z19.b }, p5/Z, [x1]
    ld1b { z18.b }, p5/Z, [x1, #1, MUL VL]
    ld1b { z17.b }, p5/Z, [x1, #2, MUL VL]
    ld1b { z16.b }, p5/Z, [x1, #3, MUL VL]
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa09fb460)  // smopa za0.s, p5/M, p5/M, z3.b, z31.b
    addvl x2, x14, #8
    addvl x1, x14, #12
    ld1b { z31.b }, p5/Z, [x14]
    KAI_ASM_INST(0xa09eb461)  // smopa za1.s, p5/M, p5/M, z3.b, z30.b
    subs x4, x4, #0x1
    ld1b { z30.b }, p5/Z, [x14, #1, MUL VL]
    KAI_ASM_INST(0xa09db462)  // smopa za2.s, p5/M, p5/M, z3.b, z29.b
    ld1b { z29.b }, p5/Z, [x14, #2, MUL VL]
    KAI_ASM_INST(0xa09cb463)  // smopa za3.s, p5/M, p5/M, z3.b, z28.b
    ld1b { z3.b }, p5/Z, [x11]
    KAI_ASM_INST(0xa09bb440)  // smopa za0.s, p5/M, p5/M, z2.b, z27.b
    ld1b { z28.b }, p5/Z, [x14, #3, MUL VL]
    KAI_ASM_INST(0xa09ab441)  // smopa za1.s, p5/M, p5/M, z2.b, z26.b
    ld1b { z27.b }, p5/Z, [x14, #4, MUL VL]
    KAI_ASM_INST(0xa099b442)  // smopa za2.s, p5/M, p5/M, z2.b, z25.b
    ld1b { z26.b }, p5/Z, [x14, #5, MUL VL]
    KAI_ASM_INST(0xa098b443)  // smopa za3.s, p5/M, p5/M, z2.b, z24.b
    ld1b { z2.b }, p5/Z, [x11, #1, MUL VL]
    KAI_ASM_INST(0xa097b420)  // smopa za0.s, p5/M, p5/M, z1.b, z23.b
    ld1b { z25.b }, p5/Z, [x14, #6, MUL VL]
    KAI_ASM_INST(0xa096b421)  // smopa za1.s, p5/M, p5/M, z1.b, z22.b
    ld1b { z24.b }, p5/Z, [x14, #7, MUL VL]
    addvl x14, x14, #16
    KAI_ASM_INST(0xa095b422)  // smopa za2.s, p5/M, p5/M, z1.b, z21.b
    ld1b { z23.b }, p5/Z, [x2]
    KAI_ASM_INST(0xa094b423)  // smopa za3.s, p5/M, p5/M, z1.b, z20.b
    ld1b { z1.b }, p5/Z, [x11, #2, MUL VL]
    KAI_ASM_INST(0xa093b400)  // smopa za0.s, p5/M, p5/M, z0.b, z19.b
    ld1b { z22.b }, p5/Z, [x2, #1, MUL VL]
    KAI_ASM_INST(0xa092b401)  // smopa za1.s, p5/M, p5/M, z0.b, z18.b
    ld1b { z21.b }, p5/Z, [x2, #2, MUL VL]
    KAI_ASM_INST(0xa091b402)  // smopa za2.s, p5/M, p5/M, z0.b, z17.b
    ld1b { z20.b }, p5/Z, [x2, #3, MUL VL]
    KAI_ASM_INST(0xa090b403)  // smopa za3.s, p5/M, p5/M, z0.b, z16.b
    ld1b { z0.b }, p5/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1b { z19.b }, p5/Z, [x1]
    ld1b { z18.b }, p5/Z, [x1, #1, MUL VL]
    ld1b { z17.b }, p5/Z, [x1, #2, MUL VL]
    ld1b { z16.b }, p5/Z, [x1, #3, MUL VL]
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa09fb460)  // smopa za0.s, p5/M, p5/M, z3.b, z31.b
    KAI_ASM_INST(0xa09eb461)  // smopa za1.s, p5/M, p5/M, z3.b, z30.b
    KAI_ASM_INST(0xa09db462)  // smopa za2.s, p5/M, p5/M, z3.b, z29.b
    KAI_ASM_INST(0xa09cb463)  // smopa za3.s, p5/M, p5/M, z3.b, z28.b
    KAI_ASM_INST(0xa09bb440)  // smopa za0.s, p5/M, p5/M, z2.b, z27.b
    KAI_ASM_INST(0xa09ab441)  // smopa za1.s, p5/M, p5/M, z2.b, z26.b
    KAI_ASM_INST(0xa099b442)  // smopa za2.s, p5/M, p5/M, z2.b, z25.b
    KAI_ASM_INST(0xa098b443)  // smopa za3.s, p5/M, p5/M, z2.b, z24.b
    KAI_ASM_INST(0xa097b420)  // smopa za0.s, p5/M, p5/M, z1.b, z23.b
    KAI_ASM_INST(0xa096b421)  // smopa za1.s, p5/M, p5/M, z1.b, z22.b
    KAI_ASM_INST(0xa095b422)  // smopa za2.s, p5/M, p5/M, z1.b, z21.b
    KAI_ASM_INST(0xa094b423)  // smopa za3.s, p5/M, p5/M, z1.b, z20.b
    KAI_ASM_INST(0xa093b400)  // smopa za0.s, p5/M, p5/M, z0.b, z19.b
    KAI_ASM_INST(0xa092b401)  // smopa za1.s, p5/M, p5/M, z0.b, z18.b
    KAI_ASM_INST(0xa091b402)  // smopa za2.s, p5/M, p5/M, z0.b, z17.b
    KAI_ASM_INST(0xa090b403)  // smopa za3.s, p5/M, p5/M, z0.b, z16.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x3, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1b { z20.b }, p5/Z, [x11]
    subs x3, x3, #0x1
    addvl x11, x11, #1
    ld1b { z19.b }, p5/Z, [x14]
    ld1b { z18.b }, p5/Z, [x14, #1, MUL VL]
    ld1b { z17.b }, p5/Z, [x14, #2, MUL VL]
    ld1b { z16.b }, p5/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    KAI_ASM_INST(0xa093b680)  // smopa za0.s, p5/M, p5/M, z20.b, z19.b
    KAI_ASM_INST(0xa092b681)  // smopa za1.s, p5/M, p5/M, z20.b, z18.b
    KAI_ASM_INST(0xa091b682)  // smopa za2.s, p5/M, p5/M, z20.b, z17.b
    KAI_ASM_INST(0xa090b683)  // smopa za3.s, p5/M, p5/M, z20.b, z16.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    ld1w { z16.s }, p5/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0xc091b600)  // addva za0.s, p5/M, p5/M, z16.s
    KAI_ASM_INST(0xc091b601)  // addva za1.s, p5/M, p5/M, z16.s
    KAI_ASM_INST(0xc091b602)  // addva za2.s, p5/M, p5/M, z16.s
    KAI_ASM_INST(0xc091b603)  // addva za3.s, p5/M, p5/M, z16.s
    tbz x24, #1, label_15
    tbz x24, #0, label_13
    mov x12, #0
    cntw x10
    cntw x9
    cntw x8, ALL, MUL #2
    cntw x7, ALL, MUL #3
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xe0bf16c0)  // st1w { za0h.s[x12] }, p5/Z, [x22, XZR, LSL #2]
    KAI_ASM_INST(0xe09f16e0)  // ld1w { za0h.s[x12] }, p5/Z, [x23, XZR, LSL #2]
    addvl x6, x22, #4
    addvl x5, x23, #4
    KAI_ASM_INST(0xe0a916c1)  // st1w { za0h.s[x12, #1] }, p5/Z, [x22, x9, LSL #2]
    KAI_ASM_INST(0xe08916e1)  // ld1w { za0h.s[x12, #1] }, p5/Z, [x23, x9, LSL #2]
    addvl x4, x22, #8
    addvl x3, x23, #8
    KAI_ASM_INST(0xe0a816c2)  // st1w { za0h.s[x12, #2] }, p5/Z, [x22, x8, LSL #2]
    KAI_ASM_INST(0xe08816e2)  // ld1w { za0h.s[x12, #2] }, p5/Z, [x23, x8, LSL #2]
    addvl x2, x22, #12
    addvl x1, x23, #12
    KAI_ASM_INST(0xe0a716c3)  // st1w { za0h.s[x12, #3] }, p5/Z, [x22, x7, LSL #2]
    KAI_ASM_INST(0xe08716e3)  // ld1w { za0h.s[x12, #3] }, p5/Z, [x23, x7, LSL #2]
    addvl x22, x22, #16
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0bf14c4)  // st1w { za1h.s[x12] }, p5/Z, [x6, XZR, LSL #2]
    KAI_ASM_INST(0xe09f14a4)  // ld1w { za1h.s[x12] }, p5/Z, [x5, XZR, LSL #2]
    KAI_ASM_INST(0xe0a914c5)  // st1w { za1h.s[x12, #1] }, p5/Z, [x6, x9, LSL #2]
    KAI_ASM_INST(0xe08914a5)  // ld1w { za1h.s[x12, #1] }, p5/Z, [x5, x9, LSL #2]
    KAI_ASM_INST(0xe0a814c6)  // st1w { za1h.s[x12, #2] }, p5/Z, [x6, x8, LSL #2]
    KAI_ASM_INST(0xe08814a6)  // ld1w { za1h.s[x12, #2] }, p5/Z, [x5, x8, LSL #2]
    KAI_ASM_INST(0xe0a714c7)  // st1w { za1h.s[x12, #3] }, p5/Z, [x6, x7, LSL #2]
    KAI_ASM_INST(0xe08714a7)  // ld1w { za1h.s[x12, #3] }, p5/Z, [x5, x7, LSL #2]
    KAI_ASM_INST(0xe0bf1488)  // st1w { za2h.s[x12] }, p5/Z, [x4, XZR, LSL #2]
    KAI_ASM_INST(0xe09f1468)  // ld1w { za2h.s[x12] }, p5/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a91489)  // st1w { za2h.s[x12, #1] }, p5/Z, [x4, x9, LSL #2]
    KAI_ASM_INST(0xe0891469)  // ld1w { za2h.s[x12, #1] }, p5/Z, [x3, x9, LSL #2]
    KAI_ASM_INST(0xe0a8148a)  // st1w { za2h.s[x12, #2] }, p5/Z, [x4, x8, LSL #2]
    KAI_ASM_INST(0xe088146a)  // ld1w { za2h.s[x12, #2] }, p5/Z, [x3, x8, LSL #2]
    KAI_ASM_INST(0xe0a7148b)  // st1w { za2h.s[x12, #3] }, p5/Z, [x4, x7, LSL #2]
    KAI_ASM_INST(0xe087146b)  // ld1w { za2h.s[x12, #3] }, p5/Z, [x3, x7, LSL #2]
    KAI_ASM_INST(0xe0bf144c)  // st1w { za3h.s[x12] }, p5/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f142c)  // ld1w { za3h.s[x12] }, p5/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a9144d)  // st1w { za3h.s[x12, #1] }, p5/Z, [x2, x9, LSL #2]
    KAI_ASM_INST(0xe089142d)  // ld1w { za3h.s[x12, #1] }, p5/Z, [x1, x9, LSL #2]
    KAI_ASM_INST(0xe0a8144e)  // st1w { za3h.s[x12, #2] }, p5/Z, [x2, x8, LSL #2]
    KAI_ASM_INST(0xe088142e)  // ld1w { za3h.s[x12, #2] }, p5/Z, [x1, x8, LSL #2]
    KAI_ASM_INST(0xe0a7144f)  // st1w { za3h.s[x12, #3] }, p5/Z, [x2, x7, LSL #2]
    KAI_ASM_INST(0xe087142f)  // ld1w { za3h.s[x12, #3] }, p5/Z, [x1, x7, LSL #2]
    add x12, x12, #0x4
    cmp x12, x10
    blt label_12
    b label_25
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xe0bf16c0)  // st1w { za0h.s[x12] }, p5/Z, [x22, XZR, LSL #2]
    addvl x3, x22, #4
    addvl x2, x22, #8
    KAI_ASM_INST(0xe0a616c1)  // st1w { za0h.s[x12, #1] }, p5/Z, [x22, x6, LSL #2]
    addvl x1, x22, #12
    KAI_ASM_INST(0xe0a516c2)  // st1w { za0h.s[x12, #2] }, p5/Z, [x22, x5, LSL #2]
    KAI_ASM_INST(0xe0a416c3)  // st1w { za0h.s[x12, #3] }, p5/Z, [x22, x4, LSL #2]
    addvl x22, x22, #16
    KAI_ASM_INST(0xe0bf1464)  // st1w { za1h.s[x12] }, p5/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a61465)  // st1w { za1h.s[x12, #1] }, p5/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0a51466)  // st1w { za1h.s[x12, #2] }, p5/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe0a41467)  // st1w { za1h.s[x12, #3] }, p5/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe0bf1448)  // st1w { za2h.s[x12] }, p5/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe0a61449)  // st1w { za2h.s[x12, #1] }, p5/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe0a5144a)  // st1w { za2h.s[x12, #2] }, p5/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe0a4144b)  // st1w { za2h.s[x12, #3] }, p5/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe0bf142c)  // st1w { za3h.s[x12] }, p5/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a6142d)  // st1w { za3h.s[x12, #1] }, p5/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0a5142e)  // st1w { za3h.s[x12, #2] }, p5/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0a4142f)  // st1w { za3h.s[x12, #3] }, p5/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_14
    b label_25
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x6, [x0, #0x50]
    sub x4, x17, x19
    cntw x3
    ldr x5, [x0, #0x58]
    whilelt p0.b, x13, x16
    add x6, x6, x13  // C += n
    madd x6, x19, x5, x6  // C += m * ldc
    tbz x24, #2, label_16
    ldr x2, [x0, #0x78]
    ldr x1, [x0, #0x88]
    add x2, x2, x13, LSL #2
    add x1, x1, x13, LSL #2
    ld1w { z2.s }, p4/Z, [x2]
    ld1w { z1.s }, p3/Z, [x2, #1, MUL VL]
    ld1w { z0.s }, p2/Z, [x2, #2, MUL VL]
    ld1w { z31.s }, p1/Z, [x2, #3, MUL VL]
    ld1w { z30.s }, p4/Z, [x1]
    ld1w { z29.s }, p3/Z, [x1, #1, MUL VL]
    ld1w { z28.s }, p2/Z, [x1, #2, MUL VL]
    ld1w { z27.s }, p1/Z, [x1, #3, MUL VL]
    b label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Load quantization parameters: Per tensor
    add x2, x0, #0xa0
    add x1, x0, #0xa4
    KAI_ASM_INST(0x8540d442)  // ld1rw { z2.s }, p5/Z, [x2]
    KAI_ASM_INST(0x8540d43e)  // ld1rw { z30.s }, p5/Z, [x1]
    mov z1.d, z2.d
    mov z0.d, z2.d
    mov z31.d, z2.d
    mov z29.d, z30.d
    mov z28.d, z30.d
    mov z27.d, z30.d
KAI_ASM_LABEL(label_17)  // Store to output array: Load quantization parameters: Done
    cmp x4, x3
    add x1, x0, #0x9c
    csel x4, x4, x3, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540d43a)  // ld1rw { z26.s }, p5/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x1
    KAI_ASM_INST(0x8540d479)  // ld1rw { z25.s }, p5/Z, [x3]
    KAI_ASM_INST(0x8540d438)  // ld1rw { z24.s }, p5/Z, [x1]
    mov x12, #0
    and x1, x4, #0x1
    cbz x2, label_19
KAI_ASM_LABEL(label_18)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0821417)  // mova z23.s, p5/M, za0h.s[x12]
    KAI_ASM_INST(0xc0821493)  // mova z19.s, p5/M, za1h.s[x12]
    KAI_ASM_INST(0x04a272f7)  // sqdmulh z23.s, z23.s, z2.s
    KAI_ASM_INST(0xc0821516)  // mova z22.s, p5/M, za2h.s[x12]
    KAI_ASM_INST(0x04a17273)  // sqdmulh z19.s, z19.s, z1.s
    KAI_ASM_INST(0xc0821590)  // mova z16.s, p5/M, za3h.s[x12]
    KAI_ASM_INST(0x04a072d6)  // sqdmulh z22.s, z22.s, z0.s
    KAI_ASM_INST(0xc0821435)  // mova z21.s, p5/M, za0h.s[x12, #1]
    KAI_ASM_INST(0x04bf7210)  // sqdmulh z16.s, z16.s, z31.s
    KAI_ASM_INST(0xc08214b2)  // mova z18.s, p5/M, za1h.s[x12, #1]
    KAI_ASM_INST(0x04a272b5)  // sqdmulh z21.s, z21.s, z2.s
    KAI_ASM_INST(0x448297d7)  // srshl z23.s, p5/M, z23.s, z30.s
    KAI_ASM_INST(0xc0821534)  // mova z20.s, p5/M, za2h.s[x12, #1]
    KAI_ASM_INST(0x04a17252)  // sqdmulh z18.s, z18.s, z1.s
    KAI_ASM_INST(0x448297b3)  // srshl z19.s, p5/M, z19.s, z29.s
    KAI_ASM_INST(0xc08215b1)  // mova z17.s, p5/M, za3h.s[x12, #1]
    KAI_ASM_INST(0x04a07294)  // sqdmulh z20.s, z20.s, z0.s
    KAI_ASM_INST(0x44829796)  // srshl z22.s, p5/M, z22.s, z28.s
    add x12, x12, #0x2
    KAI_ASM_INST(0x04bf7231)  // sqdmulh z17.s, z17.s, z31.s
    KAI_ASM_INST(0x44829770)  // srshl z16.s, p5/M, z16.s, z27.s
    cmp x12, x2, LSL #1
    KAI_ASM_INST(0x448297d5)  // srshl z21.s, p5/M, z21.s, z30.s
    add z23.s, z23.s, z26.s
    KAI_ASM_INST(0x448297b2)  // srshl z18.s, p5/M, z18.s, z29.s
    add z19.s, z19.s, z26.s
    KAI_ASM_INST(0x44829794)  // srshl z20.s, p5/M, z20.s, z28.s
    add z22.s, z22.s, z26.s
    KAI_ASM_INST(0x44829771)  // srshl z17.s, p5/M, z17.s, z27.s
    add z16.s, z16.s, z26.s
    add z21.s, z21.s, z26.s
    smin z23.s, p5/M, z23.s, z24.s
    add z18.s, z18.s, z26.s
    smin z19.s, p5/M, z19.s, z24.s
    add z20.s, z20.s, z26.s
    smin z22.s, p5/M, z22.s, z24.s
    add z17.s, z17.s, z26.s
    smin z16.s, p5/M, z16.s, z24.s
    smin z21.s, p5/M, z21.s, z24.s
    smax z23.s, p5/M, z23.s, z25.s
    smin z18.s, p5/M, z18.s, z24.s
    smax z19.s, p5/M, z19.s, z25.s
    smin z20.s, p5/M, z20.s, z24.s
    smax z22.s, p5/M, z22.s, z25.s
    smin z17.s, p5/M, z17.s, z24.s
    smax z16.s, p5/M, z16.s, z25.s
    smax z21.s, p5/M, z21.s, z25.s
    smax z18.s, p5/M, z18.s, z25.s
    uzp1 z19.b, z23.b, z19.b
    smax z20.s, p5/M, z20.s, z25.s
    smax z17.s, p5/M, z17.s, z25.s
    uzp1 z16.b, z22.b, z16.b
    uzp1 z18.b, z21.b, z18.b
    uzp1 z17.b, z20.b, z17.b
    uzp1 z16.b, z19.b, z16.b
    st1b { z16.b }, p0, [x6]
    add x6, x6, x5
    uzp1 z16.b, z18.b, z17.b
    st1b { z16.b }, p0, [x6]
    add x6, x6, x5
    blt label_18
KAI_ASM_LABEL(label_19)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_21
    KAI_ASM_INST(0xc0821413)  // mova z19.s, p5/M, za0h.s[x12]
    KAI_ASM_INST(0xc0821491)  // mova z17.s, p5/M, za1h.s[x12]
    KAI_ASM_INST(0x04a27273)  // sqdmulh z19.s, z19.s, z2.s
    KAI_ASM_INST(0xc0821512)  // mova z18.s, p5/M, za2h.s[x12]
    KAI_ASM_INST(0x04a17231)  // sqdmulh z17.s, z17.s, z1.s
    KAI_ASM_INST(0xc0821590)  // mova z16.s, p5/M, za3h.s[x12]
    KAI_ASM_INST(0x04a07252)  // sqdmulh z18.s, z18.s, z0.s
    KAI_ASM_INST(0x04bf7210)  // sqdmulh z16.s, z16.s, z31.s
    KAI_ASM_INST(0x448297d3)  // srshl z19.s, p5/M, z19.s, z30.s
    KAI_ASM_INST(0x448297b1)  // srshl z17.s, p5/M, z17.s, z29.s
    KAI_ASM_INST(0x44829792)  // srshl z18.s, p5/M, z18.s, z28.s
    KAI_ASM_INST(0x44829770)  // srshl z16.s, p5/M, z16.s, z27.s
    add z19.s, z19.s, z26.s
    add z17.s, z17.s, z26.s
    add z18.s, z18.s, z26.s
    add z16.s, z16.s, z26.s
    smin z19.s, p5/M, z19.s, z24.s
    smin z17.s, p5/M, z17.s, z24.s
    smin z18.s, p5/M, z18.s, z24.s
    smin z16.s, p5/M, z16.s, z24.s
    smax z19.s, p5/M, z19.s, z25.s
    smax z17.s, p5/M, z17.s, z25.s
    smax z18.s, p5/M, z18.s, z25.s
    smax z16.s, p5/M, z16.s, z25.s
    uzp1 z17.b, z19.b, z17.b
    uzp1 z16.b, z18.b, z16.b
    uzp1 z16.b, z17.b, z16.b
    st1b { z16.b }, p0, [x6]
KAI_ASM_LABEL(label_21)  // Store to output array: Accumulator row 0 Oddments: Skip
    tbz x24, #0, label_25
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_24)  // Store to output array: Refill accumulators: Loop
    addvl x3, x23, #4
    addvl x2, x23, #8
    KAI_ASM_INST(0xe09f16e0)  // ld1w { za0h.s[x12] }, p5/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f1464)  // ld1w { za1h.s[x12] }, p5/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f1448)  // ld1w { za2h.s[x12] }, p5/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f142c)  // ld1w { za3h.s[x12] }, p5/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe08616e1)  // ld1w { za0h.s[x12, #1] }, p5/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0861465)  // ld1w { za1h.s[x12, #1] }, p5/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0861449)  // ld1w { za2h.s[x12, #1] }, p5/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086142d)  // ld1w { za3h.s[x12, #1] }, p5/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe08516e2)  // ld1w { za0h.s[x12, #2] }, p5/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0851466)  // ld1w { za1h.s[x12, #2] }, p5/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085144a)  // ld1w { za2h.s[x12, #2] }, p5/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085142e)  // ld1w { za3h.s[x12, #2] }, p5/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe08416e3)  // ld1w { za0h.s[x12, #3] }, p5/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0841467)  // ld1w { za1h.s[x12, #3] }, p5/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084144b)  // ld1w { za2h.s[x12, #3] }, p5/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084142f)  // ld1w { za3h.s[x12, #3] }, p5/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_24
KAI_ASM_LABEL(label_25)  // End block
    incw x13, ALL, MUL #4
    cmp x13, x16
    blt label_4
    ldr x1, [x0, #0x70]
    incw x19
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
    KAI_ASM_FUNCTION_END(kai_ops_sme_interleaved_nomerge_s8q_mopa_1VLx4VL)

    KAI_ASM_END
