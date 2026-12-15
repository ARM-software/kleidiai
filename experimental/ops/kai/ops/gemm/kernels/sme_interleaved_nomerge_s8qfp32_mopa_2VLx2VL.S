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

    KAI_ASM_CODE(sme_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)
    stp x19, x20, [sp, -112]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    stp d8, d9, [sp, 48]
    stp d10, d11, [sp, 64]
    stp d12, d13, [sp, 80]
    stp d14, d15, [sp, 96]
    mov x6, #0xff800000
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    ldr x2, [x0, #0x60]
    mov x8, #0x7f800000
    mov x24, #0
    ldr x1, [x0, #0x50]
    mov x7, #0x3f800000
    ptrue p2.b
    ldr w5, [x0, #0xa8]
    cmp x2, XZR
    ldr w4, [x0, #0xac]
    cset x3, NE
    cmp x1, XZR
    ldr w2, [x0, #0x90]
    cset x1, EQ
    cmp x5, x6
    ldr x6, [x0, #0x48]
    cset x5, NE
    cmp x4, x8
    ldr w4, [x0, #0x94]
    orr x24, x24, x3
    cset x3, NE
    ldr x23, [x0, #0x68]
    cmp x2, x7
    orr x24, x24, x1, LSL #1
    ldr x2, [x0, #0x70]
    cset x1, NE
    cmp x6, #0
    orr x24, x24, x5, LSL #2
    csel x4, x4, XZR, EQ
    orr x24, x24, x3, LSL #2
    tst w4, #0x7fffffff
    orr x24, x24, x1, LSL #2
    cset x1, NE
    orr x24, x24, x1, LSL #3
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
    mov x1, x13
    mov x11, x15
    incw x1
    whilelt p1.s, x13, x16
    whilelt p0.s, x1, x16
    tbnz x24, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    add x1, x1, x13, LSL #2
    ld1w { z17.s }, p1/Z, [x1]
    ld1w { z16.s }, p0/Z, [x1, #1, MUL VL]
    KAI_ASM_INST(0xc0904a20)  // addha za0.s, p2/M, p2/M, z17.s
    KAI_ASM_INST(0xc0904a02)  // addha za2.s, p2/M, p2/M, z16.s
    KAI_ASM_INST(0xc0904a21)  // addha za1.s, p2/M, p2/M, z17.s
    KAI_ASM_INST(0xc0904a03)  // addha za3.s, p2/M, p2/M, z16.s
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x13
    mov x2, x19
    incw x1, ALL, MUL #2
    incw x2, ALL, MUL #2
    cmp x1, x16
    mov x1, x24
    csel x2, x19, x2, LT
    bfm x24, XZR, #0, #0  // bfc x24, #0, #0x1
    csel x23, x23, x21, LT
    cmp x2, x17
    csel x24, x1, x24, LT
KAI_ASM_LABEL(label_6)  // Prepare accumulators: End
    lsr x2, x20, #0x2
    and x1, x20, #0x3
    cbz x2, label_9
    subs x2, x2, #0x1
    ld1b { z31.b }, p2/Z, [x11]
    ld1b { z30.b }, p2/Z, [x11, #1, MUL VL]
    ld1b { z29.b }, p2/Z, [x11, #2, MUL VL]
    ld1b { z28.b }, p2/Z, [x11, #3, MUL VL]
    ld1b { z27.b }, p2/Z, [x11, #4, MUL VL]
    ld1b { z26.b }, p2/Z, [x11, #5, MUL VL]
    ld1b { z25.b }, p2/Z, [x11, #6, MUL VL]
    ld1b { z24.b }, p2/Z, [x11, #7, MUL VL]
    addvl x11, x11, #8
    ld1b { z23.b }, p2/Z, [x14]
    ld1b { z22.b }, p2/Z, [x14, #1, MUL VL]
    ld1b { z21.b }, p2/Z, [x14, #2, MUL VL]
    ld1b { z20.b }, p2/Z, [x14, #3, MUL VL]
    ld1b { z19.b }, p2/Z, [x14, #4, MUL VL]
    ld1b { z18.b }, p2/Z, [x14, #5, MUL VL]
    ld1b { z17.b }, p2/Z, [x14, #6, MUL VL]
    ld1b { z16.b }, p2/Z, [x14, #7, MUL VL]
    addvl x14, x14, #8
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0974be0)  // smopa za0.s, p2/M, p2/M, z31.b, z23.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa0964be2)  // smopa za2.s, p2/M, p2/M, z31.b, z22.b
    ld1b { z31.b }, p2/Z, [x11]
    KAI_ASM_INST(0xa0974bc1)  // smopa za1.s, p2/M, p2/M, z30.b, z23.b
    ld1b { z23.b }, p2/Z, [x14]
    KAI_ASM_INST(0xa0964bc3)  // smopa za3.s, p2/M, p2/M, z30.b, z22.b
    ld1b { z30.b }, p2/Z, [x11, #1, MUL VL]
    KAI_ASM_INST(0xa0954ba0)  // smopa za0.s, p2/M, p2/M, z29.b, z21.b
    ld1b { z22.b }, p2/Z, [x14, #1, MUL VL]
    KAI_ASM_INST(0xa0944ba2)  // smopa za2.s, p2/M, p2/M, z29.b, z20.b
    ld1b { z29.b }, p2/Z, [x11, #2, MUL VL]
    KAI_ASM_INST(0xa0954b81)  // smopa za1.s, p2/M, p2/M, z28.b, z21.b
    ld1b { z21.b }, p2/Z, [x14, #2, MUL VL]
    KAI_ASM_INST(0xa0944b83)  // smopa za3.s, p2/M, p2/M, z28.b, z20.b
    ld1b { z28.b }, p2/Z, [x11, #3, MUL VL]
    KAI_ASM_INST(0xa0934b60)  // smopa za0.s, p2/M, p2/M, z27.b, z19.b
    ld1b { z20.b }, p2/Z, [x14, #3, MUL VL]
    KAI_ASM_INST(0xa0924b62)  // smopa za2.s, p2/M, p2/M, z27.b, z18.b
    ld1b { z27.b }, p2/Z, [x11, #4, MUL VL]
    KAI_ASM_INST(0xa0934b41)  // smopa za1.s, p2/M, p2/M, z26.b, z19.b
    ld1b { z19.b }, p2/Z, [x14, #4, MUL VL]
    KAI_ASM_INST(0xa0924b43)  // smopa za3.s, p2/M, p2/M, z26.b, z18.b
    ld1b { z26.b }, p2/Z, [x11, #5, MUL VL]
    KAI_ASM_INST(0xa0914b20)  // smopa za0.s, p2/M, p2/M, z25.b, z17.b
    ld1b { z18.b }, p2/Z, [x14, #5, MUL VL]
    KAI_ASM_INST(0xa0904b22)  // smopa za2.s, p2/M, p2/M, z25.b, z16.b
    ld1b { z25.b }, p2/Z, [x11, #6, MUL VL]
    KAI_ASM_INST(0xa0914b01)  // smopa za1.s, p2/M, p2/M, z24.b, z17.b
    ld1b { z17.b }, p2/Z, [x14, #6, MUL VL]
    KAI_ASM_INST(0xa0904b03)  // smopa za3.s, p2/M, p2/M, z24.b, z16.b
    ld1b { z24.b }, p2/Z, [x11, #7, MUL VL]
    addvl x11, x11, #8
    ld1b { z16.b }, p2/Z, [x14, #7, MUL VL]
    addvl x14, x14, #8
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0974be0)  // smopa za0.s, p2/M, p2/M, z31.b, z23.b
    KAI_ASM_INST(0xa0964be2)  // smopa za2.s, p2/M, p2/M, z31.b, z22.b
    KAI_ASM_INST(0xa0974bc1)  // smopa za1.s, p2/M, p2/M, z30.b, z23.b
    KAI_ASM_INST(0xa0964bc3)  // smopa za3.s, p2/M, p2/M, z30.b, z22.b
    KAI_ASM_INST(0xa0954ba0)  // smopa za0.s, p2/M, p2/M, z29.b, z21.b
    KAI_ASM_INST(0xa0944ba2)  // smopa za2.s, p2/M, p2/M, z29.b, z20.b
    KAI_ASM_INST(0xa0954b81)  // smopa za1.s, p2/M, p2/M, z28.b, z21.b
    KAI_ASM_INST(0xa0944b83)  // smopa za3.s, p2/M, p2/M, z28.b, z20.b
    KAI_ASM_INST(0xa0934b60)  // smopa za0.s, p2/M, p2/M, z27.b, z19.b
    KAI_ASM_INST(0xa0924b62)  // smopa za2.s, p2/M, p2/M, z27.b, z18.b
    KAI_ASM_INST(0xa0934b41)  // smopa za1.s, p2/M, p2/M, z26.b, z19.b
    KAI_ASM_INST(0xa0924b43)  // smopa za3.s, p2/M, p2/M, z26.b, z18.b
    KAI_ASM_INST(0xa0914b20)  // smopa za0.s, p2/M, p2/M, z25.b, z17.b
    KAI_ASM_INST(0xa0904b22)  // smopa za2.s, p2/M, p2/M, z25.b, z16.b
    KAI_ASM_INST(0xa0914b01)  // smopa za1.s, p2/M, p2/M, z24.b, z17.b
    KAI_ASM_INST(0xa0904b03)  // smopa za3.s, p2/M, p2/M, z24.b, z16.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1b { z19.b }, p2/Z, [x11]
    subs x1, x1, #0x1
    ld1b { z18.b }, p2/Z, [x11, #1, MUL VL]
    addvl x11, x11, #2
    ld1b { z17.b }, p2/Z, [x14]
    ld1b { z16.b }, p2/Z, [x14, #1, MUL VL]
    addvl x14, x14, #2
    KAI_ASM_INST(0xa0914a60)  // smopa za0.s, p2/M, p2/M, z19.b, z17.b
    KAI_ASM_INST(0xa0904a62)  // smopa za2.s, p2/M, p2/M, z19.b, z16.b
    KAI_ASM_INST(0xa0914a41)  // smopa za1.s, p2/M, p2/M, z18.b, z17.b
    KAI_ASM_INST(0xa0904a43)  // smopa za3.s, p2/M, p2/M, z18.b, z16.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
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
    b label_39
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
    b label_39
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x17, x19
    ldr x6, [x0, #0x58]
    add x8, x8, x13, LSL #2  // C += n
    madd x8, x19, x6, x8  // C += m * ldc
    tbnz x24, #3, label_26
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x4
    mov z25.s, #0
    KAI_ASM_INST(0x8540c83f)  // ld1rw { z31.s }, p2/Z, [x1]
    mov z24.s, #0
    cbz x2, label_16
    add x2, x2, x13, LSL #2
    add x1, x0, #0x94
    ld1w { z25.s }, p1/Z, [x2]
    ld1w { z24.s }, p0/Z, [x2, #1, MUL VL]
    KAI_ASM_INST(0x8540c830)  // ld1rw { z16.s }, p2/Z, [x1]
    fmul z25.s, z25.s, z16.s
    fmul z24.s, z24.s, z16.s
KAI_ASM_LABEL(label_16)  // Store to output array: No beta: no late bias
    cmp x7, x4
    add x2, x0, #0xa8
    csel x3, x7, x4, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c85e)  // ld1rw { z30.s }, p2/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540c83d)  // ld1rw { z29.s }, p2/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_18
KAI_ASM_LABEL(label_17)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0820817)  // mova z23.s, p2/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820916)  // mova z22.s, p2/M, za2h.s[x12]
    scvtf z23.s, p2/m, z23.s
    KAI_ASM_INST(0xc0820835)  // mova z21.s, p2/M, za0h.s[x12, #1]
    scvtf z22.s, p2/m, z22.s
    KAI_ASM_INST(0xc0820934)  // mova z20.s, p2/M, za2h.s[x12, #1]
    scvtf z21.s, p2/m, z21.s
    KAI_ASM_INST(0xc0820853)  // mova z19.s, p2/M, za0h.s[x12, #2]
    scvtf z20.s, p2/m, z20.s
    KAI_ASM_INST(0xc0820952)  // mova z18.s, p2/M, za2h.s[x12, #2]
    scvtf z19.s, p2/m, z19.s
    fmad z23.s, p2/M, z31.s, z25.s
    KAI_ASM_INST(0xc0820871)  // mova z17.s, p2/M, za0h.s[x12, #3]
    scvtf z18.s, p2/m, z18.s
    fmad z22.s, p2/M, z31.s, z24.s
    KAI_ASM_INST(0xc0820970)  // mova z16.s, p2/M, za2h.s[x12, #3]
    scvtf z17.s, p2/m, z17.s
    fmad z21.s, p2/M, z31.s, z25.s
    add x12, x12, #0x4
    scvtf z16.s, p2/m, z16.s
    fmad z20.s, p2/M, z31.s, z24.s
    cmp x12, x2, LSL #2
    fmad z19.s, p2/M, z31.s, z25.s
    fmin z23.s, p2/M, z23.s, z29.s
    fmad z18.s, p2/M, z31.s, z24.s
    fmin z22.s, p2/M, z22.s, z29.s
    fmad z17.s, p2/M, z31.s, z25.s
    fmin z21.s, p2/M, z21.s, z29.s
    fmad z16.s, p2/M, z31.s, z24.s
    fmin z20.s, p2/M, z20.s, z29.s
    fmin z19.s, p2/M, z19.s, z29.s
    fmax z23.s, p2/M, z23.s, z30.s
    fmin z18.s, p2/M, z18.s, z29.s
    fmax z22.s, p2/M, z22.s, z30.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmax z21.s, p2/M, z21.s, z30.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z20.s, p2/M, z20.s, z30.s
    st1w { z23.s }, p1, [x8]
    fmax z19.s, p2/M, z19.s, z30.s
    st1w { z22.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    fmax z18.s, p2/M, z18.s, z30.s
    st1w { z21.s }, p1, [x8]
    fmax z17.s, p2/M, z17.s, z30.s
    st1w { z20.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z19.s }, p1, [x8]
    st1w { z18.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    blt label_17
KAI_ASM_LABEL(label_18)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_20
    KAI_ASM_INST(0xc0820815)  // mova z21.s, p2/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820834)  // mova z20.s, p2/M, za0h.s[x12, #1]
    scvtf z21.s, p2/m, z21.s
    KAI_ASM_INST(0xc0820853)  // mova z19.s, p2/M, za0h.s[x12, #2]
    scvtf z20.s, p2/m, z20.s
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820912)  // mova z18.s, p2/M, za2h.s[x12]
    scvtf z19.s, p2/m, z19.s
    KAI_ASM_INST(0xc0820931)  // mova z17.s, p2/M, za2h.s[x12, #1]
    scvtf z18.s, p2/m, z18.s
    KAI_ASM_INST(0xc0820950)  // mova z16.s, p2/M, za2h.s[x12, #2]
    scvtf z17.s, p2/m, z17.s
    fmad z21.s, p2/M, z31.s, z25.s
    scvtf z16.s, p2/m, z16.s
    fmad z20.s, p2/M, z31.s, z25.s
    fmad z19.s, p2/M, z31.s, z25.s
    fmad z18.s, p2/M, z31.s, z24.s
    fmad z17.s, p2/M, z31.s, z24.s
    fmin z21.s, p2/M, z21.s, z29.s
    fmad z16.s, p2/M, z31.s, z24.s
    fmin z20.s, p2/M, z20.s, z29.s
    fmin z19.s, p2/M, z19.s, z29.s
    fmin z18.s, p2/M, z18.s, z29.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmax z21.s, p2/M, z21.s, z30.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z20.s, p2/M, z20.s, z30.s
    fmax z19.s, p2/M, z19.s, z30.s
    fmax z18.s, p2/M, z18.s, z30.s
    fmax z17.s, p2/M, z17.s, z30.s
    st1w { z21.s }, p1, [x8]
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z18.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    beq label_20
    subs x1, x1, #0x1
    st1w { z20.s }, p1, [x8]
    st1w { z17.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    beq label_20
    st1w { z19.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
KAI_ASM_LABEL(label_20)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_25
    cmp x7, x4
    mov x12, #0
    csel x1, x7, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_22
KAI_ASM_LABEL(label_21)  // Store to output array: No beta: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0820897)  // mova z23.s, p2/M, za1h.s[x12]
    KAI_ASM_INST(0xc0820996)  // mova z22.s, p2/M, za3h.s[x12]
    scvtf z23.s, p2/m, z23.s
    KAI_ASM_INST(0xc08208b5)  // mova z21.s, p2/M, za1h.s[x12, #1]
    scvtf z22.s, p2/m, z22.s
    KAI_ASM_INST(0xc08209b4)  // mova z20.s, p2/M, za3h.s[x12, #1]
    scvtf z21.s, p2/m, z21.s
    KAI_ASM_INST(0xc08208d3)  // mova z19.s, p2/M, za1h.s[x12, #2]
    scvtf z20.s, p2/m, z20.s
    KAI_ASM_INST(0xc08209d2)  // mova z18.s, p2/M, za3h.s[x12, #2]
    scvtf z19.s, p2/m, z19.s
    fmad z23.s, p2/M, z31.s, z25.s
    KAI_ASM_INST(0xc08208f1)  // mova z17.s, p2/M, za1h.s[x12, #3]
    scvtf z18.s, p2/m, z18.s
    fmad z22.s, p2/M, z31.s, z24.s
    KAI_ASM_INST(0xc08209f0)  // mova z16.s, p2/M, za3h.s[x12, #3]
    scvtf z17.s, p2/m, z17.s
    fmad z21.s, p2/M, z31.s, z25.s
    add x12, x12, #0x4
    scvtf z16.s, p2/m, z16.s
    fmad z20.s, p2/M, z31.s, z24.s
    cmp x12, x2, LSL #2
    fmad z19.s, p2/M, z31.s, z25.s
    fmin z23.s, p2/M, z23.s, z29.s
    fmad z18.s, p2/M, z31.s, z24.s
    fmin z22.s, p2/M, z22.s, z29.s
    fmad z17.s, p2/M, z31.s, z25.s
    fmin z21.s, p2/M, z21.s, z29.s
    fmad z16.s, p2/M, z31.s, z24.s
    fmin z20.s, p2/M, z20.s, z29.s
    fmin z19.s, p2/M, z19.s, z29.s
    fmax z23.s, p2/M, z23.s, z30.s
    fmin z18.s, p2/M, z18.s, z29.s
    fmax z22.s, p2/M, z22.s, z30.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmax z21.s, p2/M, z21.s, z30.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z20.s, p2/M, z20.s, z30.s
    st1w { z23.s }, p1, [x8]
    fmax z19.s, p2/M, z19.s, z30.s
    st1w { z22.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    fmax z18.s, p2/M, z18.s, z30.s
    st1w { z21.s }, p1, [x8]
    fmax z17.s, p2/M, z17.s, z30.s
    st1w { z20.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z19.s }, p1, [x8]
    st1w { z18.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    blt label_21
KAI_ASM_LABEL(label_22)  // Store to output array: No beta: Accumulator row 1 Loop: Skip
    cbz x1, label_24
    KAI_ASM_INST(0xc0820895)  // mova z21.s, p2/M, za1h.s[x12]
    KAI_ASM_INST(0xc08208b4)  // mova z20.s, p2/M, za1h.s[x12, #1]
    scvtf z21.s, p2/m, z21.s
    KAI_ASM_INST(0xc08208d3)  // mova z19.s, p2/M, za1h.s[x12, #2]
    scvtf z20.s, p2/m, z20.s
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820992)  // mova z18.s, p2/M, za3h.s[x12]
    scvtf z19.s, p2/m, z19.s
    KAI_ASM_INST(0xc08209b1)  // mova z17.s, p2/M, za3h.s[x12, #1]
    scvtf z18.s, p2/m, z18.s
    KAI_ASM_INST(0xc08209d0)  // mova z16.s, p2/M, za3h.s[x12, #2]
    scvtf z17.s, p2/m, z17.s
    fmad z21.s, p2/M, z31.s, z25.s
    scvtf z16.s, p2/m, z16.s
    fmad z20.s, p2/M, z31.s, z25.s
    fmad z19.s, p2/M, z31.s, z25.s
    fmad z18.s, p2/M, z31.s, z24.s
    fmad z17.s, p2/M, z31.s, z24.s
    fmin z21.s, p2/M, z21.s, z29.s
    fmad z16.s, p2/M, z31.s, z24.s
    fmin z20.s, p2/M, z20.s, z29.s
    fmin z19.s, p2/M, z19.s, z29.s
    fmin z18.s, p2/M, z18.s, z29.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmax z21.s, p2/M, z21.s, z30.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z20.s, p2/M, z20.s, z30.s
    fmax z19.s, p2/M, z19.s, z30.s
    fmax z18.s, p2/M, z18.s, z30.s
    fmax z17.s, p2/M, z17.s, z30.s
    st1w { z21.s }, p1, [x8]
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z18.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    beq label_24
    subs x1, x1, #0x1
    st1w { z20.s }, p1, [x8]
    st1w { z17.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    beq label_24
    st1w { z19.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
KAI_ASM_LABEL(label_24)  // Store to output array: No beta: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_25)  // Store to output array: No beta: No more blocks
    b label_37
KAI_ASM_LABEL(label_26)  // Store to output array: No beta: Skip
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x5
    mov z28.s, #0
    KAI_ASM_INST(0x8540c83f)  // ld1rw { z31.s }, p2/Z, [x1]
    mov z27.s, #0
    cbz x2, label_27
    add x2, x2, x13, LSL #2
    add x1, x0, #0x94
    ld1w { z28.s }, p1/Z, [x2]
    ld1w { z27.s }, p0/Z, [x2, #1, MUL VL]
    KAI_ASM_INST(0x8540c830)  // ld1rw { z16.s }, p2/Z, [x1]
    fmul z28.s, z28.s, z16.s
    fmul z27.s, z27.s, z16.s
KAI_ASM_LABEL(label_27)  // Store to output array: no late bias
    cmp x7, x5
    add x1, x0, #0x94
    csel x4, x7, x5, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c83a)  // ld1rw { z26.s }, p2/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c87e)  // ld1rw { z30.s }, p2/Z, [x3]
    KAI_ASM_INST(0x8540c83d)  // ld1rw { z29.s }, p2/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: Accumulator row 0 Loop: Repeat
    ld1w { z17.s }, p1/Z, [x8]
    KAI_ASM_INST(0xc0820819)  // mova z25.s, p2/M, za0h.s[x12]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    KAI_ASM_INST(0xc0820918)  // mova z24.s, p2/M, za2h.s[x12]
    scvtf z25.s, p2/m, z25.s
    scvtf z24.s, p2/m, z24.s
    KAI_ASM_INST(0xc0820837)  // mova z23.s, p2/M, za0h.s[x12, #1]
    KAI_ASM_INST(0xc0820936)  // mova z22.s, p2/M, za2h.s[x12, #1]
    scvtf z23.s, p2/m, z23.s
    scvtf z22.s, p2/m, z22.s
    KAI_ASM_INST(0xc0820855)  // mova z21.s, p2/M, za0h.s[x12, #2]
    fmad z25.s, p2/M, z31.s, z28.s
    KAI_ASM_INST(0xc0820954)  // mova z20.s, p2/M, za2h.s[x12, #2]
    scvtf z21.s, p2/m, z21.s
    fmad z24.s, p2/M, z31.s, z27.s
    scvtf z20.s, p2/m, z20.s
    KAI_ASM_INST(0xc0820873)  // mova z19.s, p2/M, za0h.s[x12, #3]
    fmad z23.s, p2/M, z31.s, z28.s
    KAI_ASM_INST(0xc0820972)  // mova z18.s, p2/M, za2h.s[x12, #3]
    scvtf z19.s, p2/m, z19.s
    add x12, x12, #0x4
    fmad z22.s, p2/M, z31.s, z27.s
    scvtf z18.s, p2/m, z18.s
    cmp x12, x2, LSL #2
    fmad z17.s, p2/M, z26.s, z25.s
    fmad z21.s, p2/M, z31.s, z28.s
    fmad z16.s, p2/M, z26.s, z24.s
    fmad z20.s, p2/M, z31.s, z27.s
    fmad z19.s, p2/M, z31.s, z28.s
    fmad z18.s, p2/M, z31.s, z27.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    ld1w { z17.s }, p1/Z, [x8]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z23.s
    fmad z16.s, p2/M, z26.s, z22.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    ld1w { z17.s }, p1/Z, [x8]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z21.s
    fmad z16.s, p2/M, z26.s, z20.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    ld1w { z17.s }, p1/Z, [x8]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z19.s
    fmad z16.s, p2/M, z26.s, z18.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_31
    ld1w { z17.s }, p1/Z, [x8]
    KAI_ASM_INST(0xc0820817)  // mova z23.s, p2/M, za0h.s[x12]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    KAI_ASM_INST(0xc0820916)  // mova z22.s, p2/M, za2h.s[x12]
    scvtf z23.s, p2/m, z23.s
    scvtf z22.s, p2/m, z22.s
    KAI_ASM_INST(0xc0820835)  // mova z21.s, p2/M, za0h.s[x12, #1]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820854)  // mova z20.s, p2/M, za0h.s[x12, #2]
    scvtf z21.s, p2/m, z21.s
    KAI_ASM_INST(0xc0820933)  // mova z19.s, p2/M, za2h.s[x12, #1]
    scvtf z20.s, p2/m, z20.s
    fmad z23.s, p2/M, z31.s, z28.s
    KAI_ASM_INST(0xc0820952)  // mova z18.s, p2/M, za2h.s[x12, #2]
    scvtf z19.s, p2/m, z19.s
    fmad z22.s, p2/M, z31.s, z27.s
    scvtf z18.s, p2/m, z18.s
    fmad z21.s, p2/M, z31.s, z28.s
    fmad z20.s, p2/M, z31.s, z28.s
    fmad z17.s, p2/M, z26.s, z23.s
    fmad z19.s, p2/M, z31.s, z27.s
    fmad z16.s, p2/M, z26.s, z22.s
    fmad z18.s, p2/M, z31.s, z27.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    beq label_31
    ld1w { z17.s }, p1/Z, [x8]
    subs x1, x1, #0x1
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z21.s
    fmad z16.s, p2/M, z26.s, z19.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    beq label_31
    ld1w { z17.s }, p1/Z, [x8]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z20.s
    fmad z16.s, p2/M, z26.s, z18.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
KAI_ASM_LABEL(label_31)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_36
    cmp x7, x5
    mov x12, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_33
KAI_ASM_LABEL(label_32)  // Store to output array: Accumulator row 1 Loop: Repeat
    ld1w { z17.s }, p1/Z, [x8]
    KAI_ASM_INST(0xc0820899)  // mova z25.s, p2/M, za1h.s[x12]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    KAI_ASM_INST(0xc0820998)  // mova z24.s, p2/M, za3h.s[x12]
    scvtf z25.s, p2/m, z25.s
    scvtf z24.s, p2/m, z24.s
    KAI_ASM_INST(0xc08208b7)  // mova z23.s, p2/M, za1h.s[x12, #1]
    KAI_ASM_INST(0xc08209b6)  // mova z22.s, p2/M, za3h.s[x12, #1]
    scvtf z23.s, p2/m, z23.s
    scvtf z22.s, p2/m, z22.s
    KAI_ASM_INST(0xc08208d5)  // mova z21.s, p2/M, za1h.s[x12, #2]
    fmad z25.s, p2/M, z31.s, z28.s
    KAI_ASM_INST(0xc08209d4)  // mova z20.s, p2/M, za3h.s[x12, #2]
    scvtf z21.s, p2/m, z21.s
    fmad z24.s, p2/M, z31.s, z27.s
    scvtf z20.s, p2/m, z20.s
    KAI_ASM_INST(0xc08208f3)  // mova z19.s, p2/M, za1h.s[x12, #3]
    fmad z23.s, p2/M, z31.s, z28.s
    KAI_ASM_INST(0xc08209f2)  // mova z18.s, p2/M, za3h.s[x12, #3]
    scvtf z19.s, p2/m, z19.s
    add x12, x12, #0x4
    fmad z22.s, p2/M, z31.s, z27.s
    scvtf z18.s, p2/m, z18.s
    cmp x12, x2, LSL #2
    fmad z17.s, p2/M, z26.s, z25.s
    fmad z21.s, p2/M, z31.s, z28.s
    fmad z16.s, p2/M, z26.s, z24.s
    fmad z20.s, p2/M, z31.s, z27.s
    fmad z19.s, p2/M, z31.s, z28.s
    fmad z18.s, p2/M, z31.s, z27.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    ld1w { z17.s }, p1/Z, [x8]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z23.s
    fmad z16.s, p2/M, z26.s, z22.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    ld1w { z17.s }, p1/Z, [x8]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z21.s
    fmad z16.s, p2/M, z26.s, z20.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    ld1w { z17.s }, p1/Z, [x8]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z19.s
    fmad z16.s, p2/M, z26.s, z18.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    blt label_32
KAI_ASM_LABEL(label_33)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_35
    ld1w { z17.s }, p1/Z, [x8]
    KAI_ASM_INST(0xc0820897)  // mova z23.s, p2/M, za1h.s[x12]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    KAI_ASM_INST(0xc0820996)  // mova z22.s, p2/M, za3h.s[x12]
    scvtf z23.s, p2/m, z23.s
    scvtf z22.s, p2/m, z22.s
    KAI_ASM_INST(0xc08208b5)  // mova z21.s, p2/M, za1h.s[x12, #1]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc08208d4)  // mova z20.s, p2/M, za1h.s[x12, #2]
    scvtf z21.s, p2/m, z21.s
    KAI_ASM_INST(0xc08209b3)  // mova z19.s, p2/M, za3h.s[x12, #1]
    scvtf z20.s, p2/m, z20.s
    fmad z23.s, p2/M, z31.s, z28.s
    KAI_ASM_INST(0xc08209d2)  // mova z18.s, p2/M, za3h.s[x12, #2]
    scvtf z19.s, p2/m, z19.s
    fmad z22.s, p2/M, z31.s, z27.s
    scvtf z18.s, p2/m, z18.s
    fmad z21.s, p2/M, z31.s, z28.s
    fmad z20.s, p2/M, z31.s, z28.s
    fmad z17.s, p2/M, z26.s, z23.s
    fmad z19.s, p2/M, z31.s, z27.s
    fmad z16.s, p2/M, z26.s, z22.s
    fmad z18.s, p2/M, z31.s, z27.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    beq label_35
    ld1w { z17.s }, p1/Z, [x8]
    subs x1, x1, #0x1
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z21.s
    fmad z16.s, p2/M, z26.s, z19.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
    add x8, x8, x6
    beq label_35
    ld1w { z17.s }, p1/Z, [x8]
    ld1w { z16.s }, p0/Z, [x8, #1, MUL VL]
    fmad z17.s, p2/M, z26.s, z20.s
    fmad z16.s, p2/M, z26.s, z18.s
    fmin z17.s, p2/M, z17.s, z29.s
    fmin z16.s, p2/M, z16.s, z29.s
    fmax z17.s, p2/M, z17.s, z30.s
    fmax z16.s, p2/M, z16.s, z30.s
    st1w { z17.s }, p1, [x8]
    st1w { z16.s }, p0, [x8, #1, MUL VL]
KAI_ASM_LABEL(label_35)  // Store to output array: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_36)  // Store to output array: No more blocks
KAI_ASM_LABEL(label_37)  // Store to output array: End
    tbz x24, #0, label_39
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_38)  // Store to output array: Refill accumulators: Loop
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
    blt label_38
KAI_ASM_LABEL(label_39)  // End block
    incw x13, ALL, MUL #2
    cmp x13, x16
    blt label_4
    ldr x1, [x0, #0x70]
    incw x19, ALL, MUL #2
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
    KAI_ASM_FUNCTION_END(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)

    KAI_ASM_END
