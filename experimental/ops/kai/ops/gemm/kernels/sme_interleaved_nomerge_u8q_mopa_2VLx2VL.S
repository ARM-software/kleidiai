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

    KAI_ASM_CODE(sme_interleaved_nomerge_u8q_mopa_2VLx2VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_interleaved_nomerge_u8q_mopa_2VLx2VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_interleaved_nomerge_u8q_mopa_2VLx2VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_interleaved_nomerge_u8q_mopa_2VLx2VL)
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
    ptrue p3.b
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
    KAI_ASM_INST(0xe09f0ee0)  // ld1w { za0h.s[x12] }, p3/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f0c64)  // ld1w { za1h.s[x12] }, p3/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0c48)  // ld1w { za2h.s[x12] }, p3/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0c2c)  // ld1w { za3h.s[x12] }, p3/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0860ee1)  // ld1w { za0h.s[x12, #1] }, p3/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0860c65)  // ld1w { za1h.s[x12, #1] }, p3/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0860c49)  // ld1w { za2h.s[x12, #1] }, p3/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe0860c2d)  // ld1w { za3h.s[x12, #1] }, p3/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0850ee2)  // ld1w { za0h.s[x12, #2] }, p3/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0850c66)  // ld1w { za1h.s[x12, #2] }, p3/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe0850c4a)  // ld1w { za2h.s[x12, #2] }, p3/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe0850c2e)  // ld1w { za3h.s[x12, #2] }, p3/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0840ee3)  // ld1w { za0h.s[x12, #3] }, p3/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0840c67)  // ld1w { za1h.s[x12, #3] }, p3/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe0840c4b)  // ld1w { za2h.s[x12, #3] }, p3/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe0840c2f)  // ld1w { za3h.s[x12, #3] }, p3/Z, [x1, x4, LSL #2]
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
    whilelt p2.s, x13, x16
    whilelt p1.s, x1, x16
    tbnz x24, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    add x1, x1, x13, LSL #2
    ld1w { z17.s }, p2/Z, [x1]
    ld1w { z16.s }, p1/Z, [x1, #1, MUL VL]
    KAI_ASM_INST(0xc0906e20)  // addha za0.s, p3/M, p3/M, z17.s
    KAI_ASM_INST(0xc0906e02)  // addha za2.s, p3/M, p3/M, z16.s
    KAI_ASM_INST(0xc0906e21)  // addha za1.s, p3/M, p3/M, z17.s
    KAI_ASM_INST(0xc0906e03)  // addha za3.s, p3/M, p3/M, z16.s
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
    ld1b { z31.b }, p3/Z, [x11]
    ld1b { z30.b }, p3/Z, [x11, #1, MUL VL]
    ld1b { z29.b }, p3/Z, [x11, #2, MUL VL]
    ld1b { z28.b }, p3/Z, [x11, #3, MUL VL]
    ld1b { z27.b }, p3/Z, [x11, #4, MUL VL]
    ld1b { z26.b }, p3/Z, [x11, #5, MUL VL]
    ld1b { z25.b }, p3/Z, [x11, #6, MUL VL]
    ld1b { z24.b }, p3/Z, [x11, #7, MUL VL]
    addvl x11, x11, #8
    ld1b { z23.b }, p3/Z, [x14]
    ld1b { z22.b }, p3/Z, [x14, #1, MUL VL]
    ld1b { z21.b }, p3/Z, [x14, #2, MUL VL]
    ld1b { z20.b }, p3/Z, [x14, #3, MUL VL]
    ld1b { z19.b }, p3/Z, [x14, #4, MUL VL]
    ld1b { z18.b }, p3/Z, [x14, #5, MUL VL]
    ld1b { z17.b }, p3/Z, [x14, #6, MUL VL]
    ld1b { z16.b }, p3/Z, [x14, #7, MUL VL]
    addvl x14, x14, #8
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa1b76fe0)  // umopa za0.s, p3/M, p3/M, z31.b, z23.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa1b66fe2)  // umopa za2.s, p3/M, p3/M, z31.b, z22.b
    ld1b { z31.b }, p3/Z, [x11]
    KAI_ASM_INST(0xa1b76fc1)  // umopa za1.s, p3/M, p3/M, z30.b, z23.b
    ld1b { z23.b }, p3/Z, [x14]
    KAI_ASM_INST(0xa1b66fc3)  // umopa za3.s, p3/M, p3/M, z30.b, z22.b
    ld1b { z30.b }, p3/Z, [x11, #1, MUL VL]
    KAI_ASM_INST(0xa1b56fa0)  // umopa za0.s, p3/M, p3/M, z29.b, z21.b
    ld1b { z22.b }, p3/Z, [x14, #1, MUL VL]
    KAI_ASM_INST(0xa1b46fa2)  // umopa za2.s, p3/M, p3/M, z29.b, z20.b
    ld1b { z29.b }, p3/Z, [x11, #2, MUL VL]
    KAI_ASM_INST(0xa1b56f81)  // umopa za1.s, p3/M, p3/M, z28.b, z21.b
    ld1b { z21.b }, p3/Z, [x14, #2, MUL VL]
    KAI_ASM_INST(0xa1b46f83)  // umopa za3.s, p3/M, p3/M, z28.b, z20.b
    ld1b { z28.b }, p3/Z, [x11, #3, MUL VL]
    KAI_ASM_INST(0xa1b36f60)  // umopa za0.s, p3/M, p3/M, z27.b, z19.b
    ld1b { z20.b }, p3/Z, [x14, #3, MUL VL]
    KAI_ASM_INST(0xa1b26f62)  // umopa za2.s, p3/M, p3/M, z27.b, z18.b
    ld1b { z27.b }, p3/Z, [x11, #4, MUL VL]
    KAI_ASM_INST(0xa1b36f41)  // umopa za1.s, p3/M, p3/M, z26.b, z19.b
    ld1b { z19.b }, p3/Z, [x14, #4, MUL VL]
    KAI_ASM_INST(0xa1b26f43)  // umopa za3.s, p3/M, p3/M, z26.b, z18.b
    ld1b { z26.b }, p3/Z, [x11, #5, MUL VL]
    KAI_ASM_INST(0xa1b16f20)  // umopa za0.s, p3/M, p3/M, z25.b, z17.b
    ld1b { z18.b }, p3/Z, [x14, #5, MUL VL]
    KAI_ASM_INST(0xa1b06f22)  // umopa za2.s, p3/M, p3/M, z25.b, z16.b
    ld1b { z25.b }, p3/Z, [x11, #6, MUL VL]
    KAI_ASM_INST(0xa1b16f01)  // umopa za1.s, p3/M, p3/M, z24.b, z17.b
    ld1b { z17.b }, p3/Z, [x14, #6, MUL VL]
    KAI_ASM_INST(0xa1b06f03)  // umopa za3.s, p3/M, p3/M, z24.b, z16.b
    ld1b { z24.b }, p3/Z, [x11, #7, MUL VL]
    addvl x11, x11, #8
    ld1b { z16.b }, p3/Z, [x14, #7, MUL VL]
    addvl x14, x14, #8
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa1b76fe0)  // umopa za0.s, p3/M, p3/M, z31.b, z23.b
    KAI_ASM_INST(0xa1b66fe2)  // umopa za2.s, p3/M, p3/M, z31.b, z22.b
    KAI_ASM_INST(0xa1b76fc1)  // umopa za1.s, p3/M, p3/M, z30.b, z23.b
    KAI_ASM_INST(0xa1b66fc3)  // umopa za3.s, p3/M, p3/M, z30.b, z22.b
    KAI_ASM_INST(0xa1b56fa0)  // umopa za0.s, p3/M, p3/M, z29.b, z21.b
    KAI_ASM_INST(0xa1b46fa2)  // umopa za2.s, p3/M, p3/M, z29.b, z20.b
    KAI_ASM_INST(0xa1b56f81)  // umopa za1.s, p3/M, p3/M, z28.b, z21.b
    KAI_ASM_INST(0xa1b46f83)  // umopa za3.s, p3/M, p3/M, z28.b, z20.b
    KAI_ASM_INST(0xa1b36f60)  // umopa za0.s, p3/M, p3/M, z27.b, z19.b
    KAI_ASM_INST(0xa1b26f62)  // umopa za2.s, p3/M, p3/M, z27.b, z18.b
    KAI_ASM_INST(0xa1b36f41)  // umopa za1.s, p3/M, p3/M, z26.b, z19.b
    KAI_ASM_INST(0xa1b26f43)  // umopa za3.s, p3/M, p3/M, z26.b, z18.b
    KAI_ASM_INST(0xa1b16f20)  // umopa za0.s, p3/M, p3/M, z25.b, z17.b
    KAI_ASM_INST(0xa1b06f22)  // umopa za2.s, p3/M, p3/M, z25.b, z16.b
    KAI_ASM_INST(0xa1b16f01)  // umopa za1.s, p3/M, p3/M, z24.b, z17.b
    KAI_ASM_INST(0xa1b06f03)  // umopa za3.s, p3/M, p3/M, z24.b, z16.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1b { z19.b }, p3/Z, [x11]
    subs x1, x1, #0x1
    ld1b { z18.b }, p3/Z, [x11, #1, MUL VL]
    addvl x11, x11, #2
    ld1b { z17.b }, p3/Z, [x14]
    ld1b { z16.b }, p3/Z, [x14, #1, MUL VL]
    addvl x14, x14, #2
    KAI_ASM_INST(0xa1b16e60)  // umopa za0.s, p3/M, p3/M, z19.b, z17.b
    KAI_ASM_INST(0xa1b06e62)  // umopa za2.s, p3/M, p3/M, z19.b, z16.b
    KAI_ASM_INST(0xa1b16e41)  // umopa za1.s, p3/M, p3/M, z18.b, z17.b
    KAI_ASM_INST(0xa1b06e43)  // umopa za3.s, p3/M, p3/M, z18.b, z16.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    ld1w { z17.s }, p3/Z, [x11]
    ld1w { z16.s }, p3/Z, [x11, #1, MUL VL]
    addvl x11, x11, #2
    KAI_ASM_INST(0xc0916e20)  // addva za0.s, p3/M, p3/M, z17.s
    KAI_ASM_INST(0xc0916e22)  // addva za2.s, p3/M, p3/M, z17.s
    KAI_ASM_INST(0xc0916e01)  // addva za1.s, p3/M, p3/M, z16.s
    KAI_ASM_INST(0xc0916e03)  // addva za3.s, p3/M, p3/M, z16.s
    tbz x24, #1, label_15
    tbz x24, #0, label_13
    mov x12, #0
    cntw x10
    cntw x9
    cntw x8, ALL, MUL #2
    cntw x7, ALL, MUL #3
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xe0bf0ec0)  // st1w { za0h.s[x12] }, p3/Z, [x22, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0ee0)  // ld1w { za0h.s[x12] }, p3/Z, [x23, XZR, LSL #2]
    addvl x6, x22, #4
    addvl x5, x23, #4
    KAI_ASM_INST(0xe0a90ec1)  // st1w { za0h.s[x12, #1] }, p3/Z, [x22, x9, LSL #2]
    KAI_ASM_INST(0xe0890ee1)  // ld1w { za0h.s[x12, #1] }, p3/Z, [x23, x9, LSL #2]
    addvl x4, x22, #8
    addvl x3, x23, #8
    KAI_ASM_INST(0xe0a80ec2)  // st1w { za0h.s[x12, #2] }, p3/Z, [x22, x8, LSL #2]
    KAI_ASM_INST(0xe0880ee2)  // ld1w { za0h.s[x12, #2] }, p3/Z, [x23, x8, LSL #2]
    addvl x2, x22, #12
    addvl x1, x23, #12
    KAI_ASM_INST(0xe0a70ec3)  // st1w { za0h.s[x12, #3] }, p3/Z, [x22, x7, LSL #2]
    KAI_ASM_INST(0xe0870ee3)  // ld1w { za0h.s[x12, #3] }, p3/Z, [x23, x7, LSL #2]
    addvl x22, x22, #16
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0bf0cc4)  // st1w { za1h.s[x12] }, p3/Z, [x6, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0ca4)  // ld1w { za1h.s[x12] }, p3/Z, [x5, XZR, LSL #2]
    KAI_ASM_INST(0xe0a90cc5)  // st1w { za1h.s[x12, #1] }, p3/Z, [x6, x9, LSL #2]
    KAI_ASM_INST(0xe0890ca5)  // ld1w { za1h.s[x12, #1] }, p3/Z, [x5, x9, LSL #2]
    KAI_ASM_INST(0xe0a80cc6)  // st1w { za1h.s[x12, #2] }, p3/Z, [x6, x8, LSL #2]
    KAI_ASM_INST(0xe0880ca6)  // ld1w { za1h.s[x12, #2] }, p3/Z, [x5, x8, LSL #2]
    KAI_ASM_INST(0xe0a70cc7)  // st1w { za1h.s[x12, #3] }, p3/Z, [x6, x7, LSL #2]
    KAI_ASM_INST(0xe0870ca7)  // ld1w { za1h.s[x12, #3] }, p3/Z, [x5, x7, LSL #2]
    KAI_ASM_INST(0xe0bf0c88)  // st1w { za2h.s[x12] }, p3/Z, [x4, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0c68)  // ld1w { za2h.s[x12] }, p3/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a90c89)  // st1w { za2h.s[x12, #1] }, p3/Z, [x4, x9, LSL #2]
    KAI_ASM_INST(0xe0890c69)  // ld1w { za2h.s[x12, #1] }, p3/Z, [x3, x9, LSL #2]
    KAI_ASM_INST(0xe0a80c8a)  // st1w { za2h.s[x12, #2] }, p3/Z, [x4, x8, LSL #2]
    KAI_ASM_INST(0xe0880c6a)  // ld1w { za2h.s[x12, #2] }, p3/Z, [x3, x8, LSL #2]
    KAI_ASM_INST(0xe0a70c8b)  // st1w { za2h.s[x12, #3] }, p3/Z, [x4, x7, LSL #2]
    KAI_ASM_INST(0xe0870c6b)  // ld1w { za2h.s[x12, #3] }, p3/Z, [x3, x7, LSL #2]
    KAI_ASM_INST(0xe0bf0c4c)  // st1w { za3h.s[x12] }, p3/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0c2c)  // ld1w { za3h.s[x12] }, p3/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a90c4d)  // st1w { za3h.s[x12, #1] }, p3/Z, [x2, x9, LSL #2]
    KAI_ASM_INST(0xe0890c2d)  // ld1w { za3h.s[x12, #1] }, p3/Z, [x1, x9, LSL #2]
    KAI_ASM_INST(0xe0a80c4e)  // st1w { za3h.s[x12, #2] }, p3/Z, [x2, x8, LSL #2]
    KAI_ASM_INST(0xe0880c2e)  // ld1w { za3h.s[x12, #2] }, p3/Z, [x1, x8, LSL #2]
    KAI_ASM_INST(0xe0a70c4f)  // st1w { za3h.s[x12, #3] }, p3/Z, [x2, x7, LSL #2]
    KAI_ASM_INST(0xe0870c2f)  // ld1w { za3h.s[x12, #3] }, p3/Z, [x1, x7, LSL #2]
    add x12, x12, #0x4
    cmp x12, x10
    blt label_12
    b label_29
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xe0bf0ec0)  // st1w { za0h.s[x12] }, p3/Z, [x22, XZR, LSL #2]
    addvl x3, x22, #4
    addvl x2, x22, #8
    KAI_ASM_INST(0xe0a60ec1)  // st1w { za0h.s[x12, #1] }, p3/Z, [x22, x6, LSL #2]
    addvl x1, x22, #12
    KAI_ASM_INST(0xe0a50ec2)  // st1w { za0h.s[x12, #2] }, p3/Z, [x22, x5, LSL #2]
    KAI_ASM_INST(0xe0a40ec3)  // st1w { za0h.s[x12, #3] }, p3/Z, [x22, x4, LSL #2]
    addvl x22, x22, #16
    KAI_ASM_INST(0xe0bf0c64)  // st1w { za1h.s[x12] }, p3/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a60c65)  // st1w { za1h.s[x12, #1] }, p3/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0a50c66)  // st1w { za1h.s[x12, #2] }, p3/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe0a40c67)  // st1w { za1h.s[x12, #3] }, p3/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe0bf0c48)  // st1w { za2h.s[x12] }, p3/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe0a60c49)  // st1w { za2h.s[x12, #1] }, p3/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe0a50c4a)  // st1w { za2h.s[x12, #2] }, p3/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe0a40c4b)  // st1w { za2h.s[x12, #3] }, p3/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe0bf0c2c)  // st1w { za3h.s[x12] }, p3/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a60c2d)  // st1w { za3h.s[x12, #1] }, p3/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0a50c2e)  // st1w { za3h.s[x12, #2] }, p3/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0a40c2f)  // st1w { za3h.s[x12, #3] }, p3/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_14
    b label_29
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x17, x19
    cntw x6
    ldr x5, [x0, #0x58]
    whilelt p0.h, x13, x16
    add x8, x8, x13  // C += n
    madd x8, x19, x5, x8  // C += m * ldc
    tbz x24, #2, label_16
    ldr x2, [x0, #0x78]
    ldr x1, [x0, #0x88]
    add x2, x2, x13, LSL #2
    add x1, x1, x13, LSL #2
    ld1w { z30.s }, p2/Z, [x2]
    ld1w { z29.s }, p1/Z, [x2, #1, MUL VL]
    ld1w { z28.s }, p2/Z, [x1]
    ld1w { z27.s }, p1/Z, [x1, #1, MUL VL]
    b label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Load quantization parameters: Per tensor
    add x2, x0, #0xa0
    add x1, x0, #0xa4
    KAI_ASM_INST(0x8540cc5e)  // ld1rw { z30.s }, p3/Z, [x2]
    KAI_ASM_INST(0x8540cc3c)  // ld1rw { z28.s }, p3/Z, [x1]
    mov z29.d, z30.d
    mov z27.d, z28.d
KAI_ASM_LABEL(label_17)  // Store to output array: Load quantization parameters: Done
    cmp x7, x6
    add x1, x0, #0x9c
    csel x4, x7, x6, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540cc3a)  // ld1rw { z26.s }, p3/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540cc79)  // ld1rw { z25.s }, p3/Z, [x3]
    KAI_ASM_INST(0x8540cc38)  // ld1rw { z24.s }, p3/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_19
KAI_ASM_LABEL(label_18)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0820c17)  // mova z23.s, p3/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820d11)  // mova z17.s, p3/M, za2h.s[x12]
    KAI_ASM_INST(0x04be72f7)  // sqdmulh z23.s, z23.s, z30.s
    KAI_ASM_INST(0xc0820c36)  // mova z22.s, p3/M, za0h.s[x12, #1]
    KAI_ASM_INST(0x04bd7231)  // sqdmulh z17.s, z17.s, z29.s
    KAI_ASM_INST(0xc0820d30)  // mova z16.s, p3/M, za2h.s[x12, #1]
    KAI_ASM_INST(0x04be72d6)  // sqdmulh z22.s, z22.s, z30.s
    KAI_ASM_INST(0xc0820c55)  // mova z21.s, p3/M, za0h.s[x12, #2]
    KAI_ASM_INST(0x04bd7210)  // sqdmulh z16.s, z16.s, z29.s
    KAI_ASM_INST(0xc0820d54)  // mova z20.s, p3/M, za2h.s[x12, #2]
    KAI_ASM_INST(0x04be72b5)  // sqdmulh z21.s, z21.s, z30.s
    KAI_ASM_INST(0x44828f97)  // srshl z23.s, p3/M, z23.s, z28.s
    KAI_ASM_INST(0xc0820c73)  // mova z19.s, p3/M, za0h.s[x12, #3]
    KAI_ASM_INST(0x04bd7294)  // sqdmulh z20.s, z20.s, z29.s
    KAI_ASM_INST(0x44828f71)  // srshl z17.s, p3/M, z17.s, z27.s
    KAI_ASM_INST(0xc0820d72)  // mova z18.s, p3/M, za2h.s[x12, #3]
    KAI_ASM_INST(0x04be7273)  // sqdmulh z19.s, z19.s, z30.s
    KAI_ASM_INST(0x44828f96)  // srshl z22.s, p3/M, z22.s, z28.s
    add x12, x12, #0x4
    KAI_ASM_INST(0x04bd7252)  // sqdmulh z18.s, z18.s, z29.s
    KAI_ASM_INST(0x44828f70)  // srshl z16.s, p3/M, z16.s, z27.s
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x44828f95)  // srshl z21.s, p3/M, z21.s, z28.s
    add z23.s, z23.s, z26.s
    KAI_ASM_INST(0x44828f74)  // srshl z20.s, p3/M, z20.s, z27.s
    add z17.s, z17.s, z26.s
    KAI_ASM_INST(0x44828f93)  // srshl z19.s, p3/M, z19.s, z28.s
    add z22.s, z22.s, z26.s
    KAI_ASM_INST(0x44828f72)  // srshl z18.s, p3/M, z18.s, z27.s
    add z16.s, z16.s, z26.s
    add z21.s, z21.s, z26.s
    smin z23.s, p3/M, z23.s, z24.s
    add z20.s, z20.s, z26.s
    smin z17.s, p3/M, z17.s, z24.s
    add z19.s, z19.s, z26.s
    smin z22.s, p3/M, z22.s, z24.s
    add z18.s, z18.s, z26.s
    smin z16.s, p3/M, z16.s, z24.s
    smin z21.s, p3/M, z21.s, z24.s
    smax z23.s, p3/M, z23.s, z25.s
    smin z20.s, p3/M, z20.s, z24.s
    smax z17.s, p3/M, z17.s, z25.s
    smin z19.s, p3/M, z19.s, z24.s
    smax z22.s, p3/M, z22.s, z25.s
    smin z18.s, p3/M, z18.s, z24.s
    smax z16.s, p3/M, z16.s, z25.s
    smax z21.s, p3/M, z21.s, z25.s
    smax z20.s, p3/M, z20.s, z25.s
    uzp1 z17.b, z23.b, z17.b
    smax z19.s, p3/M, z19.s, z25.s
    smax z18.s, p3/M, z18.s, z25.s
    uzp1 z16.b, z22.b, z16.b
    st1b { z17.h }, p0, [x8]
    add x8, x8, x5
    uzp1 z17.b, z21.b, z20.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    uzp1 z16.b, z19.b, z18.b
    st1b { z17.h }, p0, [x8]
    add x8, x8, x5
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    blt label_18
KAI_ASM_LABEL(label_19)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_21
    KAI_ASM_INST(0xc0820c15)  // mova z21.s, p3/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820d10)  // mova z16.s, p3/M, za2h.s[x12]
    KAI_ASM_INST(0x04be72b5)  // sqdmulh z21.s, z21.s, z30.s
    KAI_ASM_INST(0x04bd7210)  // sqdmulh z16.s, z16.s, z29.s
    KAI_ASM_INST(0xc0820c34)  // mova z20.s, p3/M, za0h.s[x12, #1]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820c53)  // mova z19.s, p3/M, za0h.s[x12, #2]
    KAI_ASM_INST(0x04be7294)  // sqdmulh z20.s, z20.s, z30.s
    KAI_ASM_INST(0xc0820d32)  // mova z18.s, p3/M, za2h.s[x12, #1]
    KAI_ASM_INST(0x04be7273)  // sqdmulh z19.s, z19.s, z30.s
    KAI_ASM_INST(0xc0820d51)  // mova z17.s, p3/M, za2h.s[x12, #2]
    KAI_ASM_INST(0x44828f95)  // srshl z21.s, p3/M, z21.s, z28.s
    KAI_ASM_INST(0x04bd7252)  // sqdmulh z18.s, z18.s, z29.s
    KAI_ASM_INST(0x04bd7231)  // sqdmulh z17.s, z17.s, z29.s
    KAI_ASM_INST(0x44828f70)  // srshl z16.s, p3/M, z16.s, z27.s
    KAI_ASM_INST(0x44828f94)  // srshl z20.s, p3/M, z20.s, z28.s
    KAI_ASM_INST(0x44828f93)  // srshl z19.s, p3/M, z19.s, z28.s
    KAI_ASM_INST(0x44828f72)  // srshl z18.s, p3/M, z18.s, z27.s
    add z21.s, z21.s, z26.s
    KAI_ASM_INST(0x44828f71)  // srshl z17.s, p3/M, z17.s, z27.s
    add z16.s, z16.s, z26.s
    add z20.s, z20.s, z26.s
    add z19.s, z19.s, z26.s
    add z18.s, z18.s, z26.s
    smin z21.s, p3/M, z21.s, z24.s
    add z17.s, z17.s, z26.s
    smin z16.s, p3/M, z16.s, z24.s
    smin z20.s, p3/M, z20.s, z24.s
    smin z19.s, p3/M, z19.s, z24.s
    smax z21.s, p3/M, z21.s, z25.s
    smin z18.s, p3/M, z18.s, z24.s
    smax z16.s, p3/M, z16.s, z25.s
    smin z17.s, p3/M, z17.s, z24.s
    smax z20.s, p3/M, z20.s, z25.s
    smax z19.s, p3/M, z19.s, z25.s
    smax z18.s, p3/M, z18.s, z25.s
    smax z17.s, p3/M, z17.s, z25.s
    uzp1 z16.b, z21.b, z16.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    beq label_21
    subs x1, x1, #0x1
    uzp1 z16.b, z20.b, z18.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    beq label_21
    uzp1 z16.b, z19.b, z17.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
KAI_ASM_LABEL(label_21)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_26
    cmp x7, x6
    mov x12, #0
    csel x1, x7, x6, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_23
KAI_ASM_LABEL(label_22)  // Store to output array: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0820c97)  // mova z23.s, p3/M, za1h.s[x12]
    KAI_ASM_INST(0xc0820d91)  // mova z17.s, p3/M, za3h.s[x12]
    KAI_ASM_INST(0x04be72f7)  // sqdmulh z23.s, z23.s, z30.s
    KAI_ASM_INST(0xc0820cb6)  // mova z22.s, p3/M, za1h.s[x12, #1]
    KAI_ASM_INST(0x04bd7231)  // sqdmulh z17.s, z17.s, z29.s
    KAI_ASM_INST(0xc0820db0)  // mova z16.s, p3/M, za3h.s[x12, #1]
    KAI_ASM_INST(0x04be72d6)  // sqdmulh z22.s, z22.s, z30.s
    KAI_ASM_INST(0xc0820cd5)  // mova z21.s, p3/M, za1h.s[x12, #2]
    KAI_ASM_INST(0x04bd7210)  // sqdmulh z16.s, z16.s, z29.s
    KAI_ASM_INST(0xc0820dd4)  // mova z20.s, p3/M, za3h.s[x12, #2]
    KAI_ASM_INST(0x04be72b5)  // sqdmulh z21.s, z21.s, z30.s
    KAI_ASM_INST(0x44828f97)  // srshl z23.s, p3/M, z23.s, z28.s
    KAI_ASM_INST(0xc0820cf3)  // mova z19.s, p3/M, za1h.s[x12, #3]
    KAI_ASM_INST(0x04bd7294)  // sqdmulh z20.s, z20.s, z29.s
    KAI_ASM_INST(0x44828f71)  // srshl z17.s, p3/M, z17.s, z27.s
    KAI_ASM_INST(0xc0820df2)  // mova z18.s, p3/M, za3h.s[x12, #3]
    KAI_ASM_INST(0x04be7273)  // sqdmulh z19.s, z19.s, z30.s
    KAI_ASM_INST(0x44828f96)  // srshl z22.s, p3/M, z22.s, z28.s
    add x12, x12, #0x4
    KAI_ASM_INST(0x04bd7252)  // sqdmulh z18.s, z18.s, z29.s
    KAI_ASM_INST(0x44828f70)  // srshl z16.s, p3/M, z16.s, z27.s
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x44828f95)  // srshl z21.s, p3/M, z21.s, z28.s
    add z23.s, z23.s, z26.s
    KAI_ASM_INST(0x44828f74)  // srshl z20.s, p3/M, z20.s, z27.s
    add z17.s, z17.s, z26.s
    KAI_ASM_INST(0x44828f93)  // srshl z19.s, p3/M, z19.s, z28.s
    add z22.s, z22.s, z26.s
    KAI_ASM_INST(0x44828f72)  // srshl z18.s, p3/M, z18.s, z27.s
    add z16.s, z16.s, z26.s
    add z21.s, z21.s, z26.s
    smin z23.s, p3/M, z23.s, z24.s
    add z20.s, z20.s, z26.s
    smin z17.s, p3/M, z17.s, z24.s
    add z19.s, z19.s, z26.s
    smin z22.s, p3/M, z22.s, z24.s
    add z18.s, z18.s, z26.s
    smin z16.s, p3/M, z16.s, z24.s
    smin z21.s, p3/M, z21.s, z24.s
    smax z23.s, p3/M, z23.s, z25.s
    smin z20.s, p3/M, z20.s, z24.s
    smax z17.s, p3/M, z17.s, z25.s
    smin z19.s, p3/M, z19.s, z24.s
    smax z22.s, p3/M, z22.s, z25.s
    smin z18.s, p3/M, z18.s, z24.s
    smax z16.s, p3/M, z16.s, z25.s
    smax z21.s, p3/M, z21.s, z25.s
    smax z20.s, p3/M, z20.s, z25.s
    uzp1 z17.b, z23.b, z17.b
    smax z19.s, p3/M, z19.s, z25.s
    smax z18.s, p3/M, z18.s, z25.s
    uzp1 z16.b, z22.b, z16.b
    st1b { z17.h }, p0, [x8]
    add x8, x8, x5
    uzp1 z17.b, z21.b, z20.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    uzp1 z16.b, z19.b, z18.b
    st1b { z17.h }, p0, [x8]
    add x8, x8, x5
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    blt label_22
KAI_ASM_LABEL(label_23)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_25
    KAI_ASM_INST(0xc0820c95)  // mova z21.s, p3/M, za1h.s[x12]
    KAI_ASM_INST(0xc0820d90)  // mova z16.s, p3/M, za3h.s[x12]
    KAI_ASM_INST(0x04be72b5)  // sqdmulh z21.s, z21.s, z30.s
    KAI_ASM_INST(0x04bd7210)  // sqdmulh z16.s, z16.s, z29.s
    KAI_ASM_INST(0xc0820cb4)  // mova z20.s, p3/M, za1h.s[x12, #1]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820cd3)  // mova z19.s, p3/M, za1h.s[x12, #2]
    KAI_ASM_INST(0x04be7294)  // sqdmulh z20.s, z20.s, z30.s
    KAI_ASM_INST(0xc0820db2)  // mova z18.s, p3/M, za3h.s[x12, #1]
    KAI_ASM_INST(0x04be7273)  // sqdmulh z19.s, z19.s, z30.s
    KAI_ASM_INST(0xc0820dd1)  // mova z17.s, p3/M, za3h.s[x12, #2]
    KAI_ASM_INST(0x44828f95)  // srshl z21.s, p3/M, z21.s, z28.s
    KAI_ASM_INST(0x04bd7252)  // sqdmulh z18.s, z18.s, z29.s
    KAI_ASM_INST(0x04bd7231)  // sqdmulh z17.s, z17.s, z29.s
    KAI_ASM_INST(0x44828f70)  // srshl z16.s, p3/M, z16.s, z27.s
    KAI_ASM_INST(0x44828f94)  // srshl z20.s, p3/M, z20.s, z28.s
    KAI_ASM_INST(0x44828f93)  // srshl z19.s, p3/M, z19.s, z28.s
    KAI_ASM_INST(0x44828f72)  // srshl z18.s, p3/M, z18.s, z27.s
    add z21.s, z21.s, z26.s
    KAI_ASM_INST(0x44828f71)  // srshl z17.s, p3/M, z17.s, z27.s
    add z16.s, z16.s, z26.s
    add z20.s, z20.s, z26.s
    add z19.s, z19.s, z26.s
    add z18.s, z18.s, z26.s
    smin z21.s, p3/M, z21.s, z24.s
    add z17.s, z17.s, z26.s
    smin z16.s, p3/M, z16.s, z24.s
    smin z20.s, p3/M, z20.s, z24.s
    smin z19.s, p3/M, z19.s, z24.s
    smax z21.s, p3/M, z21.s, z25.s
    smin z18.s, p3/M, z18.s, z24.s
    smax z16.s, p3/M, z16.s, z25.s
    smin z17.s, p3/M, z17.s, z24.s
    smax z20.s, p3/M, z20.s, z25.s
    smax z19.s, p3/M, z19.s, z25.s
    smax z18.s, p3/M, z18.s, z25.s
    smax z17.s, p3/M, z17.s, z25.s
    uzp1 z16.b, z21.b, z16.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    beq label_25
    subs x1, x1, #0x1
    uzp1 z16.b, z20.b, z18.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    beq label_25
    uzp1 z16.b, z19.b, z17.b
    st1b { z16.h }, p0, [x8]
KAI_ASM_LABEL(label_25)  // Store to output array: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_26)  // Store to output array: No more blocks
    tbz x24, #0, label_29
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_28)  // Store to output array: Refill accumulators: Loop
    addvl x3, x23, #4
    addvl x2, x23, #8
    KAI_ASM_INST(0xe09f0ee0)  // ld1w { za0h.s[x12] }, p3/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f0c64)  // ld1w { za1h.s[x12] }, p3/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0c48)  // ld1w { za2h.s[x12] }, p3/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0c2c)  // ld1w { za3h.s[x12] }, p3/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0860ee1)  // ld1w { za0h.s[x12, #1] }, p3/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0860c65)  // ld1w { za1h.s[x12, #1] }, p3/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0860c49)  // ld1w { za2h.s[x12, #1] }, p3/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe0860c2d)  // ld1w { za3h.s[x12, #1] }, p3/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0850ee2)  // ld1w { za0h.s[x12, #2] }, p3/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0850c66)  // ld1w { za1h.s[x12, #2] }, p3/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe0850c4a)  // ld1w { za2h.s[x12, #2] }, p3/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe0850c2e)  // ld1w { za3h.s[x12, #2] }, p3/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0840ee3)  // ld1w { za0h.s[x12, #3] }, p3/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0840c67)  // ld1w { za1h.s[x12, #3] }, p3/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe0840c4b)  // ld1w { za2h.s[x12, #3] }, p3/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe0840c2f)  // ld1w { za3h.s[x12, #3] }, p3/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_28
KAI_ASM_LABEL(label_29)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme_interleaved_nomerge_u8q_mopa_2VLx2VL)

    KAI_ASM_END
