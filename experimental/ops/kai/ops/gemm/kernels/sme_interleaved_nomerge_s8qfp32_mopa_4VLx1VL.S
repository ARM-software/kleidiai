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

    KAI_ASM_CODE(sme_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)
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
    ptrue p1.b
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
    KAI_ASM_INST(0xe09f06e0)  // ld1w { za0h.s[x12] }, p1/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f0464)  // ld1w { za1h.s[x12] }, p1/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0448)  // ld1w { za2h.s[x12] }, p1/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f042c)  // ld1w { za3h.s[x12] }, p1/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe08606e1)  // ld1w { za0h.s[x12, #1] }, p1/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0860465)  // ld1w { za1h.s[x12, #1] }, p1/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0860449)  // ld1w { za2h.s[x12, #1] }, p1/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086042d)  // ld1w { za3h.s[x12, #1] }, p1/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe08506e2)  // ld1w { za0h.s[x12, #2] }, p1/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0850466)  // ld1w { za1h.s[x12, #2] }, p1/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085044a)  // ld1w { za2h.s[x12, #2] }, p1/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085042e)  // ld1w { za3h.s[x12, #2] }, p1/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe08406e3)  // ld1w { za0h.s[x12, #3] }, p1/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0840467)  // ld1w { za1h.s[x12, #3] }, p1/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084044b)  // ld1w { za2h.s[x12, #3] }, p1/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084042f)  // ld1w { za3h.s[x12, #3] }, p1/Z, [x1, x4, LSL #2]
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
    whilelt p0.s, x13, x16
    tbnz x24, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    ld1w { z16.s }, p0/Z, [x1, x13, LSL #2]
    KAI_ASM_INST(0xc0902600)  // addha za0.s, p1/M, p1/M, z16.s
    KAI_ASM_INST(0xc0902601)  // addha za1.s, p1/M, p1/M, z16.s
    KAI_ASM_INST(0xc0902602)  // addha za2.s, p1/M, p1/M, z16.s
    KAI_ASM_INST(0xc0902603)  // addha za3.s, p1/M, p1/M, z16.s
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
    ld1b { z3.b }, p1/Z, [x11]
    subs x4, x4, #0x1
    ld1b { z2.b }, p1/Z, [x11, #1, MUL VL]
    ld1b { z1.b }, p1/Z, [x11, #2, MUL VL]
    ld1b { z0.b }, p1/Z, [x11, #3, MUL VL]
    ld1b { z31.b }, p1/Z, [x11, #4, MUL VL]
    ld1b { z30.b }, p1/Z, [x11, #5, MUL VL]
    ld1b { z29.b }, p1/Z, [x11, #6, MUL VL]
    ld1b { z28.b }, p1/Z, [x11, #7, MUL VL]
    addvl x11, x11, #16
    ld1b { z27.b }, p1/Z, [x2]
    ld1b { z26.b }, p1/Z, [x2, #1, MUL VL]
    ld1b { z25.b }, p1/Z, [x2, #2, MUL VL]
    ld1b { z24.b }, p1/Z, [x2, #3, MUL VL]
    ld1b { z23.b }, p1/Z, [x1]
    ld1b { z22.b }, p1/Z, [x1, #1, MUL VL]
    ld1b { z21.b }, p1/Z, [x1, #2, MUL VL]
    ld1b { z20.b }, p1/Z, [x1, #3, MUL VL]
    ld1b { z19.b }, p1/Z, [x14]
    ld1b { z18.b }, p1/Z, [x14, #1, MUL VL]
    ld1b { z17.b }, p1/Z, [x14, #2, MUL VL]
    ld1b { z16.b }, p1/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0932460)  // smopa za0.s, p1/M, p1/M, z3.b, z19.b
    addvl x2, x11, #8
    addvl x1, x11, #12
    ld1b { z3.b }, p1/Z, [x11]
    KAI_ASM_INST(0xa0932441)  // smopa za1.s, p1/M, p1/M, z2.b, z19.b
    subs x4, x4, #0x1
    ld1b { z2.b }, p1/Z, [x11, #1, MUL VL]
    KAI_ASM_INST(0xa0932422)  // smopa za2.s, p1/M, p1/M, z1.b, z19.b
    ld1b { z1.b }, p1/Z, [x11, #2, MUL VL]
    KAI_ASM_INST(0xa0932403)  // smopa za3.s, p1/M, p1/M, z0.b, z19.b
    ld1b { z0.b }, p1/Z, [x11, #3, MUL VL]
    KAI_ASM_INST(0xa09227e0)  // smopa za0.s, p1/M, p1/M, z31.b, z18.b
    ld1b { z31.b }, p1/Z, [x11, #4, MUL VL]
    KAI_ASM_INST(0xa09227c1)  // smopa za1.s, p1/M, p1/M, z30.b, z18.b
    ld1b { z30.b }, p1/Z, [x11, #5, MUL VL]
    KAI_ASM_INST(0xa09227a2)  // smopa za2.s, p1/M, p1/M, z29.b, z18.b
    ld1b { z29.b }, p1/Z, [x11, #6, MUL VL]
    KAI_ASM_INST(0xa0922783)  // smopa za3.s, p1/M, p1/M, z28.b, z18.b
    ld1b { z28.b }, p1/Z, [x11, #7, MUL VL]
    addvl x11, x11, #16
    KAI_ASM_INST(0xa0912760)  // smopa za0.s, p1/M, p1/M, z27.b, z17.b
    ld1b { z27.b }, p1/Z, [x2]
    KAI_ASM_INST(0xa0912741)  // smopa za1.s, p1/M, p1/M, z26.b, z17.b
    ld1b { z26.b }, p1/Z, [x2, #1, MUL VL]
    KAI_ASM_INST(0xa0912722)  // smopa za2.s, p1/M, p1/M, z25.b, z17.b
    ld1b { z25.b }, p1/Z, [x2, #2, MUL VL]
    KAI_ASM_INST(0xa0912703)  // smopa za3.s, p1/M, p1/M, z24.b, z17.b
    ld1b { z24.b }, p1/Z, [x2, #3, MUL VL]
    KAI_ASM_INST(0xa09026e0)  // smopa za0.s, p1/M, p1/M, z23.b, z16.b
    ld1b { z23.b }, p1/Z, [x1]
    KAI_ASM_INST(0xa09026c1)  // smopa za1.s, p1/M, p1/M, z22.b, z16.b
    ld1b { z22.b }, p1/Z, [x1, #1, MUL VL]
    KAI_ASM_INST(0xa09026a2)  // smopa za2.s, p1/M, p1/M, z21.b, z16.b
    ld1b { z21.b }, p1/Z, [x1, #2, MUL VL]
    KAI_ASM_INST(0xa0902683)  // smopa za3.s, p1/M, p1/M, z20.b, z16.b
    ld1b { z20.b }, p1/Z, [x1, #3, MUL VL]
    ld1b { z19.b }, p1/Z, [x14]
    ld1b { z18.b }, p1/Z, [x14, #1, MUL VL]
    ld1b { z17.b }, p1/Z, [x14, #2, MUL VL]
    ld1b { z16.b }, p1/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0932460)  // smopa za0.s, p1/M, p1/M, z3.b, z19.b
    KAI_ASM_INST(0xa0932441)  // smopa za1.s, p1/M, p1/M, z2.b, z19.b
    KAI_ASM_INST(0xa0932422)  // smopa za2.s, p1/M, p1/M, z1.b, z19.b
    KAI_ASM_INST(0xa0932403)  // smopa za3.s, p1/M, p1/M, z0.b, z19.b
    KAI_ASM_INST(0xa09227e0)  // smopa za0.s, p1/M, p1/M, z31.b, z18.b
    KAI_ASM_INST(0xa09227c1)  // smopa za1.s, p1/M, p1/M, z30.b, z18.b
    KAI_ASM_INST(0xa09227a2)  // smopa za2.s, p1/M, p1/M, z29.b, z18.b
    KAI_ASM_INST(0xa0922783)  // smopa za3.s, p1/M, p1/M, z28.b, z18.b
    KAI_ASM_INST(0xa0912760)  // smopa za0.s, p1/M, p1/M, z27.b, z17.b
    KAI_ASM_INST(0xa0912741)  // smopa za1.s, p1/M, p1/M, z26.b, z17.b
    KAI_ASM_INST(0xa0912722)  // smopa za2.s, p1/M, p1/M, z25.b, z17.b
    KAI_ASM_INST(0xa0912703)  // smopa za3.s, p1/M, p1/M, z24.b, z17.b
    KAI_ASM_INST(0xa09026e0)  // smopa za0.s, p1/M, p1/M, z23.b, z16.b
    KAI_ASM_INST(0xa09026c1)  // smopa za1.s, p1/M, p1/M, z22.b, z16.b
    KAI_ASM_INST(0xa09026a2)  // smopa za2.s, p1/M, p1/M, z21.b, z16.b
    KAI_ASM_INST(0xa0902683)  // smopa za3.s, p1/M, p1/M, z20.b, z16.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x3, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1b { z20.b }, p1/Z, [x11]
    subs x3, x3, #0x1
    ld1b { z19.b }, p1/Z, [x11, #1, MUL VL]
    ld1b { z18.b }, p1/Z, [x11, #2, MUL VL]
    ld1b { z17.b }, p1/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1b { z16.b }, p1/Z, [x14]
    addvl x14, x14, #1
    KAI_ASM_INST(0xa0902680)  // smopa za0.s, p1/M, p1/M, z20.b, z16.b
    KAI_ASM_INST(0xa0902661)  // smopa za1.s, p1/M, p1/M, z19.b, z16.b
    KAI_ASM_INST(0xa0902642)  // smopa za2.s, p1/M, p1/M, z18.b, z16.b
    KAI_ASM_INST(0xa0902623)  // smopa za3.s, p1/M, p1/M, z17.b, z16.b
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
    KAI_ASM_INST(0xe0bf06c0)  // st1w { za0h.s[x12] }, p1/Z, [x22, XZR, LSL #2]
    KAI_ASM_INST(0xe09f06e0)  // ld1w { za0h.s[x12] }, p1/Z, [x23, XZR, LSL #2]
    addvl x6, x22, #4
    addvl x5, x23, #4
    KAI_ASM_INST(0xe0a906c1)  // st1w { za0h.s[x12, #1] }, p1/Z, [x22, x9, LSL #2]
    KAI_ASM_INST(0xe08906e1)  // ld1w { za0h.s[x12, #1] }, p1/Z, [x23, x9, LSL #2]
    addvl x4, x22, #8
    addvl x3, x23, #8
    KAI_ASM_INST(0xe0a806c2)  // st1w { za0h.s[x12, #2] }, p1/Z, [x22, x8, LSL #2]
    KAI_ASM_INST(0xe08806e2)  // ld1w { za0h.s[x12, #2] }, p1/Z, [x23, x8, LSL #2]
    addvl x2, x22, #12
    addvl x1, x23, #12
    KAI_ASM_INST(0xe0a706c3)  // st1w { za0h.s[x12, #3] }, p1/Z, [x22, x7, LSL #2]
    KAI_ASM_INST(0xe08706e3)  // ld1w { za0h.s[x12, #3] }, p1/Z, [x23, x7, LSL #2]
    addvl x22, x22, #16
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0bf04c4)  // st1w { za1h.s[x12] }, p1/Z, [x6, XZR, LSL #2]
    KAI_ASM_INST(0xe09f04a4)  // ld1w { za1h.s[x12] }, p1/Z, [x5, XZR, LSL #2]
    KAI_ASM_INST(0xe0a904c5)  // st1w { za1h.s[x12, #1] }, p1/Z, [x6, x9, LSL #2]
    KAI_ASM_INST(0xe08904a5)  // ld1w { za1h.s[x12, #1] }, p1/Z, [x5, x9, LSL #2]
    KAI_ASM_INST(0xe0a804c6)  // st1w { za1h.s[x12, #2] }, p1/Z, [x6, x8, LSL #2]
    KAI_ASM_INST(0xe08804a6)  // ld1w { za1h.s[x12, #2] }, p1/Z, [x5, x8, LSL #2]
    KAI_ASM_INST(0xe0a704c7)  // st1w { za1h.s[x12, #3] }, p1/Z, [x6, x7, LSL #2]
    KAI_ASM_INST(0xe08704a7)  // ld1w { za1h.s[x12, #3] }, p1/Z, [x5, x7, LSL #2]
    KAI_ASM_INST(0xe0bf0488)  // st1w { za2h.s[x12] }, p1/Z, [x4, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0468)  // ld1w { za2h.s[x12] }, p1/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a90489)  // st1w { za2h.s[x12, #1] }, p1/Z, [x4, x9, LSL #2]
    KAI_ASM_INST(0xe0890469)  // ld1w { za2h.s[x12, #1] }, p1/Z, [x3, x9, LSL #2]
    KAI_ASM_INST(0xe0a8048a)  // st1w { za2h.s[x12, #2] }, p1/Z, [x4, x8, LSL #2]
    KAI_ASM_INST(0xe088046a)  // ld1w { za2h.s[x12, #2] }, p1/Z, [x3, x8, LSL #2]
    KAI_ASM_INST(0xe0a7048b)  // st1w { za2h.s[x12, #3] }, p1/Z, [x4, x7, LSL #2]
    KAI_ASM_INST(0xe087046b)  // ld1w { za2h.s[x12, #3] }, p1/Z, [x3, x7, LSL #2]
    KAI_ASM_INST(0xe0bf044c)  // st1w { za3h.s[x12] }, p1/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f042c)  // ld1w { za3h.s[x12] }, p1/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a9044d)  // st1w { za3h.s[x12, #1] }, p1/Z, [x2, x9, LSL #2]
    KAI_ASM_INST(0xe089042d)  // ld1w { za3h.s[x12, #1] }, p1/Z, [x1, x9, LSL #2]
    KAI_ASM_INST(0xe0a8044e)  // st1w { za3h.s[x12, #2] }, p1/Z, [x2, x8, LSL #2]
    KAI_ASM_INST(0xe088042e)  // ld1w { za3h.s[x12, #2] }, p1/Z, [x1, x8, LSL #2]
    KAI_ASM_INST(0xe0a7044f)  // st1w { za3h.s[x12, #3] }, p1/Z, [x2, x7, LSL #2]
    KAI_ASM_INST(0xe087042f)  // ld1w { za3h.s[x12, #3] }, p1/Z, [x1, x7, LSL #2]
    add x12, x12, #0x4
    cmp x12, x10
    blt label_12
    b label_55
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xe0bf06c0)  // st1w { za0h.s[x12] }, p1/Z, [x22, XZR, LSL #2]
    addvl x3, x22, #4
    addvl x2, x22, #8
    KAI_ASM_INST(0xe0a606c1)  // st1w { za0h.s[x12, #1] }, p1/Z, [x22, x6, LSL #2]
    addvl x1, x22, #12
    KAI_ASM_INST(0xe0a506c2)  // st1w { za0h.s[x12, #2] }, p1/Z, [x22, x5, LSL #2]
    KAI_ASM_INST(0xe0a406c3)  // st1w { za0h.s[x12, #3] }, p1/Z, [x22, x4, LSL #2]
    addvl x22, x22, #16
    KAI_ASM_INST(0xe0bf0464)  // st1w { za1h.s[x12] }, p1/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a60465)  // st1w { za1h.s[x12, #1] }, p1/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0a50466)  // st1w { za1h.s[x12, #2] }, p1/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe0a40467)  // st1w { za1h.s[x12, #3] }, p1/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe0bf0448)  // st1w { za2h.s[x12] }, p1/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe0a60449)  // st1w { za2h.s[x12, #1] }, p1/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe0a5044a)  // st1w { za2h.s[x12, #2] }, p1/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe0a4044b)  // st1w { za2h.s[x12, #3] }, p1/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe0bf042c)  // st1w { za3h.s[x12] }, p1/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a6042d)  // st1w { za3h.s[x12, #1] }, p1/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0a5042e)  // st1w { za3h.s[x12, #2] }, p1/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0a4042f)  // st1w { za3h.s[x12, #3] }, p1/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_14
    b label_55
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x17, x19
    ldr x6, [x0, #0x58]
    add x8, x8, x13, LSL #2  // C += n
    madd x8, x19, x6, x8  // C += m * ldc
    tbnz x24, #3, label_34
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x4
    mov z20.s, #0
    KAI_ASM_INST(0x8540c439)  // ld1rw { z25.s }, p1/Z, [x1]
    cbz x2, label_16
    add x2, x2, x13, LSL #2
    add x1, x0, #0x94
    ld1w { z20.s }, p0/Z, [x2]
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z20.s, z20.s, z16.s
KAI_ASM_LABEL(label_16)  // Store to output array: No beta: no late bias
    cmp x7, x4
    add x2, x0, #0xa8
    csel x3, x7, x4, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c458)  // ld1rw { z24.s }, p1/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540c437)  // ld1rw { z23.s }, p1/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_18
KAI_ASM_LABEL(label_17)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0820413)  // mova z19.s, p1/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820432)  // mova z18.s, p1/M, za0h.s[x12, #1]
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc0820451)  // mova z17.s, p1/M, za0h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc0820470)  // mova z16.s, p1/M, za0h.s[x12, #3]
    scvtf z17.s, p1/m, z17.s
    add x12, x12, #0x4
    scvtf z16.s, p1/m, z16.s
    cmp x12, x2, LSL #2
    fmad z19.s, p1/M, z25.s, z20.s
    fmad z18.s, p1/M, z25.s, z20.s
    fmad z17.s, p1/M, z25.s, z20.s
    fmad z16.s, p1/M, z25.s, z20.s
    fmin z19.s, p1/M, z19.s, z23.s
    fmin z18.s, p1/M, z18.s, z23.s
    fmin z17.s, p1/M, z17.s, z23.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z19.s, p1/M, z19.s, z24.s
    fmax z18.s, p1/M, z18.s, z24.s
    fmax z17.s, p1/M, z17.s, z24.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z19.s }, p0, [x8]
    add x8, x8, x6
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_17
KAI_ASM_LABEL(label_18)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_20
    KAI_ASM_INST(0xc0820412)  // mova z18.s, p1/M, za0h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820431)  // mova z17.s, p1/M, za0h.s[x12, #1]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc0820450)  // mova z16.s, p1/M, za0h.s[x12, #2]
    scvtf z17.s, p1/m, z17.s
    scvtf z16.s, p1/m, z16.s
    fmad z18.s, p1/M, z25.s, z20.s
    fmad z17.s, p1/M, z25.s, z20.s
    fmad z16.s, p1/M, z25.s, z20.s
    fmin z18.s, p1/M, z18.s, z23.s
    fmin z17.s, p1/M, z17.s, z23.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z18.s, p1/M, z18.s, z24.s
    fmax z17.s, p1/M, z17.s, z24.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_20
    subs x1, x1, #0x1
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_20
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_20)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_33
    cmp x7, x4
    mov x12, #0
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_22
KAI_ASM_LABEL(label_21)  // Store to output array: No beta: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0820493)  // mova z19.s, p1/M, za1h.s[x12]
    KAI_ASM_INST(0xc08204b2)  // mova z18.s, p1/M, za1h.s[x12, #1]
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc08204d1)  // mova z17.s, p1/M, za1h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc08204f0)  // mova z16.s, p1/M, za1h.s[x12, #3]
    scvtf z17.s, p1/m, z17.s
    add x12, x12, #0x4
    scvtf z16.s, p1/m, z16.s
    cmp x12, x2, LSL #2
    fmad z19.s, p1/M, z25.s, z20.s
    fmad z18.s, p1/M, z25.s, z20.s
    fmad z17.s, p1/M, z25.s, z20.s
    fmad z16.s, p1/M, z25.s, z20.s
    fmin z19.s, p1/M, z19.s, z23.s
    fmin z18.s, p1/M, z18.s, z23.s
    fmin z17.s, p1/M, z17.s, z23.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z19.s, p1/M, z19.s, z24.s
    fmax z18.s, p1/M, z18.s, z24.s
    fmax z17.s, p1/M, z17.s, z24.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z19.s }, p0, [x8]
    add x8, x8, x6
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_21
KAI_ASM_LABEL(label_22)  // Store to output array: No beta: Accumulator row 1 Loop: Skip
    cbz x1, label_24
    KAI_ASM_INST(0xc0820492)  // mova z18.s, p1/M, za1h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc08204b1)  // mova z17.s, p1/M, za1h.s[x12, #1]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc08204d0)  // mova z16.s, p1/M, za1h.s[x12, #2]
    scvtf z17.s, p1/m, z17.s
    scvtf z16.s, p1/m, z16.s
    fmad z18.s, p1/M, z25.s, z20.s
    fmad z17.s, p1/M, z25.s, z20.s
    fmad z16.s, p1/M, z25.s, z20.s
    fmin z18.s, p1/M, z18.s, z23.s
    fmin z17.s, p1/M, z17.s, z23.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z18.s, p1/M, z18.s, z24.s
    fmax z17.s, p1/M, z17.s, z24.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_24
    subs x1, x1, #0x1
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_24
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_24)  // Store to output array: No beta: Accumulator row 1 Oddments: Skip
    subs x7, x7, x3
    beq label_33
    cmp x7, x4
    mov x12, #0
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_26
KAI_ASM_LABEL(label_25)  // Store to output array: No beta: Accumulator row 2 Loop: Repeat
    KAI_ASM_INST(0xc0820513)  // mova z19.s, p1/M, za2h.s[x12]
    KAI_ASM_INST(0xc0820532)  // mova z18.s, p1/M, za2h.s[x12, #1]
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc0820551)  // mova z17.s, p1/M, za2h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc0820570)  // mova z16.s, p1/M, za2h.s[x12, #3]
    scvtf z17.s, p1/m, z17.s
    add x12, x12, #0x4
    scvtf z16.s, p1/m, z16.s
    cmp x12, x2, LSL #2
    fmad z19.s, p1/M, z25.s, z20.s
    fmad z18.s, p1/M, z25.s, z20.s
    fmad z17.s, p1/M, z25.s, z20.s
    fmad z16.s, p1/M, z25.s, z20.s
    fmin z19.s, p1/M, z19.s, z23.s
    fmin z18.s, p1/M, z18.s, z23.s
    fmin z17.s, p1/M, z17.s, z23.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z19.s, p1/M, z19.s, z24.s
    fmax z18.s, p1/M, z18.s, z24.s
    fmax z17.s, p1/M, z17.s, z24.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z19.s }, p0, [x8]
    add x8, x8, x6
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_25
KAI_ASM_LABEL(label_26)  // Store to output array: No beta: Accumulator row 2 Loop: Skip
    cbz x1, label_28
    KAI_ASM_INST(0xc0820512)  // mova z18.s, p1/M, za2h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820531)  // mova z17.s, p1/M, za2h.s[x12, #1]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc0820550)  // mova z16.s, p1/M, za2h.s[x12, #2]
    scvtf z17.s, p1/m, z17.s
    scvtf z16.s, p1/m, z16.s
    fmad z18.s, p1/M, z25.s, z20.s
    fmad z17.s, p1/M, z25.s, z20.s
    fmad z16.s, p1/M, z25.s, z20.s
    fmin z18.s, p1/M, z18.s, z23.s
    fmin z17.s, p1/M, z17.s, z23.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z18.s, p1/M, z18.s, z24.s
    fmax z17.s, p1/M, z17.s, z24.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_28
    subs x1, x1, #0x1
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_28
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_28)  // Store to output array: No beta: Accumulator row 2 Oddments: Skip
    subs x7, x7, x3
    beq label_33
    cmp x7, x4
    mov x12, #0
    csel x1, x7, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_30
KAI_ASM_LABEL(label_29)  // Store to output array: No beta: Accumulator row 3 Loop: Repeat
    KAI_ASM_INST(0xc0820593)  // mova z19.s, p1/M, za3h.s[x12]
    KAI_ASM_INST(0xc08205b2)  // mova z18.s, p1/M, za3h.s[x12, #1]
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc08205d1)  // mova z17.s, p1/M, za3h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc08205f0)  // mova z16.s, p1/M, za3h.s[x12, #3]
    scvtf z17.s, p1/m, z17.s
    add x12, x12, #0x4
    scvtf z16.s, p1/m, z16.s
    cmp x12, x2, LSL #2
    fmad z19.s, p1/M, z25.s, z20.s
    fmad z18.s, p1/M, z25.s, z20.s
    fmad z17.s, p1/M, z25.s, z20.s
    fmad z16.s, p1/M, z25.s, z20.s
    fmin z19.s, p1/M, z19.s, z23.s
    fmin z18.s, p1/M, z18.s, z23.s
    fmin z17.s, p1/M, z17.s, z23.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z19.s, p1/M, z19.s, z24.s
    fmax z18.s, p1/M, z18.s, z24.s
    fmax z17.s, p1/M, z17.s, z24.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z19.s }, p0, [x8]
    add x8, x8, x6
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_29
KAI_ASM_LABEL(label_30)  // Store to output array: No beta: Accumulator row 3 Loop: Skip
    cbz x1, label_32
    KAI_ASM_INST(0xc0820592)  // mova z18.s, p1/M, za3h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc08205b1)  // mova z17.s, p1/M, za3h.s[x12, #1]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc08205d0)  // mova z16.s, p1/M, za3h.s[x12, #2]
    scvtf z17.s, p1/m, z17.s
    scvtf z16.s, p1/m, z16.s
    fmad z18.s, p1/M, z25.s, z20.s
    fmad z17.s, p1/M, z25.s, z20.s
    fmad z16.s, p1/M, z25.s, z20.s
    fmin z18.s, p1/M, z18.s, z23.s
    fmin z17.s, p1/M, z17.s, z23.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z18.s, p1/M, z18.s, z24.s
    fmax z17.s, p1/M, z17.s, z24.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_32
    subs x1, x1, #0x1
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_32
    st1w { z16.s }, p0, [x8]
KAI_ASM_LABEL(label_32)  // Store to output array: No beta: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_33)  // Store to output array: No beta: No more blocks
    b label_53
KAI_ASM_LABEL(label_34)  // Store to output array: No beta: Skip
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x5
    mov z22.s, #0
    KAI_ASM_INST(0x8540c439)  // ld1rw { z25.s }, p1/Z, [x1]
    cbz x2, label_35
    add x2, x2, x13, LSL #2
    add x1, x0, #0x94
    ld1w { z22.s }, p0/Z, [x2]
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z22.s, z22.s, z16.s
KAI_ASM_LABEL(label_35)  // Store to output array: no late bias
    cmp x7, x5
    add x1, x0, #0x94
    csel x4, x7, x5, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c435)  // ld1rw { z21.s }, p1/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c478)  // ld1rw { z24.s }, p1/Z, [x3]
    KAI_ASM_INST(0x8540c437)  // ld1rw { z23.s }, p1/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_37
KAI_ASM_LABEL(label_36)  // Store to output array: Accumulator row 0 Loop: Repeat
    ld1w { z16.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820414)  // mova z20.s, p1/M, za0h.s[x12]
    scvtf z20.s, p1/m, z20.s
    KAI_ASM_INST(0xc0820433)  // mova z19.s, p1/M, za0h.s[x12, #1]
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc0820452)  // mova z18.s, p1/M, za0h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc0820471)  // mova z17.s, p1/M, za0h.s[x12, #3]
    add x12, x12, #0x4
    scvtf z17.s, p1/m, z17.s
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z25.s, z22.s
    fmad z19.s, p1/M, z25.s, z22.s
    fmad z18.s, p1/M, z25.s, z22.s
    fmad z17.s, p1/M, z25.s, z22.s
    fmad z16.s, p1/M, z21.s, z20.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z19.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z18.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z17.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_36
KAI_ASM_LABEL(label_37)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_39
    ld1w { z16.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820413)  // mova z19.s, p1/M, za0h.s[x12]
    subs x1, x1, #0x1
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc0820432)  // mova z18.s, p1/M, za0h.s[x12, #1]
    KAI_ASM_INST(0xc0820451)  // mova z17.s, p1/M, za0h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    scvtf z17.s, p1/m, z17.s
    fmad z19.s, p1/M, z25.s, z22.s
    fmad z18.s, p1/M, z25.s, z22.s
    fmad z17.s, p1/M, z25.s, z22.s
    fmad z16.s, p1/M, z21.s, z19.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_39
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z21.s, z18.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_39
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z17.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_39)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_52
    cmp x7, x5
    mov x12, #0
    csel x3, x7, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_41
KAI_ASM_LABEL(label_40)  // Store to output array: Accumulator row 1 Loop: Repeat
    ld1w { z16.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820494)  // mova z20.s, p1/M, za1h.s[x12]
    scvtf z20.s, p1/m, z20.s
    KAI_ASM_INST(0xc08204b3)  // mova z19.s, p1/M, za1h.s[x12, #1]
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc08204d2)  // mova z18.s, p1/M, za1h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc08204f1)  // mova z17.s, p1/M, za1h.s[x12, #3]
    add x12, x12, #0x4
    scvtf z17.s, p1/m, z17.s
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z25.s, z22.s
    fmad z19.s, p1/M, z25.s, z22.s
    fmad z18.s, p1/M, z25.s, z22.s
    fmad z17.s, p1/M, z25.s, z22.s
    fmad z16.s, p1/M, z21.s, z20.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z19.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z18.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z17.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_40
KAI_ASM_LABEL(label_41)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_43
    ld1w { z16.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820493)  // mova z19.s, p1/M, za1h.s[x12]
    subs x1, x1, #0x1
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc08204b2)  // mova z18.s, p1/M, za1h.s[x12, #1]
    KAI_ASM_INST(0xc08204d1)  // mova z17.s, p1/M, za1h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    scvtf z17.s, p1/m, z17.s
    fmad z19.s, p1/M, z25.s, z22.s
    fmad z18.s, p1/M, z25.s, z22.s
    fmad z17.s, p1/M, z25.s, z22.s
    fmad z16.s, p1/M, z21.s, z19.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_43
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z21.s, z18.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_43
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z17.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_43)  // Store to output array: Accumulator row 1 Oddments: Skip
    subs x7, x7, x3
    beq label_52
    cmp x7, x5
    mov x12, #0
    csel x3, x7, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_45
KAI_ASM_LABEL(label_44)  // Store to output array: Accumulator row 2 Loop: Repeat
    ld1w { z16.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820514)  // mova z20.s, p1/M, za2h.s[x12]
    scvtf z20.s, p1/m, z20.s
    KAI_ASM_INST(0xc0820533)  // mova z19.s, p1/M, za2h.s[x12, #1]
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc0820552)  // mova z18.s, p1/M, za2h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc0820571)  // mova z17.s, p1/M, za2h.s[x12, #3]
    add x12, x12, #0x4
    scvtf z17.s, p1/m, z17.s
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z25.s, z22.s
    fmad z19.s, p1/M, z25.s, z22.s
    fmad z18.s, p1/M, z25.s, z22.s
    fmad z17.s, p1/M, z25.s, z22.s
    fmad z16.s, p1/M, z21.s, z20.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z19.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z18.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z17.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_44
KAI_ASM_LABEL(label_45)  // Store to output array: Accumulator row 2 Loop: Skip
    cbz x1, label_47
    ld1w { z16.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820513)  // mova z19.s, p1/M, za2h.s[x12]
    subs x1, x1, #0x1
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc0820532)  // mova z18.s, p1/M, za2h.s[x12, #1]
    KAI_ASM_INST(0xc0820551)  // mova z17.s, p1/M, za2h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    scvtf z17.s, p1/m, z17.s
    fmad z19.s, p1/M, z25.s, z22.s
    fmad z18.s, p1/M, z25.s, z22.s
    fmad z17.s, p1/M, z25.s, z22.s
    fmad z16.s, p1/M, z21.s, z19.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_47
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z21.s, z18.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_47
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z17.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_47)  // Store to output array: Accumulator row 2 Oddments: Skip
    subs x7, x7, x3
    beq label_52
    cmp x7, x5
    mov x12, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_49
KAI_ASM_LABEL(label_48)  // Store to output array: Accumulator row 3 Loop: Repeat
    ld1w { z16.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820594)  // mova z20.s, p1/M, za3h.s[x12]
    scvtf z20.s, p1/m, z20.s
    KAI_ASM_INST(0xc08205b3)  // mova z19.s, p1/M, za3h.s[x12, #1]
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc08205d2)  // mova z18.s, p1/M, za3h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    KAI_ASM_INST(0xc08205f1)  // mova z17.s, p1/M, za3h.s[x12, #3]
    add x12, x12, #0x4
    scvtf z17.s, p1/m, z17.s
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z25.s, z22.s
    fmad z19.s, p1/M, z25.s, z22.s
    fmad z18.s, p1/M, z25.s, z22.s
    fmad z17.s, p1/M, z25.s, z22.s
    fmad z16.s, p1/M, z21.s, z20.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z19.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z18.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z17.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_48
KAI_ASM_LABEL(label_49)  // Store to output array: Accumulator row 3 Loop: Skip
    cbz x1, label_51
    ld1w { z16.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820593)  // mova z19.s, p1/M, za3h.s[x12]
    subs x1, x1, #0x1
    scvtf z19.s, p1/m, z19.s
    KAI_ASM_INST(0xc08205b2)  // mova z18.s, p1/M, za3h.s[x12, #1]
    KAI_ASM_INST(0xc08205d1)  // mova z17.s, p1/M, za3h.s[x12, #2]
    scvtf z18.s, p1/m, z18.s
    scvtf z17.s, p1/m, z17.s
    fmad z19.s, p1/M, z25.s, z22.s
    fmad z18.s, p1/M, z25.s, z22.s
    fmad z17.s, p1/M, z25.s, z22.s
    fmad z16.s, p1/M, z21.s, z19.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_51
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z21.s, z18.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_51
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z21.s, z17.s
    fmin z16.s, p1/M, z16.s, z23.s
    fmax z16.s, p1/M, z16.s, z24.s
    st1w { z16.s }, p0, [x8]
KAI_ASM_LABEL(label_51)  // Store to output array: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_52)  // Store to output array: No more blocks
KAI_ASM_LABEL(label_53)  // Store to output array: End
    tbz x24, #0, label_55
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_54)  // Store to output array: Refill accumulators: Loop
    addvl x3, x23, #4
    addvl x2, x23, #8
    KAI_ASM_INST(0xe09f06e0)  // ld1w { za0h.s[x12] }, p1/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f0464)  // ld1w { za1h.s[x12] }, p1/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0448)  // ld1w { za2h.s[x12] }, p1/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f042c)  // ld1w { za3h.s[x12] }, p1/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe08606e1)  // ld1w { za0h.s[x12, #1] }, p1/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0860465)  // ld1w { za1h.s[x12, #1] }, p1/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0860449)  // ld1w { za2h.s[x12, #1] }, p1/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086042d)  // ld1w { za3h.s[x12, #1] }, p1/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe08506e2)  // ld1w { za0h.s[x12, #2] }, p1/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0850466)  // ld1w { za1h.s[x12, #2] }, p1/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085044a)  // ld1w { za2h.s[x12, #2] }, p1/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085042e)  // ld1w { za3h.s[x12, #2] }, p1/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe08406e3)  // ld1w { za0h.s[x12, #3] }, p1/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0840467)  // ld1w { za1h.s[x12, #3] }, p1/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084044b)  // ld1w { za2h.s[x12, #3] }, p1/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084042f)  // ld1w { za3h.s[x12, #3] }, p1/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_54
KAI_ASM_LABEL(label_55)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)

    KAI_ASM_END
