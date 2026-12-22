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

    KAI_ASM_CODE(sme_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)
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
    ptrue p4.b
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
    KAI_ASM_INST(0xe09f12e0)  // ld1w { za0h.s[x12] }, p4/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f1064)  // ld1w { za1h.s[x12] }, p4/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f1048)  // ld1w { za2h.s[x12] }, p4/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f102c)  // ld1w { za3h.s[x12] }, p4/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe08612e1)  // ld1w { za0h.s[x12, #1] }, p4/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0861065)  // ld1w { za1h.s[x12, #1] }, p4/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0861049)  // ld1w { za2h.s[x12, #1] }, p4/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086102d)  // ld1w { za3h.s[x12, #1] }, p4/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe08512e2)  // ld1w { za0h.s[x12, #2] }, p4/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0851066)  // ld1w { za1h.s[x12, #2] }, p4/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085104a)  // ld1w { za2h.s[x12, #2] }, p4/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085102e)  // ld1w { za3h.s[x12, #2] }, p4/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe08412e3)  // ld1w { za0h.s[x12, #3] }, p4/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0841067)  // ld1w { za1h.s[x12, #3] }, p4/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084104b)  // ld1w { za2h.s[x12, #3] }, p4/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084102f)  // ld1w { za3h.s[x12, #3] }, p4/Z, [x1, x4, LSL #2]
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
    whilelt p3.s, x13, x16
    incw x1
    mov x11, x15
    whilelt p2.s, x1, x16
    incw x1
    whilelt p1.s, x1, x16
    incw x1
    whilelt p0.s, x1, x16
    tbnz x24, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    add x1, x1, x13, LSL #2
    ld1w { z19.s }, p3/Z, [x1]
    ld1w { z18.s }, p2/Z, [x1, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x1, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x1, #3, MUL VL]
    KAI_ASM_INST(0xc0909260)  // addha za0.s, p4/M, p4/M, z19.s
    KAI_ASM_INST(0xc0909241)  // addha za1.s, p4/M, p4/M, z18.s
    KAI_ASM_INST(0xc0909222)  // addha za2.s, p4/M, p4/M, z17.s
    KAI_ASM_INST(0xc0909203)  // addha za3.s, p4/M, p4/M, z16.s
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
    ld1b { z3.b }, p4/Z, [x11]
    subs x4, x4, #0x1
    ld1b { z2.b }, p4/Z, [x11, #1, MUL VL]
    ld1b { z1.b }, p4/Z, [x11, #2, MUL VL]
    ld1b { z0.b }, p4/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1b { z31.b }, p4/Z, [x14]
    ld1b { z30.b }, p4/Z, [x14, #1, MUL VL]
    ld1b { z29.b }, p4/Z, [x14, #2, MUL VL]
    ld1b { z28.b }, p4/Z, [x14, #3, MUL VL]
    ld1b { z27.b }, p4/Z, [x14, #4, MUL VL]
    ld1b { z26.b }, p4/Z, [x14, #5, MUL VL]
    ld1b { z25.b }, p4/Z, [x14, #6, MUL VL]
    ld1b { z24.b }, p4/Z, [x14, #7, MUL VL]
    addvl x14, x14, #16
    ld1b { z23.b }, p4/Z, [x2]
    ld1b { z22.b }, p4/Z, [x2, #1, MUL VL]
    ld1b { z21.b }, p4/Z, [x2, #2, MUL VL]
    ld1b { z20.b }, p4/Z, [x2, #3, MUL VL]
    ld1b { z19.b }, p4/Z, [x1]
    ld1b { z18.b }, p4/Z, [x1, #1, MUL VL]
    ld1b { z17.b }, p4/Z, [x1, #2, MUL VL]
    ld1b { z16.b }, p4/Z, [x1, #3, MUL VL]
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa09f9060)  // smopa za0.s, p4/M, p4/M, z3.b, z31.b
    addvl x2, x14, #8
    addvl x1, x14, #12
    ld1b { z31.b }, p4/Z, [x14]
    KAI_ASM_INST(0xa09e9061)  // smopa za1.s, p4/M, p4/M, z3.b, z30.b
    subs x4, x4, #0x1
    ld1b { z30.b }, p4/Z, [x14, #1, MUL VL]
    KAI_ASM_INST(0xa09d9062)  // smopa za2.s, p4/M, p4/M, z3.b, z29.b
    ld1b { z29.b }, p4/Z, [x14, #2, MUL VL]
    KAI_ASM_INST(0xa09c9063)  // smopa za3.s, p4/M, p4/M, z3.b, z28.b
    ld1b { z3.b }, p4/Z, [x11]
    KAI_ASM_INST(0xa09b9040)  // smopa za0.s, p4/M, p4/M, z2.b, z27.b
    ld1b { z28.b }, p4/Z, [x14, #3, MUL VL]
    KAI_ASM_INST(0xa09a9041)  // smopa za1.s, p4/M, p4/M, z2.b, z26.b
    ld1b { z27.b }, p4/Z, [x14, #4, MUL VL]
    KAI_ASM_INST(0xa0999042)  // smopa za2.s, p4/M, p4/M, z2.b, z25.b
    ld1b { z26.b }, p4/Z, [x14, #5, MUL VL]
    KAI_ASM_INST(0xa0989043)  // smopa za3.s, p4/M, p4/M, z2.b, z24.b
    ld1b { z2.b }, p4/Z, [x11, #1, MUL VL]
    KAI_ASM_INST(0xa0979020)  // smopa za0.s, p4/M, p4/M, z1.b, z23.b
    ld1b { z25.b }, p4/Z, [x14, #6, MUL VL]
    KAI_ASM_INST(0xa0969021)  // smopa za1.s, p4/M, p4/M, z1.b, z22.b
    ld1b { z24.b }, p4/Z, [x14, #7, MUL VL]
    addvl x14, x14, #16
    KAI_ASM_INST(0xa0959022)  // smopa za2.s, p4/M, p4/M, z1.b, z21.b
    ld1b { z23.b }, p4/Z, [x2]
    KAI_ASM_INST(0xa0949023)  // smopa za3.s, p4/M, p4/M, z1.b, z20.b
    ld1b { z1.b }, p4/Z, [x11, #2, MUL VL]
    KAI_ASM_INST(0xa0939000)  // smopa za0.s, p4/M, p4/M, z0.b, z19.b
    ld1b { z22.b }, p4/Z, [x2, #1, MUL VL]
    KAI_ASM_INST(0xa0929001)  // smopa za1.s, p4/M, p4/M, z0.b, z18.b
    ld1b { z21.b }, p4/Z, [x2, #2, MUL VL]
    KAI_ASM_INST(0xa0919002)  // smopa za2.s, p4/M, p4/M, z0.b, z17.b
    ld1b { z20.b }, p4/Z, [x2, #3, MUL VL]
    KAI_ASM_INST(0xa0909003)  // smopa za3.s, p4/M, p4/M, z0.b, z16.b
    ld1b { z0.b }, p4/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1b { z19.b }, p4/Z, [x1]
    ld1b { z18.b }, p4/Z, [x1, #1, MUL VL]
    ld1b { z17.b }, p4/Z, [x1, #2, MUL VL]
    ld1b { z16.b }, p4/Z, [x1, #3, MUL VL]
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa09f9060)  // smopa za0.s, p4/M, p4/M, z3.b, z31.b
    KAI_ASM_INST(0xa09e9061)  // smopa za1.s, p4/M, p4/M, z3.b, z30.b
    KAI_ASM_INST(0xa09d9062)  // smopa za2.s, p4/M, p4/M, z3.b, z29.b
    KAI_ASM_INST(0xa09c9063)  // smopa za3.s, p4/M, p4/M, z3.b, z28.b
    KAI_ASM_INST(0xa09b9040)  // smopa za0.s, p4/M, p4/M, z2.b, z27.b
    KAI_ASM_INST(0xa09a9041)  // smopa za1.s, p4/M, p4/M, z2.b, z26.b
    KAI_ASM_INST(0xa0999042)  // smopa za2.s, p4/M, p4/M, z2.b, z25.b
    KAI_ASM_INST(0xa0989043)  // smopa za3.s, p4/M, p4/M, z2.b, z24.b
    KAI_ASM_INST(0xa0979020)  // smopa za0.s, p4/M, p4/M, z1.b, z23.b
    KAI_ASM_INST(0xa0969021)  // smopa za1.s, p4/M, p4/M, z1.b, z22.b
    KAI_ASM_INST(0xa0959022)  // smopa za2.s, p4/M, p4/M, z1.b, z21.b
    KAI_ASM_INST(0xa0949023)  // smopa za3.s, p4/M, p4/M, z1.b, z20.b
    KAI_ASM_INST(0xa0939000)  // smopa za0.s, p4/M, p4/M, z0.b, z19.b
    KAI_ASM_INST(0xa0929001)  // smopa za1.s, p4/M, p4/M, z0.b, z18.b
    KAI_ASM_INST(0xa0919002)  // smopa za2.s, p4/M, p4/M, z0.b, z17.b
    KAI_ASM_INST(0xa0909003)  // smopa za3.s, p4/M, p4/M, z0.b, z16.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x3, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1b { z20.b }, p4/Z, [x11]
    subs x3, x3, #0x1
    addvl x11, x11, #1
    ld1b { z19.b }, p4/Z, [x14]
    ld1b { z18.b }, p4/Z, [x14, #1, MUL VL]
    ld1b { z17.b }, p4/Z, [x14, #2, MUL VL]
    ld1b { z16.b }, p4/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    KAI_ASM_INST(0xa0939280)  // smopa za0.s, p4/M, p4/M, z20.b, z19.b
    KAI_ASM_INST(0xa0929281)  // smopa za1.s, p4/M, p4/M, z20.b, z18.b
    KAI_ASM_INST(0xa0919282)  // smopa za2.s, p4/M, p4/M, z20.b, z17.b
    KAI_ASM_INST(0xa0909283)  // smopa za3.s, p4/M, p4/M, z20.b, z16.b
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
    KAI_ASM_INST(0xe0bf12c0)  // st1w { za0h.s[x12] }, p4/Z, [x22, XZR, LSL #2]
    KAI_ASM_INST(0xe09f12e0)  // ld1w { za0h.s[x12] }, p4/Z, [x23, XZR, LSL #2]
    addvl x6, x22, #4
    addvl x5, x23, #4
    KAI_ASM_INST(0xe0a912c1)  // st1w { za0h.s[x12, #1] }, p4/Z, [x22, x9, LSL #2]
    KAI_ASM_INST(0xe08912e1)  // ld1w { za0h.s[x12, #1] }, p4/Z, [x23, x9, LSL #2]
    addvl x4, x22, #8
    addvl x3, x23, #8
    KAI_ASM_INST(0xe0a812c2)  // st1w { za0h.s[x12, #2] }, p4/Z, [x22, x8, LSL #2]
    KAI_ASM_INST(0xe08812e2)  // ld1w { za0h.s[x12, #2] }, p4/Z, [x23, x8, LSL #2]
    addvl x2, x22, #12
    addvl x1, x23, #12
    KAI_ASM_INST(0xe0a712c3)  // st1w { za0h.s[x12, #3] }, p4/Z, [x22, x7, LSL #2]
    KAI_ASM_INST(0xe08712e3)  // ld1w { za0h.s[x12, #3] }, p4/Z, [x23, x7, LSL #2]
    addvl x22, x22, #16
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0bf10c4)  // st1w { za1h.s[x12] }, p4/Z, [x6, XZR, LSL #2]
    KAI_ASM_INST(0xe09f10a4)  // ld1w { za1h.s[x12] }, p4/Z, [x5, XZR, LSL #2]
    KAI_ASM_INST(0xe0a910c5)  // st1w { za1h.s[x12, #1] }, p4/Z, [x6, x9, LSL #2]
    KAI_ASM_INST(0xe08910a5)  // ld1w { za1h.s[x12, #1] }, p4/Z, [x5, x9, LSL #2]
    KAI_ASM_INST(0xe0a810c6)  // st1w { za1h.s[x12, #2] }, p4/Z, [x6, x8, LSL #2]
    KAI_ASM_INST(0xe08810a6)  // ld1w { za1h.s[x12, #2] }, p4/Z, [x5, x8, LSL #2]
    KAI_ASM_INST(0xe0a710c7)  // st1w { za1h.s[x12, #3] }, p4/Z, [x6, x7, LSL #2]
    KAI_ASM_INST(0xe08710a7)  // ld1w { za1h.s[x12, #3] }, p4/Z, [x5, x7, LSL #2]
    KAI_ASM_INST(0xe0bf1088)  // st1w { za2h.s[x12] }, p4/Z, [x4, XZR, LSL #2]
    KAI_ASM_INST(0xe09f1068)  // ld1w { za2h.s[x12] }, p4/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a91089)  // st1w { za2h.s[x12, #1] }, p4/Z, [x4, x9, LSL #2]
    KAI_ASM_INST(0xe0891069)  // ld1w { za2h.s[x12, #1] }, p4/Z, [x3, x9, LSL #2]
    KAI_ASM_INST(0xe0a8108a)  // st1w { za2h.s[x12, #2] }, p4/Z, [x4, x8, LSL #2]
    KAI_ASM_INST(0xe088106a)  // ld1w { za2h.s[x12, #2] }, p4/Z, [x3, x8, LSL #2]
    KAI_ASM_INST(0xe0a7108b)  // st1w { za2h.s[x12, #3] }, p4/Z, [x4, x7, LSL #2]
    KAI_ASM_INST(0xe087106b)  // ld1w { za2h.s[x12, #3] }, p4/Z, [x3, x7, LSL #2]
    KAI_ASM_INST(0xe0bf104c)  // st1w { za3h.s[x12] }, p4/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f102c)  // ld1w { za3h.s[x12] }, p4/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a9104d)  // st1w { za3h.s[x12, #1] }, p4/Z, [x2, x9, LSL #2]
    KAI_ASM_INST(0xe089102d)  // ld1w { za3h.s[x12, #1] }, p4/Z, [x1, x9, LSL #2]
    KAI_ASM_INST(0xe0a8104e)  // st1w { za3h.s[x12, #2] }, p4/Z, [x2, x8, LSL #2]
    KAI_ASM_INST(0xe088102e)  // ld1w { za3h.s[x12, #2] }, p4/Z, [x1, x8, LSL #2]
    KAI_ASM_INST(0xe0a7104f)  // st1w { za3h.s[x12, #3] }, p4/Z, [x2, x7, LSL #2]
    KAI_ASM_INST(0xe087102f)  // ld1w { za3h.s[x12, #3] }, p4/Z, [x1, x7, LSL #2]
    add x12, x12, #0x4
    cmp x12, x10
    blt label_12
    b label_31
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xe0bf12c0)  // st1w { za0h.s[x12] }, p4/Z, [x22, XZR, LSL #2]
    addvl x3, x22, #4
    addvl x2, x22, #8
    KAI_ASM_INST(0xe0a612c1)  // st1w { za0h.s[x12, #1] }, p4/Z, [x22, x6, LSL #2]
    addvl x1, x22, #12
    KAI_ASM_INST(0xe0a512c2)  // st1w { za0h.s[x12, #2] }, p4/Z, [x22, x5, LSL #2]
    KAI_ASM_INST(0xe0a412c3)  // st1w { za0h.s[x12, #3] }, p4/Z, [x22, x4, LSL #2]
    addvl x22, x22, #16
    KAI_ASM_INST(0xe0bf1064)  // st1w { za1h.s[x12] }, p4/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a61065)  // st1w { za1h.s[x12, #1] }, p4/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0a51066)  // st1w { za1h.s[x12, #2] }, p4/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe0a41067)  // st1w { za1h.s[x12, #3] }, p4/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe0bf1048)  // st1w { za2h.s[x12] }, p4/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe0a61049)  // st1w { za2h.s[x12, #1] }, p4/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe0a5104a)  // st1w { za2h.s[x12, #2] }, p4/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe0a4104b)  // st1w { za2h.s[x12, #3] }, p4/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe0bf102c)  // st1w { za3h.s[x12] }, p4/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a6102d)  // st1w { za3h.s[x12, #1] }, p4/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0a5102e)  // st1w { za3h.s[x12, #2] }, p4/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0a4102f)  // st1w { za3h.s[x12, #3] }, p4/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_14
    b label_31
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x6, [x0, #0x50]
    sub x4, x17, x19
    ldr x5, [x0, #0x58]
    add x6, x6, x13, LSL #2  // C += n
    madd x6, x19, x5, x6  // C += m * ldc
    tbnz x24, #3, label_22
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x3
    mov z3.s, #0
    KAI_ASM_INST(0x8540d029)  // ld1rw { z9.s }, p4/Z, [x1]
    mov z2.s, #0
    mov z1.s, #0
    mov z0.s, #0
    cbz x2, label_16
    add x2, x2, x13, LSL #2
    add x1, x0, #0x94
    ld1w { z3.s }, p3/Z, [x2]
    ld1w { z2.s }, p2/Z, [x2, #1, MUL VL]
    ld1w { z1.s }, p1/Z, [x2, #2, MUL VL]
    ld1w { z0.s }, p0/Z, [x2, #3, MUL VL]
    KAI_ASM_INST(0x8540d030)  // ld1rw { z16.s }, p4/Z, [x1]
    fmul z3.s, z3.s, z16.s
    fmul z2.s, z2.s, z16.s
    fmul z1.s, z1.s, z16.s
    fmul z0.s, z0.s, z16.s
KAI_ASM_LABEL(label_16)  // Store to output array: No beta: no late bias
    cmp x4, x3
    add x2, x0, #0xa8
    csel x3, x4, x3, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540d048)  // ld1rw { z8.s }, p4/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540d027)  // ld1rw { z7.s }, p4/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_18
KAI_ASM_LABEL(label_17)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc082101f)  // mova z31.s, p4/M, za0h.s[x12]
    KAI_ASM_INST(0xc082109e)  // mova z30.s, p4/M, za1h.s[x12]
    scvtf z31.s, p4/m, z31.s
    KAI_ASM_INST(0xc082111d)  // mova z29.s, p4/M, za2h.s[x12]
    scvtf z30.s, p4/m, z30.s
    KAI_ASM_INST(0xc082119c)  // mova z28.s, p4/M, za3h.s[x12]
    scvtf z29.s, p4/m, z29.s
    KAI_ASM_INST(0xc082103b)  // mova z27.s, p4/M, za0h.s[x12, #1]
    scvtf z28.s, p4/m, z28.s
    KAI_ASM_INST(0xc08210ba)  // mova z26.s, p4/M, za1h.s[x12, #1]
    scvtf z27.s, p4/m, z27.s
    KAI_ASM_INST(0xc0821139)  // mova z25.s, p4/M, za2h.s[x12, #1]
    scvtf z26.s, p4/m, z26.s
    KAI_ASM_INST(0xc08211b8)  // mova z24.s, p4/M, za3h.s[x12, #1]
    scvtf z25.s, p4/m, z25.s
    fmad z31.s, p4/M, z9.s, z3.s
    KAI_ASM_INST(0xc0821057)  // mova z23.s, p4/M, za0h.s[x12, #2]
    scvtf z24.s, p4/m, z24.s
    fmad z30.s, p4/M, z9.s, z2.s
    KAI_ASM_INST(0xc08210d6)  // mova z22.s, p4/M, za1h.s[x12, #2]
    scvtf z23.s, p4/m, z23.s
    fmad z29.s, p4/M, z9.s, z1.s
    KAI_ASM_INST(0xc0821155)  // mova z21.s, p4/M, za2h.s[x12, #2]
    scvtf z22.s, p4/m, z22.s
    fmad z28.s, p4/M, z9.s, z0.s
    KAI_ASM_INST(0xc08211d4)  // mova z20.s, p4/M, za3h.s[x12, #2]
    scvtf z21.s, p4/m, z21.s
    fmad z27.s, p4/M, z9.s, z3.s
    KAI_ASM_INST(0xc0821073)  // mova z19.s, p4/M, za0h.s[x12, #3]
    scvtf z20.s, p4/m, z20.s
    fmad z26.s, p4/M, z9.s, z2.s
    KAI_ASM_INST(0xc08210f2)  // mova z18.s, p4/M, za1h.s[x12, #3]
    scvtf z19.s, p4/m, z19.s
    fmad z25.s, p4/M, z9.s, z1.s
    KAI_ASM_INST(0xc0821171)  // mova z17.s, p4/M, za2h.s[x12, #3]
    scvtf z18.s, p4/m, z18.s
    fmad z24.s, p4/M, z9.s, z0.s
    KAI_ASM_INST(0xc08211f0)  // mova z16.s, p4/M, za3h.s[x12, #3]
    scvtf z17.s, p4/m, z17.s
    fmad z23.s, p4/M, z9.s, z3.s
    add x12, x12, #0x4
    scvtf z16.s, p4/m, z16.s
    fmad z22.s, p4/M, z9.s, z2.s
    cmp x12, x2, LSL #2
    fmad z21.s, p4/M, z9.s, z1.s
    fmad z20.s, p4/M, z9.s, z0.s
    fmad z19.s, p4/M, z9.s, z3.s
    fmad z18.s, p4/M, z9.s, z2.s
    fmad z17.s, p4/M, z9.s, z1.s
    fmin z31.s, p4/M, z31.s, z7.s
    fmad z16.s, p4/M, z9.s, z0.s
    fmin z30.s, p4/M, z30.s, z7.s
    fmin z29.s, p4/M, z29.s, z7.s
    fmin z28.s, p4/M, z28.s, z7.s
    fmin z27.s, p4/M, z27.s, z7.s
    fmin z26.s, p4/M, z26.s, z7.s
    fmin z25.s, p4/M, z25.s, z7.s
    fmin z24.s, p4/M, z24.s, z7.s
    fmin z23.s, p4/M, z23.s, z7.s
    fmin z22.s, p4/M, z22.s, z7.s
    fmin z21.s, p4/M, z21.s, z7.s
    fmin z20.s, p4/M, z20.s, z7.s
    fmin z19.s, p4/M, z19.s, z7.s
    fmin z18.s, p4/M, z18.s, z7.s
    fmin z17.s, p4/M, z17.s, z7.s
    fmin z16.s, p4/M, z16.s, z7.s
    fmax z31.s, p4/M, z31.s, z8.s
    fmax z30.s, p4/M, z30.s, z8.s
    fmax z29.s, p4/M, z29.s, z8.s
    fmax z28.s, p4/M, z28.s, z8.s
    fmax z27.s, p4/M, z27.s, z8.s
    fmax z26.s, p4/M, z26.s, z8.s
    fmax z25.s, p4/M, z25.s, z8.s
    fmax z24.s, p4/M, z24.s, z8.s
    st1w { z31.s }, p3, [x6]
    fmax z23.s, p4/M, z23.s, z8.s
    fmax z22.s, p4/M, z22.s, z8.s
    st1w { z30.s }, p2, [x6, #1, MUL VL]
    fmax z21.s, p4/M, z21.s, z8.s
    fmax z20.s, p4/M, z20.s, z8.s
    st1w { z29.s }, p1, [x6, #2, MUL VL]
    fmax z19.s, p4/M, z19.s, z8.s
    fmax z18.s, p4/M, z18.s, z8.s
    st1w { z28.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    fmax z17.s, p4/M, z17.s, z8.s
    fmax z16.s, p4/M, z16.s, z8.s
    st1w { z27.s }, p3, [x6]
    st1w { z26.s }, p2, [x6, #1, MUL VL]
    st1w { z25.s }, p1, [x6, #2, MUL VL]
    st1w { z24.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    st1w { z23.s }, p3, [x6]
    st1w { z22.s }, p2, [x6, #1, MUL VL]
    st1w { z21.s }, p1, [x6, #2, MUL VL]
    st1w { z20.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    blt label_17
KAI_ASM_LABEL(label_18)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_20
    KAI_ASM_INST(0xc082101b)  // mova z27.s, p4/M, za0h.s[x12]
    KAI_ASM_INST(0xc082103a)  // mova z26.s, p4/M, za0h.s[x12, #1]
    scvtf z27.s, p4/m, z27.s
    KAI_ASM_INST(0xc0821059)  // mova z25.s, p4/M, za0h.s[x12, #2]
    scvtf z26.s, p4/m, z26.s
    KAI_ASM_INST(0xc0821098)  // mova z24.s, p4/M, za1h.s[x12]
    scvtf z25.s, p4/m, z25.s
    KAI_ASM_INST(0xc08210b7)  // mova z23.s, p4/M, za1h.s[x12, #1]
    scvtf z24.s, p4/m, z24.s
    KAI_ASM_INST(0xc08210d6)  // mova z22.s, p4/M, za1h.s[x12, #2]
    scvtf z23.s, p4/m, z23.s
    fmad z27.s, p4/M, z9.s, z3.s
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0821115)  // mova z21.s, p4/M, za2h.s[x12]
    scvtf z22.s, p4/m, z22.s
    fmad z26.s, p4/M, z9.s, z3.s
    KAI_ASM_INST(0xc0821134)  // mova z20.s, p4/M, za2h.s[x12, #1]
    scvtf z21.s, p4/m, z21.s
    fmad z25.s, p4/M, z9.s, z3.s
    KAI_ASM_INST(0xc0821153)  // mova z19.s, p4/M, za2h.s[x12, #2]
    scvtf z20.s, p4/m, z20.s
    fmad z24.s, p4/M, z9.s, z2.s
    KAI_ASM_INST(0xc0821192)  // mova z18.s, p4/M, za3h.s[x12]
    scvtf z19.s, p4/m, z19.s
    fmad z23.s, p4/M, z9.s, z2.s
    KAI_ASM_INST(0xc08211b1)  // mova z17.s, p4/M, za3h.s[x12, #1]
    scvtf z18.s, p4/m, z18.s
    fmad z22.s, p4/M, z9.s, z2.s
    KAI_ASM_INST(0xc08211d0)  // mova z16.s, p4/M, za3h.s[x12, #2]
    scvtf z17.s, p4/m, z17.s
    fmad z21.s, p4/M, z9.s, z1.s
    scvtf z16.s, p4/m, z16.s
    fmad z20.s, p4/M, z9.s, z1.s
    fmad z19.s, p4/M, z9.s, z1.s
    fmin z27.s, p4/M, z27.s, z7.s
    fmad z18.s, p4/M, z9.s, z0.s
    fmin z26.s, p4/M, z26.s, z7.s
    fmad z17.s, p4/M, z9.s, z0.s
    fmin z25.s, p4/M, z25.s, z7.s
    fmad z16.s, p4/M, z9.s, z0.s
    fmin z24.s, p4/M, z24.s, z7.s
    fmin z23.s, p4/M, z23.s, z7.s
    fmin z22.s, p4/M, z22.s, z7.s
    fmin z21.s, p4/M, z21.s, z7.s
    fmin z20.s, p4/M, z20.s, z7.s
    fmin z19.s, p4/M, z19.s, z7.s
    fmin z18.s, p4/M, z18.s, z7.s
    fmin z17.s, p4/M, z17.s, z7.s
    fmin z16.s, p4/M, z16.s, z7.s
    fmax z27.s, p4/M, z27.s, z8.s
    fmax z26.s, p4/M, z26.s, z8.s
    fmax z25.s, p4/M, z25.s, z8.s
    fmax z24.s, p4/M, z24.s, z8.s
    fmax z23.s, p4/M, z23.s, z8.s
    fmax z22.s, p4/M, z22.s, z8.s
    fmax z21.s, p4/M, z21.s, z8.s
    fmax z20.s, p4/M, z20.s, z8.s
    fmax z19.s, p4/M, z19.s, z8.s
    fmax z18.s, p4/M, z18.s, z8.s
    st1w { z27.s }, p3, [x6]
    fmax z17.s, p4/M, z17.s, z8.s
    fmax z16.s, p4/M, z16.s, z8.s
    st1w { z24.s }, p2, [x6, #1, MUL VL]
    st1w { z21.s }, p1, [x6, #2, MUL VL]
    st1w { z18.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    beq label_20
    subs x1, x1, #0x1
    st1w { z26.s }, p3, [x6]
    st1w { z23.s }, p2, [x6, #1, MUL VL]
    st1w { z20.s }, p1, [x6, #2, MUL VL]
    st1w { z17.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    beq label_20
    st1w { z25.s }, p3, [x6]
    st1w { z22.s }, p2, [x6, #1, MUL VL]
    st1w { z19.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
KAI_ASM_LABEL(label_20)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    b label_29
KAI_ASM_LABEL(label_22)  // Store to output array: No beta: Skip
    ldr x3, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x2
    mov z6.s, #0
    KAI_ASM_INST(0x8540d029)  // ld1rw { z9.s }, p4/Z, [x1]
    mov z5.s, #0
    mov z4.s, #0
    mov z3.s, #0
    cbz x3, label_23
    add x3, x3, x13, LSL #2
    add x1, x0, #0x94
    ld1w { z6.s }, p3/Z, [x3]
    ld1w { z5.s }, p2/Z, [x3, #1, MUL VL]
    ld1w { z4.s }, p1/Z, [x3, #2, MUL VL]
    ld1w { z3.s }, p0/Z, [x3, #3, MUL VL]
    KAI_ASM_INST(0x8540d030)  // ld1rw { z16.s }, p4/Z, [x1]
    fmul z6.s, z6.s, z16.s
    fmul z5.s, z5.s, z16.s
    fmul z4.s, z4.s, z16.s
    fmul z3.s, z3.s, z16.s
KAI_ASM_LABEL(label_23)  // Store to output array: no late bias
    cmp x4, x2
    add x1, x0, #0x94
    csel x4, x4, x2, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540d022)  // ld1rw { z2.s }, p4/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540d068)  // ld1rw { z8.s }, p4/Z, [x3]
    KAI_ASM_INST(0x8540d027)  // ld1rw { z7.s }, p4/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_25
KAI_ASM_LABEL(label_24)  // Store to output array: Accumulator row 0 Loop: Repeat
    ld1w { z1.s }, p3/Z, [x6]
    KAI_ASM_INST(0xc0821015)  // mova z21.s, p4/M, za0h.s[x12]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    KAI_ASM_INST(0xc0821094)  // mova z20.s, p4/M, za1h.s[x12]
    scvtf z21.s, p4/m, z21.s
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    KAI_ASM_INST(0xc0821100)  // mova z0.s, p4/M, za2h.s[x12]
    scvtf z20.s, p4/m, z20.s
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    KAI_ASM_INST(0xc0821193)  // mova z19.s, p4/M, za3h.s[x12]
    scvtf z0.s, p4/m, z0.s
    scvtf z19.s, p4/m, z19.s
    KAI_ASM_INST(0xc082103f)  // mova z31.s, p4/M, za0h.s[x12, #1]
    fmad z21.s, p4/M, z9.s, z6.s
    KAI_ASM_INST(0xc08210be)  // mova z30.s, p4/M, za1h.s[x12, #1]
    scvtf z31.s, p4/m, z31.s
    fmad z20.s, p4/M, z9.s, z5.s
    KAI_ASM_INST(0xc082113d)  // mova z29.s, p4/M, za2h.s[x12, #1]
    scvtf z30.s, p4/m, z30.s
    fmad z0.s, p4/M, z9.s, z4.s
    KAI_ASM_INST(0xc08211bc)  // mova z28.s, p4/M, za3h.s[x12, #1]
    scvtf z29.s, p4/m, z29.s
    fmad z19.s, p4/M, z9.s, z3.s
    scvtf z28.s, p4/m, z28.s
    KAI_ASM_INST(0xc082105b)  // mova z27.s, p4/M, za0h.s[x12, #2]
    fmad z1.s, p4/M, z2.s, z21.s
    fmad z31.s, p4/M, z9.s, z6.s
    KAI_ASM_INST(0xc08210da)  // mova z26.s, p4/M, za1h.s[x12, #2]
    fmad z18.s, p4/M, z2.s, z20.s
    fmad z30.s, p4/M, z9.s, z5.s
    KAI_ASM_INST(0xc0821159)  // mova z25.s, p4/M, za2h.s[x12, #2]
    fmad z17.s, p4/M, z2.s, z0.s
    fmad z29.s, p4/M, z9.s, z4.s
    KAI_ASM_INST(0xc08211d8)  // mova z24.s, p4/M, za3h.s[x12, #2]
    fmad z16.s, p4/M, z2.s, z19.s
    fmad z28.s, p4/M, z9.s, z3.s
    KAI_ASM_INST(0xc0821077)  // mova z23.s, p4/M, za0h.s[x12, #3]
    fmin z1.s, p4/M, z1.s, z7.s
    scvtf z27.s, p4/m, z27.s
    KAI_ASM_INST(0xc08210f6)  // mova z22.s, p4/M, za1h.s[x12, #3]
    fmin z18.s, p4/M, z18.s, z7.s
    scvtf z26.s, p4/m, z26.s
    KAI_ASM_INST(0xc0821175)  // mova z21.s, p4/M, za2h.s[x12, #3]
    fmin z17.s, p4/M, z17.s, z7.s
    scvtf z25.s, p4/m, z25.s
    KAI_ASM_INST(0xc08211f4)  // mova z20.s, p4/M, za3h.s[x12, #3]
    add x12, x12, #0x4
    fmin z16.s, p4/M, z16.s, z7.s
    scvtf z24.s, p4/m, z24.s
    cmp x12, x2, LSL #2
    fmax z1.s, p4/M, z1.s, z8.s
    fmad z27.s, p4/M, z9.s, z6.s
    fmax z18.s, p4/M, z18.s, z8.s
    fmad z26.s, p4/M, z9.s, z5.s
    fmax z17.s, p4/M, z17.s, z8.s
    fmad z25.s, p4/M, z9.s, z4.s
    fmax z16.s, p4/M, z16.s, z8.s
    fmad z24.s, p4/M, z9.s, z3.s
    st1w { z1.s }, p3, [x6]
    scvtf z23.s, p4/m, z23.s
    scvtf z22.s, p4/m, z22.s
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    scvtf z21.s, p4/m, z21.s
    scvtf z20.s, p4/m, z20.s
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    ld1w { z19.s }, p3/Z, [x6]
    fmad z23.s, p4/M, z9.s, z6.s
    fmad z22.s, p4/M, z9.s, z5.s
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    fmad z21.s, p4/M, z9.s, z4.s
    fmad z20.s, p4/M, z9.s, z3.s
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z2.s, z31.s
    fmad z18.s, p4/M, z2.s, z30.s
    fmad z17.s, p4/M, z2.s, z29.s
    fmad z16.s, p4/M, z2.s, z28.s
    fmin z19.s, p4/M, z19.s, z7.s
    fmin z18.s, p4/M, z18.s, z7.s
    fmin z17.s, p4/M, z17.s, z7.s
    fmin z16.s, p4/M, z16.s, z7.s
    fmax z19.s, p4/M, z19.s, z8.s
    fmax z18.s, p4/M, z18.s, z8.s
    fmax z17.s, p4/M, z17.s, z8.s
    fmax z16.s, p4/M, z16.s, z8.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    ld1w { z19.s }, p3/Z, [x6]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z2.s, z27.s
    fmad z18.s, p4/M, z2.s, z26.s
    fmad z17.s, p4/M, z2.s, z25.s
    fmad z16.s, p4/M, z2.s, z24.s
    fmin z19.s, p4/M, z19.s, z7.s
    fmin z18.s, p4/M, z18.s, z7.s
    fmin z17.s, p4/M, z17.s, z7.s
    fmin z16.s, p4/M, z16.s, z7.s
    fmax z19.s, p4/M, z19.s, z8.s
    fmax z18.s, p4/M, z18.s, z8.s
    fmax z17.s, p4/M, z17.s, z8.s
    fmax z16.s, p4/M, z16.s, z8.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    ld1w { z19.s }, p3/Z, [x6]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z2.s, z23.s
    fmad z18.s, p4/M, z2.s, z22.s
    fmad z17.s, p4/M, z2.s, z21.s
    fmad z16.s, p4/M, z2.s, z20.s
    fmin z19.s, p4/M, z19.s, z7.s
    fmin z18.s, p4/M, z18.s, z7.s
    fmin z17.s, p4/M, z17.s, z7.s
    fmin z16.s, p4/M, z16.s, z7.s
    fmax z19.s, p4/M, z19.s, z8.s
    fmax z18.s, p4/M, z18.s, z8.s
    fmax z17.s, p4/M, z17.s, z8.s
    fmax z16.s, p4/M, z16.s, z8.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    blt label_24
KAI_ASM_LABEL(label_25)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_27
    ld1w { z29.s }, p3/Z, [x6]
    KAI_ASM_INST(0xc082101f)  // mova z31.s, p4/M, za0h.s[x12]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    KAI_ASM_INST(0xc082109e)  // mova z30.s, p4/M, za1h.s[x12]
    scvtf z31.s, p4/m, z31.s
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    KAI_ASM_INST(0xc082111c)  // mova z28.s, p4/M, za2h.s[x12]
    scvtf z30.s, p4/m, z30.s
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    KAI_ASM_INST(0xc0821193)  // mova z19.s, p4/M, za3h.s[x12]
    scvtf z28.s, p4/m, z28.s
    scvtf z19.s, p4/m, z19.s
    KAI_ASM_INST(0xc082103b)  // mova z27.s, p4/M, za0h.s[x12, #1]
    fmad z31.s, p4/M, z9.s, z6.s
    KAI_ASM_INST(0xc082105a)  // mova z26.s, p4/M, za0h.s[x12, #2]
    fmad z30.s, p4/M, z9.s, z5.s
    KAI_ASM_INST(0xc08210b9)  // mova z25.s, p4/M, za1h.s[x12, #1]
    scvtf z27.s, p4/m, z27.s
    subs x1, x1, #0x1
    fmad z28.s, p4/M, z9.s, z4.s
    KAI_ASM_INST(0xc08210d8)  // mova z24.s, p4/M, za1h.s[x12, #2]
    scvtf z26.s, p4/m, z26.s
    fmad z19.s, p4/M, z9.s, z3.s
    KAI_ASM_INST(0xc0821137)  // mova z23.s, p4/M, za2h.s[x12, #1]
    scvtf z25.s, p4/m, z25.s
    fmad z29.s, p4/M, z2.s, z31.s
    KAI_ASM_INST(0xc0821156)  // mova z22.s, p4/M, za2h.s[x12, #2]
    scvtf z24.s, p4/m, z24.s
    fmad z18.s, p4/M, z2.s, z30.s
    KAI_ASM_INST(0xc08211b5)  // mova z21.s, p4/M, za3h.s[x12, #1]
    scvtf z23.s, p4/m, z23.s
    fmad z17.s, p4/M, z2.s, z28.s
    KAI_ASM_INST(0xc08211d4)  // mova z20.s, p4/M, za3h.s[x12, #2]
    scvtf z22.s, p4/m, z22.s
    fmad z16.s, p4/M, z2.s, z19.s
    scvtf z21.s, p4/m, z21.s
    scvtf z20.s, p4/m, z20.s
    fmin z29.s, p4/M, z29.s, z7.s
    fmin z18.s, p4/M, z18.s, z7.s
    fmad z27.s, p4/M, z9.s, z6.s
    fmin z17.s, p4/M, z17.s, z7.s
    fmad z26.s, p4/M, z9.s, z6.s
    fmin z16.s, p4/M, z16.s, z7.s
    fmad z25.s, p4/M, z9.s, z5.s
    fmad z24.s, p4/M, z9.s, z5.s
    fmad z23.s, p4/M, z9.s, z4.s
    fmad z22.s, p4/M, z9.s, z4.s
    fmad z21.s, p4/M, z9.s, z3.s
    fmad z20.s, p4/M, z9.s, z3.s
    fmax z29.s, p4/M, z29.s, z8.s
    fmax z18.s, p4/M, z18.s, z8.s
    fmax z17.s, p4/M, z17.s, z8.s
    fmax z16.s, p4/M, z16.s, z8.s
    st1w { z29.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    beq label_27
    ld1w { z19.s }, p3/Z, [x6]
    subs x1, x1, #0x1
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z2.s, z27.s
    fmad z18.s, p4/M, z2.s, z25.s
    fmad z17.s, p4/M, z2.s, z23.s
    fmad z16.s, p4/M, z2.s, z21.s
    fmin z19.s, p4/M, z19.s, z7.s
    fmin z18.s, p4/M, z18.s, z7.s
    fmin z17.s, p4/M, z17.s, z7.s
    fmin z16.s, p4/M, z16.s, z7.s
    fmax z19.s, p4/M, z19.s, z8.s
    fmax z18.s, p4/M, z18.s, z8.s
    fmax z17.s, p4/M, z17.s, z8.s
    fmax z16.s, p4/M, z16.s, z8.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    beq label_27
    ld1w { z19.s }, p3/Z, [x6]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z2.s, z26.s
    fmad z18.s, p4/M, z2.s, z24.s
    fmad z17.s, p4/M, z2.s, z22.s
    fmad z16.s, p4/M, z2.s, z20.s
    fmin z19.s, p4/M, z19.s, z7.s
    fmin z18.s, p4/M, z18.s, z7.s
    fmin z17.s, p4/M, z17.s, z7.s
    fmin z16.s, p4/M, z16.s, z7.s
    fmax z19.s, p4/M, z19.s, z8.s
    fmax z18.s, p4/M, z18.s, z8.s
    fmax z17.s, p4/M, z17.s, z8.s
    fmax z16.s, p4/M, z16.s, z8.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
KAI_ASM_LABEL(label_27)  // Store to output array: Accumulator row 0 Oddments: Skip
KAI_ASM_LABEL(label_29)  // Store to output array: End
    tbz x24, #0, label_31
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_30)  // Store to output array: Refill accumulators: Loop
    addvl x3, x23, #4
    addvl x2, x23, #8
    KAI_ASM_INST(0xe09f12e0)  // ld1w { za0h.s[x12] }, p4/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f1064)  // ld1w { za1h.s[x12] }, p4/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f1048)  // ld1w { za2h.s[x12] }, p4/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f102c)  // ld1w { za3h.s[x12] }, p4/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe08612e1)  // ld1w { za0h.s[x12, #1] }, p4/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0861065)  // ld1w { za1h.s[x12, #1] }, p4/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0861049)  // ld1w { za2h.s[x12, #1] }, p4/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086102d)  // ld1w { za3h.s[x12, #1] }, p4/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe08512e2)  // ld1w { za0h.s[x12, #2] }, p4/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0851066)  // ld1w { za1h.s[x12, #2] }, p4/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085104a)  // ld1w { za2h.s[x12, #2] }, p4/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085102e)  // ld1w { za3h.s[x12, #2] }, p4/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe08412e3)  // ld1w { za0h.s[x12, #3] }, p4/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0841067)  // ld1w { za1h.s[x12, #3] }, p4/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084104b)  // ld1w { za2h.s[x12, #3] }, p4/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084102f)  // ld1w { za3h.s[x12, #3] }, p4/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_30
KAI_ASM_LABEL(label_31)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)

    KAI_ASM_END
