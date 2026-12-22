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

    KAI_ASM_CODE(sme_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)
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
    ldr x6, [x0, #0x40]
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
    add x20, x20, #0x1
    ldr x15, [x0, #0x20]
    lsr x20, x20, #0x1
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
    add x2, x1, x13, LSL #2
    add x1, x0, #0x94
    ld1w { z20.s }, p3/Z, [x2]
    ld1w { z19.s }, p2/Z, [x2, #1, MUL VL]
    ld1w { z18.s }, p1/Z, [x2, #2, MUL VL]
    ld1w { z17.s }, p0/Z, [x2, #3, MUL VL]
    KAI_ASM_INST(0x8540d030)  // ld1rw { z16.s }, p4/Z, [x1]
    KAI_ASM_INST(0x80949200)  // fmopa za0.s, p4/M, p4/M, z16.s, z20.s
    KAI_ASM_INST(0x80939201)  // fmopa za1.s, p4/M, p4/M, z16.s, z19.s
    KAI_ASM_INST(0x80929202)  // fmopa za2.s, p4/M, p4/M, z16.s, z18.s
    KAI_ASM_INST(0x80919203)  // fmopa za3.s, p4/M, p4/M, z16.s, z17.s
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
    ld1h { z3.h }, p4/Z, [x11]
    subs x4, x4, #0x1
    ld1h { z2.h }, p4/Z, [x11, #1, MUL VL]
    ld1h { z1.h }, p4/Z, [x11, #2, MUL VL]
    ld1h { z0.h }, p4/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1h { z31.h }, p4/Z, [x14]
    ld1h { z30.h }, p4/Z, [x14, #1, MUL VL]
    ld1h { z29.h }, p4/Z, [x14, #2, MUL VL]
    ld1h { z28.h }, p4/Z, [x14, #3, MUL VL]
    ld1h { z27.h }, p4/Z, [x14, #4, MUL VL]
    ld1h { z26.h }, p4/Z, [x14, #5, MUL VL]
    ld1h { z25.h }, p4/Z, [x14, #6, MUL VL]
    ld1h { z24.h }, p4/Z, [x14, #7, MUL VL]
    addvl x14, x14, #16
    ld1h { z23.h }, p4/Z, [x2]
    ld1h { z22.h }, p4/Z, [x2, #1, MUL VL]
    ld1h { z21.h }, p4/Z, [x2, #2, MUL VL]
    ld1h { z20.h }, p4/Z, [x2, #3, MUL VL]
    ld1h { z19.h }, p4/Z, [x1]
    ld1h { z18.h }, p4/Z, [x1, #1, MUL VL]
    ld1h { z17.h }, p4/Z, [x1, #2, MUL VL]
    ld1h { z16.h }, p4/Z, [x1, #3, MUL VL]
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x819f9060)  // bfmopa za0.s, p4/M, p4/M, z3.h, z31.h
    addvl x2, x14, #8
    addvl x1, x14, #12
    ld1h { z31.h }, p4/Z, [x14]
    KAI_ASM_INST(0x819e9061)  // bfmopa za1.s, p4/M, p4/M, z3.h, z30.h
    subs x4, x4, #0x1
    ld1h { z30.h }, p4/Z, [x14, #1, MUL VL]
    KAI_ASM_INST(0x819d9062)  // bfmopa za2.s, p4/M, p4/M, z3.h, z29.h
    ld1h { z29.h }, p4/Z, [x14, #2, MUL VL]
    KAI_ASM_INST(0x819c9063)  // bfmopa za3.s, p4/M, p4/M, z3.h, z28.h
    ld1h { z3.h }, p4/Z, [x11]
    KAI_ASM_INST(0x819b9040)  // bfmopa za0.s, p4/M, p4/M, z2.h, z27.h
    ld1h { z28.h }, p4/Z, [x14, #3, MUL VL]
    KAI_ASM_INST(0x819a9041)  // bfmopa za1.s, p4/M, p4/M, z2.h, z26.h
    ld1h { z27.h }, p4/Z, [x14, #4, MUL VL]
    KAI_ASM_INST(0x81999042)  // bfmopa za2.s, p4/M, p4/M, z2.h, z25.h
    ld1h { z26.h }, p4/Z, [x14, #5, MUL VL]
    KAI_ASM_INST(0x81989043)  // bfmopa za3.s, p4/M, p4/M, z2.h, z24.h
    ld1h { z2.h }, p4/Z, [x11, #1, MUL VL]
    KAI_ASM_INST(0x81979020)  // bfmopa za0.s, p4/M, p4/M, z1.h, z23.h
    ld1h { z25.h }, p4/Z, [x14, #6, MUL VL]
    KAI_ASM_INST(0x81969021)  // bfmopa za1.s, p4/M, p4/M, z1.h, z22.h
    ld1h { z24.h }, p4/Z, [x14, #7, MUL VL]
    addvl x14, x14, #16
    KAI_ASM_INST(0x81959022)  // bfmopa za2.s, p4/M, p4/M, z1.h, z21.h
    ld1h { z23.h }, p4/Z, [x2]
    KAI_ASM_INST(0x81949023)  // bfmopa za3.s, p4/M, p4/M, z1.h, z20.h
    ld1h { z1.h }, p4/Z, [x11, #2, MUL VL]
    KAI_ASM_INST(0x81939000)  // bfmopa za0.s, p4/M, p4/M, z0.h, z19.h
    ld1h { z22.h }, p4/Z, [x2, #1, MUL VL]
    KAI_ASM_INST(0x81929001)  // bfmopa za1.s, p4/M, p4/M, z0.h, z18.h
    ld1h { z21.h }, p4/Z, [x2, #2, MUL VL]
    KAI_ASM_INST(0x81919002)  // bfmopa za2.s, p4/M, p4/M, z0.h, z17.h
    ld1h { z20.h }, p4/Z, [x2, #3, MUL VL]
    KAI_ASM_INST(0x81909003)  // bfmopa za3.s, p4/M, p4/M, z0.h, z16.h
    ld1h { z0.h }, p4/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1h { z19.h }, p4/Z, [x1]
    ld1h { z18.h }, p4/Z, [x1, #1, MUL VL]
    ld1h { z17.h }, p4/Z, [x1, #2, MUL VL]
    ld1h { z16.h }, p4/Z, [x1, #3, MUL VL]
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x819f9060)  // bfmopa za0.s, p4/M, p4/M, z3.h, z31.h
    KAI_ASM_INST(0x819e9061)  // bfmopa za1.s, p4/M, p4/M, z3.h, z30.h
    KAI_ASM_INST(0x819d9062)  // bfmopa za2.s, p4/M, p4/M, z3.h, z29.h
    KAI_ASM_INST(0x819c9063)  // bfmopa za3.s, p4/M, p4/M, z3.h, z28.h
    KAI_ASM_INST(0x819b9040)  // bfmopa za0.s, p4/M, p4/M, z2.h, z27.h
    KAI_ASM_INST(0x819a9041)  // bfmopa za1.s, p4/M, p4/M, z2.h, z26.h
    KAI_ASM_INST(0x81999042)  // bfmopa za2.s, p4/M, p4/M, z2.h, z25.h
    KAI_ASM_INST(0x81989043)  // bfmopa za3.s, p4/M, p4/M, z2.h, z24.h
    KAI_ASM_INST(0x81979020)  // bfmopa za0.s, p4/M, p4/M, z1.h, z23.h
    KAI_ASM_INST(0x81969021)  // bfmopa za1.s, p4/M, p4/M, z1.h, z22.h
    KAI_ASM_INST(0x81959022)  // bfmopa za2.s, p4/M, p4/M, z1.h, z21.h
    KAI_ASM_INST(0x81949023)  // bfmopa za3.s, p4/M, p4/M, z1.h, z20.h
    KAI_ASM_INST(0x81939000)  // bfmopa za0.s, p4/M, p4/M, z0.h, z19.h
    KAI_ASM_INST(0x81929001)  // bfmopa za1.s, p4/M, p4/M, z0.h, z18.h
    KAI_ASM_INST(0x81919002)  // bfmopa za2.s, p4/M, p4/M, z0.h, z17.h
    KAI_ASM_INST(0x81909003)  // bfmopa za3.s, p4/M, p4/M, z0.h, z16.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x3, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1h { z20.h }, p4/Z, [x11]
    subs x3, x3, #0x1
    addvl x11, x11, #1
    ld1h { z19.h }, p4/Z, [x14]
    ld1h { z18.h }, p4/Z, [x14, #1, MUL VL]
    ld1h { z17.h }, p4/Z, [x14, #2, MUL VL]
    ld1h { z16.h }, p4/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    KAI_ASM_INST(0x81939280)  // bfmopa za0.s, p4/M, p4/M, z20.h, z19.h
    KAI_ASM_INST(0x81929281)  // bfmopa za1.s, p4/M, p4/M, z20.h, z18.h
    KAI_ASM_INST(0x81919282)  // bfmopa za2.s, p4/M, p4/M, z20.h, z17.h
    KAI_ASM_INST(0x81909283)  // bfmopa za3.s, p4/M, p4/M, z20.h, z16.h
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
    b label_35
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
    b label_35
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x6, [x0, #0x50]
    sub x4, x17, x19
    ldr x5, [x0, #0x58]
    add x6, x6, x13, LSL #2  // C += n
    madd x6, x19, x5, x6  // C += m * ldc
    tbnz x24, #2, label_21
    cntw x1
    mov x12, #0
    cmp x4, x1
    csel x1, x4, x1, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0821013)  // mova z19.s, p4/M, za0h.s[x12]
    KAI_ASM_INST(0xc0821092)  // mova z18.s, p4/M, za1h.s[x12]
    st1w { z19.s }, p3, [x6]
    KAI_ASM_INST(0xc0821111)  // mova z17.s, p4/M, za2h.s[x12]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    KAI_ASM_INST(0xc0821190)  // mova z16.s, p4/M, za3h.s[x12]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    KAI_ASM_INST(0xc082103b)  // mova z27.s, p4/M, za0h.s[x12, #1]
    KAI_ASM_INST(0xc082105a)  // mova z26.s, p4/M, za0h.s[x12, #2]
    KAI_ASM_INST(0xc0821079)  // mova z25.s, p4/M, za0h.s[x12, #3]
    add x6, x6, x5
    KAI_ASM_INST(0xc08210b8)  // mova z24.s, p4/M, za1h.s[x12, #1]
    KAI_ASM_INST(0xc08210d7)  // mova z23.s, p4/M, za1h.s[x12, #2]
    st1w { z27.s }, p3, [x6]
    KAI_ASM_INST(0xc08210f6)  // mova z22.s, p4/M, za1h.s[x12, #3]
    st1w { z24.s }, p2, [x6, #1, MUL VL]
    KAI_ASM_INST(0xc0821135)  // mova z21.s, p4/M, za2h.s[x12, #1]
    KAI_ASM_INST(0xc0821154)  // mova z20.s, p4/M, za2h.s[x12, #2]
    st1w { z21.s }, p1, [x6, #2, MUL VL]
    KAI_ASM_INST(0xc0821173)  // mova z19.s, p4/M, za2h.s[x12, #3]
    KAI_ASM_INST(0xc08211b2)  // mova z18.s, p4/M, za3h.s[x12, #1]
    KAI_ASM_INST(0xc08211d1)  // mova z17.s, p4/M, za3h.s[x12, #2]
    st1w { z18.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    KAI_ASM_INST(0xc08211f0)  // mova z16.s, p4/M, za3h.s[x12, #3]
    add x12, x12, #0x4
    st1w { z26.s }, p3, [x6]
    st1w { z23.s }, p2, [x6, #1, MUL VL]
    cmp x12, x2, LSL #2
    st1w { z20.s }, p1, [x6, #2, MUL VL]
    st1w { z17.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    st1w { z25.s }, p3, [x6]
    st1w { z22.s }, p2, [x6, #1, MUL VL]
    st1w { z19.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    KAI_ASM_INST(0xc0821010)  // mova z16.s, p4/M, za0h.s[x12]
    KAI_ASM_INST(0xc082103a)  // mova z26.s, p4/M, za0h.s[x12, #1]
    st1w { z16.s }, p3, [x6]
    KAI_ASM_INST(0xc0821059)  // mova z25.s, p4/M, za0h.s[x12, #2]
    KAI_ASM_INST(0xc0821098)  // mova z24.s, p4/M, za1h.s[x12]
    KAI_ASM_INST(0xc08210b7)  // mova z23.s, p4/M, za1h.s[x12, #1]
    st1w { z24.s }, p2, [x6, #1, MUL VL]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc08210d6)  // mova z22.s, p4/M, za1h.s[x12, #2]
    KAI_ASM_INST(0xc0821115)  // mova z21.s, p4/M, za2h.s[x12]
    KAI_ASM_INST(0xc0821134)  // mova z20.s, p4/M, za2h.s[x12, #1]
    st1w { z21.s }, p1, [x6, #2, MUL VL]
    KAI_ASM_INST(0xc0821153)  // mova z19.s, p4/M, za2h.s[x12, #2]
    KAI_ASM_INST(0xc0821192)  // mova z18.s, p4/M, za3h.s[x12]
    KAI_ASM_INST(0xc08211b1)  // mova z17.s, p4/M, za3h.s[x12, #1]
    st1w { z18.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    KAI_ASM_INST(0xc08211d0)  // mova z16.s, p4/M, za3h.s[x12, #2]
    beq label_19
    subs x1, x1, #0x1
    st1w { z26.s }, p3, [x6]
    st1w { z23.s }, p2, [x6, #1, MUL VL]
    st1w { z20.s }, p1, [x6, #2, MUL VL]
    st1w { z17.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    beq label_19
    st1w { z25.s }, p3, [x6]
    st1w { z22.s }, p2, [x6, #1, MUL VL]
    st1w { z19.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    b label_33
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Skip
    tbnz x24, #3, label_27
    cntw x3
    add x1, x0, #0x90
    cmp x4, x3
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540d024)  // ld1rw { z4.s }, p4/Z, [x1]
    csel x3, x4, x3, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540d043)  // ld1rw { z3.s }, p4/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540d022)  // ld1rw { z2.s }, p4/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_23
KAI_ASM_LABEL(label_22)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc082101f)  // mova z31.s, p4/M, za0h.s[x12]
    KAI_ASM_INST(0xc082109e)  // mova z30.s, p4/M, za1h.s[x12]
    fmul z31.s, z31.s, z4.s
    KAI_ASM_INST(0xc082111d)  // mova z29.s, p4/M, za2h.s[x12]
    fmul z30.s, z30.s, z4.s
    KAI_ASM_INST(0xc082119c)  // mova z28.s, p4/M, za3h.s[x12]
    fmul z29.s, z29.s, z4.s
    KAI_ASM_INST(0xc082103b)  // mova z27.s, p4/M, za0h.s[x12, #1]
    fmul z28.s, z28.s, z4.s
    KAI_ASM_INST(0xc08210ba)  // mova z26.s, p4/M, za1h.s[x12, #1]
    fmul z27.s, z27.s, z4.s
    KAI_ASM_INST(0xc0821139)  // mova z25.s, p4/M, za2h.s[x12, #1]
    fmul z26.s, z26.s, z4.s
    KAI_ASM_INST(0xc08211b8)  // mova z24.s, p4/M, za3h.s[x12, #1]
    fmul z25.s, z25.s, z4.s
    fmin z31.s, p4/M, z31.s, z2.s
    KAI_ASM_INST(0xc0821057)  // mova z23.s, p4/M, za0h.s[x12, #2]
    fmul z24.s, z24.s, z4.s
    fmin z30.s, p4/M, z30.s, z2.s
    KAI_ASM_INST(0xc08210d6)  // mova z22.s, p4/M, za1h.s[x12, #2]
    fmul z23.s, z23.s, z4.s
    fmin z29.s, p4/M, z29.s, z2.s
    KAI_ASM_INST(0xc0821155)  // mova z21.s, p4/M, za2h.s[x12, #2]
    fmul z22.s, z22.s, z4.s
    fmin z28.s, p4/M, z28.s, z2.s
    KAI_ASM_INST(0xc08211d4)  // mova z20.s, p4/M, za3h.s[x12, #2]
    fmul z21.s, z21.s, z4.s
    fmin z27.s, p4/M, z27.s, z2.s
    KAI_ASM_INST(0xc0821073)  // mova z19.s, p4/M, za0h.s[x12, #3]
    fmul z20.s, z20.s, z4.s
    fmin z26.s, p4/M, z26.s, z2.s
    KAI_ASM_INST(0xc08210f2)  // mova z18.s, p4/M, za1h.s[x12, #3]
    fmul z19.s, z19.s, z4.s
    fmin z25.s, p4/M, z25.s, z2.s
    KAI_ASM_INST(0xc0821171)  // mova z17.s, p4/M, za2h.s[x12, #3]
    fmul z18.s, z18.s, z4.s
    fmin z24.s, p4/M, z24.s, z2.s
    KAI_ASM_INST(0xc08211f0)  // mova z16.s, p4/M, za3h.s[x12, #3]
    fmul z17.s, z17.s, z4.s
    fmin z23.s, p4/M, z23.s, z2.s
    add x12, x12, #0x4
    fmul z16.s, z16.s, z4.s
    fmin z22.s, p4/M, z22.s, z2.s
    cmp x12, x2, LSL #2
    fmin z21.s, p4/M, z21.s, z2.s
    fmin z20.s, p4/M, z20.s, z2.s
    fmin z19.s, p4/M, z19.s, z2.s
    fmin z18.s, p4/M, z18.s, z2.s
    fmin z17.s, p4/M, z17.s, z2.s
    fmax z31.s, p4/M, z31.s, z3.s
    fmin z16.s, p4/M, z16.s, z2.s
    fmax z30.s, p4/M, z30.s, z3.s
    fmax z29.s, p4/M, z29.s, z3.s
    fmax z28.s, p4/M, z28.s, z3.s
    fmax z27.s, p4/M, z27.s, z3.s
    fmax z26.s, p4/M, z26.s, z3.s
    st1w { z31.s }, p3, [x6]
    fmax z25.s, p4/M, z25.s, z3.s
    fmax z24.s, p4/M, z24.s, z3.s
    st1w { z30.s }, p2, [x6, #1, MUL VL]
    fmax z23.s, p4/M, z23.s, z3.s
    fmax z22.s, p4/M, z22.s, z3.s
    st1w { z29.s }, p1, [x6, #2, MUL VL]
    fmax z21.s, p4/M, z21.s, z3.s
    fmax z20.s, p4/M, z20.s, z3.s
    st1w { z28.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    fmax z19.s, p4/M, z19.s, z3.s
    fmax z18.s, p4/M, z18.s, z3.s
    st1w { z27.s }, p3, [x6]
    fmax z17.s, p4/M, z17.s, z3.s
    fmax z16.s, p4/M, z16.s, z3.s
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
    blt label_22
KAI_ASM_LABEL(label_23)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_25
    KAI_ASM_INST(0xc082101b)  // mova z27.s, p4/M, za0h.s[x12]
    KAI_ASM_INST(0xc082103a)  // mova z26.s, p4/M, za0h.s[x12, #1]
    fmul z27.s, z27.s, z4.s
    KAI_ASM_INST(0xc0821059)  // mova z25.s, p4/M, za0h.s[x12, #2]
    fmul z26.s, z26.s, z4.s
    KAI_ASM_INST(0xc0821098)  // mova z24.s, p4/M, za1h.s[x12]
    fmul z25.s, z25.s, z4.s
    KAI_ASM_INST(0xc08210b7)  // mova z23.s, p4/M, za1h.s[x12, #1]
    fmul z24.s, z24.s, z4.s
    KAI_ASM_INST(0xc08210d6)  // mova z22.s, p4/M, za1h.s[x12, #2]
    fmul z23.s, z23.s, z4.s
    fmin z27.s, p4/M, z27.s, z2.s
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0821115)  // mova z21.s, p4/M, za2h.s[x12]
    fmul z22.s, z22.s, z4.s
    fmin z26.s, p4/M, z26.s, z2.s
    KAI_ASM_INST(0xc0821134)  // mova z20.s, p4/M, za2h.s[x12, #1]
    fmul z21.s, z21.s, z4.s
    fmin z25.s, p4/M, z25.s, z2.s
    KAI_ASM_INST(0xc0821153)  // mova z19.s, p4/M, za2h.s[x12, #2]
    fmul z20.s, z20.s, z4.s
    fmin z24.s, p4/M, z24.s, z2.s
    KAI_ASM_INST(0xc0821192)  // mova z18.s, p4/M, za3h.s[x12]
    fmul z19.s, z19.s, z4.s
    fmin z23.s, p4/M, z23.s, z2.s
    KAI_ASM_INST(0xc08211b1)  // mova z17.s, p4/M, za3h.s[x12, #1]
    fmul z18.s, z18.s, z4.s
    fmin z22.s, p4/M, z22.s, z2.s
    KAI_ASM_INST(0xc08211d0)  // mova z16.s, p4/M, za3h.s[x12, #2]
    fmul z17.s, z17.s, z4.s
    fmin z21.s, p4/M, z21.s, z2.s
    fmul z16.s, z16.s, z4.s
    fmin z20.s, p4/M, z20.s, z2.s
    fmin z19.s, p4/M, z19.s, z2.s
    fmax z27.s, p4/M, z27.s, z3.s
    fmin z18.s, p4/M, z18.s, z2.s
    fmax z26.s, p4/M, z26.s, z3.s
    fmin z17.s, p4/M, z17.s, z2.s
    fmax z25.s, p4/M, z25.s, z3.s
    fmin z16.s, p4/M, z16.s, z2.s
    fmax z24.s, p4/M, z24.s, z3.s
    fmax z23.s, p4/M, z23.s, z3.s
    fmax z22.s, p4/M, z22.s, z3.s
    st1w { z27.s }, p3, [x6]
    fmax z21.s, p4/M, z21.s, z3.s
    fmax z20.s, p4/M, z20.s, z3.s
    fmax z19.s, p4/M, z19.s, z3.s
    fmax z18.s, p4/M, z18.s, z3.s
    fmax z17.s, p4/M, z17.s, z3.s
    fmax z16.s, p4/M, z16.s, z3.s
    st1w { z24.s }, p2, [x6, #1, MUL VL]
    st1w { z21.s }, p1, [x6, #2, MUL VL]
    st1w { z18.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    beq label_25
    subs x1, x1, #0x1
    st1w { z26.s }, p3, [x6]
    st1w { z23.s }, p2, [x6, #1, MUL VL]
    st1w { z20.s }, p1, [x6, #2, MUL VL]
    st1w { z17.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    beq label_25
    st1w { z25.s }, p3, [x6]
    st1w { z22.s }, p2, [x6, #1, MUL VL]
    st1w { z19.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
KAI_ASM_LABEL(label_25)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    b label_33
KAI_ASM_LABEL(label_27)  // Store to output array: No beta: Skip
    cntw x3
    add x2, x0, #0x90
    cmp x4, x3
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540d044)  // ld1rw { z4.s }, p4/Z, [x2]
    csel x4, x4, x3, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540d021)  // ld1rw { z1.s }, p4/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540d063)  // ld1rw { z3.s }, p4/Z, [x3]
    KAI_ASM_INST(0x8540d022)  // ld1rw { z2.s }, p4/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: Accumulator row 0 Loop: Repeat
    ld1w { z0.s }, p3/Z, [x6]
    KAI_ASM_INST(0xc0821016)  // mova z22.s, p4/M, za0h.s[x12]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    KAI_ASM_INST(0xc0821095)  // mova z21.s, p4/M, za1h.s[x12]
    fmul z22.s, z22.s, z4.s
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    KAI_ASM_INST(0xc0821114)  // mova z20.s, p4/M, za2h.s[x12]
    fmul z21.s, z21.s, z4.s
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    KAI_ASM_INST(0xc0821193)  // mova z19.s, p4/M, za3h.s[x12]
    fmul z20.s, z20.s, z4.s
    fmul z19.s, z19.s, z4.s
    KAI_ASM_INST(0xc082103f)  // mova z31.s, p4/M, za0h.s[x12, #1]
    fmad z0.s, p4/M, z1.s, z22.s
    KAI_ASM_INST(0xc08210be)  // mova z30.s, p4/M, za1h.s[x12, #1]
    fmul z31.s, z31.s, z4.s
    fmad z18.s, p4/M, z1.s, z21.s
    KAI_ASM_INST(0xc082113d)  // mova z29.s, p4/M, za2h.s[x12, #1]
    fmul z30.s, z30.s, z4.s
    fmad z17.s, p4/M, z1.s, z20.s
    KAI_ASM_INST(0xc08211bc)  // mova z28.s, p4/M, za3h.s[x12, #1]
    fmul z29.s, z29.s, z4.s
    fmad z16.s, p4/M, z1.s, z19.s
    fmul z28.s, z28.s, z4.s
    KAI_ASM_INST(0xc082105b)  // mova z27.s, p4/M, za0h.s[x12, #2]
    fmin z0.s, p4/M, z0.s, z2.s
    KAI_ASM_INST(0xc08210da)  // mova z26.s, p4/M, za1h.s[x12, #2]
    fmul z27.s, z27.s, z4.s
    fmin z18.s, p4/M, z18.s, z2.s
    KAI_ASM_INST(0xc0821159)  // mova z25.s, p4/M, za2h.s[x12, #2]
    fmul z26.s, z26.s, z4.s
    fmin z17.s, p4/M, z17.s, z2.s
    KAI_ASM_INST(0xc08211d8)  // mova z24.s, p4/M, za3h.s[x12, #2]
    fmul z25.s, z25.s, z4.s
    fmin z16.s, p4/M, z16.s, z2.s
    fmul z24.s, z24.s, z4.s
    KAI_ASM_INST(0xc0821077)  // mova z23.s, p4/M, za0h.s[x12, #3]
    fmax z0.s, p4/M, z0.s, z3.s
    KAI_ASM_INST(0xc08210f6)  // mova z22.s, p4/M, za1h.s[x12, #3]
    fmul z23.s, z23.s, z4.s
    fmax z18.s, p4/M, z18.s, z3.s
    KAI_ASM_INST(0xc0821175)  // mova z21.s, p4/M, za2h.s[x12, #3]
    fmul z22.s, z22.s, z4.s
    fmax z17.s, p4/M, z17.s, z3.s
    KAI_ASM_INST(0xc08211f4)  // mova z20.s, p4/M, za3h.s[x12, #3]
    fmul z21.s, z21.s, z4.s
    add x12, x12, #0x4
    fmax z16.s, p4/M, z16.s, z3.s
    fmul z20.s, z20.s, z4.s
    cmp x12, x2, LSL #2
    st1w { z0.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    ld1w { z19.s }, p3/Z, [x6]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z1.s, z31.s
    fmad z18.s, p4/M, z1.s, z30.s
    fmad z17.s, p4/M, z1.s, z29.s
    fmad z16.s, p4/M, z1.s, z28.s
    fmin z19.s, p4/M, z19.s, z2.s
    fmin z18.s, p4/M, z18.s, z2.s
    fmin z17.s, p4/M, z17.s, z2.s
    fmin z16.s, p4/M, z16.s, z2.s
    fmax z19.s, p4/M, z19.s, z3.s
    fmax z18.s, p4/M, z18.s, z3.s
    fmax z17.s, p4/M, z17.s, z3.s
    fmax z16.s, p4/M, z16.s, z3.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    ld1w { z19.s }, p3/Z, [x6]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z1.s, z27.s
    fmad z18.s, p4/M, z1.s, z26.s
    fmad z17.s, p4/M, z1.s, z25.s
    fmad z16.s, p4/M, z1.s, z24.s
    fmin z19.s, p4/M, z19.s, z2.s
    fmin z18.s, p4/M, z18.s, z2.s
    fmin z17.s, p4/M, z17.s, z2.s
    fmin z16.s, p4/M, z16.s, z2.s
    fmax z19.s, p4/M, z19.s, z3.s
    fmax z18.s, p4/M, z18.s, z3.s
    fmax z17.s, p4/M, z17.s, z3.s
    fmax z16.s, p4/M, z16.s, z3.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    ld1w { z19.s }, p3/Z, [x6]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z1.s, z23.s
    fmad z18.s, p4/M, z1.s, z22.s
    fmad z17.s, p4/M, z1.s, z21.s
    fmad z16.s, p4/M, z1.s, z20.s
    fmin z19.s, p4/M, z19.s, z2.s
    fmin z18.s, p4/M, z18.s, z2.s
    fmin z17.s, p4/M, z17.s, z2.s
    fmin z16.s, p4/M, z16.s, z2.s
    fmax z19.s, p4/M, z19.s, z3.s
    fmax z18.s, p4/M, z18.s, z3.s
    fmax z17.s, p4/M, z17.s, z3.s
    fmax z16.s, p4/M, z16.s, z3.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_31
    ld1w { z29.s }, p3/Z, [x6]
    KAI_ASM_INST(0xc0821014)  // mova z20.s, p4/M, za0h.s[x12]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    KAI_ASM_INST(0xc082109e)  // mova z30.s, p4/M, za1h.s[x12]
    fmul z20.s, z20.s, z4.s
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    KAI_ASM_INST(0xc082111c)  // mova z28.s, p4/M, za2h.s[x12]
    fmul z30.s, z30.s, z4.s
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    KAI_ASM_INST(0xc0821193)  // mova z19.s, p4/M, za3h.s[x12]
    fmul z28.s, z28.s, z4.s
    fmul z19.s, z19.s, z4.s
    KAI_ASM_INST(0xc082103b)  // mova z27.s, p4/M, za0h.s[x12, #1]
    fmad z29.s, p4/M, z1.s, z20.s
    KAI_ASM_INST(0xc082105a)  // mova z26.s, p4/M, za0h.s[x12, #2]
    fmad z18.s, p4/M, z1.s, z30.s
    KAI_ASM_INST(0xc08210b9)  // mova z25.s, p4/M, za1h.s[x12, #1]
    subs x1, x1, #0x1
    fmul z27.s, z27.s, z4.s
    fmad z17.s, p4/M, z1.s, z28.s
    KAI_ASM_INST(0xc08210d8)  // mova z24.s, p4/M, za1h.s[x12, #2]
    fmul z26.s, z26.s, z4.s
    fmad z16.s, p4/M, z1.s, z19.s
    KAI_ASM_INST(0xc0821137)  // mova z23.s, p4/M, za2h.s[x12, #1]
    fmul z25.s, z25.s, z4.s
    fmin z29.s, p4/M, z29.s, z2.s
    KAI_ASM_INST(0xc0821156)  // mova z22.s, p4/M, za2h.s[x12, #2]
    fmul z24.s, z24.s, z4.s
    fmin z18.s, p4/M, z18.s, z2.s
    KAI_ASM_INST(0xc08211b5)  // mova z21.s, p4/M, za3h.s[x12, #1]
    fmul z23.s, z23.s, z4.s
    fmin z17.s, p4/M, z17.s, z2.s
    KAI_ASM_INST(0xc08211d4)  // mova z20.s, p4/M, za3h.s[x12, #2]
    fmul z22.s, z22.s, z4.s
    fmin z16.s, p4/M, z16.s, z2.s
    fmul z21.s, z21.s, z4.s
    fmul z20.s, z20.s, z4.s
    fmax z29.s, p4/M, z29.s, z3.s
    fmax z18.s, p4/M, z18.s, z3.s
    fmax z17.s, p4/M, z17.s, z3.s
    fmax z16.s, p4/M, z16.s, z3.s
    st1w { z29.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    beq label_31
    ld1w { z19.s }, p3/Z, [x6]
    subs x1, x1, #0x1
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z1.s, z27.s
    fmad z18.s, p4/M, z1.s, z25.s
    fmad z17.s, p4/M, z1.s, z23.s
    fmad z16.s, p4/M, z1.s, z21.s
    fmin z19.s, p4/M, z19.s, z2.s
    fmin z18.s, p4/M, z18.s, z2.s
    fmin z17.s, p4/M, z17.s, z2.s
    fmin z16.s, p4/M, z16.s, z2.s
    fmax z19.s, p4/M, z19.s, z3.s
    fmax z18.s, p4/M, z18.s, z3.s
    fmax z17.s, p4/M, z17.s, z3.s
    fmax z16.s, p4/M, z16.s, z3.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
    add x6, x6, x5
    beq label_31
    ld1w { z19.s }, p3/Z, [x6]
    ld1w { z18.s }, p2/Z, [x6, #1, MUL VL]
    ld1w { z17.s }, p1/Z, [x6, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x6, #3, MUL VL]
    fmad z19.s, p4/M, z1.s, z26.s
    fmad z18.s, p4/M, z1.s, z24.s
    fmad z17.s, p4/M, z1.s, z22.s
    fmad z16.s, p4/M, z1.s, z20.s
    fmin z19.s, p4/M, z19.s, z2.s
    fmin z18.s, p4/M, z18.s, z2.s
    fmin z17.s, p4/M, z17.s, z2.s
    fmin z16.s, p4/M, z16.s, z2.s
    fmax z19.s, p4/M, z19.s, z3.s
    fmax z18.s, p4/M, z18.s, z3.s
    fmax z17.s, p4/M, z17.s, z3.s
    fmax z16.s, p4/M, z16.s, z3.s
    st1w { z19.s }, p3, [x6]
    st1w { z18.s }, p2, [x6, #1, MUL VL]
    st1w { z17.s }, p1, [x6, #2, MUL VL]
    st1w { z16.s }, p0, [x6, #3, MUL VL]
KAI_ASM_LABEL(label_31)  // Store to output array: Accumulator row 0 Oddments: Skip
KAI_ASM_LABEL(label_33)  // Store to output array: End
    tbz x24, #0, label_35
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_34)  // Store to output array: Refill accumulators: Loop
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
    blt label_34
KAI_ASM_LABEL(label_35)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)

    KAI_ASM_END
