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

    KAI_ASM_CODE(sme_interleaved_nomerge_fp16fp32fp16_mopa_4VLx1VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_interleaved_nomerge_fp16fp32fp16_mopa_4VLx1VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_interleaved_nomerge_fp16fp32fp16_mopa_4VLx1VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_interleaved_nomerge_fp16fp32fp16_mopa_4VLx1VL)
    stp x19, x20, [sp, -112]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    stp d8, d9, [sp, 48]
    stp d10, d11, [sp, 64]
    stp d12, d13, [sp, 80]
    stp d14, d15, [sp, 96]
    mov x6, #0xfc00
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    ldr x2, [x0, #0x60]
    mov x8, #0x7c00
    mov x24, #0
    ldr x1, [x0, #0x50]
    mov x7, #0x3f800000
    ptrue p1.b
    ldrh w5, [x0, #0xa8]
    cmp x2, XZR
    ldrh w4, [x0, #0xac]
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
    add x20, x20, #0x1
    ldr x15, [x0, #0x20]
    lsr x20, x20, #0x1
KAI_ASM_LABEL(label_3)  // M loop
    ldr x14, [x0, #0x30]
    mov x13, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x11, x15
    whilelt p8.s, x13, x16
    tbnz x24, #0, label_5
    ldr x2, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x2, label_6
    add x1, x0, #0x94
    fmov z18.h, #0.0
    whilelt p0.h, x13, x16
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    ld1h { z16.h }, p0/Z, [x2, x13, LSL #1]
    fcvt z17.h, p1/m, z17.s
    zip1 z16.h, z16.h, z18.h
    mov z17.h, z17.h[0]
    KAI_ASM_INST(0x81b02620)  // fmopa za0.s, p1/M, p1/M, z17.h, z16.h
    KAI_ASM_INST(0x81b02621)  // fmopa za1.s, p1/M, p1/M, z17.h, z16.h
    KAI_ASM_INST(0x81b02622)  // fmopa za2.s, p1/M, p1/M, z17.h, z16.h
    KAI_ASM_INST(0x81b02623)  // fmopa za3.s, p1/M, p1/M, z17.h, z16.h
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
    ld1h { z3.h }, p1/Z, [x11]
    subs x4, x4, #0x1
    ld1h { z2.h }, p1/Z, [x11, #1, MUL VL]
    ld1h { z1.h }, p1/Z, [x11, #2, MUL VL]
    ld1h { z0.h }, p1/Z, [x11, #3, MUL VL]
    ld1h { z31.h }, p1/Z, [x11, #4, MUL VL]
    ld1h { z30.h }, p1/Z, [x11, #5, MUL VL]
    ld1h { z29.h }, p1/Z, [x11, #6, MUL VL]
    ld1h { z28.h }, p1/Z, [x11, #7, MUL VL]
    addvl x11, x11, #16
    ld1h { z27.h }, p1/Z, [x2]
    ld1h { z26.h }, p1/Z, [x2, #1, MUL VL]
    ld1h { z25.h }, p1/Z, [x2, #2, MUL VL]
    ld1h { z24.h }, p1/Z, [x2, #3, MUL VL]
    ld1h { z23.h }, p1/Z, [x1]
    ld1h { z22.h }, p1/Z, [x1, #1, MUL VL]
    ld1h { z21.h }, p1/Z, [x1, #2, MUL VL]
    ld1h { z20.h }, p1/Z, [x1, #3, MUL VL]
    ld1h { z19.h }, p1/Z, [x14]
    ld1h { z18.h }, p1/Z, [x14, #1, MUL VL]
    ld1h { z17.h }, p1/Z, [x14, #2, MUL VL]
    ld1h { z16.h }, p1/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x81b32460)  // fmopa za0.s, p1/M, p1/M, z3.h, z19.h
    addvl x2, x11, #8
    addvl x1, x11, #12
    ld1h { z3.h }, p1/Z, [x11]
    KAI_ASM_INST(0x81b32441)  // fmopa za1.s, p1/M, p1/M, z2.h, z19.h
    subs x4, x4, #0x1
    ld1h { z2.h }, p1/Z, [x11, #1, MUL VL]
    KAI_ASM_INST(0x81b32422)  // fmopa za2.s, p1/M, p1/M, z1.h, z19.h
    ld1h { z1.h }, p1/Z, [x11, #2, MUL VL]
    KAI_ASM_INST(0x81b32403)  // fmopa za3.s, p1/M, p1/M, z0.h, z19.h
    ld1h { z0.h }, p1/Z, [x11, #3, MUL VL]
    KAI_ASM_INST(0x81b227e0)  // fmopa za0.s, p1/M, p1/M, z31.h, z18.h
    ld1h { z31.h }, p1/Z, [x11, #4, MUL VL]
    KAI_ASM_INST(0x81b227c1)  // fmopa za1.s, p1/M, p1/M, z30.h, z18.h
    ld1h { z30.h }, p1/Z, [x11, #5, MUL VL]
    KAI_ASM_INST(0x81b227a2)  // fmopa za2.s, p1/M, p1/M, z29.h, z18.h
    ld1h { z29.h }, p1/Z, [x11, #6, MUL VL]
    KAI_ASM_INST(0x81b22783)  // fmopa za3.s, p1/M, p1/M, z28.h, z18.h
    ld1h { z28.h }, p1/Z, [x11, #7, MUL VL]
    addvl x11, x11, #16
    KAI_ASM_INST(0x81b12760)  // fmopa za0.s, p1/M, p1/M, z27.h, z17.h
    ld1h { z27.h }, p1/Z, [x2]
    KAI_ASM_INST(0x81b12741)  // fmopa za1.s, p1/M, p1/M, z26.h, z17.h
    ld1h { z26.h }, p1/Z, [x2, #1, MUL VL]
    KAI_ASM_INST(0x81b12722)  // fmopa za2.s, p1/M, p1/M, z25.h, z17.h
    ld1h { z25.h }, p1/Z, [x2, #2, MUL VL]
    KAI_ASM_INST(0x81b12703)  // fmopa za3.s, p1/M, p1/M, z24.h, z17.h
    ld1h { z24.h }, p1/Z, [x2, #3, MUL VL]
    KAI_ASM_INST(0x81b026e0)  // fmopa za0.s, p1/M, p1/M, z23.h, z16.h
    ld1h { z23.h }, p1/Z, [x1]
    KAI_ASM_INST(0x81b026c1)  // fmopa za1.s, p1/M, p1/M, z22.h, z16.h
    ld1h { z22.h }, p1/Z, [x1, #1, MUL VL]
    KAI_ASM_INST(0x81b026a2)  // fmopa za2.s, p1/M, p1/M, z21.h, z16.h
    ld1h { z21.h }, p1/Z, [x1, #2, MUL VL]
    KAI_ASM_INST(0x81b02683)  // fmopa za3.s, p1/M, p1/M, z20.h, z16.h
    ld1h { z20.h }, p1/Z, [x1, #3, MUL VL]
    ld1h { z19.h }, p1/Z, [x14]
    ld1h { z18.h }, p1/Z, [x14, #1, MUL VL]
    ld1h { z17.h }, p1/Z, [x14, #2, MUL VL]
    ld1h { z16.h }, p1/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x81b32460)  // fmopa za0.s, p1/M, p1/M, z3.h, z19.h
    KAI_ASM_INST(0x81b32441)  // fmopa za1.s, p1/M, p1/M, z2.h, z19.h
    KAI_ASM_INST(0x81b32422)  // fmopa za2.s, p1/M, p1/M, z1.h, z19.h
    KAI_ASM_INST(0x81b32403)  // fmopa za3.s, p1/M, p1/M, z0.h, z19.h
    KAI_ASM_INST(0x81b227e0)  // fmopa za0.s, p1/M, p1/M, z31.h, z18.h
    KAI_ASM_INST(0x81b227c1)  // fmopa za1.s, p1/M, p1/M, z30.h, z18.h
    KAI_ASM_INST(0x81b227a2)  // fmopa za2.s, p1/M, p1/M, z29.h, z18.h
    KAI_ASM_INST(0x81b22783)  // fmopa za3.s, p1/M, p1/M, z28.h, z18.h
    KAI_ASM_INST(0x81b12760)  // fmopa za0.s, p1/M, p1/M, z27.h, z17.h
    KAI_ASM_INST(0x81b12741)  // fmopa za1.s, p1/M, p1/M, z26.h, z17.h
    KAI_ASM_INST(0x81b12722)  // fmopa za2.s, p1/M, p1/M, z25.h, z17.h
    KAI_ASM_INST(0x81b12703)  // fmopa za3.s, p1/M, p1/M, z24.h, z17.h
    KAI_ASM_INST(0x81b026e0)  // fmopa za0.s, p1/M, p1/M, z23.h, z16.h
    KAI_ASM_INST(0x81b026c1)  // fmopa za1.s, p1/M, p1/M, z22.h, z16.h
    KAI_ASM_INST(0x81b026a2)  // fmopa za2.s, p1/M, p1/M, z21.h, z16.h
    KAI_ASM_INST(0x81b02683)  // fmopa za3.s, p1/M, p1/M, z20.h, z16.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x3, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1h { z20.h }, p1/Z, [x11]
    subs x3, x3, #0x1
    ld1h { z19.h }, p1/Z, [x11, #1, MUL VL]
    ld1h { z18.h }, p1/Z, [x11, #2, MUL VL]
    ld1h { z17.h }, p1/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1h { z16.h }, p1/Z, [x14]
    addvl x14, x14, #1
    KAI_ASM_INST(0x81b02680)  // fmopa za0.s, p1/M, p1/M, z20.h, z16.h
    KAI_ASM_INST(0x81b02661)  // fmopa za1.s, p1/M, p1/M, z19.h, z16.h
    KAI_ASM_INST(0x81b02642)  // fmopa za2.s, p1/M, p1/M, z18.h, z16.h
    KAI_ASM_INST(0x81b02623)  // fmopa za3.s, p1/M, p1/M, z17.h, z16.h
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
    b label_71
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
    b label_71
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x17, x19
    ldr x6, [x0, #0x58]
    add x8, x8, x13, LSL #1  // C += n
    madd x8, x19, x6, x8  // C += m * ldc
    tbnz x24, #2, label_33
    cntw x4
    whilelt p0.s, x13, x16
    cmp x7, x4
    mov x12, #0
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0820413)  // mova z19.s, p1/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820432)  // mova z18.s, p1/M, za0h.s[x12, #1]
    fcvt z19.h, p1/m, z19.s
    KAI_ASM_INST(0xc0820451)  // mova z17.s, p1/M, za0h.s[x12, #2]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc0820470)  // mova z16.s, p1/M, za0h.s[x12, #3]
    add x12, x12, #0x4
    fcvt z17.h, p1/m, z17.s
    cmp x12, x2, LSL #2
    fcvt z16.h, p1/m, z16.s
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    KAI_ASM_INST(0xc0820412)  // mova z18.s, p1/M, za0h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820431)  // mova z17.s, p1/M, za0h.s[x12, #1]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc0820450)  // mova z16.s, p1/M, za0h.s[x12, #2]
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_19
    subs x1, x1, #0x1
    fcvt z17.h, p1/m, z17.s
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_19
    fcvt z16.h, p1/m, z16.s
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_32
    cmp x7, x4
    mov x12, #0
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_21
KAI_ASM_LABEL(label_20)  // Store to output array: Fast path: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0820493)  // mova z19.s, p1/M, za1h.s[x12]
    KAI_ASM_INST(0xc08204b2)  // mova z18.s, p1/M, za1h.s[x12, #1]
    fcvt z19.h, p1/m, z19.s
    KAI_ASM_INST(0xc08204d1)  // mova z17.s, p1/M, za1h.s[x12, #2]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc08204f0)  // mova z16.s, p1/M, za1h.s[x12, #3]
    add x12, x12, #0x4
    fcvt z17.h, p1/m, z17.s
    cmp x12, x2, LSL #2
    fcvt z16.h, p1/m, z16.s
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_20
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Accumulator row 1 Loop: Skip
    cbz x1, label_23
    KAI_ASM_INST(0xc0820492)  // mova z18.s, p1/M, za1h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc08204b1)  // mova z17.s, p1/M, za1h.s[x12, #1]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc08204d0)  // mova z16.s, p1/M, za1h.s[x12, #2]
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_23
    subs x1, x1, #0x1
    fcvt z17.h, p1/m, z17.s
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_23
    fcvt z16.h, p1/m, z16.s
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_23)  // Store to output array: Fast path: Accumulator row 1 Oddments: Skip
    subs x7, x7, x3
    beq label_32
    cmp x7, x4
    mov x12, #0
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_25
KAI_ASM_LABEL(label_24)  // Store to output array: Fast path: Accumulator row 2 Loop: Repeat
    KAI_ASM_INST(0xc0820513)  // mova z19.s, p1/M, za2h.s[x12]
    KAI_ASM_INST(0xc0820532)  // mova z18.s, p1/M, za2h.s[x12, #1]
    fcvt z19.h, p1/m, z19.s
    KAI_ASM_INST(0xc0820551)  // mova z17.s, p1/M, za2h.s[x12, #2]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc0820570)  // mova z16.s, p1/M, za2h.s[x12, #3]
    add x12, x12, #0x4
    fcvt z17.h, p1/m, z17.s
    cmp x12, x2, LSL #2
    fcvt z16.h, p1/m, z16.s
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_24
KAI_ASM_LABEL(label_25)  // Store to output array: Fast path: Accumulator row 2 Loop: Skip
    cbz x1, label_27
    KAI_ASM_INST(0xc0820512)  // mova z18.s, p1/M, za2h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820531)  // mova z17.s, p1/M, za2h.s[x12, #1]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc0820550)  // mova z16.s, p1/M, za2h.s[x12, #2]
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_27
    subs x1, x1, #0x1
    fcvt z17.h, p1/m, z17.s
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_27
    fcvt z16.h, p1/m, z16.s
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_27)  // Store to output array: Fast path: Accumulator row 2 Oddments: Skip
    subs x7, x7, x3
    beq label_32
    cmp x7, x4
    mov x12, #0
    csel x1, x7, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: Fast path: Accumulator row 3 Loop: Repeat
    KAI_ASM_INST(0xc0820593)  // mova z19.s, p1/M, za3h.s[x12]
    KAI_ASM_INST(0xc08205b2)  // mova z18.s, p1/M, za3h.s[x12, #1]
    fcvt z19.h, p1/m, z19.s
    KAI_ASM_INST(0xc08205d1)  // mova z17.s, p1/M, za3h.s[x12, #2]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc08205f0)  // mova z16.s, p1/M, za3h.s[x12, #3]
    add x12, x12, #0x4
    fcvt z17.h, p1/m, z17.s
    cmp x12, x2, LSL #2
    fcvt z16.h, p1/m, z16.s
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: Fast path: Accumulator row 3 Loop: Skip
    cbz x1, label_31
    KAI_ASM_INST(0xc0820592)  // mova z18.s, p1/M, za3h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc08205b1)  // mova z17.s, p1/M, za3h.s[x12, #1]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc08205d0)  // mova z16.s, p1/M, za3h.s[x12, #2]
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_31
    subs x1, x1, #0x1
    fcvt z17.h, p1/m, z17.s
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_31
    fcvt z16.h, p1/m, z16.s
    st1h { z16.s }, p0, [x8]
KAI_ASM_LABEL(label_31)  // Store to output array: Fast path: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_32)  // Store to output array: Fast path: No more blocks
    b label_69
KAI_ASM_LABEL(label_33)  // Store to output array: Fast path: Skip
    tbnz x24, #3, label_51
    cntw x5
    whilelt p0.s, x13, x16
    cmp x7, x5
    add x1, x0, #0x90
    csel x4, x7, x5, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c438)  // ld1rw { z24.s }, p1/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x84c0a477)  // ld1rh { z23.h }, p1/Z, [x3]
    KAI_ASM_INST(0x84c0a436)  // ld1rh { z22.h }, p1/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_35
KAI_ASM_LABEL(label_34)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0820413)  // mova z19.s, p1/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820432)  // mova z18.s, p1/M, za0h.s[x12, #1]
    fmul z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc0820451)  // mova z17.s, p1/M, za0h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820470)  // mova z16.s, p1/M, za0h.s[x12, #3]
    fmul z17.s, z17.s, z24.s
    add x12, x12, #0x4
    fmul z16.s, z16.s, z24.s
    cmp x12, x2, LSL #2
    fcvt z19.h, p1/m, z19.s
    fcvt z18.h, p1/m, z18.s
    fcvt z17.h, p1/m, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z19.h, p1/M, z19.h, z22.h
    fmin z18.h, p1/M, z18.h, z22.h
    fmin z17.h, p1/M, z17.h, z22.h
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z19.h, p1/M, z19.h, z23.h
    fmax z18.h, p1/M, z18.h, z23.h
    fmax z17.h, p1/M, z17.h, z23.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_34
KAI_ASM_LABEL(label_35)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_37
    KAI_ASM_INST(0xc0820412)  // mova z18.s, p1/M, za0h.s[x12]
    subs x1, x1, #0x1
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820431)  // mova z17.s, p1/M, za0h.s[x12, #1]
    KAI_ASM_INST(0xc0820450)  // mova z16.s, p1/M, za0h.s[x12, #2]
    fmul z17.s, z17.s, z24.s
    fmul z16.s, z16.s, z24.s
    fcvt z18.h, p1/m, z18.s
    fmin z18.h, p1/M, z18.h, z22.h
    fmax z18.h, p1/M, z18.h, z23.h
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_37
    fcvt z17.h, p1/m, z17.s
    subs x1, x1, #0x1
    fmin z17.h, p1/M, z17.h, z22.h
    fmax z17.h, p1/M, z17.h, z23.h
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_37
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_37)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_50
    cmp x7, x5
    mov x12, #0
    csel x3, x7, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_39
KAI_ASM_LABEL(label_38)  // Store to output array: No beta: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0820493)  // mova z19.s, p1/M, za1h.s[x12]
    KAI_ASM_INST(0xc08204b2)  // mova z18.s, p1/M, za1h.s[x12, #1]
    fmul z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc08204d1)  // mova z17.s, p1/M, za1h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08204f0)  // mova z16.s, p1/M, za1h.s[x12, #3]
    fmul z17.s, z17.s, z24.s
    add x12, x12, #0x4
    fmul z16.s, z16.s, z24.s
    cmp x12, x2, LSL #2
    fcvt z19.h, p1/m, z19.s
    fcvt z18.h, p1/m, z18.s
    fcvt z17.h, p1/m, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z19.h, p1/M, z19.h, z22.h
    fmin z18.h, p1/M, z18.h, z22.h
    fmin z17.h, p1/M, z17.h, z22.h
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z19.h, p1/M, z19.h, z23.h
    fmax z18.h, p1/M, z18.h, z23.h
    fmax z17.h, p1/M, z17.h, z23.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_38
KAI_ASM_LABEL(label_39)  // Store to output array: No beta: Accumulator row 1 Loop: Skip
    cbz x1, label_41
    KAI_ASM_INST(0xc0820492)  // mova z18.s, p1/M, za1h.s[x12]
    subs x1, x1, #0x1
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08204b1)  // mova z17.s, p1/M, za1h.s[x12, #1]
    KAI_ASM_INST(0xc08204d0)  // mova z16.s, p1/M, za1h.s[x12, #2]
    fmul z17.s, z17.s, z24.s
    fmul z16.s, z16.s, z24.s
    fcvt z18.h, p1/m, z18.s
    fmin z18.h, p1/M, z18.h, z22.h
    fmax z18.h, p1/M, z18.h, z23.h
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_41
    fcvt z17.h, p1/m, z17.s
    subs x1, x1, #0x1
    fmin z17.h, p1/M, z17.h, z22.h
    fmax z17.h, p1/M, z17.h, z23.h
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_41
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_41)  // Store to output array: No beta: Accumulator row 1 Oddments: Skip
    subs x7, x7, x3
    beq label_50
    cmp x7, x5
    mov x12, #0
    csel x3, x7, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_43
KAI_ASM_LABEL(label_42)  // Store to output array: No beta: Accumulator row 2 Loop: Repeat
    KAI_ASM_INST(0xc0820513)  // mova z19.s, p1/M, za2h.s[x12]
    KAI_ASM_INST(0xc0820532)  // mova z18.s, p1/M, za2h.s[x12, #1]
    fmul z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc0820551)  // mova z17.s, p1/M, za2h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820570)  // mova z16.s, p1/M, za2h.s[x12, #3]
    fmul z17.s, z17.s, z24.s
    add x12, x12, #0x4
    fmul z16.s, z16.s, z24.s
    cmp x12, x2, LSL #2
    fcvt z19.h, p1/m, z19.s
    fcvt z18.h, p1/m, z18.s
    fcvt z17.h, p1/m, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z19.h, p1/M, z19.h, z22.h
    fmin z18.h, p1/M, z18.h, z22.h
    fmin z17.h, p1/M, z17.h, z22.h
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z19.h, p1/M, z19.h, z23.h
    fmax z18.h, p1/M, z18.h, z23.h
    fmax z17.h, p1/M, z17.h, z23.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_42
KAI_ASM_LABEL(label_43)  // Store to output array: No beta: Accumulator row 2 Loop: Skip
    cbz x1, label_45
    KAI_ASM_INST(0xc0820512)  // mova z18.s, p1/M, za2h.s[x12]
    subs x1, x1, #0x1
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820531)  // mova z17.s, p1/M, za2h.s[x12, #1]
    KAI_ASM_INST(0xc0820550)  // mova z16.s, p1/M, za2h.s[x12, #2]
    fmul z17.s, z17.s, z24.s
    fmul z16.s, z16.s, z24.s
    fcvt z18.h, p1/m, z18.s
    fmin z18.h, p1/M, z18.h, z22.h
    fmax z18.h, p1/M, z18.h, z23.h
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_45
    fcvt z17.h, p1/m, z17.s
    subs x1, x1, #0x1
    fmin z17.h, p1/M, z17.h, z22.h
    fmax z17.h, p1/M, z17.h, z23.h
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_45
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_45)  // Store to output array: No beta: Accumulator row 2 Oddments: Skip
    subs x7, x7, x3
    beq label_50
    cmp x7, x5
    mov x12, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_47
KAI_ASM_LABEL(label_46)  // Store to output array: No beta: Accumulator row 3 Loop: Repeat
    KAI_ASM_INST(0xc0820593)  // mova z19.s, p1/M, za3h.s[x12]
    KAI_ASM_INST(0xc08205b2)  // mova z18.s, p1/M, za3h.s[x12, #1]
    fmul z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc08205d1)  // mova z17.s, p1/M, za3h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08205f0)  // mova z16.s, p1/M, za3h.s[x12, #3]
    fmul z17.s, z17.s, z24.s
    add x12, x12, #0x4
    fmul z16.s, z16.s, z24.s
    cmp x12, x2, LSL #2
    fcvt z19.h, p1/m, z19.s
    fcvt z18.h, p1/m, z18.s
    fcvt z17.h, p1/m, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z19.h, p1/M, z19.h, z22.h
    fmin z18.h, p1/M, z18.h, z22.h
    fmin z17.h, p1/M, z17.h, z22.h
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z19.h, p1/M, z19.h, z23.h
    fmax z18.h, p1/M, z18.h, z23.h
    fmax z17.h, p1/M, z17.h, z23.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_46
KAI_ASM_LABEL(label_47)  // Store to output array: No beta: Accumulator row 3 Loop: Skip
    cbz x1, label_49
    KAI_ASM_INST(0xc0820592)  // mova z18.s, p1/M, za3h.s[x12]
    subs x1, x1, #0x1
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08205b1)  // mova z17.s, p1/M, za3h.s[x12, #1]
    KAI_ASM_INST(0xc08205d0)  // mova z16.s, p1/M, za3h.s[x12, #2]
    fmul z17.s, z17.s, z24.s
    fmul z16.s, z16.s, z24.s
    fcvt z18.h, p1/m, z18.s
    fmin z18.h, p1/M, z18.h, z22.h
    fmax z18.h, p1/M, z18.h, z23.h
    st1h { z18.s }, p0, [x8]
    add x8, x8, x6
    beq label_49
    fcvt z17.h, p1/m, z17.s
    subs x1, x1, #0x1
    fmin z17.h, p1/M, z17.h, z22.h
    fmax z17.h, p1/M, z17.h, z23.h
    st1h { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_49
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
KAI_ASM_LABEL(label_49)  // Store to output array: No beta: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_50)  // Store to output array: No beta: No more blocks
    b label_69
KAI_ASM_LABEL(label_51)  // Store to output array: No beta: Skip
    cntw x5
    whilelt p0.s, x13, x16
    cmp x7, x5
    add x1, x0, #0x90
    csel x4, x7, x5, LT
    add x2, x0, #0x94
    KAI_ASM_INST(0x8540c438)  // ld1rw { z24.s }, p1/Z, [x1]
    add x3, x0, #0xa8
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c455)  // ld1rw { z21.s }, p1/Z, [x2]
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x84c0a477)  // ld1rh { z23.h }, p1/Z, [x3]
    mov x12, #0
    KAI_ASM_INST(0x84c0a436)  // ld1rh { z22.h }, p1/Z, [x1]
    and x1, x4, #0x3
    cbz x2, label_53
KAI_ASM_LABEL(label_52)  // Store to output array: Accumulator row 0 Loop: Repeat
    ld1h { z20.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820410)  // mova z16.s, p1/M, za0h.s[x12]
    fmul z16.s, z16.s, z24.s
    KAI_ASM_INST(0xc0820433)  // mova z19.s, p1/M, za0h.s[x12, #1]
    fcvt z20.s, p1/m, z20.h
    fmul z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc0820452)  // mova z18.s, p1/M, za0h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820471)  // mova z17.s, p1/M, za0h.s[x12, #3]
    add x12, x12, #0x4
    fmul z17.s, z17.s, z24.s
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z21.s, z16.s
    fcvt z20.h, p1/m, z20.s
    fmin z20.h, p1/M, z20.h, z22.h
    fmax z20.h, p1/M, z20.h, z23.h
    st1h { z20.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z19.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z18.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_52
KAI_ASM_LABEL(label_53)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_55
    ld1h { z19.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820410)  // mova z16.s, p1/M, za0h.s[x12]
    subs x1, x1, #0x1
    fmul z16.s, z16.s, z24.s
    KAI_ASM_INST(0xc0820432)  // mova z18.s, p1/M, za0h.s[x12, #1]
    fcvt z19.s, p1/m, z19.h
    KAI_ASM_INST(0xc0820451)  // mova z17.s, p1/M, za0h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    fmul z17.s, z17.s, z24.s
    fmad z19.s, p1/M, z21.s, z16.s
    fcvt z19.h, p1/m, z19.s
    fmin z19.h, p1/M, z19.h, z22.h
    fmax z19.h, p1/M, z19.h, z23.h
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    beq label_55
    ld1h { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z18.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_55
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_55)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_68
    cmp x7, x5
    mov x12, #0
    csel x3, x7, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_57
KAI_ASM_LABEL(label_56)  // Store to output array: Accumulator row 1 Loop: Repeat
    ld1h { z20.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820490)  // mova z16.s, p1/M, za1h.s[x12]
    fmul z16.s, z16.s, z24.s
    KAI_ASM_INST(0xc08204b3)  // mova z19.s, p1/M, za1h.s[x12, #1]
    fcvt z20.s, p1/m, z20.h
    fmul z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc08204d2)  // mova z18.s, p1/M, za1h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08204f1)  // mova z17.s, p1/M, za1h.s[x12, #3]
    add x12, x12, #0x4
    fmul z17.s, z17.s, z24.s
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z21.s, z16.s
    fcvt z20.h, p1/m, z20.s
    fmin z20.h, p1/M, z20.h, z22.h
    fmax z20.h, p1/M, z20.h, z23.h
    st1h { z20.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z19.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z18.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_56
KAI_ASM_LABEL(label_57)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_59
    ld1h { z19.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820490)  // mova z16.s, p1/M, za1h.s[x12]
    subs x1, x1, #0x1
    fmul z16.s, z16.s, z24.s
    KAI_ASM_INST(0xc08204b2)  // mova z18.s, p1/M, za1h.s[x12, #1]
    fcvt z19.s, p1/m, z19.h
    KAI_ASM_INST(0xc08204d1)  // mova z17.s, p1/M, za1h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    fmul z17.s, z17.s, z24.s
    fmad z19.s, p1/M, z21.s, z16.s
    fcvt z19.h, p1/m, z19.s
    fmin z19.h, p1/M, z19.h, z22.h
    fmax z19.h, p1/M, z19.h, z23.h
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    beq label_59
    ld1h { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z18.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_59
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_59)  // Store to output array: Accumulator row 1 Oddments: Skip
    subs x7, x7, x3
    beq label_68
    cmp x7, x5
    mov x12, #0
    csel x3, x7, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_61
KAI_ASM_LABEL(label_60)  // Store to output array: Accumulator row 2 Loop: Repeat
    ld1h { z20.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820510)  // mova z16.s, p1/M, za2h.s[x12]
    fmul z16.s, z16.s, z24.s
    KAI_ASM_INST(0xc0820533)  // mova z19.s, p1/M, za2h.s[x12, #1]
    fcvt z20.s, p1/m, z20.h
    fmul z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc0820552)  // mova z18.s, p1/M, za2h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc0820571)  // mova z17.s, p1/M, za2h.s[x12, #3]
    add x12, x12, #0x4
    fmul z17.s, z17.s, z24.s
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z21.s, z16.s
    fcvt z20.h, p1/m, z20.s
    fmin z20.h, p1/M, z20.h, z22.h
    fmax z20.h, p1/M, z20.h, z23.h
    st1h { z20.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z19.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z18.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_60
KAI_ASM_LABEL(label_61)  // Store to output array: Accumulator row 2 Loop: Skip
    cbz x1, label_63
    ld1h { z19.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820510)  // mova z16.s, p1/M, za2h.s[x12]
    subs x1, x1, #0x1
    fmul z16.s, z16.s, z24.s
    KAI_ASM_INST(0xc0820532)  // mova z18.s, p1/M, za2h.s[x12, #1]
    fcvt z19.s, p1/m, z19.h
    KAI_ASM_INST(0xc0820551)  // mova z17.s, p1/M, za2h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    fmul z17.s, z17.s, z24.s
    fmad z19.s, p1/M, z21.s, z16.s
    fcvt z19.h, p1/m, z19.s
    fmin z19.h, p1/M, z19.h, z22.h
    fmax z19.h, p1/M, z19.h, z23.h
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    beq label_63
    ld1h { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z18.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_63
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_63)  // Store to output array: Accumulator row 2 Oddments: Skip
    subs x7, x7, x3
    beq label_68
    cmp x7, x5
    mov x12, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_65
KAI_ASM_LABEL(label_64)  // Store to output array: Accumulator row 3 Loop: Repeat
    ld1h { z20.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820590)  // mova z16.s, p1/M, za3h.s[x12]
    fmul z16.s, z16.s, z24.s
    KAI_ASM_INST(0xc08205b3)  // mova z19.s, p1/M, za3h.s[x12, #1]
    fcvt z20.s, p1/m, z20.h
    fmul z19.s, z19.s, z24.s
    KAI_ASM_INST(0xc08205d2)  // mova z18.s, p1/M, za3h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    KAI_ASM_INST(0xc08205f1)  // mova z17.s, p1/M, za3h.s[x12, #3]
    add x12, x12, #0x4
    fmul z17.s, z17.s, z24.s
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z21.s, z16.s
    fcvt z20.h, p1/m, z20.s
    fmin z20.h, p1/M, z20.h, z22.h
    fmax z20.h, p1/M, z20.h, z23.h
    st1h { z20.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z19.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z18.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_64
KAI_ASM_LABEL(label_65)  // Store to output array: Accumulator row 3 Loop: Skip
    cbz x1, label_67
    ld1h { z19.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc0820590)  // mova z16.s, p1/M, za3h.s[x12]
    subs x1, x1, #0x1
    fmul z16.s, z16.s, z24.s
    KAI_ASM_INST(0xc08205b2)  // mova z18.s, p1/M, za3h.s[x12, #1]
    fcvt z19.s, p1/m, z19.h
    KAI_ASM_INST(0xc08205d1)  // mova z17.s, p1/M, za3h.s[x12, #2]
    fmul z18.s, z18.s, z24.s
    fmul z17.s, z17.s, z24.s
    fmad z19.s, p1/M, z21.s, z16.s
    fcvt z19.h, p1/m, z19.s
    fmin z19.h, p1/M, z19.h, z22.h
    fmax z19.h, p1/M, z19.h, z23.h
    st1h { z19.s }, p0, [x8]
    add x8, x8, x6
    beq label_67
    ld1h { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z18.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_67
    ld1h { z16.s }, p0/Z, [x8]
    fcvt z16.s, p1/m, z16.h
    fmad z16.s, p1/M, z21.s, z17.s
    fcvt z16.h, p1/m, z16.s
    fmin z16.h, p1/M, z16.h, z22.h
    fmax z16.h, p1/M, z16.h, z23.h
    st1h { z16.s }, p0, [x8]
KAI_ASM_LABEL(label_67)  // Store to output array: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_68)  // Store to output array: No more blocks
KAI_ASM_LABEL(label_69)  // Store to output array: End
    tbz x24, #0, label_71
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_70)  // Store to output array: Refill accumulators: Loop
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
    blt label_70
KAI_ASM_LABEL(label_71)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme_interleaved_nomerge_fp16fp32fp16_mopa_4VLx1VL)

    KAI_ASM_END
