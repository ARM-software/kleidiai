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

    KAI_ASM_CODE(sme2_interleaved_nomerge_s8s32_mopa_4VLx1VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_4VLx1VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_4VLx1VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_4VLx1VL)
    stp x19, x20, [sp, -96]!
    str x21, [sp, 16]
    stp d8, d9, [sp, 24]
    stp d10, d11, [sp, 40]
    stp d12, d13, [sp, 56]
    stp d14, d15, [sp, 72]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x21, #0
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207810)  // ptrue pn8.b
    ptrue p1.b
    ldr x3, [x0, #0x50]
    ldr x20, [x0, #0x68]
    cmp x1, XZR
    ldr x2, [x0, #0x70]
    cset x1, NE
    cmp x3, XZR
    orr x21, x21, x1
    cset x1, EQ
    orr x21, x21, x1, LSL #1
    mov x19, x20
    add x17, x20, x2
    tbz x21, #0, label_2
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040c284)  // ld1w { z4.s-z7.s }, pn8.b/Z, [x20]
    KAI_ASM_INST(0xa041c298)  // ld1w { z24.s-z27.s }, pn8.b/Z, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c290)  // ld1w { z16.s-z19.s }, pn8.b/Z, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c294)  // ld1w { z20.s-z23.s }, pn8.b/Z, [x20, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840480)  // mova za0h.s[x12], { z4.s-z7.s }
    addvl x20, x20, #16
    KAI_ASM_INST(0xc0840701)  // mova za1h.s[x12], { z24.s-z27.s }
    KAI_ASM_INST(0xc0840602)  // mova za2h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xc0840683)  // mova za3h.s[x12], { z20.s-z23.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x16, [x0, #0x10]
    mov x15, #0
    ldr x14, [x0, #0]
    ldr x13, [x0, #0x8]
    add x16, x16, #0x3
    ldr x11, [x0, #0x20]
    lsr x16, x16, #0x2
KAI_ASM_LABEL(label_3)  // M loop
    ldr x10, [x0, #0x30]
    mov x9, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x8, x11
    whilelt p0.s, x9, x13
    tbnz x21, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    ld1w { z10.s }, p0/Z, [x1, x9, LSL #2]
    KAI_ASM_INST(0xc0902540)  // addha za0.s, p1/M, p1/M, z10.s
    KAI_ASM_INST(0xc0902541)  // addha za1.s, p1/M, p1/M, z10.s
    KAI_ASM_INST(0xc0902542)  // addha za2.s, p1/M, p1/M, z10.s
    KAI_ASM_INST(0xc0902543)  // addha za3.s, p1/M, p1/M, z10.s
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x9
    mov x2, x15
    incw x1
    incw x2, ALL, MUL #4
    cmp x1, x13
    mov x1, x21
    csel x2, x15, x2, LT
    bfm x21, XZR, #0, #0  // bfc x21, #0, #0x1
    csel x20, x20, x17, LT
    cmp x2, x14
    csel x21, x1, x21, LT
KAI_ASM_LABEL(label_6)  // Prepare accumulators: End
    lsr x2, x16, #0x2
    and x1, x16, #0x3
    cbz x2, label_9
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa1408113)  // ld1b { z19.b, z23.b, z27.b, z31.b }, pn8.b/Z, [x8]
    KAI_ASM_INST(0xa1418112)  // ld1b { z18.b, z22.b, z26.b, z30.b }, pn8.b/Z, [x8, #0x4, MUL VL]
    KAI_ASM_INST(0xa1428111)  // ld1b { z17.b, z21.b, z25.b, z29.b }, pn8.b/Z, [x8, #0x8, MUL VL]
    KAI_ASM_INST(0xa1438110)  // ld1b { z16.b, z20.b, z24.b, z28.b }, pn8.b/Z, [x8, #0xc, MUL VL]
    addvl x8, x8, #16
    KAI_ASM_INST(0xa1408142)  // ld1b { z2.b, z6.b, z10.b, z14.b }, pn8.b/Z, [x10]
    addvl x10, x10, #4
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0822660)  // smopa za0.s, p1/M, p1/M, z19.b, z2.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa08226e1)  // smopa za1.s, p1/M, p1/M, z23.b, z2.b
    KAI_ASM_INST(0xa0822762)  // smopa za2.s, p1/M, p1/M, z27.b, z2.b
    KAI_ASM_INST(0xa08227e3)  // smopa za3.s, p1/M, p1/M, z31.b, z2.b
    KAI_ASM_INST(0xa1408113)  // ld1b { z19.b, z23.b, z27.b, z31.b }, pn8.b/Z, [x8]
    KAI_ASM_INST(0xa0862640)  // smopa za0.s, p1/M, p1/M, z18.b, z6.b
    KAI_ASM_INST(0xa08626c1)  // smopa za1.s, p1/M, p1/M, z22.b, z6.b
    KAI_ASM_INST(0xa0862742)  // smopa za2.s, p1/M, p1/M, z26.b, z6.b
    KAI_ASM_INST(0xa08627c3)  // smopa za3.s, p1/M, p1/M, z30.b, z6.b
    KAI_ASM_INST(0xa1418112)  // ld1b { z18.b, z22.b, z26.b, z30.b }, pn8.b/Z, [x8, #0x4, MUL VL]
    KAI_ASM_INST(0xa08a2620)  // smopa za0.s, p1/M, p1/M, z17.b, z10.b
    KAI_ASM_INST(0xa08a26a1)  // smopa za1.s, p1/M, p1/M, z21.b, z10.b
    KAI_ASM_INST(0xa08a2722)  // smopa za2.s, p1/M, p1/M, z25.b, z10.b
    KAI_ASM_INST(0xa08a27a3)  // smopa za3.s, p1/M, p1/M, z29.b, z10.b
    KAI_ASM_INST(0xa1428111)  // ld1b { z17.b, z21.b, z25.b, z29.b }, pn8.b/Z, [x8, #0x8, MUL VL]
    KAI_ASM_INST(0xa08e2600)  // smopa za0.s, p1/M, p1/M, z16.b, z14.b
    KAI_ASM_INST(0xa08e2681)  // smopa za1.s, p1/M, p1/M, z20.b, z14.b
    KAI_ASM_INST(0xa08e2702)  // smopa za2.s, p1/M, p1/M, z24.b, z14.b
    KAI_ASM_INST(0xa08e2783)  // smopa za3.s, p1/M, p1/M, z28.b, z14.b
    KAI_ASM_INST(0xa1438110)  // ld1b { z16.b, z20.b, z24.b, z28.b }, pn8.b/Z, [x8, #0xc, MUL VL]
    addvl x8, x8, #16
    KAI_ASM_INST(0xa1408142)  // ld1b { z2.b, z6.b, z10.b, z14.b }, pn8.b/Z, [x10]
    addvl x10, x10, #4
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0822660)  // smopa za0.s, p1/M, p1/M, z19.b, z2.b
    KAI_ASM_INST(0xa08226e1)  // smopa za1.s, p1/M, p1/M, z23.b, z2.b
    KAI_ASM_INST(0xa0822762)  // smopa za2.s, p1/M, p1/M, z27.b, z2.b
    KAI_ASM_INST(0xa08227e3)  // smopa za3.s, p1/M, p1/M, z31.b, z2.b
    KAI_ASM_INST(0xa0862640)  // smopa za0.s, p1/M, p1/M, z18.b, z6.b
    KAI_ASM_INST(0xa08626c1)  // smopa za1.s, p1/M, p1/M, z22.b, z6.b
    KAI_ASM_INST(0xa0862742)  // smopa za2.s, p1/M, p1/M, z26.b, z6.b
    KAI_ASM_INST(0xa08627c3)  // smopa za3.s, p1/M, p1/M, z30.b, z6.b
    KAI_ASM_INST(0xa08a2620)  // smopa za0.s, p1/M, p1/M, z17.b, z10.b
    KAI_ASM_INST(0xa08a26a1)  // smopa za1.s, p1/M, p1/M, z21.b, z10.b
    KAI_ASM_INST(0xa08a2722)  // smopa za2.s, p1/M, p1/M, z25.b, z10.b
    KAI_ASM_INST(0xa08a27a3)  // smopa za3.s, p1/M, p1/M, z29.b, z10.b
    KAI_ASM_INST(0xa08e2600)  // smopa za0.s, p1/M, p1/M, z16.b, z14.b
    KAI_ASM_INST(0xa08e2681)  // smopa za1.s, p1/M, p1/M, z20.b, z14.b
    KAI_ASM_INST(0xa08e2702)  // smopa za2.s, p1/M, p1/M, z24.b, z14.b
    KAI_ASM_INST(0xa08e2783)  // smopa za3.s, p1/M, p1/M, z28.b, z14.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    KAI_ASM_INST(0xa1408112)  // ld1b { z18.b, z22.b, z26.b, z30.b }, pn8.b/Z, [x8]
    subs x1, x1, #0x1
    addvl x8, x8, #4
    ld1b { z15.b }, p1/Z, [x10]
    addvl x10, x10, #1
    KAI_ASM_INST(0xa08f2640)  // smopa za0.s, p1/M, p1/M, z18.b, z15.b
    KAI_ASM_INST(0xa08f26c1)  // smopa za1.s, p1/M, p1/M, z22.b, z15.b
    KAI_ASM_INST(0xa08f2742)  // smopa za2.s, p1/M, p1/M, z26.b, z15.b
    KAI_ASM_INST(0xa08f27c3)  // smopa za3.s, p1/M, p1/M, z30.b, z15.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x21, #1, label_15
    tbz x21, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c294)  // ld1w { z20.s-z23.s }, pn8.b/Z, [x20]
    KAI_ASM_INST(0xc0860408)  // mova { z8.s-z11.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860420)  // mova { z0.s-z3.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c298)  // ld1w { z24.s-z27.s }, pn8.b/Z, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c290)  // ld1w { z16.s-z19.s }, pn8.b/Z, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c29c)  // ld1w { z28.s-z31.s }, pn8.b/Z, [x20, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840680)  // mova za0h.s[x12], { z20.s-z23.s }
    addvl x20, x20, #16
    KAI_ASM_INST(0xc0840701)  // mova za1h.s[x12], { z24.s-z27.s }
    KAI_ASM_INST(0xa060c268)  // st1w { z8.s-z11.s }, pn8.b, [x19]
    KAI_ASM_INST(0xc0840602)  // mova za2h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xa061c260)  // st1w { z0.s-z3.s }, pn8.b, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840783)  // mova za3h.s[x12], { z28.s-z31.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c26c)  // st1w { z12.s-z15.s }, pn8.b, [x19, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c264)  // st1w { z4.s-z7.s }, pn8.b, [x19, #0xc, MUL VL]
    addvl x19, x19, #16
    blt label_12
    b label_35
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860428)  // mova { z8.s-z11.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c260)  // st1w { z0.s-z3.s }, pn8.b, [x19]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c268)  // st1w { z8.s-z11.s }, pn8.b, [x19, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c26c)  // st1w { z12.s-z15.s }, pn8.b, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c264)  // st1w { z4.s-z7.s }, pn8.b, [x19, #0xc, MUL VL]
    addvl x19, x19, #16
    blt label_14
    b label_35
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x7, [x0, #0x50]
    sub x6, x14, x15
    cntw x5
    ldr x4, [x0, #0x58]
    cmp x6, x5
    mov x12, #0
    csel x3, x6, x5, LT
    add x7, x7, x9, LSL #2  // C += n
    lsr x2, x3, #0x2
    madd x7, x15, x4, x7  // C += m * ldc
    and x1, x3, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc086040c)  // mova { z12.s-z15.s }, za0h.s[x12]
    add x12, x12, #0x4
    st1w { z12.s }, p0, [x7]
    add x7, x7, x4
    cmp x12, x2, LSL #2
    st1w { z13.s }, p0, [x7]
    add x7, x7, x4
    st1w { z14.s }, p0, [x7]
    add x7, x7, x4
    st1w { z15.s }, p0, [x7]
    add x7, x7, x4
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860410)  // mova { z16.s-z19.s }, za0h.s[x12]
    st1w { z16.s }, p0, [x7]
    add x7, x7, x4
    beq label_19
    subs x1, x1, #0x1
    st1w { z17.s }, p0, [x7]
    add x7, x7, x4
    beq label_19
    st1w { z18.s }, p0, [x7]
    add x7, x7, x4
KAI_ASM_LABEL(label_19)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x6, x6, x3
    beq label_32
    cmp x6, x5
    mov x12, #0
    csel x3, x6, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_21
KAI_ASM_LABEL(label_20)  // Store to output array: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0860420)  // mova { z0.s-z3.s }, za1h.s[x12]
    add x12, x12, #0x4
    st1w { z0.s }, p0, [x7]
    add x7, x7, x4
    cmp x12, x2, LSL #2
    st1w { z1.s }, p0, [x7]
    add x7, x7, x4
    st1w { z2.s }, p0, [x7]
    add x7, x7, x4
    st1w { z3.s }, p0, [x7]
    add x7, x7, x4
    blt label_20
KAI_ASM_LABEL(label_21)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_23
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc086042c)  // mova { z12.s-z15.s }, za1h.s[x12]
    st1w { z12.s }, p0, [x7]
    add x7, x7, x4
    beq label_23
    subs x1, x1, #0x1
    st1w { z13.s }, p0, [x7]
    add x7, x7, x4
    beq label_23
    st1w { z14.s }, p0, [x7]
    add x7, x7, x4
KAI_ASM_LABEL(label_23)  // Store to output array: Accumulator row 1 Oddments: Skip
    subs x6, x6, x3
    beq label_32
    cmp x6, x5
    mov x12, #0
    csel x3, x6, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_25
KAI_ASM_LABEL(label_24)  // Store to output array: Accumulator row 2 Loop: Repeat
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    add x12, x12, #0x4
    st1w { z8.s }, p0, [x7]
    add x7, x7, x4
    cmp x12, x2, LSL #2
    st1w { z9.s }, p0, [x7]
    add x7, x7, x4
    st1w { z10.s }, p0, [x7]
    add x7, x7, x4
    st1w { z11.s }, p0, [x7]
    add x7, x7, x4
    blt label_24
KAI_ASM_LABEL(label_25)  // Store to output array: Accumulator row 2 Loop: Skip
    cbz x1, label_27
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860450)  // mova { z16.s-z19.s }, za2h.s[x12]
    st1w { z16.s }, p0, [x7]
    add x7, x7, x4
    beq label_27
    subs x1, x1, #0x1
    st1w { z17.s }, p0, [x7]
    add x7, x7, x4
    beq label_27
    st1w { z18.s }, p0, [x7]
    add x7, x7, x4
KAI_ASM_LABEL(label_27)  // Store to output array: Accumulator row 2 Oddments: Skip
    subs x6, x6, x3
    beq label_32
    cmp x6, x5
    mov x12, #0
    csel x1, x6, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: Accumulator row 3 Loop: Repeat
    KAI_ASM_INST(0xc0860470)  // mova { z16.s-z19.s }, za3h.s[x12]
    add x12, x12, #0x4
    st1w { z16.s }, p0, [x7]
    add x7, x7, x4
    cmp x12, x2, LSL #2
    st1w { z17.s }, p0, [x7]
    add x7, x7, x4
    st1w { z18.s }, p0, [x7]
    add x7, x7, x4
    st1w { z19.s }, p0, [x7]
    add x7, x7, x4
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: Accumulator row 3 Loop: Skip
    cbz x1, label_31
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    st1w { z12.s }, p0, [x7]
    add x7, x7, x4
    beq label_31
    subs x1, x1, #0x1
    st1w { z13.s }, p0, [x7]
    add x7, x7, x4
    beq label_31
    st1w { z14.s }, p0, [x7]
KAI_ASM_LABEL(label_31)  // Store to output array: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_32)  // Store to output array: No more blocks
    tbz x21, #0, label_35
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_34)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c298)  // ld1w { z24.s-z27.s }, pn8.b/Z, [x20]
    KAI_ASM_INST(0xa041c28c)  // ld1w { z12.s-z15.s }, pn8.b/Z, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c29c)  // ld1w { z28.s-z31.s }, pn8.b/Z, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c284)  // ld1w { z4.s-z7.s }, pn8.b/Z, [x20, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840700)  // mova za0h.s[x12], { z24.s-z27.s }
    addvl x20, x20, #16
    KAI_ASM_INST(0xc0840581)  // mova za1h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840782)  // mova za2h.s[x12], { z28.s-z31.s }
    KAI_ASM_INST(0xc0840483)  // mova za3h.s[x12], { z4.s-z7.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_34
KAI_ASM_LABEL(label_35)  // End block
    incw x9
    cmp x9, x13
    blt label_4
    ldr x1, [x0, #0x70]
    incw x15, ALL, MUL #4
    mov x19, x17
    cmp x15, x14
    mov x11, x8
    add x17, x19, x1
    blt label_3
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldr x21, [sp, 16]
    ldp d8, d9, [sp, 24]
    ldp d10, d11, [sp, 40]
    ldp d12, d13, [sp, 56]
    ldp d14, d15, [sp, 72]
    ldp x19, x20, [sp], 96
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_4VLx1VL)

    KAI_ASM_END
