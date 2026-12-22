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

    KAI_ASM_CODE(sme2_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)
    stp x19, x20, [sp, -96]!
    stp x21, x22, [sp, 16]
    stp d8, d9, [sp, 32]
    stp d10, d11, [sp, 48]
    stp d12, d13, [sp, 64]
    stp d14, d15, [sp, 80]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xff800000
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207810)  // ptrue pn8.b
    mov x22, #0
    ldr x2, [x0, #0x50]
    mov x8, #0x7f800000
    mov x7, #0x3f800000
    ldr w4, [x0, #0xa8]
    ptrue p1.b
    cmp x1, XZR
    ldr w3, [x0, #0xac]
    cset x1, NE
    cmp x2, XZR
    ldr w6, [x0, #0x90]
    cset x2, EQ
    cmp x4, x5
    ldr x5, [x0, #0x48]
    orr x22, x22, x1
    cset x1, NE
    ldr w4, [x0, #0x94]
    cmp x3, x8
    orr x22, x22, x2, LSL #1
    ldr x21, [x0, #0x68]
    cset x3, NE
    cmp x6, x7
    ldr x2, [x0, #0x70]
    orr x22, x22, x1, LSL #2
    cset x1, NE
    cmp x5, #0
    orr x22, x22, x3, LSL #2
    csel x4, x4, XZR, EQ
    orr x22, x22, x1, LSL #3
    tst w4, #0x7fffffff
    orr x22, x22, x1, LSL #2
    cset x1, NE
    mov x20, x21
    orr x22, x22, x1, LSL #4
    add x19, x21, x2
    orr x22, x22, x1, LSL #3
    orr x22, x22, x1, LSL #2
    tbz x22, #0, label_2
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040c2b4)  // ld1w { z20.s-z23.s }, pn8.b/Z, [x21]
    KAI_ASM_INST(0xa041c2bc)  // ld1w { z28.s-z31.s }, pn8.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c2a4)  // ld1w { z4.s-z7.s }, pn8.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c2b0)  // ld1w { z16.s-z19.s }, pn8.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840680)  // mova za0h.s[x12], { z20.s-z23.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840781)  // mova za1h.s[x12], { z28.s-z31.s }
    KAI_ASM_INST(0xc0840482)  // mova za2h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xc0840603)  // mova za3h.s[x12], { z16.s-z19.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x17, [x0, #0x10]
    mov x16, #0
    ldr x15, [x0, #0]
    ldr x14, [x0, #0x8]
    add x17, x17, #0x3
    ldr x13, [x0, #0x20]
    lsr x17, x17, #0x2
KAI_ASM_LABEL(label_3)  // M loop
    ldr x11, [x0, #0x30]
    mov x10, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x9, x13
    whilelt p0.s, x10, x14
    tbnz x22, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    ld1w { z22.s }, p0/Z, [x1, x10, LSL #2]
    KAI_ASM_INST(0xc09026c0)  // addha za0.s, p1/M, p1/M, z22.s
    KAI_ASM_INST(0xc09026c1)  // addha za1.s, p1/M, p1/M, z22.s
    KAI_ASM_INST(0xc09026c2)  // addha za2.s, p1/M, p1/M, z22.s
    KAI_ASM_INST(0xc09026c3)  // addha za3.s, p1/M, p1/M, z22.s
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x10
    mov x2, x16
    incw x1
    incw x2, ALL, MUL #4
    cmp x1, x14
    mov x1, x22
    csel x2, x16, x2, LT
    bfm x22, XZR, #0, #0  // bfc x22, #0, #0x1
    csel x21, x21, x19, LT
    cmp x2, x15
    csel x22, x1, x22, LT
KAI_ASM_LABEL(label_6)  // Prepare accumulators: End
    lsr x2, x17, #0x2
    and x1, x17, #0x3
    cbz x2, label_9
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa1408123)  // ld1b { z3.b, z7.b, z11.b, z15.b }, pn8.b/Z, [x9]
    KAI_ASM_INST(0xa1418120)  // ld1b { z0.b, z4.b, z8.b, z12.b }, pn8.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0xa1428130)  // ld1b { z16.b, z20.b, z24.b, z28.b }, pn8.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0xa1438122)  // ld1b { z2.b, z6.b, z10.b, z14.b }, pn8.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    KAI_ASM_INST(0xa1408172)  // ld1b { z18.b, z22.b, z26.b, z30.b }, pn8.b/Z, [x11]
    addvl x11, x11, #4
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0922460)  // smopa za0.s, p1/M, p1/M, z3.b, z18.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa09224e1)  // smopa za1.s, p1/M, p1/M, z7.b, z18.b
    KAI_ASM_INST(0xa0922562)  // smopa za2.s, p1/M, p1/M, z11.b, z18.b
    KAI_ASM_INST(0xa09225e3)  // smopa za3.s, p1/M, p1/M, z15.b, z18.b
    KAI_ASM_INST(0xa1408123)  // ld1b { z3.b, z7.b, z11.b, z15.b }, pn8.b/Z, [x9]
    KAI_ASM_INST(0xa0962400)  // smopa za0.s, p1/M, p1/M, z0.b, z22.b
    KAI_ASM_INST(0xa0962481)  // smopa za1.s, p1/M, p1/M, z4.b, z22.b
    KAI_ASM_INST(0xa0962502)  // smopa za2.s, p1/M, p1/M, z8.b, z22.b
    KAI_ASM_INST(0xa0962583)  // smopa za3.s, p1/M, p1/M, z12.b, z22.b
    KAI_ASM_INST(0xa1418120)  // ld1b { z0.b, z4.b, z8.b, z12.b }, pn8.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0xa09a2600)  // smopa za0.s, p1/M, p1/M, z16.b, z26.b
    KAI_ASM_INST(0xa09a2681)  // smopa za1.s, p1/M, p1/M, z20.b, z26.b
    KAI_ASM_INST(0xa09a2702)  // smopa za2.s, p1/M, p1/M, z24.b, z26.b
    KAI_ASM_INST(0xa09a2783)  // smopa za3.s, p1/M, p1/M, z28.b, z26.b
    KAI_ASM_INST(0xa1428130)  // ld1b { z16.b, z20.b, z24.b, z28.b }, pn8.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0xa09e2440)  // smopa za0.s, p1/M, p1/M, z2.b, z30.b
    KAI_ASM_INST(0xa09e24c1)  // smopa za1.s, p1/M, p1/M, z6.b, z30.b
    KAI_ASM_INST(0xa09e2542)  // smopa za2.s, p1/M, p1/M, z10.b, z30.b
    KAI_ASM_INST(0xa09e25c3)  // smopa za3.s, p1/M, p1/M, z14.b, z30.b
    KAI_ASM_INST(0xa1438122)  // ld1b { z2.b, z6.b, z10.b, z14.b }, pn8.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    KAI_ASM_INST(0xa1408172)  // ld1b { z18.b, z22.b, z26.b, z30.b }, pn8.b/Z, [x11]
    addvl x11, x11, #4
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0922460)  // smopa za0.s, p1/M, p1/M, z3.b, z18.b
    KAI_ASM_INST(0xa09224e1)  // smopa za1.s, p1/M, p1/M, z7.b, z18.b
    KAI_ASM_INST(0xa0922562)  // smopa za2.s, p1/M, p1/M, z11.b, z18.b
    KAI_ASM_INST(0xa09225e3)  // smopa za3.s, p1/M, p1/M, z15.b, z18.b
    KAI_ASM_INST(0xa0962400)  // smopa za0.s, p1/M, p1/M, z0.b, z22.b
    KAI_ASM_INST(0xa0962481)  // smopa za1.s, p1/M, p1/M, z4.b, z22.b
    KAI_ASM_INST(0xa0962502)  // smopa za2.s, p1/M, p1/M, z8.b, z22.b
    KAI_ASM_INST(0xa0962583)  // smopa za3.s, p1/M, p1/M, z12.b, z22.b
    KAI_ASM_INST(0xa09a2600)  // smopa za0.s, p1/M, p1/M, z16.b, z26.b
    KAI_ASM_INST(0xa09a2681)  // smopa za1.s, p1/M, p1/M, z20.b, z26.b
    KAI_ASM_INST(0xa09a2702)  // smopa za2.s, p1/M, p1/M, z24.b, z26.b
    KAI_ASM_INST(0xa09a2783)  // smopa za3.s, p1/M, p1/M, z28.b, z26.b
    KAI_ASM_INST(0xa09e2440)  // smopa za0.s, p1/M, p1/M, z2.b, z30.b
    KAI_ASM_INST(0xa09e24c1)  // smopa za1.s, p1/M, p1/M, z6.b, z30.b
    KAI_ASM_INST(0xa09e2542)  // smopa za2.s, p1/M, p1/M, z10.b, z30.b
    KAI_ASM_INST(0xa09e25c3)  // smopa za3.s, p1/M, p1/M, z14.b, z30.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    KAI_ASM_INST(0xa1408132)  // ld1b { z18.b, z22.b, z26.b, z30.b }, pn8.b/Z, [x9]
    subs x1, x1, #0x1
    addvl x9, x9, #4
    ld1b { z2.b }, p1/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0xa0822640)  // smopa za0.s, p1/M, p1/M, z18.b, z2.b
    KAI_ASM_INST(0xa08226c1)  // smopa za1.s, p1/M, p1/M, z22.b, z2.b
    KAI_ASM_INST(0xa0822742)  // smopa za2.s, p1/M, p1/M, z26.b, z2.b
    KAI_ASM_INST(0xa08227c3)  // smopa za3.s, p1/M, p1/M, z30.b, z2.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x22, #1, label_15
    tbz x22, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c2a0)  // ld1w { z0.s-z3.s }, pn8.b/Z, [x21]
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c2ac)  // ld1w { z12.s-z15.s }, pn8.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xc0860458)  // mova { z24.s-z27.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c2a8)  // ld1w { z8.s-z11.s }, pn8.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c2b4)  // ld1w { z20.s-z23.s }, pn8.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840400)  // mova za0h.s[x12], { z0.s-z3.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840581)  // mova za1h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xa060c29c)  // st1w { z28.s-z31.s }, pn8.b, [x20]
    KAI_ASM_INST(0xc0840502)  // mova za2h.s[x12], { z8.s-z11.s }
    KAI_ASM_INST(0xa061c290)  // st1w { z16.s-z19.s }, pn8.b, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840683)  // mova za3h.s[x12], { z20.s-z23.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c298)  // st1w { z24.s-z27.s }, pn8.b, [x20, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c284)  // st1w { z4.s-z7.s }, pn8.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_12
    b label_55
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086042c)  // mova { z12.s-z15.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860450)  // mova { z16.s-z19.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c29c)  // st1w { z28.s-z31.s }, pn8.b, [x20]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c28c)  // st1w { z12.s-z15.s }, pn8.b, [x20, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c290)  // st1w { z16.s-z19.s }, pn8.b, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c284)  // st1w { z4.s-z7.s }, pn8.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_14
    b label_55
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x15, x16
    ldr x6, [x0, #0x58]
    add x8, x8, x10, LSL #2  // C += n
    madd x8, x16, x6, x8  // C += m * ldc
    tbnz x22, #4, label_34
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x4
    mov z30.s, #0
    KAI_ASM_INST(0x8540c43b)  // ld1rw { z27.s }, p1/Z, [x1]
    cbz x2, label_16
    add x2, x2, x10, LSL #2
    add x1, x0, #0x94
    ld1w { z30.s }, p0/Z, [x2]
    KAI_ASM_INST(0x8540c42b)  // ld1rw { z11.s }, p1/Z, [x1]
    fmul z30.s, z30.s, z11.s
KAI_ASM_LABEL(label_16)  // Store to output array: No beta: no late bias
    cmp x7, x4
    add x2, x0, #0xa8
    csel x3, x7, x4, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c44a)  // ld1rw { z10.s }, p1/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540c421)  // ld1rw { z1.s }, p1/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_18
KAI_ASM_LABEL(label_17)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860414)  // mova { z20.s-z23.s }, za0h.s[x12]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc132e294)  // scvtf { z20.s-z23.s }, { z20.s-z23.s }
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z27.s, z30.s
    fmad z21.s, p1/M, z27.s, z30.s
    fmad z22.s, p1/M, z27.s, z30.s
    fmad z23.s, p1/M, z27.s, z30.s
    KAI_ASM_INST(0xc1a1c954)  // fclamp { z20.s-z23.s }, z10.s, z1.s
    st1w { z20.s }, p0, [x8]
    add x8, x8, x6
    st1w { z21.s }, p0, [x8]
    add x8, x8, x6
    st1w { z22.s }, p0, [x8]
    add x8, x8, x6
    st1w { z23.s }, p0, [x8]
    add x8, x8, x6
    blt label_17
KAI_ASM_LABEL(label_18)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_20
    KAI_ASM_INST(0xc0860410)  // mova { z16.s-z19.s }, za0h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc132e210)  // scvtf { z16.s-z19.s }, { z16.s-z19.s }
    fmad z16.s, p1/M, z27.s, z30.s
    fmad z17.s, p1/M, z27.s, z30.s
    fmad z18.s, p1/M, z27.s, z30.s
    fmad z19.s, p1/M, z27.s, z30.s
    KAI_ASM_INST(0xc1a1c950)  // fclamp { z16.s-z19.s }, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_20
    subs x1, x1, #0x1
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_20
    st1w { z18.s }, p0, [x8]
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
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc132e084)  // scvtf { z4.s-z7.s }, { z4.s-z7.s }
    cmp x12, x2, LSL #2
    fmad z4.s, p1/M, z27.s, z30.s
    fmad z5.s, p1/M, z27.s, z30.s
    fmad z6.s, p1/M, z27.s, z30.s
    fmad z7.s, p1/M, z27.s, z30.s
    KAI_ASM_INST(0xc1a1c944)  // fclamp { z4.s-z7.s }, z10.s, z1.s
    st1w { z4.s }, p0, [x8]
    add x8, x8, x6
    st1w { z5.s }, p0, [x8]
    add x8, x8, x6
    st1w { z6.s }, p0, [x8]
    add x8, x8, x6
    st1w { z7.s }, p0, [x8]
    add x8, x8, x6
    blt label_21
KAI_ASM_LABEL(label_22)  // Store to output array: No beta: Accumulator row 1 Loop: Skip
    cbz x1, label_24
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc132e210)  // scvtf { z16.s-z19.s }, { z16.s-z19.s }
    fmad z16.s, p1/M, z27.s, z30.s
    fmad z17.s, p1/M, z27.s, z30.s
    fmad z18.s, p1/M, z27.s, z30.s
    fmad z19.s, p1/M, z27.s, z30.s
    KAI_ASM_INST(0xc1a1c950)  // fclamp { z16.s-z19.s }, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_24
    subs x1, x1, #0x1
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_24
    st1w { z18.s }, p0, [x8]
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
    KAI_ASM_INST(0xc0860450)  // mova { z16.s-z19.s }, za2h.s[x12]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc132e210)  // scvtf { z16.s-z19.s }, { z16.s-z19.s }
    cmp x12, x2, LSL #2
    fmad z16.s, p1/M, z27.s, z30.s
    fmad z17.s, p1/M, z27.s, z30.s
    fmad z18.s, p1/M, z27.s, z30.s
    fmad z19.s, p1/M, z27.s, z30.s
    KAI_ASM_INST(0xc1a1c950)  // fclamp { z16.s-z19.s }, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    st1w { z19.s }, p0, [x8]
    add x8, x8, x6
    blt label_25
KAI_ASM_LABEL(label_26)  // Store to output array: No beta: Accumulator row 2 Loop: Skip
    cbz x1, label_28
    KAI_ASM_INST(0xc0860444)  // mova { z4.s-z7.s }, za2h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc132e084)  // scvtf { z4.s-z7.s }, { z4.s-z7.s }
    fmad z4.s, p1/M, z27.s, z30.s
    fmad z5.s, p1/M, z27.s, z30.s
    fmad z6.s, p1/M, z27.s, z30.s
    fmad z7.s, p1/M, z27.s, z30.s
    KAI_ASM_INST(0xc1a1c944)  // fclamp { z4.s-z7.s }, z10.s, z1.s
    st1w { z4.s }, p0, [x8]
    add x8, x8, x6
    beq label_28
    subs x1, x1, #0x1
    st1w { z5.s }, p0, [x8]
    add x8, x8, x6
    beq label_28
    st1w { z6.s }, p0, [x8]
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
    KAI_ASM_INST(0xc0860474)  // mova { z20.s-z23.s }, za3h.s[x12]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc132e294)  // scvtf { z20.s-z23.s }, { z20.s-z23.s }
    cmp x12, x2, LSL #2
    fmad z20.s, p1/M, z27.s, z30.s
    fmad z21.s, p1/M, z27.s, z30.s
    fmad z22.s, p1/M, z27.s, z30.s
    fmad z23.s, p1/M, z27.s, z30.s
    KAI_ASM_INST(0xc1a1c954)  // fclamp { z20.s-z23.s }, z10.s, z1.s
    st1w { z20.s }, p0, [x8]
    add x8, x8, x6
    st1w { z21.s }, p0, [x8]
    add x8, x8, x6
    st1w { z22.s }, p0, [x8]
    add x8, x8, x6
    st1w { z23.s }, p0, [x8]
    add x8, x8, x6
    blt label_29
KAI_ASM_LABEL(label_30)  // Store to output array: No beta: Accumulator row 3 Loop: Skip
    cbz x1, label_32
    KAI_ASM_INST(0xc0860470)  // mova { z16.s-z19.s }, za3h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc132e210)  // scvtf { z16.s-z19.s }, { z16.s-z19.s }
    fmad z16.s, p1/M, z27.s, z30.s
    fmad z17.s, p1/M, z27.s, z30.s
    fmad z18.s, p1/M, z27.s, z30.s
    fmad z19.s, p1/M, z27.s, z30.s
    KAI_ASM_INST(0xc1a1c950)  // fclamp { z16.s-z19.s }, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_32
    subs x1, x1, #0x1
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    beq label_32
    st1w { z18.s }, p0, [x8]
KAI_ASM_LABEL(label_32)  // Store to output array: No beta: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_33)  // Store to output array: No beta: No more blocks
    b label_53
KAI_ASM_LABEL(label_34)  // Store to output array: No beta: Skip
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x5
    mov z18.s, #0
    KAI_ASM_INST(0x8540c43b)  // ld1rw { z27.s }, p1/Z, [x1]
    cbz x2, label_35
    add x2, x2, x10, LSL #2
    add x1, x0, #0x94
    ld1w { z18.s }, p0/Z, [x2]
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fmul z18.s, z18.s, z16.s
KAI_ASM_LABEL(label_35)  // Store to output array: no late bias
    cmp x7, x5
    add x1, x0, #0x94
    csel x4, x7, x5, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c46a)  // ld1rw { z10.s }, p1/Z, [x3]
    KAI_ASM_INST(0x8540c421)  // ld1rw { z1.s }, p1/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_37
KAI_ASM_LABEL(label_36)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    cmp x12, x2, LSL #2
    fmad z28.s, p1/M, z27.s, z18.s
    fmad z29.s, p1/M, z27.s, z18.s
    fmad z30.s, p1/M, z27.s, z18.s
    fmad z31.s, p1/M, z27.s, z18.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z31.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_36
KAI_ASM_LABEL(label_37)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_39
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    fmad z28.s, p1/M, z27.s, z18.s
    fmad z29.s, p1/M, z27.s, z18.s
    fmad z30.s, p1/M, z27.s, z18.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_39
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_39
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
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
    KAI_ASM_INST(0xc086043c)  // mova { z28.s-z31.s }, za1h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    cmp x12, x2, LSL #2
    fmad z28.s, p1/M, z27.s, z18.s
    fmad z29.s, p1/M, z27.s, z18.s
    fmad z30.s, p1/M, z27.s, z18.s
    fmad z31.s, p1/M, z27.s, z18.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z31.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_40
KAI_ASM_LABEL(label_41)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_43
    KAI_ASM_INST(0xc086043c)  // mova { z28.s-z31.s }, za1h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    fmad z28.s, p1/M, z27.s, z18.s
    fmad z29.s, p1/M, z27.s, z18.s
    fmad z30.s, p1/M, z27.s, z18.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_43
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_43
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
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
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    cmp x12, x2, LSL #2
    fmad z28.s, p1/M, z27.s, z18.s
    fmad z29.s, p1/M, z27.s, z18.s
    fmad z30.s, p1/M, z27.s, z18.s
    fmad z31.s, p1/M, z27.s, z18.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z31.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_44
KAI_ASM_LABEL(label_45)  // Store to output array: Accumulator row 2 Loop: Skip
    cbz x1, label_47
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    fmad z28.s, p1/M, z27.s, z18.s
    fmad z29.s, p1/M, z27.s, z18.s
    fmad z30.s, p1/M, z27.s, z18.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_47
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_47
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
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
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    cmp x12, x2, LSL #2
    fmad z28.s, p1/M, z27.s, z18.s
    fmad z29.s, p1/M, z27.s, z18.s
    fmad z30.s, p1/M, z27.s, z18.s
    fmad z31.s, p1/M, z27.s, z18.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z31.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_48
KAI_ASM_LABEL(label_49)  // Store to output array: Accumulator row 3 Loop: Skip
    cbz x1, label_51
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    fmad z28.s, p1/M, z27.s, z18.s
    fmad z29.s, p1/M, z27.s, z18.s
    fmad z30.s, p1/M, z27.s, z18.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_51
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_51
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64a12550)  // fclamp z16.s, z10.s, z1.s
    st1w { z16.s }, p0, [x8]
KAI_ASM_LABEL(label_51)  // Store to output array: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_52)  // Store to output array: No more blocks
KAI_ASM_LABEL(label_53)  // Store to output array: End
    tbz x22, #0, label_55
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_54)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c2b8)  // ld1w { z24.s-z27.s }, pn8.b/Z, [x21]
    KAI_ASM_INST(0xa041c2a0)  // ld1w { z0.s-z3.s }, pn8.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c2bc)  // ld1w { z28.s-z31.s }, pn8.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c2a4)  // ld1w { z4.s-z7.s }, pn8.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840700)  // mova za0h.s[x12], { z24.s-z27.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840401)  // mova za1h.s[x12], { z0.s-z3.s }
    KAI_ASM_INST(0xc0840782)  // mova za2h.s[x12], { z28.s-z31.s }
    KAI_ASM_INST(0xc0840483)  // mova za3h.s[x12], { z4.s-z7.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_54
KAI_ASM_LABEL(label_55)  // End block
    incw x10
    cmp x10, x14
    blt label_4
    ldr x1, [x0, #0x70]
    incw x16, ALL, MUL #4
    mov x20, x19
    cmp x16, x15
    mov x13, x9
    add x19, x20, x1
    blt label_3
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldp x21, x22, [sp, 16]
    ldp d8, d9, [sp, 32]
    ldp d10, d11, [sp, 48]
    ldp d12, d13, [sp, 64]
    ldp d14, d15, [sp, 80]
    ldp x19, x20, [sp], 96
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_4VLx1VL)

    KAI_ASM_END
