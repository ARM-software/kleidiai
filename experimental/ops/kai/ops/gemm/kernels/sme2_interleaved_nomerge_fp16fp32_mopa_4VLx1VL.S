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

    KAI_ASM_CODE(sme2_interleaved_nomerge_fp16fp32_mopa_4VLx1VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_fp16fp32_mopa_4VLx1VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_fp16fp32_mopa_4VLx1VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_fp16fp32_mopa_4VLx1VL)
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
    ldr x5, [x0, #0x40]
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
    KAI_ASM_INST(0xa040c2a0)  // ld1w { z0.s-z3.s }, pn8.b/Z, [x21]
    KAI_ASM_INST(0xa041c2b8)  // ld1w { z24.s-z27.s }, pn8.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c2a8)  // ld1w { z8.s-z11.s }, pn8.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c2a4)  // ld1w { z4.s-z7.s }, pn8.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840400)  // mova za0h.s[x12], { z0.s-z3.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840701)  // mova za1h.s[x12], { z24.s-z27.s }
    KAI_ASM_INST(0xc0840502)  // mova za2h.s[x12], { z8.s-z11.s }
    KAI_ASM_INST(0xc0840483)  // mova za3h.s[x12], { z4.s-z7.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x17, [x0, #0x10]
    mov x16, #0
    ldr x15, [x0, #0]
    ldr x14, [x0, #0x8]
    add x17, x17, #0x1
    ldr x13, [x0, #0x20]
    lsr x17, x17, #0x1
KAI_ASM_LABEL(label_3)  // M loop
    ldr x11, [x0, #0x30]
    mov x10, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x9, x13
    whilelt p0.s, x10, x14
    tbnz x22, #0, label_5
    ldr x2, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x2, label_6
    add x1, x0, #0x94
    ld1w { z25.s }, p0/Z, [x2, x10, LSL #2]
    KAI_ASM_INST(0x8540c42d)  // ld1rw { z13.s }, p1/Z, [x1]
    KAI_ASM_INST(0x809925a0)  // fmopa za0.s, p1/M, p1/M, z13.s, z25.s
    KAI_ASM_INST(0x809925a1)  // fmopa za1.s, p1/M, p1/M, z13.s, z25.s
    KAI_ASM_INST(0x809925a2)  // fmopa za2.s, p1/M, p1/M, z13.s, z25.s
    KAI_ASM_INST(0x809925a3)  // fmopa za3.s, p1/M, p1/M, z13.s, z25.s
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
    KAI_ASM_INST(0xa040a128)  // ld1h { z8.h-z11.h }, pn8.b/Z, [x9]
    KAI_ASM_INST(0xa041a120)  // ld1h { z0.h-z3.h }, pn8.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0xa142a131)  // ld1h { z17.h, z21.h, z25.h, z29.h }, pn8.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0xa143a133)  // ld1h { z19.h, z23.h, z27.h, z31.h }, pn8.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    KAI_ASM_INST(0xa140a172)  // ld1h { z18.h, z22.h, z26.h, z30.h }, pn8.b/Z, [x11]
    addvl x11, x11, #4
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x81b22500)  // fmopa za0.s, p1/M, p1/M, z8.h, z18.h
    subs x2, x2, #0x1
    KAI_ASM_INST(0x81b22521)  // fmopa za1.s, p1/M, p1/M, z9.h, z18.h
    KAI_ASM_INST(0x81b22542)  // fmopa za2.s, p1/M, p1/M, z10.h, z18.h
    KAI_ASM_INST(0x81b22563)  // fmopa za3.s, p1/M, p1/M, z11.h, z18.h
    KAI_ASM_INST(0xa040a128)  // ld1h { z8.h-z11.h }, pn8.b/Z, [x9]
    KAI_ASM_INST(0x81b62400)  // fmopa za0.s, p1/M, p1/M, z0.h, z22.h
    KAI_ASM_INST(0x81b62421)  // fmopa za1.s, p1/M, p1/M, z1.h, z22.h
    KAI_ASM_INST(0x81b62442)  // fmopa za2.s, p1/M, p1/M, z2.h, z22.h
    KAI_ASM_INST(0x81b62463)  // fmopa za3.s, p1/M, p1/M, z3.h, z22.h
    KAI_ASM_INST(0xa041a120)  // ld1h { z0.h-z3.h }, pn8.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0x81ba2620)  // fmopa za0.s, p1/M, p1/M, z17.h, z26.h
    KAI_ASM_INST(0x81ba26a1)  // fmopa za1.s, p1/M, p1/M, z21.h, z26.h
    KAI_ASM_INST(0x81ba2722)  // fmopa za2.s, p1/M, p1/M, z25.h, z26.h
    KAI_ASM_INST(0x81ba27a3)  // fmopa za3.s, p1/M, p1/M, z29.h, z26.h
    KAI_ASM_INST(0xa142a131)  // ld1h { z17.h, z21.h, z25.h, z29.h }, pn8.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0x81be2660)  // fmopa za0.s, p1/M, p1/M, z19.h, z30.h
    KAI_ASM_INST(0x81be26e1)  // fmopa za1.s, p1/M, p1/M, z23.h, z30.h
    KAI_ASM_INST(0x81be2762)  // fmopa za2.s, p1/M, p1/M, z27.h, z30.h
    KAI_ASM_INST(0x81be27e3)  // fmopa za3.s, p1/M, p1/M, z31.h, z30.h
    KAI_ASM_INST(0xa143a133)  // ld1h { z19.h, z23.h, z27.h, z31.h }, pn8.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    KAI_ASM_INST(0xa140a172)  // ld1h { z18.h, z22.h, z26.h, z30.h }, pn8.b/Z, [x11]
    addvl x11, x11, #4
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x81b22500)  // fmopa za0.s, p1/M, p1/M, z8.h, z18.h
    KAI_ASM_INST(0x81b22521)  // fmopa za1.s, p1/M, p1/M, z9.h, z18.h
    KAI_ASM_INST(0x81b22542)  // fmopa za2.s, p1/M, p1/M, z10.h, z18.h
    KAI_ASM_INST(0x81b22563)  // fmopa za3.s, p1/M, p1/M, z11.h, z18.h
    KAI_ASM_INST(0x81b62400)  // fmopa za0.s, p1/M, p1/M, z0.h, z22.h
    KAI_ASM_INST(0x81b62421)  // fmopa za1.s, p1/M, p1/M, z1.h, z22.h
    KAI_ASM_INST(0x81b62442)  // fmopa za2.s, p1/M, p1/M, z2.h, z22.h
    KAI_ASM_INST(0x81b62463)  // fmopa za3.s, p1/M, p1/M, z3.h, z22.h
    KAI_ASM_INST(0x81ba2620)  // fmopa za0.s, p1/M, p1/M, z17.h, z26.h
    KAI_ASM_INST(0x81ba26a1)  // fmopa za1.s, p1/M, p1/M, z21.h, z26.h
    KAI_ASM_INST(0x81ba2722)  // fmopa za2.s, p1/M, p1/M, z25.h, z26.h
    KAI_ASM_INST(0x81ba27a3)  // fmopa za3.s, p1/M, p1/M, z29.h, z26.h
    KAI_ASM_INST(0x81be2660)  // fmopa za0.s, p1/M, p1/M, z19.h, z30.h
    KAI_ASM_INST(0x81be26e1)  // fmopa za1.s, p1/M, p1/M, z23.h, z30.h
    KAI_ASM_INST(0x81be2762)  // fmopa za2.s, p1/M, p1/M, z27.h, z30.h
    KAI_ASM_INST(0x81be27e3)  // fmopa za3.s, p1/M, p1/M, z31.h, z30.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    KAI_ASM_INST(0xa140a130)  // ld1h { z16.h, z20.h, z24.h, z28.h }, pn8.b/Z, [x9]
    subs x1, x1, #0x1
    addvl x9, x9, #4
    ld1h { z15.h }, p1/Z, [x11]
    addvl x11, x11, #1
    KAI_ASM_INST(0x81af2600)  // fmopa za0.s, p1/M, p1/M, z16.h, z15.h
    KAI_ASM_INST(0x81af2681)  // fmopa za1.s, p1/M, p1/M, z20.h, z15.h
    KAI_ASM_INST(0x81af2702)  // fmopa za2.s, p1/M, p1/M, z24.h, z15.h
    KAI_ASM_INST(0x81af2783)  // fmopa za3.s, p1/M, p1/M, z28.h, z15.h
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x22, #1, label_15
    tbz x22, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c2bc)  // ld1w { z28.s-z31.s }, pn8.b/Z, [x21]
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c2a8)  // ld1w { z8.s-z11.s }, pn8.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860470)  // mova { z16.s-z19.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c2b8)  // ld1w { z24.s-z27.s }, pn8.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c2b4)  // ld1w { z20.s-z23.s }, pn8.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840780)  // mova za0h.s[x12], { z28.s-z31.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840501)  // mova za1h.s[x12], { z8.s-z11.s }
    KAI_ASM_INST(0xa060c280)  // st1w { z0.s-z3.s }, pn8.b, [x20]
    KAI_ASM_INST(0xc0840702)  // mova za2h.s[x12], { z24.s-z27.s }
    KAI_ASM_INST(0xa061c284)  // st1w { z4.s-z7.s }, pn8.b, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840683)  // mova za3h.s[x12], { z20.s-z23.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c28c)  // st1w { z12.s-z15.s }, pn8.b, [x20, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c290)  // st1w { z16.s-z19.s }, pn8.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_12
    b label_89
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860410)  // mova { z16.s-z19.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860434)  // mova { z20.s-z23.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860468)  // mova { z8.s-z11.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c290)  // st1w { z16.s-z19.s }, pn8.b, [x20]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c294)  // st1w { z20.s-z23.s }, pn8.b, [x20, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c29c)  // st1w { z28.s-z31.s }, pn8.b, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c288)  // st1w { z8.s-z11.s }, pn8.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_14
    b label_89
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x15, x16
    ldr x6, [x0, #0x58]
    add x8, x8, x10, LSL #2  // C += n
    madd x8, x16, x6, x8  // C += m * ldc
    tbnz x22, #2, label_33
    cntw x4
    mov x12, #0
    cmp x7, x4
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    add x12, x12, #0x4
    st1w { z28.s }, p0, [x8]
    add x8, x8, x6
    cmp x12, x2, LSL #2
    st1w { z29.s }, p0, [x8]
    add x8, x8, x6
    st1w { z30.s }, p0, [x8]
    add x8, x8, x6
    st1w { z31.s }, p0, [x8]
    add x8, x8, x6
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    st1w { z4.s }, p0, [x8]
    add x8, x8, x6
    beq label_19
    subs x1, x1, #0x1
    st1w { z5.s }, p0, [x8]
    add x8, x8, x6
    beq label_19
    st1w { z6.s }, p0, [x8]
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
    KAI_ASM_INST(0xc0860434)  // mova { z20.s-z23.s }, za1h.s[x12]
    add x12, x12, #0x4
    st1w { z20.s }, p0, [x8]
    add x8, x8, x6
    cmp x12, x2, LSL #2
    st1w { z21.s }, p0, [x8]
    add x8, x8, x6
    st1w { z22.s }, p0, [x8]
    add x8, x8, x6
    st1w { z23.s }, p0, [x8]
    add x8, x8, x6
    blt label_20
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Accumulator row 1 Loop: Skip
    cbz x1, label_23
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    st1w { z4.s }, p0, [x8]
    add x8, x8, x6
    beq label_23
    subs x1, x1, #0x1
    st1w { z5.s }, p0, [x8]
    add x8, x8, x6
    beq label_23
    st1w { z6.s }, p0, [x8]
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
    KAI_ASM_INST(0xc0860444)  // mova { z4.s-z7.s }, za2h.s[x12]
    add x12, x12, #0x4
    st1w { z4.s }, p0, [x8]
    add x8, x8, x6
    cmp x12, x2, LSL #2
    st1w { z5.s }, p0, [x8]
    add x8, x8, x6
    st1w { z6.s }, p0, [x8]
    add x8, x8, x6
    st1w { z7.s }, p0, [x8]
    add x8, x8, x6
    blt label_24
KAI_ASM_LABEL(label_25)  // Store to output array: Fast path: Accumulator row 2 Loop: Skip
    cbz x1, label_27
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    st1w { z12.s }, p0, [x8]
    add x8, x8, x6
    beq label_27
    subs x1, x1, #0x1
    st1w { z13.s }, p0, [x8]
    add x8, x8, x6
    beq label_27
    st1w { z14.s }, p0, [x8]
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
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    add x12, x12, #0x4
    st1w { z12.s }, p0, [x8]
    add x8, x8, x6
    cmp x12, x2, LSL #2
    st1w { z13.s }, p0, [x8]
    add x8, x8, x6
    st1w { z14.s }, p0, [x8]
    add x8, x8, x6
    st1w { z15.s }, p0, [x8]
    add x8, x8, x6
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: Fast path: Accumulator row 3 Loop: Skip
    cbz x1, label_31
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    st1w { z12.s }, p0, [x8]
    add x8, x8, x6
    beq label_31
    subs x1, x1, #0x1
    st1w { z13.s }, p0, [x8]
    add x8, x8, x6
    beq label_31
    st1w { z14.s }, p0, [x8]
KAI_ASM_LABEL(label_31)  // Store to output array: Fast path: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_32)  // Store to output array: Fast path: No more blocks
    b label_87
KAI_ASM_LABEL(label_33)  // Store to output array: Fast path: Skip
    tbnz x22, #3, label_51
    cntw x4
    add x2, x0, #0xa8
    cmp x7, x4
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c45a)  // ld1rw { z26.s }, p1/Z, [x2]
    csel x3, x7, x4, LT
    KAI_ASM_INST(0x8540c43b)  // ld1rw { z27.s }, p1/Z, [x1]
    mov x12, #0
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_35
KAI_ASM_LABEL(label_34)  // Store to output array: Activation only: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc1bbcb40)  // fclamp { z0.s-z3.s }, z26.s, z27.s
    cmp x12, x2, LSL #2
    st1w { z0.s }, p0, [x8]
    add x8, x8, x6
    st1w { z1.s }, p0, [x8]
    add x8, x8, x6
    st1w { z2.s }, p0, [x8]
    add x8, x8, x6
    st1w { z3.s }, p0, [x8]
    add x8, x8, x6
    blt label_34
KAI_ASM_LABEL(label_35)  // Store to output array: Activation only: Accumulator row 0 Loop: Skip
    cbz x1, label_37
    KAI_ASM_INST(0xc086040c)  // mova { z12.s-z15.s }, za0h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc1bbcb4c)  // fclamp { z12.s-z15.s }, z26.s, z27.s
    st1w { z12.s }, p0, [x8]
    add x8, x8, x6
    beq label_37
    subs x1, x1, #0x1
    st1w { z13.s }, p0, [x8]
    add x8, x8, x6
    beq label_37
    st1w { z14.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_37)  // Store to output array: Activation only: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_50
    cmp x7, x4
    mov x12, #0
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_39
KAI_ASM_LABEL(label_38)  // Store to output array: Activation only: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0860420)  // mova { z0.s-z3.s }, za1h.s[x12]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc1bbcb40)  // fclamp { z0.s-z3.s }, z26.s, z27.s
    cmp x12, x2, LSL #2
    st1w { z0.s }, p0, [x8]
    add x8, x8, x6
    st1w { z1.s }, p0, [x8]
    add x8, x8, x6
    st1w { z2.s }, p0, [x8]
    add x8, x8, x6
    st1w { z3.s }, p0, [x8]
    add x8, x8, x6
    blt label_38
KAI_ASM_LABEL(label_39)  // Store to output array: Activation only: Accumulator row 1 Loop: Skip
    cbz x1, label_41
    KAI_ASM_INST(0xc086042c)  // mova { z12.s-z15.s }, za1h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc1bbcb4c)  // fclamp { z12.s-z15.s }, z26.s, z27.s
    st1w { z12.s }, p0, [x8]
    add x8, x8, x6
    beq label_41
    subs x1, x1, #0x1
    st1w { z13.s }, p0, [x8]
    add x8, x8, x6
    beq label_41
    st1w { z14.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_41)  // Store to output array: Activation only: Accumulator row 1 Oddments: Skip
    subs x7, x7, x3
    beq label_50
    cmp x7, x4
    mov x12, #0
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_43
KAI_ASM_LABEL(label_42)  // Store to output array: Activation only: Accumulator row 2 Loop: Repeat
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc1bbcb5c)  // fclamp { z28.s-z31.s }, z26.s, z27.s
    cmp x12, x2, LSL #2
    st1w { z28.s }, p0, [x8]
    add x8, x8, x6
    st1w { z29.s }, p0, [x8]
    add x8, x8, x6
    st1w { z30.s }, p0, [x8]
    add x8, x8, x6
    st1w { z31.s }, p0, [x8]
    add x8, x8, x6
    blt label_42
KAI_ASM_LABEL(label_43)  // Store to output array: Activation only: Accumulator row 2 Loop: Skip
    cbz x1, label_45
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc1bbcb4c)  // fclamp { z12.s-z15.s }, z26.s, z27.s
    st1w { z12.s }, p0, [x8]
    add x8, x8, x6
    beq label_45
    subs x1, x1, #0x1
    st1w { z13.s }, p0, [x8]
    add x8, x8, x6
    beq label_45
    st1w { z14.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_45)  // Store to output array: Activation only: Accumulator row 2 Oddments: Skip
    subs x7, x7, x3
    beq label_50
    cmp x7, x4
    mov x12, #0
    csel x1, x7, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_47
KAI_ASM_LABEL(label_46)  // Store to output array: Activation only: Accumulator row 3 Loop: Repeat
    KAI_ASM_INST(0xc0860474)  // mova { z20.s-z23.s }, za3h.s[x12]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc1bbcb54)  // fclamp { z20.s-z23.s }, z26.s, z27.s
    cmp x12, x2, LSL #2
    st1w { z20.s }, p0, [x8]
    add x8, x8, x6
    st1w { z21.s }, p0, [x8]
    add x8, x8, x6
    st1w { z22.s }, p0, [x8]
    add x8, x8, x6
    st1w { z23.s }, p0, [x8]
    add x8, x8, x6
    blt label_46
KAI_ASM_LABEL(label_47)  // Store to output array: Activation only: Accumulator row 3 Loop: Skip
    cbz x1, label_49
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc1bbcb5c)  // fclamp { z28.s-z31.s }, z26.s, z27.s
    st1w { z28.s }, p0, [x8]
    add x8, x8, x6
    beq label_49
    subs x1, x1, #0x1
    st1w { z29.s }, p0, [x8]
    add x8, x8, x6
    beq label_49
    st1w { z30.s }, p0, [x8]
KAI_ASM_LABEL(label_49)  // Store to output array: Activation only: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_50)  // Store to output array: Activation only: No more blocks
    b label_87
KAI_ASM_LABEL(label_51)  // Store to output array: Activation only: Skip
    tbnz x22, #4, label_69
    cntw x4
    add x1, x0, #0x90
    cmp x7, x4
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c439)  // ld1rw { z25.s }, p1/Z, [x1]
    csel x3, x7, x4, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c45a)  // ld1rw { z26.s }, p1/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540c43b)  // ld1rw { z27.s }, p1/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_53
KAI_ASM_LABEL(label_52)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860410)  // mova { z16.s-z19.s }, za0h.s[x12]
    add x12, x12, #0x4
    fmul z16.s, z16.s, z25.s
    fmul z17.s, z17.s, z25.s
    cmp x12, x2, LSL #2
    fmul z18.s, z18.s, z25.s
    fmul z19.s, z19.s, z25.s
    KAI_ASM_INST(0xc1bbcb50)  // fclamp { z16.s-z19.s }, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    st1w { z19.s }, p0, [x8]
    add x8, x8, x6
    blt label_52
KAI_ASM_LABEL(label_53)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_55
    KAI_ASM_INST(0xc086040c)  // mova { z12.s-z15.s }, za0h.s[x12]
    subs x1, x1, #0x1
    fmul z12.s, z12.s, z25.s
    fmul z13.s, z13.s, z25.s
    fmul z14.s, z14.s, z25.s
    fmul z15.s, z15.s, z25.s
    KAI_ASM_INST(0xc1bbcb4c)  // fclamp { z12.s-z15.s }, z26.s, z27.s
    st1w { z12.s }, p0, [x8]
    add x8, x8, x6
    beq label_55
    subs x1, x1, #0x1
    st1w { z13.s }, p0, [x8]
    add x8, x8, x6
    beq label_55
    st1w { z14.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_55)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_68
    cmp x7, x4
    mov x12, #0
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_57
KAI_ASM_LABEL(label_56)  // Store to output array: No beta: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    add x12, x12, #0x4
    fmul z16.s, z16.s, z25.s
    fmul z17.s, z17.s, z25.s
    cmp x12, x2, LSL #2
    fmul z18.s, z18.s, z25.s
    fmul z19.s, z19.s, z25.s
    KAI_ASM_INST(0xc1bbcb50)  // fclamp { z16.s-z19.s }, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    st1w { z17.s }, p0, [x8]
    add x8, x8, x6
    st1w { z18.s }, p0, [x8]
    add x8, x8, x6
    st1w { z19.s }, p0, [x8]
    add x8, x8, x6
    blt label_56
KAI_ASM_LABEL(label_57)  // Store to output array: No beta: Accumulator row 1 Loop: Skip
    cbz x1, label_59
    KAI_ASM_INST(0xc086042c)  // mova { z12.s-z15.s }, za1h.s[x12]
    subs x1, x1, #0x1
    fmul z12.s, z12.s, z25.s
    fmul z13.s, z13.s, z25.s
    fmul z14.s, z14.s, z25.s
    fmul z15.s, z15.s, z25.s
    KAI_ASM_INST(0xc1bbcb4c)  // fclamp { z12.s-z15.s }, z26.s, z27.s
    st1w { z12.s }, p0, [x8]
    add x8, x8, x6
    beq label_59
    subs x1, x1, #0x1
    st1w { z13.s }, p0, [x8]
    add x8, x8, x6
    beq label_59
    st1w { z14.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_59)  // Store to output array: No beta: Accumulator row 1 Oddments: Skip
    subs x7, x7, x3
    beq label_68
    cmp x7, x4
    mov x12, #0
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_61
KAI_ASM_LABEL(label_60)  // Store to output array: No beta: Accumulator row 2 Loop: Repeat
    KAI_ASM_INST(0xc0860444)  // mova { z4.s-z7.s }, za2h.s[x12]
    add x12, x12, #0x4
    fmul z4.s, z4.s, z25.s
    fmul z5.s, z5.s, z25.s
    cmp x12, x2, LSL #2
    fmul z6.s, z6.s, z25.s
    fmul z7.s, z7.s, z25.s
    KAI_ASM_INST(0xc1bbcb44)  // fclamp { z4.s-z7.s }, z26.s, z27.s
    st1w { z4.s }, p0, [x8]
    add x8, x8, x6
    st1w { z5.s }, p0, [x8]
    add x8, x8, x6
    st1w { z6.s }, p0, [x8]
    add x8, x8, x6
    st1w { z7.s }, p0, [x8]
    add x8, x8, x6
    blt label_60
KAI_ASM_LABEL(label_61)  // Store to output array: No beta: Accumulator row 2 Loop: Skip
    cbz x1, label_63
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    subs x1, x1, #0x1
    fmul z8.s, z8.s, z25.s
    fmul z9.s, z9.s, z25.s
    fmul z10.s, z10.s, z25.s
    fmul z11.s, z11.s, z25.s
    KAI_ASM_INST(0xc1bbcb48)  // fclamp { z8.s-z11.s }, z26.s, z27.s
    st1w { z8.s }, p0, [x8]
    add x8, x8, x6
    beq label_63
    subs x1, x1, #0x1
    st1w { z9.s }, p0, [x8]
    add x8, x8, x6
    beq label_63
    st1w { z10.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_63)  // Store to output array: No beta: Accumulator row 2 Oddments: Skip
    subs x7, x7, x3
    beq label_68
    cmp x7, x4
    mov x12, #0
    csel x1, x7, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_65
KAI_ASM_LABEL(label_64)  // Store to output array: No beta: Accumulator row 3 Loop: Repeat
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    add x12, x12, #0x4
    fmul z12.s, z12.s, z25.s
    fmul z13.s, z13.s, z25.s
    cmp x12, x2, LSL #2
    fmul z14.s, z14.s, z25.s
    fmul z15.s, z15.s, z25.s
    KAI_ASM_INST(0xc1bbcb4c)  // fclamp { z12.s-z15.s }, z26.s, z27.s
    st1w { z12.s }, p0, [x8]
    add x8, x8, x6
    st1w { z13.s }, p0, [x8]
    add x8, x8, x6
    st1w { z14.s }, p0, [x8]
    add x8, x8, x6
    st1w { z15.s }, p0, [x8]
    add x8, x8, x6
    blt label_64
KAI_ASM_LABEL(label_65)  // Store to output array: No beta: Accumulator row 3 Loop: Skip
    cbz x1, label_67
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    subs x1, x1, #0x1
    fmul z28.s, z28.s, z25.s
    fmul z29.s, z29.s, z25.s
    fmul z30.s, z30.s, z25.s
    fmul z31.s, z31.s, z25.s
    KAI_ASM_INST(0xc1bbcb5c)  // fclamp { z28.s-z31.s }, z26.s, z27.s
    st1w { z28.s }, p0, [x8]
    add x8, x8, x6
    beq label_67
    subs x1, x1, #0x1
    st1w { z29.s }, p0, [x8]
    add x8, x8, x6
    beq label_67
    st1w { z30.s }, p0, [x8]
KAI_ASM_LABEL(label_67)  // Store to output array: No beta: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_68)  // Store to output array: No beta: No more blocks
    b label_87
KAI_ASM_LABEL(label_69)  // Store to output array: No beta: Skip
    cntw x5
    add x2, x0, #0x90
    cmp x7, x5
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c459)  // ld1rw { z25.s }, p1/Z, [x2]
    csel x4, x7, x5, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c47a)  // ld1rw { z26.s }, p1/Z, [x3]
    KAI_ASM_INST(0x8540c43b)  // ld1rw { z27.s }, p1/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_71
KAI_ASM_LABEL(label_70)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    add x12, x12, #0x4
    fmul z28.s, z28.s, z25.s
    fmul z29.s, z29.s, z25.s
    cmp x12, x2, LSL #2
    fmul z30.s, z30.s, z25.s
    fmul z31.s, z31.s, z25.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z31.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_70
KAI_ASM_LABEL(label_71)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_73
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmul z28.s, z28.s, z25.s
    fmul z29.s, z29.s, z25.s
    fmul z30.s, z30.s, z25.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_73
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_73
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_73)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_86
    cmp x7, x5
    mov x12, #0
    csel x3, x7, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_75
KAI_ASM_LABEL(label_74)  // Store to output array: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc086043c)  // mova { z28.s-z31.s }, za1h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    add x12, x12, #0x4
    fmul z28.s, z28.s, z25.s
    fmul z29.s, z29.s, z25.s
    cmp x12, x2, LSL #2
    fmul z30.s, z30.s, z25.s
    fmul z31.s, z31.s, z25.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z31.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_74
KAI_ASM_LABEL(label_75)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_77
    KAI_ASM_INST(0xc086043c)  // mova { z28.s-z31.s }, za1h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmul z28.s, z28.s, z25.s
    fmul z29.s, z29.s, z25.s
    fmul z30.s, z30.s, z25.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_77
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_77
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_77)  // Store to output array: Accumulator row 1 Oddments: Skip
    subs x7, x7, x3
    beq label_86
    cmp x7, x5
    mov x12, #0
    csel x3, x7, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_79
KAI_ASM_LABEL(label_78)  // Store to output array: Accumulator row 2 Loop: Repeat
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    add x12, x12, #0x4
    fmul z28.s, z28.s, z25.s
    fmul z29.s, z29.s, z25.s
    cmp x12, x2, LSL #2
    fmul z30.s, z30.s, z25.s
    fmul z31.s, z31.s, z25.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z31.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_78
KAI_ASM_LABEL(label_79)  // Store to output array: Accumulator row 2 Loop: Skip
    cbz x1, label_81
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmul z28.s, z28.s, z25.s
    fmul z29.s, z29.s, z25.s
    fmul z30.s, z30.s, z25.s
    fmad z16.s, p1/M, z17.s, z28.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_81
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z17.s, z29.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_81
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z30.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_81)  // Store to output array: Accumulator row 2 Oddments: Skip
    subs x7, x7, x3
    beq label_86
    cmp x7, x5
    mov x12, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_83
KAI_ASM_LABEL(label_82)  // Store to output array: Accumulator row 3 Loop: Repeat
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    add x12, x12, #0x4
    fmul z12.s, z12.s, z25.s
    fmul z13.s, z13.s, z25.s
    cmp x12, x2, LSL #2
    fmul z14.s, z14.s, z25.s
    fmul z15.s, z15.s, z25.s
    fmad z16.s, p1/M, z17.s, z12.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z13.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z14.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z15.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    blt label_82
KAI_ASM_LABEL(label_83)  // Store to output array: Accumulator row 3 Loop: Skip
    cbz x1, label_85
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmul z12.s, z12.s, z25.s
    fmul z13.s, z13.s, z25.s
    fmul z14.s, z14.s, z25.s
    fmad z16.s, p1/M, z17.s, z12.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_85
    ld1w { z16.s }, p0/Z, [x8]
    subs x1, x1, #0x1
    fmad z16.s, p1/M, z17.s, z13.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
    add x8, x8, x6
    beq label_85
    ld1w { z16.s }, p0/Z, [x8]
    fmad z16.s, p1/M, z17.s, z14.s
    KAI_ASM_INST(0x64bb2750)  // fclamp z16.s, z26.s, z27.s
    st1w { z16.s }, p0, [x8]
KAI_ASM_LABEL(label_85)  // Store to output array: Accumulator row 3 Oddments: Skip
KAI_ASM_LABEL(label_86)  // Store to output array: No more blocks
KAI_ASM_LABEL(label_87)  // Store to output array: End
    tbz x22, #0, label_89
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_88)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c2b0)  // ld1w { z16.s-z19.s }, pn8.b/Z, [x21]
    KAI_ASM_INST(0xa041c2ac)  // ld1w { z12.s-z15.s }, pn8.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c2a4)  // ld1w { z4.s-z7.s }, pn8.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c2a8)  // ld1w { z8.s-z11.s }, pn8.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840600)  // mova za0h.s[x12], { z16.s-z19.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840581)  // mova za1h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840482)  // mova za2h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xc0840503)  // mova za3h.s[x12], { z8.s-z11.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_88
KAI_ASM_LABEL(label_89)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_fp16fp32_mopa_4VLx1VL)

    KAI_ASM_END
