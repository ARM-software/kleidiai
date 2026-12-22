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

    KAI_ASM_CODE(sme2_interleaved_nomerge_bf16_mopa_2VLx1VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_bf16_mopa_2VLx1VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_bf16_mopa_2VLx1VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_bf16_mopa_2VLx1VL)
    stp x19, x20, [sp, -96]!
    str x21, [sp, 16]
    stp d8, d9, [sp, 24]
    stp d10, d11, [sp, 40]
    stp d12, d13, [sp, 56]
    stp d14, d15, [sp, 72]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xff80
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207810)  // ptrue pn8.b
    mov x21, #0
    ldr x2, [x0, #0x50]
    mov x8, #0x7f80
    mov x7, #0x3f800000
    ldrh w4, [x0, #0xa8]
    ptrue p1.b
    cmp x1, XZR
    ldrh w3, [x0, #0xac]
    cset x1, NE
    cmp x2, XZR
    ldr w6, [x0, #0x90]
    cset x2, EQ
    cmp x4, x5
    ldr x5, [x0, #0x40]
    orr x21, x21, x1
    cset x1, NE
    ldr w4, [x0, #0x94]
    cmp x3, x8
    orr x21, x21, x2, LSL #1
    ldr x20, [x0, #0x68]
    cset x3, NE
    cmp x6, x7
    ldr x2, [x0, #0x70]
    orr x21, x21, x1, LSL #2
    cset x1, NE
    cmp x5, #0
    orr x21, x21, x3, LSL #2
    csel x4, x4, XZR, EQ
    orr x21, x21, x1, LSL #3
    tst w4, #0x7fffffff
    orr x21, x21, x1, LSL #2
    cset x1, NE
    mov x19, x20
    orr x21, x21, x1, LSL #4
    add x17, x20, x2
    orr x21, x21, x1, LSL #3
    orr x21, x21, x1, LSL #2
    tbz x21, #0, label_2
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040a288)  // ld1h { z8.h-z11.h }, pn8.b/Z, [x20]
    KAI_ASM_INST(0xa041a280)  // ld1h { z0.h-z3.h }, pn8.b/Z, [x20, #0x4, MUL VL]
    addvl x20, x20, #8
    KAI_ASM_INST(0xc0440500)  // mova za0h.h[x12, 0:3], { z8.h-z11.h }
    KAI_ASM_INST(0xc0440402)  // mova za1h.h[x12, 0:3], { z0.h-z3.h }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x16, [x0, #0x10]
    mov x15, #0
    ldr x14, [x0, #0]
    ldr x13, [x0, #0x8]
    ldr x11, [x0, #0x20]
KAI_ASM_LABEL(label_3)  // M loop
    ldr x10, [x0, #0x30]
    mov x9, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x8, x11
    whilelt p0.h, x9, x13
    tbnz x21, #0, label_5
    ldr x2, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x2, label_6
    add x1, x0, #0x94
    ld1h { z26.h }, p0/Z, [x2, x9, LSL #1]
    KAI_ASM_INST(0x8540c432)  // ld1rw { z18.s }, p1/Z, [x1]
    KAI_ASM_INST(0x658aa652)  // bfcvt z18.h, p1/M, z18.s
    mov z18.h, z18.h[0]
    KAI_ASM_INST(0x81ba2648)  // bfmopa za0.h, p1/M, p1/M, z18.h, z26.h
    KAI_ASM_INST(0x81ba2649)  // bfmopa za1.h, p1/M, p1/M, z18.h, z26.h
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x9
    mov x2, x15
    inch x1
    inch x2, ALL, MUL #2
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
    KAI_ASM_INST(0xa140a100)  // ld1h { z0.h, z4.h, z8.h, z12.h }, pn8.b/Z, [x8]
    KAI_ASM_INST(0xa041a114)  // ld1h { z20.h-z23.h }, pn8.b/Z, [x8, #0x4, MUL VL]
    addvl x8, x8, #8
    KAI_ASM_INST(0xa040a15c)  // ld1h { z28.h-z31.h }, pn8.b/Z, [x10]
    addvl x10, x10, #4
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x81bc2408)  // bfmopa za0.h, p1/M, p1/M, z0.h, z28.h
    subs x2, x2, #0x1
    KAI_ASM_INST(0x81bc2489)  // bfmopa za1.h, p1/M, p1/M, z4.h, z28.h
    KAI_ASM_INST(0x81bd2508)  // bfmopa za0.h, p1/M, p1/M, z8.h, z29.h
    KAI_ASM_INST(0x81bd2589)  // bfmopa za1.h, p1/M, p1/M, z12.h, z29.h
    KAI_ASM_INST(0xa140a100)  // ld1h { z0.h, z4.h, z8.h, z12.h }, pn8.b/Z, [x8]
    KAI_ASM_INST(0x81be2688)  // bfmopa za0.h, p1/M, p1/M, z20.h, z30.h
    KAI_ASM_INST(0x81be26a9)  // bfmopa za1.h, p1/M, p1/M, z21.h, z30.h
    KAI_ASM_INST(0x81bf26c8)  // bfmopa za0.h, p1/M, p1/M, z22.h, z31.h
    KAI_ASM_INST(0x81bf26e9)  // bfmopa za1.h, p1/M, p1/M, z23.h, z31.h
    KAI_ASM_INST(0xa041a114)  // ld1h { z20.h-z23.h }, pn8.b/Z, [x8, #0x4, MUL VL]
    addvl x8, x8, #8
    KAI_ASM_INST(0xa040a15c)  // ld1h { z28.h-z31.h }, pn8.b/Z, [x10]
    addvl x10, x10, #4
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x81bc2408)  // bfmopa za0.h, p1/M, p1/M, z0.h, z28.h
    KAI_ASM_INST(0x81bc2489)  // bfmopa za1.h, p1/M, p1/M, z4.h, z28.h
    KAI_ASM_INST(0x81bd2508)  // bfmopa za0.h, p1/M, p1/M, z8.h, z29.h
    KAI_ASM_INST(0x81bd2589)  // bfmopa za1.h, p1/M, p1/M, z12.h, z29.h
    KAI_ASM_INST(0x81be2688)  // bfmopa za0.h, p1/M, p1/M, z20.h, z30.h
    KAI_ASM_INST(0x81be26a9)  // bfmopa za1.h, p1/M, p1/M, z21.h, z30.h
    KAI_ASM_INST(0x81bf26c8)  // bfmopa za0.h, p1/M, p1/M, z22.h, z31.h
    KAI_ASM_INST(0x81bf26e9)  // bfmopa za1.h, p1/M, p1/M, z23.h, z31.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    KAI_ASM_INST(0xa0402114)  // ld1h { z20.h-z21.h }, pn8.b/Z, [x8]
    subs x1, x1, #0x1
    addvl x8, x8, #2
    ld1h { z1.h }, p1/Z, [x10]
    addvl x10, x10, #1
    KAI_ASM_INST(0x81a12688)  // bfmopa za0.h, p1/M, p1/M, z20.h, z1.h
    KAI_ASM_INST(0x81a126a9)  // bfmopa za1.h, p1/M, p1/M, z21.h, z1.h
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x21, #1, label_15
    tbz x21, #0, label_13
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040a294)  // ld1h { z20.h-z23.h }, pn8.b/Z, [x20]
    KAI_ASM_INST(0xc0460400)  // mova { z0.h-z3.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460448)  // mova { z8.h-z11.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xa041a28c)  // ld1h { z12.h-z15.h }, pn8.b/Z, [x20, #0x4, MUL VL]
    addvl x20, x20, #8
    KAI_ASM_INST(0xa060a260)  // st1h { z0.h-z3.h }, pn8.b, [x19]
    KAI_ASM_INST(0xc0440680)  // mova za0h.h[x12, 0:3], { z20.h-z23.h }
    KAI_ASM_INST(0xa061a268)  // st1h { z8.h-z11.h }, pn8.b, [x19, #0x4, MUL VL]
    addvl x19, x19, #8
    KAI_ASM_INST(0xc0440582)  // mova za1h.h[x12, 0:3], { z12.h-z15.h }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_12
    b label_57
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0460404)  // mova { z4.h-z7.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046044c)  // mova { z12.h-z15.h }, za1h.h[x12, 0:3]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa060a264)  // st1h { z4.h-z7.h }, pn8.b, [x19]
    cmp x12, x1
    KAI_ASM_INST(0xa061a26c)  // st1h { z12.h-z15.h }, pn8.b, [x19, #0x4, MUL VL]
    addvl x19, x19, #8
    blt label_14
    b label_57
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x7, [x0, #0x50]
    sub x6, x14, x15
    ldr x5, [x0, #0x58]
    add x7, x7, x9, LSL #1  // C += n
    madd x7, x15, x5, x7  // C += m * ldc
    tbnz x21, #2, label_25
    cnth x4
    mov x12, #0
    cmp x6, x4
    csel x3, x6, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc046040c)  // mova { z12.h-z15.h }, za0h.h[x12, 0:3]
    add x12, x12, #0x4
    st1h { z12.h }, p0, [x7]
    add x7, x7, x5
    cmp x12, x2, LSL #2
    st1h { z13.h }, p0, [x7]
    add x7, x7, x5
    st1h { z14.h }, p0, [x7]
    add x7, x7, x5
    st1h { z15.h }, p0, [x7]
    add x7, x7, x5
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc046040c)  // mova { z12.h-z15.h }, za0h.h[x12, 0:3]
    st1h { z12.h }, p0, [x7]
    add x7, x7, x5
    beq label_19
    subs x1, x1, #0x1
    st1h { z13.h }, p0, [x7]
    add x7, x7, x5
    beq label_19
    st1h { z14.h }, p0, [x7]
    add x7, x7, x5
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    subs x6, x6, x3
    beq label_24
    cmp x6, x4
    mov x12, #0
    csel x1, x6, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_21
KAI_ASM_LABEL(label_20)  // Store to output array: Fast path: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0460454)  // mova { z20.h-z23.h }, za1h.h[x12, 0:3]
    add x12, x12, #0x4
    st1h { z20.h }, p0, [x7]
    add x7, x7, x5
    cmp x12, x2, LSL #2
    st1h { z21.h }, p0, [x7]
    add x7, x7, x5
    st1h { z22.h }, p0, [x7]
    add x7, x7, x5
    st1h { z23.h }, p0, [x7]
    add x7, x7, x5
    blt label_20
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Accumulator row 1 Loop: Skip
    cbz x1, label_23
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460444)  // mova { z4.h-z7.h }, za1h.h[x12, 0:3]
    st1h { z4.h }, p0, [x7]
    add x7, x7, x5
    beq label_23
    subs x1, x1, #0x1
    st1h { z5.h }, p0, [x7]
    add x7, x7, x5
    beq label_23
    st1h { z6.h }, p0, [x7]
KAI_ASM_LABEL(label_23)  // Store to output array: Fast path: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_24)  // Store to output array: Fast path: No more blocks
    b label_55
KAI_ASM_LABEL(label_25)  // Store to output array: Fast path: Skip
    tbnz x21, #3, label_35
    cnth x4
    add x2, x0, #0xa8
    cmp x6, x4
    add x1, x0, #0xac
    KAI_ASM_INST(0x84c0a455)  // ld1rh { z21.h }, p1/Z, [x2]
    csel x3, x6, x4, LT
    KAI_ASM_INST(0x84c0a439)  // ld1rh { z25.h }, p1/Z, [x1]
    mov x12, #0
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_27
KAI_ASM_LABEL(label_26)  // Store to output array: Activation only: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc046041c)  // mova { z28.h-z31.h }, za0h.h[x12, 0:3]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc139cabc)  // bfclamp { z28.h-z31.h }, z21.h, z25.h
    cmp x12, x2, LSL #2
    st1h { z28.h }, p0, [x7]
    add x7, x7, x5
    st1h { z29.h }, p0, [x7]
    add x7, x7, x5
    st1h { z30.h }, p0, [x7]
    add x7, x7, x5
    st1h { z31.h }, p0, [x7]
    add x7, x7, x5
    blt label_26
KAI_ASM_LABEL(label_27)  // Store to output array: Activation only: Accumulator row 0 Loop: Skip
    cbz x1, label_29
    KAI_ASM_INST(0xc0460410)  // mova { z16.h-z19.h }, za0h.h[x12, 0:3]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc139cab0)  // bfclamp { z16.h-z19.h }, z21.h, z25.h
    st1h { z16.h }, p0, [x7]
    add x7, x7, x5
    beq label_29
    subs x1, x1, #0x1
    st1h { z17.h }, p0, [x7]
    add x7, x7, x5
    beq label_29
    st1h { z18.h }, p0, [x7]
    add x7, x7, x5
KAI_ASM_LABEL(label_29)  // Store to output array: Activation only: Accumulator row 0 Oddments: Skip
    subs x6, x6, x3
    beq label_34
    cmp x6, x4
    mov x12, #0
    csel x1, x6, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_31
KAI_ASM_LABEL(label_30)  // Store to output array: Activation only: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0460444)  // mova { z4.h-z7.h }, za1h.h[x12, 0:3]
    add x12, x12, #0x4
    KAI_ASM_INST(0xc139caa4)  // bfclamp { z4.h-z7.h }, z21.h, z25.h
    cmp x12, x2, LSL #2
    st1h { z4.h }, p0, [x7]
    add x7, x7, x5
    st1h { z5.h }, p0, [x7]
    add x7, x7, x5
    st1h { z6.h }, p0, [x7]
    add x7, x7, x5
    st1h { z7.h }, p0, [x7]
    add x7, x7, x5
    blt label_30
KAI_ASM_LABEL(label_31)  // Store to output array: Activation only: Accumulator row 1 Loop: Skip
    cbz x1, label_33
    KAI_ASM_INST(0xc046044c)  // mova { z12.h-z15.h }, za1h.h[x12, 0:3]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc139caac)  // bfclamp { z12.h-z15.h }, z21.h, z25.h
    st1h { z12.h }, p0, [x7]
    add x7, x7, x5
    beq label_33
    subs x1, x1, #0x1
    st1h { z13.h }, p0, [x7]
    add x7, x7, x5
    beq label_33
    st1h { z14.h }, p0, [x7]
KAI_ASM_LABEL(label_33)  // Store to output array: Activation only: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_34)  // Store to output array: Activation only: No more blocks
    b label_55
KAI_ASM_LABEL(label_35)  // Store to output array: Activation only: Skip
    tbnz x21, #4, label_45
    add x1, x0, #0x90
    cnth x4
    KAI_ASM_INST(0x8540c434)  // ld1rw { z20.s }, p1/Z, [x1]
    cmp x6, x4
    add x2, x0, #0xa8
    csel x3, x6, x4, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x84c0a455)  // ld1rh { z21.h }, p1/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x84c0a439)  // ld1rh { z25.h }, p1/Z, [x1]
    mov x12, #0
    KAI_ASM_INST(0x658aa694)  // bfcvt z20.h, p1/M, z20.s
    and x1, x3, #0x3
    mov z20.h, z20.h[0]
    cbz x2, label_37
KAI_ASM_LABEL(label_36)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0460410)  // mova { z16.h-z19.h }, za0h.h[x12, 0:3]
    add x12, x12, #0x4
    KAI_ASM_INST(0x65140a10)  // bfmul z16.h, z16.h, z20.h
    KAI_ASM_INST(0x65140a31)  // bfmul z17.h, z17.h, z20.h
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x65140a52)  // bfmul z18.h, z18.h, z20.h
    KAI_ASM_INST(0x65140a73)  // bfmul z19.h, z19.h, z20.h
    KAI_ASM_INST(0xc139cab0)  // bfclamp { z16.h-z19.h }, z21.h, z25.h
    st1h { z16.h }, p0, [x7]
    add x7, x7, x5
    st1h { z17.h }, p0, [x7]
    add x7, x7, x5
    st1h { z18.h }, p0, [x7]
    add x7, x7, x5
    st1h { z19.h }, p0, [x7]
    add x7, x7, x5
    blt label_36
KAI_ASM_LABEL(label_37)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_39
    KAI_ASM_INST(0xc046040c)  // mova { z12.h-z15.h }, za0h.h[x12, 0:3]
    subs x1, x1, #0x1
    KAI_ASM_INST(0x6514098c)  // bfmul z12.h, z12.h, z20.h
    KAI_ASM_INST(0x651409ad)  // bfmul z13.h, z13.h, z20.h
    KAI_ASM_INST(0x651409ce)  // bfmul z14.h, z14.h, z20.h
    KAI_ASM_INST(0x651409ef)  // bfmul z15.h, z15.h, z20.h
    KAI_ASM_INST(0xc139caac)  // bfclamp { z12.h-z15.h }, z21.h, z25.h
    st1h { z12.h }, p0, [x7]
    add x7, x7, x5
    beq label_39
    subs x1, x1, #0x1
    st1h { z13.h }, p0, [x7]
    add x7, x7, x5
    beq label_39
    st1h { z14.h }, p0, [x7]
    add x7, x7, x5
KAI_ASM_LABEL(label_39)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    subs x6, x6, x3
    beq label_44
    cmp x6, x4
    mov x12, #0
    csel x1, x6, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_41
KAI_ASM_LABEL(label_40)  // Store to output array: No beta: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0460450)  // mova { z16.h-z19.h }, za1h.h[x12, 0:3]
    add x12, x12, #0x4
    KAI_ASM_INST(0x65140a10)  // bfmul z16.h, z16.h, z20.h
    KAI_ASM_INST(0x65140a31)  // bfmul z17.h, z17.h, z20.h
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x65140a52)  // bfmul z18.h, z18.h, z20.h
    KAI_ASM_INST(0x65140a73)  // bfmul z19.h, z19.h, z20.h
    KAI_ASM_INST(0xc139cab0)  // bfclamp { z16.h-z19.h }, z21.h, z25.h
    st1h { z16.h }, p0, [x7]
    add x7, x7, x5
    st1h { z17.h }, p0, [x7]
    add x7, x7, x5
    st1h { z18.h }, p0, [x7]
    add x7, x7, x5
    st1h { z19.h }, p0, [x7]
    add x7, x7, x5
    blt label_40
KAI_ASM_LABEL(label_41)  // Store to output array: No beta: Accumulator row 1 Loop: Skip
    cbz x1, label_43
    KAI_ASM_INST(0xc046045c)  // mova { z28.h-z31.h }, za1h.h[x12, 0:3]
    subs x1, x1, #0x1
    KAI_ASM_INST(0x65140b9c)  // bfmul z28.h, z28.h, z20.h
    KAI_ASM_INST(0x65140bbd)  // bfmul z29.h, z29.h, z20.h
    KAI_ASM_INST(0x65140bde)  // bfmul z30.h, z30.h, z20.h
    KAI_ASM_INST(0x65140bff)  // bfmul z31.h, z31.h, z20.h
    KAI_ASM_INST(0xc139cabc)  // bfclamp { z28.h-z31.h }, z21.h, z25.h
    st1h { z28.h }, p0, [x7]
    add x7, x7, x5
    beq label_43
    subs x1, x1, #0x1
    st1h { z29.h }, p0, [x7]
    add x7, x7, x5
    beq label_43
    st1h { z30.h }, p0, [x7]
KAI_ASM_LABEL(label_43)  // Store to output array: No beta: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_44)  // Store to output array: No beta: No more blocks
    b label_55
KAI_ASM_LABEL(label_45)  // Store to output array: No beta: Skip
    add x2, x0, #0x90
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c454)  // ld1rw { z20.s }, p1/Z, [x2]
    cnth x4
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    cmp x6, x4
    add x1, x0, #0xac
    csel x3, x6, x4, LT
    KAI_ASM_INST(0x84c0a455)  // ld1rh { z21.h }, p1/Z, [x2]
    mov x12, #0
    KAI_ASM_INST(0x658aa694)  // bfcvt z20.h, p1/M, z20.s
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x84c0a439)  // ld1rh { z25.h }, p1/Z, [x1]
    and x1, x3, #0x3
    KAI_ASM_INST(0x658aa631)  // bfcvt z17.h, p1/M, z17.s
    mov z20.h, z20.h[0]
    mov z17.h, z17.h[0]
    cbz x2, label_47
KAI_ASM_LABEL(label_46)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0460408)  // mova { z8.h-z11.h }, za0h.h[x12, 0:3]
    ld1h { z16.h }, p0/Z, [x7]
    add x12, x12, #0x4
    KAI_ASM_INST(0x65140908)  // bfmul z8.h, z8.h, z20.h
    KAI_ASM_INST(0x65140929)  // bfmul z9.h, z9.h, z20.h
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x6514094a)  // bfmul z10.h, z10.h, z20.h
    KAI_ASM_INST(0x6514096b)  // bfmul z11.h, z11.h, z20.h
    KAI_ASM_INST(0x65310608)  // bfmla z8.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926a8)  // bclamp z8.h, z21.h, z25.h
    st1h { z8.h }, p0, [x7]
    add x7, x7, x5
    ld1h { z16.h }, p0/Z, [x7]
    KAI_ASM_INST(0x65310609)  // bfmla z9.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926a9)  // bclamp z9.h, z21.h, z25.h
    st1h { z9.h }, p0, [x7]
    add x7, x7, x5
    ld1h { z16.h }, p0/Z, [x7]
    KAI_ASM_INST(0x6531060a)  // bfmla z10.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926aa)  // bclamp z10.h, z21.h, z25.h
    st1h { z10.h }, p0, [x7]
    add x7, x7, x5
    ld1h { z16.h }, p0/Z, [x7]
    KAI_ASM_INST(0x6531060b)  // bfmla z11.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926ab)  // bclamp z11.h, z21.h, z25.h
    st1h { z11.h }, p0, [x7]
    add x7, x7, x5
    blt label_46
KAI_ASM_LABEL(label_47)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_49
    KAI_ASM_INST(0xc0460408)  // mova { z8.h-z11.h }, za0h.h[x12, 0:3]
    ld1h { z16.h }, p0/Z, [x7]
    subs x1, x1, #0x1
    KAI_ASM_INST(0x65140908)  // bfmul z8.h, z8.h, z20.h
    KAI_ASM_INST(0x65140929)  // bfmul z9.h, z9.h, z20.h
    KAI_ASM_INST(0x6514094a)  // bfmul z10.h, z10.h, z20.h
    KAI_ASM_INST(0x65310608)  // bfmla z8.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926a8)  // bclamp z8.h, z21.h, z25.h
    st1h { z8.h }, p0, [x7]
    add x7, x7, x5
    beq label_49
    ld1h { z16.h }, p0/Z, [x7]
    subs x1, x1, #0x1
    KAI_ASM_INST(0x65310609)  // bfmla z9.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926a9)  // bclamp z9.h, z21.h, z25.h
    st1h { z9.h }, p0, [x7]
    add x7, x7, x5
    beq label_49
    ld1h { z16.h }, p0/Z, [x7]
    KAI_ASM_INST(0x6531060a)  // bfmla z10.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926aa)  // bclamp z10.h, z21.h, z25.h
    st1h { z10.h }, p0, [x7]
    add x7, x7, x5
KAI_ASM_LABEL(label_49)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x6, x6, x3
    beq label_54
    cmp x6, x4
    mov x12, #0
    csel x1, x6, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_51
KAI_ASM_LABEL(label_50)  // Store to output array: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0460444)  // mova { z4.h-z7.h }, za1h.h[x12, 0:3]
    ld1h { z16.h }, p0/Z, [x7]
    add x12, x12, #0x4
    KAI_ASM_INST(0x65140884)  // bfmul z4.h, z4.h, z20.h
    KAI_ASM_INST(0x651408a5)  // bfmul z5.h, z5.h, z20.h
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0x651408c6)  // bfmul z6.h, z6.h, z20.h
    KAI_ASM_INST(0x651408e7)  // bfmul z7.h, z7.h, z20.h
    KAI_ASM_INST(0x65310604)  // bfmla z4.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926a4)  // bclamp z4.h, z21.h, z25.h
    st1h { z4.h }, p0, [x7]
    add x7, x7, x5
    ld1h { z16.h }, p0/Z, [x7]
    KAI_ASM_INST(0x65310605)  // bfmla z5.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926a5)  // bclamp z5.h, z21.h, z25.h
    st1h { z5.h }, p0, [x7]
    add x7, x7, x5
    ld1h { z16.h }, p0/Z, [x7]
    KAI_ASM_INST(0x65310606)  // bfmla z6.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926a6)  // bclamp z6.h, z21.h, z25.h
    st1h { z6.h }, p0, [x7]
    add x7, x7, x5
    ld1h { z16.h }, p0/Z, [x7]
    KAI_ASM_INST(0x65310607)  // bfmla z7.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926a7)  // bclamp z7.h, z21.h, z25.h
    st1h { z7.h }, p0, [x7]
    add x7, x7, x5
    blt label_50
KAI_ASM_LABEL(label_51)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_53
    KAI_ASM_INST(0xc046044c)  // mova { z12.h-z15.h }, za1h.h[x12, 0:3]
    ld1h { z16.h }, p0/Z, [x7]
    subs x1, x1, #0x1
    KAI_ASM_INST(0x6514098c)  // bfmul z12.h, z12.h, z20.h
    KAI_ASM_INST(0x651409ad)  // bfmul z13.h, z13.h, z20.h
    KAI_ASM_INST(0x651409ce)  // bfmul z14.h, z14.h, z20.h
    KAI_ASM_INST(0x6531060c)  // bfmla z12.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926ac)  // bclamp z12.h, z21.h, z25.h
    st1h { z12.h }, p0, [x7]
    add x7, x7, x5
    beq label_53
    ld1h { z16.h }, p0/Z, [x7]
    subs x1, x1, #0x1
    KAI_ASM_INST(0x6531060d)  // bfmla z13.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926ad)  // bclamp z13.h, z21.h, z25.h
    st1h { z13.h }, p0, [x7]
    add x7, x7, x5
    beq label_53
    ld1h { z16.h }, p0/Z, [x7]
    KAI_ASM_INST(0x6531060e)  // bfmla z14.h, p1/M, z16.h, z17.h
    KAI_ASM_INST(0x647926ae)  // bclamp z14.h, z21.h, z25.h
    st1h { z14.h }, p0, [x7]
KAI_ASM_LABEL(label_53)  // Store to output array: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_54)  // Store to output array: No more blocks
KAI_ASM_LABEL(label_55)  // Store to output array: End
    tbz x21, #0, label_57
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_56)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040a284)  // ld1h { z4.h-z7.h }, pn8.b/Z, [x20]
    KAI_ASM_INST(0xa041a288)  // ld1h { z8.h-z11.h }, pn8.b/Z, [x20, #0x4, MUL VL]
    addvl x20, x20, #8
    KAI_ASM_INST(0xc0440480)  // mova za0h.h[x12, 0:3], { z4.h-z7.h }
    KAI_ASM_INST(0xc0440502)  // mova za1h.h[x12, 0:3], { z8.h-z11.h }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_56
KAI_ASM_LABEL(label_57)  // End block
    inch x9
    cmp x9, x13
    blt label_4
    ldr x1, [x0, #0x70]
    inch x15, ALL, MUL #2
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_bf16_mopa_2VLx1VL)

    KAI_ASM_END
