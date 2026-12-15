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

    KAI_ASM_CODE(sme2_interleaved_nomerge_bf16fp32_mopa_2VLx2VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_bf16fp32_mopa_2VLx2VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_bf16fp32_mopa_2VLx2VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_bf16fp32_mopa_2VLx2VL)
    stp x19, x20, [sp, -96]!
    stp x21, x22, [sp, 16]
    stp d8, d9, [sp, 32]
    stp d10, d11, [sp, 48]
    stp d12, d13, [sp, 64]
    stp d14, d15, [sp, 80]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xff800000
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    mov x22, #0
    ldr x2, [x0, #0x50]
    mov x8, #0x7f800000
    mov x7, #0x3f800000
    ldr w4, [x0, #0xa8]
    ptrue p0.b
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
    KAI_ASM_INST(0xa040c6a4)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x21]
    KAI_ASM_INST(0xa041c6ac)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c6b0)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c6bc)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840480)  // mova za0h.s[x12], { z4.s-z7.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840581)  // mova za1h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840602)  // mova za2h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xc0840783)  // mova za3h.s[x12], { z28.s-z31.s }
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
    KAI_ASM_INST(0x25ae4550)  // whilelt pn8.s, x10, x14, VLx2
    tbnz x22, #0, label_5
    ldr x2, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x2, label_6
    add x1, x0, #0x94
    KAI_ASM_INST(0xa10a4045)  // ld1w { z5.s, z13.s }, p8/Z, [x2, x10, LSL #2]
    KAI_ASM_INST(0x8540c03e)  // ld1rw { z30.s }, p0/Z, [x1]
    KAI_ASM_INST(0x808503c0)  // fmopa za0.s, p0/M, p0/M, z30.s, z5.s
    KAI_ASM_INST(0x808d03c2)  // fmopa za2.s, p0/M, p0/M, z30.s, z13.s
    KAI_ASM_INST(0x808503c1)  // fmopa za1.s, p0/M, p0/M, z30.s, z5.s
    KAI_ASM_INST(0x808d03c3)  // fmopa za3.s, p0/M, p0/M, z30.s, z13.s
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x10
    mov x2, x16
    incw x1, ALL, MUL #2
    incw x2, ALL, MUL #2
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
    KAI_ASM_INST(0xa040a530)  // ld1h { z16.h-z19.h }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa041a528)  // ld1h { z8.h-z11.h }, pn9.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    KAI_ASM_INST(0xa040a57c)  // ld1h { z28.h-z31.h }, pn9.b/Z, [x11]
    KAI_ASM_INST(0xa041a560)  // ld1h { z0.h-z3.h }, pn9.b/Z, [x11, #0x4, MUL VL]
    addvl x11, x11, #8
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x819c0200)  // bfmopa za0.s, p0/M, p0/M, z16.h, z28.h
    subs x2, x2, #0x1
    KAI_ASM_INST(0x819d0202)  // bfmopa za2.s, p0/M, p0/M, z16.h, z29.h
    KAI_ASM_INST(0x819c0221)  // bfmopa za1.s, p0/M, p0/M, z17.h, z28.h
    KAI_ASM_INST(0x819d0223)  // bfmopa za3.s, p0/M, p0/M, z17.h, z29.h
    KAI_ASM_INST(0x819e0240)  // bfmopa za0.s, p0/M, p0/M, z18.h, z30.h
    KAI_ASM_INST(0x819f0242)  // bfmopa za2.s, p0/M, p0/M, z18.h, z31.h
    KAI_ASM_INST(0x819e0261)  // bfmopa za1.s, p0/M, p0/M, z19.h, z30.h
    KAI_ASM_INST(0x819f0263)  // bfmopa za3.s, p0/M, p0/M, z19.h, z31.h
    KAI_ASM_INST(0xa040a530)  // ld1h { z16.h-z19.h }, pn9.b/Z, [x9]
    KAI_ASM_INST(0x81800100)  // bfmopa za0.s, p0/M, p0/M, z8.h, z0.h
    KAI_ASM_INST(0xa040a57c)  // ld1h { z28.h-z31.h }, pn9.b/Z, [x11]
    KAI_ASM_INST(0x81810102)  // bfmopa za2.s, p0/M, p0/M, z8.h, z1.h
    KAI_ASM_INST(0x81800121)  // bfmopa za1.s, p0/M, p0/M, z9.h, z0.h
    KAI_ASM_INST(0x81810123)  // bfmopa za3.s, p0/M, p0/M, z9.h, z1.h
    KAI_ASM_INST(0x81820140)  // bfmopa za0.s, p0/M, p0/M, z10.h, z2.h
    KAI_ASM_INST(0x81830142)  // bfmopa za2.s, p0/M, p0/M, z10.h, z3.h
    KAI_ASM_INST(0x81820161)  // bfmopa za1.s, p0/M, p0/M, z11.h, z2.h
    KAI_ASM_INST(0x81830163)  // bfmopa za3.s, p0/M, p0/M, z11.h, z3.h
    KAI_ASM_INST(0xa041a528)  // ld1h { z8.h-z11.h }, pn9.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    KAI_ASM_INST(0xa041a560)  // ld1h { z0.h-z3.h }, pn9.b/Z, [x11, #0x4, MUL VL]
    addvl x11, x11, #8
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x819c0200)  // bfmopa za0.s, p0/M, p0/M, z16.h, z28.h
    KAI_ASM_INST(0x819d0202)  // bfmopa za2.s, p0/M, p0/M, z16.h, z29.h
    KAI_ASM_INST(0x819c0221)  // bfmopa za1.s, p0/M, p0/M, z17.h, z28.h
    KAI_ASM_INST(0x819d0223)  // bfmopa za3.s, p0/M, p0/M, z17.h, z29.h
    KAI_ASM_INST(0x819e0240)  // bfmopa za0.s, p0/M, p0/M, z18.h, z30.h
    KAI_ASM_INST(0x819f0242)  // bfmopa za2.s, p0/M, p0/M, z18.h, z31.h
    KAI_ASM_INST(0x819e0261)  // bfmopa za1.s, p0/M, p0/M, z19.h, z30.h
    KAI_ASM_INST(0x819f0263)  // bfmopa za3.s, p0/M, p0/M, z19.h, z31.h
    KAI_ASM_INST(0x81800100)  // bfmopa za0.s, p0/M, p0/M, z8.h, z0.h
    KAI_ASM_INST(0x81810102)  // bfmopa za2.s, p0/M, p0/M, z8.h, z1.h
    KAI_ASM_INST(0x81800121)  // bfmopa za1.s, p0/M, p0/M, z9.h, z0.h
    KAI_ASM_INST(0x81810123)  // bfmopa za3.s, p0/M, p0/M, z9.h, z1.h
    KAI_ASM_INST(0x81820140)  // bfmopa za0.s, p0/M, p0/M, z10.h, z2.h
    KAI_ASM_INST(0x81830142)  // bfmopa za2.s, p0/M, p0/M, z10.h, z3.h
    KAI_ASM_INST(0x81820161)  // bfmopa za1.s, p0/M, p0/M, z11.h, z2.h
    KAI_ASM_INST(0x81830163)  // bfmopa za3.s, p0/M, p0/M, z11.h, z3.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    KAI_ASM_INST(0xa0402536)  // ld1h { z22.h-z23.h }, pn9.b/Z, [x9]
    subs x1, x1, #0x1
    addvl x9, x9, #2
    KAI_ASM_INST(0xa1402561)  // ld1h { z1.h, z9.h }, pn9.b/Z, [x11]
    addvl x11, x11, #2
    KAI_ASM_INST(0x818102c0)  // bfmopa za0.s, p0/M, p0/M, z22.h, z1.h
    KAI_ASM_INST(0x818902c2)  // bfmopa za2.s, p0/M, p0/M, z22.h, z9.h
    KAI_ASM_INST(0x818102e1)  // bfmopa za1.s, p0/M, p0/M, z23.h, z1.h
    KAI_ASM_INST(0x818902e3)  // bfmopa za3.s, p0/M, p0/M, z23.h, z9.h
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x22, #1, label_15
    tbz x22, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c6b4)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x21]
    KAI_ASM_INST(0xc086040c)  // mova { z12.s-z15.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086043c)  // mova { z28.s-z31.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c6a0)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c6b0)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c6b8)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840680)  // mova za0h.s[x12], { z20.s-z23.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840401)  // mova za1h.s[x12], { z0.s-z3.s }
    KAI_ASM_INST(0xa060c68c)  // st1w { z12.s-z15.s }, pn9.b, [x20]
    KAI_ASM_INST(0xc0840602)  // mova za2h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xa061c69c)  // st1w { z28.s-z31.s }, pn9.b, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840703)  // mova za3h.s[x12], { z24.s-z27.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c688)  // st1w { z8.s-z11.s }, pn9.b, [x20, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c684)  // st1w { z4.s-z7.s }, pn9.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_12
    b label_57
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860428)  // mova { z8.s-z11.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860440)  // mova { z0.s-z3.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c69c)  // st1w { z28.s-z31.s }, pn9.b, [x20]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c688)  // st1w { z8.s-z11.s }, pn9.b, [x20, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c680)  // st1w { z0.s-z3.s }, pn9.b, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c684)  // st1w { z4.s-z7.s }, pn9.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_14
    b label_57
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x15, x16
    ldr x6, [x0, #0x58]
    add x8, x8, x10, LSL #2  // C += n
    madd x8, x16, x6, x8  // C += m * ldc
    tbnz x22, #2, label_25
    cntw x4
    mov x12, #0
    cmp x7, x4
    csel x3, x7, x4, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xa1604104)  // st1w { z4.s, z12.s }, p8, [x8]
    add x8, x8, x6
    add x12, x12, #0x4
    KAI_ASM_INST(0xa1604105)  // st1w { z5.s, z13.s }, p8, [x8]
    add x8, x8, x6
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa1604106)  // st1w { z6.s, z14.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604107)  // st1w { z7.s, z15.s }, p8, [x8]
    add x8, x8, x6
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xa1604100)  // st1w { z0.s, z8.s }, p8, [x8]
    add x8, x8, x6
    beq label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa1604101)  // st1w { z1.s, z9.s }, p8, [x8]
    add x8, x8, x6
    beq label_19
    KAI_ASM_INST(0xa1604102)  // st1w { z2.s, z10.s }, p8, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_24
    cmp x7, x4
    mov x12, #0
    csel x1, x7, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_21
KAI_ASM_LABEL(label_20)  // Store to output array: Fast path: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xa1604104)  // st1w { z4.s, z12.s }, p8, [x8]
    add x8, x8, x6
    add x12, x12, #0x4
    KAI_ASM_INST(0xa1604105)  // st1w { z5.s, z13.s }, p8, [x8]
    add x8, x8, x6
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa1604106)  // st1w { z6.s, z14.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604107)  // st1w { z7.s, z15.s }, p8, [x8]
    add x8, x8, x6
    blt label_20
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Accumulator row 1 Loop: Skip
    cbz x1, label_23
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860434)  // mova { z20.s-z23.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    KAI_ASM_INST(0xa1604114)  // st1w { z20.s, z28.s }, p8, [x8]
    add x8, x8, x6
    beq label_23
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa1604115)  // st1w { z21.s, z29.s }, p8, [x8]
    add x8, x8, x6
    beq label_23
    KAI_ASM_INST(0xa1604116)  // st1w { z22.s, z30.s }, p8, [x8]
KAI_ASM_LABEL(label_23)  // Store to output array: Fast path: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_24)  // Store to output array: Fast path: No more blocks
    b label_55
KAI_ASM_LABEL(label_25)  // Store to output array: Fast path: Skip
    tbnz x22, #3, label_35
    cntw x4
    add x2, x0, #0xa8
    cmp x7, x4
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c049)  // ld1rw { z9.s }, p0/Z, [x2]
    csel x3, x7, x4, LT
    KAI_ASM_INST(0x8540c028)  // ld1rw { z8.s }, p0/Z, [x1]
    mov x12, #0
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_27
KAI_ASM_LABEL(label_26)  // Store to output array: Activation only: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc1a8c924)  // fclamp { z4.s-z7.s }, z9.s, z8.s
    KAI_ASM_INST(0xc1a8c92c)  // fclamp { z12.s-z15.s }, z9.s, z8.s
    add x12, x12, #0x4
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa1604104)  // st1w { z4.s, z12.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604105)  // st1w { z5.s, z13.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604106)  // st1w { z6.s, z14.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604107)  // st1w { z7.s, z15.s }, p8, [x8]
    add x8, x8, x6
    blt label_26
KAI_ASM_LABEL(label_27)  // Store to output array: Activation only: Accumulator row 0 Loop: Skip
    cbz x1, label_29
    KAI_ASM_INST(0xc0860410)  // mova { z16.s-z19.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860458)  // mova { z24.s-z27.s }, za2h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc1a8c930)  // fclamp { z16.s-z19.s }, z9.s, z8.s
    KAI_ASM_INST(0xc1a8c938)  // fclamp { z24.s-z27.s }, z9.s, z8.s
    KAI_ASM_INST(0xa1604110)  // st1w { z16.s, z24.s }, p8, [x8]
    add x8, x8, x6
    beq label_29
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa1604111)  // st1w { z17.s, z25.s }, p8, [x8]
    add x8, x8, x6
    beq label_29
    KAI_ASM_INST(0xa1604112)  // st1w { z18.s, z26.s }, p8, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_29)  // Store to output array: Activation only: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_34
    cmp x7, x4
    mov x12, #0
    csel x1, x7, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_31
KAI_ASM_LABEL(label_30)  // Store to output array: Activation only: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860478)  // mova { z24.s-z27.s }, za3h.s[x12]
    KAI_ASM_INST(0xc1a8c930)  // fclamp { z16.s-z19.s }, z9.s, z8.s
    KAI_ASM_INST(0xc1a8c938)  // fclamp { z24.s-z27.s }, z9.s, z8.s
    add x12, x12, #0x4
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa1604110)  // st1w { z16.s, z24.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604111)  // st1w { z17.s, z25.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604112)  // st1w { z18.s, z26.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604113)  // st1w { z19.s, z27.s }, p8, [x8]
    add x8, x8, x6
    blt label_30
KAI_ASM_LABEL(label_31)  // Store to output array: Activation only: Accumulator row 1 Loop: Skip
    cbz x1, label_33
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860478)  // mova { z24.s-z27.s }, za3h.s[x12]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc1a8c930)  // fclamp { z16.s-z19.s }, z9.s, z8.s
    KAI_ASM_INST(0xc1a8c938)  // fclamp { z24.s-z27.s }, z9.s, z8.s
    KAI_ASM_INST(0xa1604110)  // st1w { z16.s, z24.s }, p8, [x8]
    add x8, x8, x6
    beq label_33
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa1604111)  // st1w { z17.s, z25.s }, p8, [x8]
    add x8, x8, x6
    beq label_33
    KAI_ASM_INST(0xa1604112)  // st1w { z18.s, z26.s }, p8, [x8]
KAI_ASM_LABEL(label_33)  // Store to output array: Activation only: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_34)  // Store to output array: Activation only: No more blocks
    b label_55
KAI_ASM_LABEL(label_35)  // Store to output array: Activation only: Skip
    tbnz x22, #4, label_45
    cntw x4
    add x1, x0, #0x90
    cmp x7, x4
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c022)  // ld1rw { z2.s }, p0/Z, [x1]
    csel x3, x7, x4, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c049)  // ld1rw { z9.s }, p0/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540c028)  // ld1rw { z8.s }, p0/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_37
KAI_ASM_LABEL(label_36)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860410)  // mova { z16.s-z19.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860458)  // mova { z24.s-z27.s }, za2h.s[x12]
    fmul z16.s, z16.s, z2.s
    fmul z17.s, z17.s, z2.s
    add x12, x12, #0x4
    fmul z18.s, z18.s, z2.s
    fmul z19.s, z19.s, z2.s
    cmp x12, x2, LSL #2
    fmul z24.s, z24.s, z2.s
    fmul z25.s, z25.s, z2.s
    fmul z26.s, z26.s, z2.s
    fmul z27.s, z27.s, z2.s
    KAI_ASM_INST(0xc1a8c930)  // fclamp { z16.s-z19.s }, z9.s, z8.s
    KAI_ASM_INST(0xc1a8c938)  // fclamp { z24.s-z27.s }, z9.s, z8.s
    KAI_ASM_INST(0xa1604110)  // st1w { z16.s, z24.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604111)  // st1w { z17.s, z25.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604112)  // st1w { z18.s, z26.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604113)  // st1w { z19.s, z27.s }, p8, [x8]
    add x8, x8, x6
    blt label_36
KAI_ASM_LABEL(label_37)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_39
    KAI_ASM_INST(0xc0860414)  // mova { z20.s-z23.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    fmul z20.s, z20.s, z2.s
    fmul z21.s, z21.s, z2.s
    subs x1, x1, #0x1
    fmul z22.s, z22.s, z2.s
    fmul z23.s, z23.s, z2.s
    fmul z28.s, z28.s, z2.s
    fmul z29.s, z29.s, z2.s
    fmul z30.s, z30.s, z2.s
    fmul z31.s, z31.s, z2.s
    KAI_ASM_INST(0xc1a8c934)  // fclamp { z20.s-z23.s }, z9.s, z8.s
    KAI_ASM_INST(0xc1a8c93c)  // fclamp { z28.s-z31.s }, z9.s, z8.s
    KAI_ASM_INST(0xa1604114)  // st1w { z20.s, z28.s }, p8, [x8]
    add x8, x8, x6
    beq label_39
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa1604115)  // st1w { z21.s, z29.s }, p8, [x8]
    add x8, x8, x6
    beq label_39
    KAI_ASM_INST(0xa1604116)  // st1w { z22.s, z30.s }, p8, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_39)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_44
    cmp x7, x4
    mov x12, #0
    csel x1, x7, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_41
KAI_ASM_LABEL(label_40)  // Store to output array: No beta: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    fmul z4.s, z4.s, z2.s
    fmul z5.s, z5.s, z2.s
    add x12, x12, #0x4
    fmul z6.s, z6.s, z2.s
    fmul z7.s, z7.s, z2.s
    cmp x12, x2, LSL #2
    fmul z12.s, z12.s, z2.s
    fmul z13.s, z13.s, z2.s
    fmul z14.s, z14.s, z2.s
    fmul z15.s, z15.s, z2.s
    KAI_ASM_INST(0xc1a8c924)  // fclamp { z4.s-z7.s }, z9.s, z8.s
    KAI_ASM_INST(0xc1a8c92c)  // fclamp { z12.s-z15.s }, z9.s, z8.s
    KAI_ASM_INST(0xa1604104)  // st1w { z4.s, z12.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604105)  // st1w { z5.s, z13.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604106)  // st1w { z6.s, z14.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604107)  // st1w { z7.s, z15.s }, p8, [x8]
    add x8, x8, x6
    blt label_40
KAI_ASM_LABEL(label_41)  // Store to output array: No beta: Accumulator row 1 Loop: Skip
    cbz x1, label_43
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    fmul z4.s, z4.s, z2.s
    fmul z5.s, z5.s, z2.s
    subs x1, x1, #0x1
    fmul z6.s, z6.s, z2.s
    fmul z7.s, z7.s, z2.s
    fmul z12.s, z12.s, z2.s
    fmul z13.s, z13.s, z2.s
    fmul z14.s, z14.s, z2.s
    fmul z15.s, z15.s, z2.s
    KAI_ASM_INST(0xc1a8c924)  // fclamp { z4.s-z7.s }, z9.s, z8.s
    KAI_ASM_INST(0xc1a8c92c)  // fclamp { z12.s-z15.s }, z9.s, z8.s
    KAI_ASM_INST(0xa1604104)  // st1w { z4.s, z12.s }, p8, [x8]
    add x8, x8, x6
    beq label_43
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa1604105)  // st1w { z5.s, z13.s }, p8, [x8]
    add x8, x8, x6
    beq label_43
    KAI_ASM_INST(0xa1604106)  // st1w { z6.s, z14.s }, p8, [x8]
KAI_ASM_LABEL(label_43)  // Store to output array: No beta: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_44)  // Store to output array: No beta: No more blocks
    b label_55
KAI_ASM_LABEL(label_45)  // Store to output array: No beta: Skip
    cntw x5
    add x2, x0, #0x90
    cmp x7, x5
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c042)  // ld1rw { z2.s }, p0/Z, [x2]
    csel x4, x7, x5, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c034)  // ld1rw { z20.s }, p0/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c069)  // ld1rw { z9.s }, p0/Z, [x3]
    KAI_ASM_INST(0x8540c028)  // ld1rw { z8.s }, p0/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_47
KAI_ASM_LABEL(label_46)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860444)  // mova { z4.s-z7.s }, za2h.s[x12]
    KAI_ASM_INST(0xa040410e)  // ld1w { z14.s-z15.s }, p8/Z, [x8]
    fmul z28.s, z28.s, z2.s
    fmul z4.s, z4.s, z2.s
    add x12, x12, #0x4
    fmul z29.s, z29.s, z2.s
    fmul z5.s, z5.s, z2.s
    cmp x12, x2, LSL #2
    fmul z30.s, z30.s, z2.s
    fmul z6.s, z6.s, z2.s
    fmul z31.s, z31.s, z2.s
    fmul z7.s, z7.s, z2.s
    fmad z14.s, p0/M, z20.s, z28.s
    fmad z15.s, p0/M, z20.s, z4.s
    KAI_ASM_INST(0xc1a8c12e)  // fclamp { z14.s-z15.s }, z9.s, z8.s
    KAI_ASM_INST(0xa060410e)  // st1w { z14.s-z15.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa040410e)  // ld1w { z14.s-z15.s }, p8/Z, [x8]
    fmad z14.s, p0/M, z20.s, z29.s
    fmad z15.s, p0/M, z20.s, z5.s
    KAI_ASM_INST(0xc1a8c12e)  // fclamp { z14.s-z15.s }, z9.s, z8.s
    KAI_ASM_INST(0xa060410e)  // st1w { z14.s-z15.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa040410e)  // ld1w { z14.s-z15.s }, p8/Z, [x8]
    fmad z14.s, p0/M, z20.s, z30.s
    fmad z15.s, p0/M, z20.s, z6.s
    KAI_ASM_INST(0xc1a8c12e)  // fclamp { z14.s-z15.s }, z9.s, z8.s
    KAI_ASM_INST(0xa060410e)  // st1w { z14.s-z15.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa0404100)  // ld1w { z0.s-z1.s }, p8/Z, [x8]
    fmad z0.s, p0/M, z20.s, z31.s
    fmad z1.s, p0/M, z20.s, z7.s
    KAI_ASM_INST(0xc1a8c120)  // fclamp { z0.s-z1.s }, z9.s, z8.s
    KAI_ASM_INST(0xa0604100)  // st1w { z0.s-z1.s }, p8, [x8]
    add x8, x8, x6
    blt label_46
KAI_ASM_LABEL(label_47)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_49
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860458)  // mova { z24.s-z27.s }, za2h.s[x12]
    KAI_ASM_INST(0xa0404116)  // ld1w { z22.s-z23.s }, p8/Z, [x8]
    fmul z4.s, z4.s, z2.s
    fmul z24.s, z24.s, z2.s
    subs x1, x1, #0x1
    fmul z5.s, z5.s, z2.s
    fmul z6.s, z6.s, z2.s
    fmul z25.s, z25.s, z2.s
    fmul z26.s, z26.s, z2.s
    fmad z22.s, p0/M, z20.s, z4.s
    fmad z23.s, p0/M, z20.s, z24.s
    KAI_ASM_INST(0xc1a8c136)  // fclamp { z22.s-z23.s }, z9.s, z8.s
    KAI_ASM_INST(0xa0604116)  // st1w { z22.s-z23.s }, p8, [x8]
    add x8, x8, x6
    beq label_49
    KAI_ASM_INST(0xa0404112)  // ld1w { z18.s-z19.s }, p8/Z, [x8]
    subs x1, x1, #0x1
    fmad z18.s, p0/M, z20.s, z5.s
    fmad z19.s, p0/M, z20.s, z25.s
    KAI_ASM_INST(0xc1a8c132)  // fclamp { z18.s-z19.s }, z9.s, z8.s
    KAI_ASM_INST(0xa0604112)  // st1w { z18.s-z19.s }, p8, [x8]
    add x8, x8, x6
    beq label_49
    KAI_ASM_INST(0xa0404112)  // ld1w { z18.s-z19.s }, p8/Z, [x8]
    fmad z18.s, p0/M, z20.s, z6.s
    fmad z19.s, p0/M, z20.s, z26.s
    KAI_ASM_INST(0xc1a8c132)  // fclamp { z18.s-z19.s }, z9.s, z8.s
    KAI_ASM_INST(0xa0604112)  // st1w { z18.s-z19.s }, p8, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_49)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_54
    cmp x7, x5
    mov x12, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_51
KAI_ASM_LABEL(label_50)  // Store to output array: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc086042c)  // mova { z12.s-z15.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    KAI_ASM_INST(0xa0404110)  // ld1w { z16.s-z17.s }, p8/Z, [x8]
    fmul z12.s, z12.s, z2.s
    fmul z28.s, z28.s, z2.s
    add x12, x12, #0x4
    fmul z13.s, z13.s, z2.s
    fmul z29.s, z29.s, z2.s
    cmp x12, x2, LSL #2
    fmul z14.s, z14.s, z2.s
    fmul z30.s, z30.s, z2.s
    fmul z15.s, z15.s, z2.s
    fmul z31.s, z31.s, z2.s
    fmad z16.s, p0/M, z20.s, z12.s
    fmad z17.s, p0/M, z20.s, z28.s
    KAI_ASM_INST(0xc1a8c130)  // fclamp { z16.s-z17.s }, z9.s, z8.s
    KAI_ASM_INST(0xa0604110)  // st1w { z16.s-z17.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa0404104)  // ld1w { z4.s-z5.s }, p8/Z, [x8]
    fmad z4.s, p0/M, z20.s, z13.s
    fmad z5.s, p0/M, z20.s, z29.s
    KAI_ASM_INST(0xc1a8c124)  // fclamp { z4.s-z5.s }, z9.s, z8.s
    KAI_ASM_INST(0xa0604104)  // st1w { z4.s-z5.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa040410a)  // ld1w { z10.s-z11.s }, p8/Z, [x8]
    fmad z10.s, p0/M, z20.s, z14.s
    fmad z11.s, p0/M, z20.s, z30.s
    KAI_ASM_INST(0xc1a8c12a)  // fclamp { z10.s-z11.s }, z9.s, z8.s
    KAI_ASM_INST(0xa060410a)  // st1w { z10.s-z11.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa0404112)  // ld1w { z18.s-z19.s }, p8/Z, [x8]
    fmad z18.s, p0/M, z20.s, z15.s
    fmad z19.s, p0/M, z20.s, z31.s
    KAI_ASM_INST(0xc1a8c132)  // fclamp { z18.s-z19.s }, z9.s, z8.s
    KAI_ASM_INST(0xa0604112)  // st1w { z18.s-z19.s }, p8, [x8]
    add x8, x8, x6
    blt label_50
KAI_ASM_LABEL(label_51)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_53
    KAI_ASM_INST(0xc086043c)  // mova { z28.s-z31.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860478)  // mova { z24.s-z27.s }, za3h.s[x12]
    KAI_ASM_INST(0xa0404112)  // ld1w { z18.s-z19.s }, p8/Z, [x8]
    fmul z28.s, z28.s, z2.s
    fmul z24.s, z24.s, z2.s
    subs x1, x1, #0x1
    fmul z29.s, z29.s, z2.s
    fmul z30.s, z30.s, z2.s
    fmul z25.s, z25.s, z2.s
    fmul z26.s, z26.s, z2.s
    fmad z18.s, p0/M, z20.s, z28.s
    fmad z19.s, p0/M, z20.s, z24.s
    KAI_ASM_INST(0xc1a8c132)  // fclamp { z18.s-z19.s }, z9.s, z8.s
    KAI_ASM_INST(0xa0604112)  // st1w { z18.s-z19.s }, p8, [x8]
    add x8, x8, x6
    beq label_53
    KAI_ASM_INST(0xa040410a)  // ld1w { z10.s-z11.s }, p8/Z, [x8]
    subs x1, x1, #0x1
    fmad z10.s, p0/M, z20.s, z29.s
    fmad z11.s, p0/M, z20.s, z25.s
    KAI_ASM_INST(0xc1a8c12a)  // fclamp { z10.s-z11.s }, z9.s, z8.s
    KAI_ASM_INST(0xa060410a)  // st1w { z10.s-z11.s }, p8, [x8]
    add x8, x8, x6
    beq label_53
    KAI_ASM_INST(0xa0404112)  // ld1w { z18.s-z19.s }, p8/Z, [x8]
    fmad z18.s, p0/M, z20.s, z30.s
    fmad z19.s, p0/M, z20.s, z26.s
    KAI_ASM_INST(0xc1a8c132)  // fclamp { z18.s-z19.s }, z9.s, z8.s
    KAI_ASM_INST(0xa0604112)  // st1w { z18.s-z19.s }, p8, [x8]
KAI_ASM_LABEL(label_53)  // Store to output array: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_54)  // Store to output array: No more blocks
KAI_ASM_LABEL(label_55)  // Store to output array: End
    tbz x22, #0, label_57
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_56)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c6bc)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x21]
    KAI_ASM_INST(0xa041c6ac)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c6a0)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c6a8)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840780)  // mova za0h.s[x12], { z28.s-z31.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840581)  // mova za1h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840402)  // mova za2h.s[x12], { z0.s-z3.s }
    KAI_ASM_INST(0xc0840503)  // mova za3h.s[x12], { z8.s-z11.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_56
KAI_ASM_LABEL(label_57)  // End block
    incw x10, ALL, MUL #2
    cmp x10, x14
    blt label_4
    ldr x1, [x0, #0x70]
    incw x16, ALL, MUL #2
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_bf16fp32_mopa_2VLx2VL)

    KAI_ASM_END
