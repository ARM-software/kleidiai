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

    KAI_ASM_CODE(sme2_interleaved_nomerge_fp16fp32fp16_mopa_2VLx2VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_fp16fp32fp16_mopa_2VLx2VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_fp16fp32fp16_mopa_2VLx2VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_fp16fp32fp16_mopa_2VLx2VL)
    stp x19, x20, [sp, -96]!
    stp x21, x22, [sp, 16]
    stp d8, d9, [sp, 32]
    stp d10, d11, [sp, 48]
    stp d12, d13, [sp, 64]
    stp d14, d15, [sp, 80]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xfc00
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207810)  // ptrue pn8.b
    mov x22, #0
    ldr x2, [x0, #0x50]
    mov x8, #0x7c00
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
    KAI_ASM_INST(0xa040c2a8)  // ld1w { z8.s-z11.s }, pn8.b/Z, [x21]
    KAI_ASM_INST(0xa041c2b4)  // ld1w { z20.s-z23.s }, pn8.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c2b8)  // ld1w { z24.s-z27.s }, pn8.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c2ac)  // ld1w { z12.s-z15.s }, pn8.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840500)  // mova za0h.s[x12], { z8.s-z11.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840681)  // mova za1h.s[x12], { z20.s-z23.s }
    KAI_ASM_INST(0xc0840702)  // mova za2h.s[x12], { z24.s-z27.s }
    KAI_ASM_INST(0xc0840583)  // mova za3h.s[x12], { z12.s-z15.s }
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
    tbnz x22, #0, label_5
    ldr x2, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x2, label_6
    add x1, x0, #0x94
    fmov z6.h, #0.0
    whilelt p0.h, x10, x14
    KAI_ASM_INST(0x8540c42f)  // ld1rw { z15.s }, p1/Z, [x1]
    ld1h { z31.h }, p0/Z, [x2, x10, LSL #1]
    fcvt z15.h, p1/m, z15.s
    zip1 z8.h, z31.h, z6.h
    zip2 z28.h, z31.h, z6.h
    mov z15.h, z15.h[0]
    KAI_ASM_INST(0x81a825e0)  // fmopa za0.s, p1/M, p1/M, z15.h, z8.h
    KAI_ASM_INST(0x81bc25e2)  // fmopa za2.s, p1/M, p1/M, z15.h, z28.h
    KAI_ASM_INST(0x81a825e1)  // fmopa za1.s, p1/M, p1/M, z15.h, z8.h
    KAI_ASM_INST(0x81bc25e3)  // fmopa za3.s, p1/M, p1/M, z15.h, z28.h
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
    KAI_ASM_INST(0xa140a133)  // ld1h { z19.h, z23.h, z27.h, z31.h }, pn8.b/Z, [x9]
    KAI_ASM_INST(0xa041a12c)  // ld1h { z12.h-z15.h }, pn8.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    KAI_ASM_INST(0xa040a164)  // ld1h { z4.h-z7.h }, pn8.b/Z, [x11]
    KAI_ASM_INST(0xa041a168)  // ld1h { z8.h-z11.h }, pn8.b/Z, [x11, #0x4, MUL VL]
    addvl x11, x11, #8
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x81a42660)  // fmopa za0.s, p1/M, p1/M, z19.h, z4.h
    subs x2, x2, #0x1
    KAI_ASM_INST(0x81a52662)  // fmopa za2.s, p1/M, p1/M, z19.h, z5.h
    KAI_ASM_INST(0x81a426e1)  // fmopa za1.s, p1/M, p1/M, z23.h, z4.h
    KAI_ASM_INST(0x81a526e3)  // fmopa za3.s, p1/M, p1/M, z23.h, z5.h
    KAI_ASM_INST(0x81a62760)  // fmopa za0.s, p1/M, p1/M, z27.h, z6.h
    KAI_ASM_INST(0x81a72762)  // fmopa za2.s, p1/M, p1/M, z27.h, z7.h
    KAI_ASM_INST(0x81a627e1)  // fmopa za1.s, p1/M, p1/M, z31.h, z6.h
    KAI_ASM_INST(0x81a727e3)  // fmopa za3.s, p1/M, p1/M, z31.h, z7.h
    KAI_ASM_INST(0xa140a133)  // ld1h { z19.h, z23.h, z27.h, z31.h }, pn8.b/Z, [x9]
    KAI_ASM_INST(0x81a82580)  // fmopa za0.s, p1/M, p1/M, z12.h, z8.h
    KAI_ASM_INST(0xa040a164)  // ld1h { z4.h-z7.h }, pn8.b/Z, [x11]
    KAI_ASM_INST(0x81a92582)  // fmopa za2.s, p1/M, p1/M, z12.h, z9.h
    KAI_ASM_INST(0x81a825a1)  // fmopa za1.s, p1/M, p1/M, z13.h, z8.h
    KAI_ASM_INST(0x81a925a3)  // fmopa za3.s, p1/M, p1/M, z13.h, z9.h
    KAI_ASM_INST(0x81aa25c0)  // fmopa za0.s, p1/M, p1/M, z14.h, z10.h
    KAI_ASM_INST(0x81ab25c2)  // fmopa za2.s, p1/M, p1/M, z14.h, z11.h
    KAI_ASM_INST(0x81aa25e1)  // fmopa za1.s, p1/M, p1/M, z15.h, z10.h
    KAI_ASM_INST(0x81ab25e3)  // fmopa za3.s, p1/M, p1/M, z15.h, z11.h
    KAI_ASM_INST(0xa041a12c)  // ld1h { z12.h-z15.h }, pn8.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    KAI_ASM_INST(0xa041a168)  // ld1h { z8.h-z11.h }, pn8.b/Z, [x11, #0x4, MUL VL]
    addvl x11, x11, #8
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x81a42660)  // fmopa za0.s, p1/M, p1/M, z19.h, z4.h
    KAI_ASM_INST(0x81a52662)  // fmopa za2.s, p1/M, p1/M, z19.h, z5.h
    KAI_ASM_INST(0x81a426e1)  // fmopa za1.s, p1/M, p1/M, z23.h, z4.h
    KAI_ASM_INST(0x81a526e3)  // fmopa za3.s, p1/M, p1/M, z23.h, z5.h
    KAI_ASM_INST(0x81a62760)  // fmopa za0.s, p1/M, p1/M, z27.h, z6.h
    KAI_ASM_INST(0x81a72762)  // fmopa za2.s, p1/M, p1/M, z27.h, z7.h
    KAI_ASM_INST(0x81a627e1)  // fmopa za1.s, p1/M, p1/M, z31.h, z6.h
    KAI_ASM_INST(0x81a727e3)  // fmopa za3.s, p1/M, p1/M, z31.h, z7.h
    KAI_ASM_INST(0x81a82580)  // fmopa za0.s, p1/M, p1/M, z12.h, z8.h
    KAI_ASM_INST(0x81a92582)  // fmopa za2.s, p1/M, p1/M, z12.h, z9.h
    KAI_ASM_INST(0x81a825a1)  // fmopa za1.s, p1/M, p1/M, z13.h, z8.h
    KAI_ASM_INST(0x81a925a3)  // fmopa za3.s, p1/M, p1/M, z13.h, z9.h
    KAI_ASM_INST(0x81aa25c0)  // fmopa za0.s, p1/M, p1/M, z14.h, z10.h
    KAI_ASM_INST(0x81ab25c2)  // fmopa za2.s, p1/M, p1/M, z14.h, z11.h
    KAI_ASM_INST(0x81aa25e1)  // fmopa za1.s, p1/M, p1/M, z15.h, z10.h
    KAI_ASM_INST(0x81ab25e3)  // fmopa za3.s, p1/M, p1/M, z15.h, z11.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    KAI_ASM_INST(0xa1402134)  // ld1h { z20.h, z28.h }, pn8.b/Z, [x9]
    subs x1, x1, #0x1
    addvl x9, x9, #2
    KAI_ASM_INST(0xa040217a)  // ld1h { z26.h-z27.h }, pn8.b/Z, [x11]
    addvl x11, x11, #2
    KAI_ASM_INST(0x81ba2680)  // fmopa za0.s, p1/M, p1/M, z20.h, z26.h
    KAI_ASM_INST(0x81bb2682)  // fmopa za2.s, p1/M, p1/M, z20.h, z27.h
    KAI_ASM_INST(0x81ba2781)  // fmopa za1.s, p1/M, p1/M, z28.h, z26.h
    KAI_ASM_INST(0x81bb2783)  // fmopa za3.s, p1/M, p1/M, z28.h, z27.h
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x22, #1, label_15
    tbz x22, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c2a0)  // ld1w { z0.s-z3.s }, pn8.b/Z, [x21]
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860434)  // mova { z20.s-z23.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c2a8)  // ld1w { z8.s-z11.s }, pn8.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xc0860458)  // mova { z24.s-z27.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c2b0)  // ld1w { z16.s-z19.s }, pn8.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c2ac)  // ld1w { z12.s-z15.s }, pn8.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840400)  // mova za0h.s[x12], { z0.s-z3.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840501)  // mova za1h.s[x12], { z8.s-z11.s }
    KAI_ASM_INST(0xa060c284)  // st1w { z4.s-z7.s }, pn8.b, [x20]
    KAI_ASM_INST(0xc0840602)  // mova za2h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xa061c294)  // st1w { z20.s-z23.s }, pn8.b, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840583)  // mova za3h.s[x12], { z12.s-z15.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c298)  // st1w { z24.s-z27.s }, pn8.b, [x20, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c29c)  // st1w { z28.s-z31.s }, pn8.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_12
    b label_57
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860408)  // mova { z8.s-z11.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860434)  // mova { z20.s-z23.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860458)  // mova { z24.s-z27.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c288)  // st1w { z8.s-z11.s }, pn8.b, [x20]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c294)  // st1w { z20.s-z23.s }, pn8.b, [x20, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c298)  // st1w { z24.s-z27.s }, pn8.b, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c284)  // st1w { z4.s-z7.s }, pn8.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_14
    b label_57
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x15, x16
    ldr x6, [x0, #0x58]
    add x8, x8, x10, LSL #1  // C += n
    madd x8, x16, x6, x8  // C += m * ldc
    tbnz x22, #2, label_25
    cntw x5
    whilelt p0.h, x10, x14
    cmp x7, x5
    mov x4, #0
    csel x3, x7, x5, LT
    lsr x2, x3, #0x2
    and x1, x3, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    lsl x12, x4, #0x1
    add x4, x4, #0x4
    KAI_ASM_INST(0xc046040c)  // mova { z12.h-z15.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460428)  // mova { z8.h-z11.h }, za0h.h[x12, 4:7]
    KAI_ASM_INST(0xc120e194)  // fcvt z20.h, { z12.s-z13.s }
    KAI_ASM_INST(0xc120e1cf)  // fcvt z15.h, { z14.s-z15.s }
    st1h { z20.h }, p0, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xc120e10d)  // fcvt z13.h, { z8.s-z9.s }
    st1h { z15.h }, p0, [x8]
    add x8, x8, x6
    cmp x4, x2, LSL #2
    st1h { z13.h }, p0, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xc120e150)  // fcvt z16.h, { z10.s-z11.s }
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    lsl x12, x4, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460408)  // mova { z8.h-z11.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460430)  // mova { z16.h-z19.h }, za0h.h[x12, 4:7]
    KAI_ASM_INST(0xc120e10e)  // fcvt z14.h, { z8.s-z9.s }
    st1h { z14.h }, p0, [x8]
    add x8, x8, x6
    beq label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc120e15f)  // fcvt z31.h, { z10.s-z11.s }
    st1h { z31.h }, p0, [x8]
    add x8, x8, x6
    beq label_19
    KAI_ASM_INST(0xc120e204)  // fcvt z4.h, { z16.s-z17.s }
    st1h { z4.h }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_24
    cmp x7, x5
    mov x3, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_21
KAI_ASM_LABEL(label_20)  // Store to output array: Fast path: Accumulator row 1 Loop: Repeat
    lsl x12, x3, #0x1
    add x3, x3, #0x4
    KAI_ASM_INST(0xc0460458)  // mova { z24.h-z27.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460474)  // mova { z20.h-z23.h }, za1h.h[x12, 4:7]
    KAI_ASM_INST(0xc120e30e)  // fcvt z14.h, { z24.s-z25.s }
    KAI_ASM_INST(0xc120e359)  // fcvt z25.h, { z26.s-z27.s }
    st1h { z14.h }, p0, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xc120e28f)  // fcvt z15.h, { z20.s-z21.s }
    st1h { z25.h }, p0, [x8]
    add x8, x8, x6
    cmp x3, x2, LSL #2
    st1h { z15.h }, p0, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xc120e2d0)  // fcvt z16.h, { z22.s-z23.s }
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    blt label_20
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Accumulator row 1 Loop: Skip
    cbz x1, label_23
    lsl x12, x3, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460440)  // mova { z0.h-z3.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460468)  // mova { z8.h-z11.h }, za1h.h[x12, 4:7]
    KAI_ASM_INST(0xc120e00b)  // fcvt z11.h, { z0.s-z1.s }
    st1h { z11.h }, p0, [x8]
    add x8, x8, x6
    beq label_23
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc120e04f)  // fcvt z15.h, { z2.s-z3.s }
    st1h { z15.h }, p0, [x8]
    add x8, x8, x6
    beq label_23
    KAI_ASM_INST(0xc120e10a)  // fcvt z10.h, { z8.s-z9.s }
    st1h { z10.h }, p0, [x8]
KAI_ASM_LABEL(label_23)  // Store to output array: Fast path: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_24)  // Store to output array: Fast path: No more blocks
    b label_55
KAI_ASM_LABEL(label_25)  // Store to output array: Fast path: Skip
    tbnz x22, #3, label_35
    cntw x5
    whilelt p0.h, x10, x14
    cmp x7, x5
    add x2, x0, #0xa8
    csel x4, x7, x5, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x84c0a45f)  // ld1rh { z31.h }, p1/Z, [x2]
    lsr x3, x4, #0x2
    KAI_ASM_INST(0x84c0a43e)  // ld1rh { z30.h }, p1/Z, [x1]
    mov x2, #0
    and x1, x4, #0x3
    cbz x3, label_27
KAI_ASM_LABEL(label_26)  // Store to output array: Activation only: Accumulator row 0 Loop: Repeat
    lsl x12, x2, #0x1
    add x2, x2, #0x4
    KAI_ASM_INST(0xc0460410)  // mova { z16.h-z19.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046042c)  // mova { z12.h-z15.h }, za0h.h[x12, 4:7]
    KAI_ASM_INST(0xc120e21a)  // fcvt z26.h, { z16.s-z17.s }
    KAI_ASM_INST(0xc120e256)  // fcvt z22.h, { z18.s-z19.s }
    KAI_ASM_INST(0x647e27fa)  // fclamp z26.h, z31.h, z30.h
    KAI_ASM_INST(0x647e27f6)  // fclamp z22.h, z31.h, z30.h
    KAI_ASM_INST(0xc120e19d)  // fcvt z29.h, { z12.s-z13.s }
    KAI_ASM_INST(0xc120e1c9)  // fcvt z9.h, { z14.s-z15.s }
    KAI_ASM_INST(0x647e27fd)  // fclamp z29.h, z31.h, z30.h
    cmp x2, x3, LSL #2
    KAI_ASM_INST(0x647e27e9)  // fclamp z9.h, z31.h, z30.h
    st1h { z26.h }, p0, [x8]
    add x8, x8, x6
    st1h { z22.h }, p0, [x8]
    add x8, x8, x6
    st1h { z29.h }, p0, [x8]
    add x8, x8, x6
    st1h { z9.h }, p0, [x8]
    add x8, x8, x6
    blt label_26
KAI_ASM_LABEL(label_27)  // Store to output array: Activation only: Accumulator row 0 Loop: Skip
    cbz x1, label_29
    lsl x12, x2, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460414)  // mova { z20.h-z23.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046042c)  // mova { z12.h-z15.h }, za0h.h[x12, 4:7]
    KAI_ASM_INST(0xc120e291)  // fcvt z17.h, { z20.s-z21.s }
    KAI_ASM_INST(0x647e27f1)  // fclamp z17.h, z31.h, z30.h
    st1h { z17.h }, p0, [x8]
    add x8, x8, x6
    beq label_29
    KAI_ASM_INST(0xc120e2d0)  // fcvt z16.h, { z22.s-z23.s }
    subs x1, x1, #0x1
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    beq label_29
    KAI_ASM_INST(0xc120e197)  // fcvt z23.h, { z12.s-z13.s }
    KAI_ASM_INST(0x647e27f7)  // fclamp z23.h, z31.h, z30.h
    st1h { z23.h }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_29)  // Store to output array: Activation only: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_34
    cmp x7, x5
    mov x3, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_31
KAI_ASM_LABEL(label_30)  // Store to output array: Activation only: Accumulator row 1 Loop: Repeat
    lsl x12, x3, #0x1
    add x3, x3, #0x4
    KAI_ASM_INST(0xc0460458)  // mova { z24.h-z27.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460470)  // mova { z16.h-z19.h }, za1h.h[x12, 4:7]
    KAI_ASM_INST(0xc120e309)  // fcvt z9.h, { z24.s-z25.s }
    KAI_ASM_INST(0xc120e346)  // fcvt z6.h, { z26.s-z27.s }
    KAI_ASM_INST(0x647e27e9)  // fclamp z9.h, z31.h, z30.h
    KAI_ASM_INST(0x647e27e6)  // fclamp z6.h, z31.h, z30.h
    KAI_ASM_INST(0xc120e200)  // fcvt z0.h, { z16.s-z17.s }
    KAI_ASM_INST(0xc120e243)  // fcvt z3.h, { z18.s-z19.s }
    KAI_ASM_INST(0x647e27e0)  // fclamp z0.h, z31.h, z30.h
    cmp x3, x2, LSL #2
    KAI_ASM_INST(0x647e27e3)  // fclamp z3.h, z31.h, z30.h
    st1h { z9.h }, p0, [x8]
    add x8, x8, x6
    st1h { z6.h }, p0, [x8]
    add x8, x8, x6
    st1h { z0.h }, p0, [x8]
    add x8, x8, x6
    st1h { z3.h }, p0, [x8]
    add x8, x8, x6
    blt label_30
KAI_ASM_LABEL(label_31)  // Store to output array: Activation only: Accumulator row 1 Loop: Skip
    cbz x1, label_33
    lsl x12, x3, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460440)  // mova { z0.h-z3.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460470)  // mova { z16.h-z19.h }, za1h.h[x12, 4:7]
    KAI_ASM_INST(0xc120e000)  // fcvt z0.h, { z0.s-z1.s }
    KAI_ASM_INST(0x647e27e0)  // fclamp z0.h, z31.h, z30.h
    st1h { z0.h }, p0, [x8]
    add x8, x8, x6
    beq label_33
    KAI_ASM_INST(0xc120e052)  // fcvt z18.h, { z2.s-z3.s }
    subs x1, x1, #0x1
    KAI_ASM_INST(0x647e27f2)  // fclamp z18.h, z31.h, z30.h
    st1h { z18.h }, p0, [x8]
    add x8, x8, x6
    beq label_33
    KAI_ASM_INST(0xc120e210)  // fcvt z16.h, { z16.s-z17.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
KAI_ASM_LABEL(label_33)  // Store to output array: Activation only: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_34)  // Store to output array: Activation only: No more blocks
    b label_55
KAI_ASM_LABEL(label_35)  // Store to output array: Activation only: Skip
    tbnz x22, #4, label_45
    cntw x5
    whilelt p0.h, x10, x14
    cmp x7, x5
    add x1, x0, #0x90
    csel x4, x7, x5, LT
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c43a)  // ld1rw { z26.s }, p1/Z, [x1]
    add x1, x0, #0xac
    lsr x3, x4, #0x2
    KAI_ASM_INST(0x84c0a45f)  // ld1rh { z31.h }, p1/Z, [x2]
    KAI_ASM_INST(0x84c0a43e)  // ld1rh { z30.h }, p1/Z, [x1]
    mov x2, #0
    and x1, x4, #0x3
    cbz x3, label_37
KAI_ASM_LABEL(label_36)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    lsl x12, x2, #0x1
    add x2, x2, #0x4
    KAI_ASM_INST(0xc0460408)  // mova { z8.h-z11.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046042c)  // mova { z12.h-z15.h }, za0h.h[x12, 4:7]
    fmul z8.s, z8.s, z26.s
    fmul z9.s, z9.s, z26.s
    cmp x2, x3, LSL #2
    fmul z10.s, z10.s, z26.s
    fmul z11.s, z11.s, z26.s
    fmul z12.s, z12.s, z26.s
    fmul z13.s, z13.s, z26.s
    fmul z14.s, z14.s, z26.s
    fmul z15.s, z15.s, z26.s
    KAI_ASM_INST(0xc120e113)  // fcvt z19.h, { z8.s-z9.s }
    KAI_ASM_INST(0x647e27f3)  // fclamp z19.h, z31.h, z30.h
    KAI_ASM_INST(0xc120e152)  // fcvt z18.h, { z10.s-z11.s }
    KAI_ASM_INST(0x647e27f2)  // fclamp z18.h, z31.h, z30.h
    KAI_ASM_INST(0xc120e191)  // fcvt z17.h, { z12.s-z13.s }
    KAI_ASM_INST(0x647e27f1)  // fclamp z17.h, z31.h, z30.h
    KAI_ASM_INST(0xc120e1d0)  // fcvt z16.h, { z14.s-z15.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z19.h }, p0, [x8]
    add x8, x8, x6
    st1h { z18.h }, p0, [x8]
    add x8, x8, x6
    st1h { z17.h }, p0, [x8]
    add x8, x8, x6
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    blt label_36
KAI_ASM_LABEL(label_37)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_39
    lsl x12, x2, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460408)  // mova { z8.h-z11.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046042c)  // mova { z12.h-z15.h }, za0h.h[x12, 4:7]
    fmul z8.s, z8.s, z26.s
    fmul z9.s, z9.s, z26.s
    fmul z10.s, z10.s, z26.s
    fmul z12.s, z12.s, z26.s
    fmul z11.s, z11.s, z26.s
    fmul z13.s, z13.s, z26.s
    KAI_ASM_INST(0xc120e10f)  // fcvt z15.h, { z8.s-z9.s }
    KAI_ASM_INST(0x647e27ef)  // fclamp z15.h, z31.h, z30.h
    st1h { z15.h }, p0, [x8]
    add x8, x8, x6
    beq label_39
    KAI_ASM_INST(0xc120e150)  // fcvt z16.h, { z10.s-z11.s }
    subs x1, x1, #0x1
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    beq label_39
    KAI_ASM_INST(0xc120e190)  // fcvt z16.h, { z12.s-z13.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_39)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_44
    cmp x7, x5
    mov x3, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_41
KAI_ASM_LABEL(label_40)  // Store to output array: No beta: Accumulator row 1 Loop: Repeat
    lsl x12, x3, #0x1
    add x3, x3, #0x4
    KAI_ASM_INST(0xc0460444)  // mova { z4.h-z7.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xc046046c)  // mova { z12.h-z15.h }, za1h.h[x12, 4:7]
    fmul z4.s, z4.s, z26.s
    fmul z5.s, z5.s, z26.s
    cmp x3, x2, LSL #2
    fmul z6.s, z6.s, z26.s
    fmul z7.s, z7.s, z26.s
    fmul z12.s, z12.s, z26.s
    fmul z13.s, z13.s, z26.s
    fmul z14.s, z14.s, z26.s
    fmul z15.s, z15.s, z26.s
    KAI_ASM_INST(0xc120e093)  // fcvt z19.h, { z4.s-z5.s }
    KAI_ASM_INST(0x647e27f3)  // fclamp z19.h, z31.h, z30.h
    KAI_ASM_INST(0xc120e0d2)  // fcvt z18.h, { z6.s-z7.s }
    KAI_ASM_INST(0x647e27f2)  // fclamp z18.h, z31.h, z30.h
    KAI_ASM_INST(0xc120e191)  // fcvt z17.h, { z12.s-z13.s }
    KAI_ASM_INST(0x647e27f1)  // fclamp z17.h, z31.h, z30.h
    KAI_ASM_INST(0xc120e1d0)  // fcvt z16.h, { z14.s-z15.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z19.h }, p0, [x8]
    add x8, x8, x6
    st1h { z18.h }, p0, [x8]
    add x8, x8, x6
    st1h { z17.h }, p0, [x8]
    add x8, x8, x6
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    blt label_40
KAI_ASM_LABEL(label_41)  // Store to output array: No beta: Accumulator row 1 Loop: Skip
    cbz x1, label_43
    lsl x12, x3, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460440)  // mova { z0.h-z3.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xc046046c)  // mova { z12.h-z15.h }, za1h.h[x12, 4:7]
    fmul z0.s, z0.s, z26.s
    fmul z1.s, z1.s, z26.s
    fmul z2.s, z2.s, z26.s
    fmul z12.s, z12.s, z26.s
    fmul z3.s, z3.s, z26.s
    fmul z13.s, z13.s, z26.s
    KAI_ASM_INST(0xc120e01c)  // fcvt z28.h, { z0.s-z1.s }
    KAI_ASM_INST(0x647e27fc)  // fclamp z28.h, z31.h, z30.h
    st1h { z28.h }, p0, [x8]
    add x8, x8, x6
    beq label_43
    KAI_ASM_INST(0xc120e050)  // fcvt z16.h, { z2.s-z3.s }
    subs x1, x1, #0x1
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    beq label_43
    KAI_ASM_INST(0xc120e190)  // fcvt z16.h, { z12.s-z13.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
KAI_ASM_LABEL(label_43)  // Store to output array: No beta: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_44)  // Store to output array: No beta: No more blocks
    b label_55
KAI_ASM_LABEL(label_45)  // Store to output array: No beta: Skip
    cntw x5
    whilelt p0.h, x10, x14
    cmp x7, x5
    add x1, x0, #0x90
    csel x4, x7, x5, LT
    add x3, x0, #0x94
    KAI_ASM_INST(0x8540c43a)  // ld1rw { z26.s }, p1/Z, [x1]
    add x2, x0, #0xa8
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c479)  // ld1rw { z25.s }, p1/Z, [x3]
    lsr x3, x4, #0x2
    KAI_ASM_INST(0x84c0a45f)  // ld1rh { z31.h }, p1/Z, [x2]
    mov x2, #0
    KAI_ASM_INST(0x84c0a43e)  // ld1rh { z30.h }, p1/Z, [x1]
    and x1, x4, #0x3
    cbz x3, label_47
KAI_ASM_LABEL(label_46)  // Store to output array: Accumulator row 0 Loop: Repeat
    fmov z24.h, #0.0
    ld1h { z16.h }, p0/Z, [x8]
    lsl x12, x2, #0x1
    fmov z19.h, #0.0
    KAI_ASM_INST(0xc0460414)  // mova { z20.h-z23.h }, za0h.h[x12, 0:3]
    fmov z17.h, #0.0
    KAI_ASM_INST(0xc0460428)  // mova { z8.h-z11.h }, za0h.h[x12, 4:7]
    fmov z18.h, #0.0
    fmul z20.s, z20.s, z26.s
    fmul z21.s, z21.s, z26.s
    add x2, x2, #0x4
    fmul z22.s, z22.s, z26.s
    fmul z23.s, z23.s, z26.s
    cmp x2, x3, LSL #2
    zip1 z28.h, z16.h, z24.h
    zip2 z29.h, z16.h, z24.h
    fmul z8.s, z8.s, z26.s
    fmul z9.s, z9.s, z26.s
    fmul z10.s, z10.s, z26.s
    fmul z11.s, z11.s, z26.s
    fcvt z28.s, p1/m, z28.h
    fcvt z29.s, p1/m, z29.h
    fmad z28.s, p1/M, z25.s, z20.s
    fmad z29.s, p1/M, z25.s, z21.s
    KAI_ASM_INST(0xc120e390)  // fcvt z16.h, { z28.s-z29.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.h }, p0/Z, [x8]
    zip1 z14.h, z16.h, z19.h
    zip2 z15.h, z16.h, z19.h
    fcvt z14.s, p1/m, z14.h
    fcvt z15.s, p1/m, z15.h
    fmad z14.s, p1/M, z25.s, z22.s
    fmad z15.s, p1/M, z25.s, z23.s
    KAI_ASM_INST(0xc120e1d0)  // fcvt z16.h, { z14.s-z15.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.h }, p0/Z, [x8]
    zip1 z14.h, z16.h, z17.h
    zip2 z15.h, z16.h, z17.h
    fcvt z14.s, p1/m, z14.h
    fcvt z15.s, p1/m, z15.h
    fmad z14.s, p1/M, z25.s, z8.s
    fmad z15.s, p1/M, z25.s, z9.s
    KAI_ASM_INST(0xc120e1d0)  // fcvt z16.h, { z14.s-z15.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    ld1h { z17.h }, p0/Z, [x8]
    zip1 z16.h, z17.h, z18.h
    zip2 z17.h, z17.h, z18.h
    fcvt z16.s, p1/m, z16.h
    fcvt z17.s, p1/m, z17.h
    fmad z16.s, p1/M, z25.s, z10.s
    fmad z17.s, p1/M, z25.s, z11.s
    KAI_ASM_INST(0xc120e210)  // fcvt z16.h, { z16.s-z17.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    blt label_46
KAI_ASM_LABEL(label_47)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_49
    fmov z18.h, #0.0
    ld1h { z17.h }, p0/Z, [x8]
    lsl x12, x2, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460404)  // mova { z4.h-z7.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046042c)  // mova { z12.h-z15.h }, za0h.h[x12, 4:7]
    fmul z4.s, z4.s, z26.s
    fmul z5.s, z5.s, z26.s
    fmul z6.s, z6.s, z26.s
    fmul z12.s, z12.s, z26.s
    zip1 z16.h, z17.h, z18.h
    zip2 z17.h, z17.h, z18.h
    fmul z7.s, z7.s, z26.s
    fmul z13.s, z13.s, z26.s
    fcvt z16.s, p1/m, z16.h
    fcvt z17.s, p1/m, z17.h
    fmad z16.s, p1/M, z25.s, z4.s
    fmad z17.s, p1/M, z25.s, z5.s
    KAI_ASM_INST(0xc120e210)  // fcvt z16.h, { z16.s-z17.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    beq label_49
    fmov z18.h, #0.0
    ld1h { z17.h }, p0/Z, [x8]
    subs x1, x1, #0x1
    zip1 z16.h, z17.h, z18.h
    zip2 z17.h, z17.h, z18.h
    fcvt z16.s, p1/m, z16.h
    fcvt z17.s, p1/m, z17.h
    fmad z16.s, p1/M, z25.s, z6.s
    fmad z17.s, p1/M, z25.s, z7.s
    KAI_ASM_INST(0xc120e210)  // fcvt z16.h, { z16.s-z17.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    beq label_49
    fmov z17.h, #0.0
    ld1h { z16.h }, p0/Z, [x8]
    zip1 z18.h, z16.h, z17.h
    zip2 z19.h, z16.h, z17.h
    fcvt z18.s, p1/m, z18.h
    fcvt z19.s, p1/m, z19.h
    fmad z18.s, p1/M, z25.s, z12.s
    fmad z19.s, p1/M, z25.s, z13.s
    KAI_ASM_INST(0xc120e250)  // fcvt z16.h, { z18.s-z19.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_49)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_54
    cmp x7, x5
    mov x3, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_51
KAI_ASM_LABEL(label_50)  // Store to output array: Accumulator row 1 Loop: Repeat
    fmov z17.h, #0.0
    ld1h { z16.h }, p0/Z, [x8]
    lsl x12, x3, #0x1
    fmov z20.h, #0.0
    KAI_ASM_INST(0xc0460440)  // mova { z0.h-z3.h }, za1h.h[x12, 0:3]
    fmov z19.h, #0.0
    KAI_ASM_INST(0xc0460468)  // mova { z8.h-z11.h }, za1h.h[x12, 4:7]
    fmov z18.h, #0.0
    fmul z0.s, z0.s, z26.s
    fmul z1.s, z1.s, z26.s
    add x3, x3, #0x4
    fmul z2.s, z2.s, z26.s
    fmul z3.s, z3.s, z26.s
    cmp x3, x2, LSL #2
    zip1 z14.h, z16.h, z17.h
    zip2 z15.h, z16.h, z17.h
    fmul z8.s, z8.s, z26.s
    fmul z9.s, z9.s, z26.s
    fmul z10.s, z10.s, z26.s
    fmul z11.s, z11.s, z26.s
    fcvt z14.s, p1/m, z14.h
    fcvt z15.s, p1/m, z15.h
    fmad z14.s, p1/M, z25.s, z0.s
    fmad z15.s, p1/M, z25.s, z1.s
    KAI_ASM_INST(0xc120e1d0)  // fcvt z16.h, { z14.s-z15.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    ld1h { z17.h }, p0/Z, [x8]
    zip1 z16.h, z17.h, z20.h
    zip2 z17.h, z17.h, z20.h
    fcvt z16.s, p1/m, z16.h
    fcvt z17.s, p1/m, z17.h
    fmad z16.s, p1/M, z25.s, z2.s
    fmad z17.s, p1/M, z25.s, z3.s
    KAI_ASM_INST(0xc120e210)  // fcvt z16.h, { z16.s-z17.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    ld1h { z16.h }, p0/Z, [x8]
    zip1 z22.h, z16.h, z19.h
    zip2 z23.h, z16.h, z19.h
    fcvt z22.s, p1/m, z22.h
    fcvt z23.s, p1/m, z23.h
    fmad z22.s, p1/M, z25.s, z8.s
    fmad z23.s, p1/M, z25.s, z9.s
    KAI_ASM_INST(0xc120e2d0)  // fcvt z16.h, { z22.s-z23.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    ld1h { z17.h }, p0/Z, [x8]
    zip1 z16.h, z17.h, z18.h
    zip2 z17.h, z17.h, z18.h
    fcvt z16.s, p1/m, z16.h
    fcvt z17.s, p1/m, z17.h
    fmad z16.s, p1/M, z25.s, z10.s
    fmad z17.s, p1/M, z25.s, z11.s
    KAI_ASM_INST(0xc120e210)  // fcvt z16.h, { z16.s-z17.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    blt label_50
KAI_ASM_LABEL(label_51)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_53
    fmov z17.h, #0.0
    ld1h { z16.h }, p0/Z, [x8]
    lsl x12, x3, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460440)  // mova { z0.h-z3.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460464)  // mova { z4.h-z7.h }, za1h.h[x12, 4:7]
    fmul z0.s, z0.s, z26.s
    fmul z1.s, z1.s, z26.s
    fmul z2.s, z2.s, z26.s
    fmul z4.s, z4.s, z26.s
    zip1 z18.h, z16.h, z17.h
    zip2 z19.h, z16.h, z17.h
    fmul z3.s, z3.s, z26.s
    fmul z5.s, z5.s, z26.s
    fcvt z18.s, p1/m, z18.h
    fcvt z19.s, p1/m, z19.h
    fmad z18.s, p1/M, z25.s, z0.s
    fmad z19.s, p1/M, z25.s, z1.s
    KAI_ASM_INST(0xc120e250)  // fcvt z16.h, { z18.s-z19.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    beq label_53
    fmov z17.h, #0.0
    ld1h { z16.h }, p0/Z, [x8]
    subs x1, x1, #0x1
    zip1 z18.h, z16.h, z17.h
    zip2 z19.h, z16.h, z17.h
    fcvt z18.s, p1/m, z18.h
    fcvt z19.s, p1/m, z19.h
    fmad z18.s, p1/M, z25.s, z2.s
    fmad z19.s, p1/M, z25.s, z3.s
    KAI_ASM_INST(0xc120e250)  // fcvt z16.h, { z18.s-z19.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
    add x8, x8, x6
    beq label_53
    fmov z17.h, #0.0
    ld1h { z16.h }, p0/Z, [x8]
    zip1 z18.h, z16.h, z17.h
    zip2 z19.h, z16.h, z17.h
    fcvt z18.s, p1/m, z18.h
    fcvt z19.s, p1/m, z19.h
    fmad z18.s, p1/M, z25.s, z4.s
    fmad z19.s, p1/M, z25.s, z5.s
    KAI_ASM_INST(0xc120e250)  // fcvt z16.h, { z18.s-z19.s }
    KAI_ASM_INST(0x647e27f0)  // fclamp z16.h, z31.h, z30.h
    st1h { z16.h }, p0, [x8]
KAI_ASM_LABEL(label_53)  // Store to output array: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_54)  // Store to output array: No more blocks
KAI_ASM_LABEL(label_55)  // Store to output array: End
    tbz x22, #0, label_57
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_56)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c2a4)  // ld1w { z4.s-z7.s }, pn8.b/Z, [x21]
    KAI_ASM_INST(0xa041c2ac)  // ld1w { z12.s-z15.s }, pn8.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c2a0)  // ld1w { z0.s-z3.s }, pn8.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c2a8)  // ld1w { z8.s-z11.s }, pn8.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840480)  // mova za0h.s[x12], { z4.s-z7.s }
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_fp16fp32fp16_mopa_2VLx2VL)

    KAI_ASM_END
