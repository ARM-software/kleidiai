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

    KAI_ASM_CODE(sme2_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)
    stp x19, x20, [sp, -80]!
    stp d8, d9, [sp, 16]
    stp d10, d11, [sp, 32]
    stp d12, d13, [sp, 48]
    stp d14, d15, [sp, 64]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xfc00
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    mov x20, #0
    ldr x2, [x0, #0x50]
    mov x8, #0x7c00
    mov x7, #0x3f800000
    ldrh w4, [x0, #0xa8]
    ptrue p0.b
    cmp x1, XZR
    ldrh w3, [x0, #0xac]
    cset x1, NE
    cmp x2, XZR
    ldr w6, [x0, #0x90]
    cset x2, EQ
    cmp x4, x5
    ldr x5, [x0, #0x40]
    orr x20, x20, x1
    cset x1, NE
    ldr w4, [x0, #0x94]
    cmp x3, x8
    orr x20, x20, x2, LSL #1
    ldr x19, [x0, #0x68]
    cset x3, NE
    cmp x6, x7
    ldr x2, [x0, #0x70]
    orr x20, x20, x1, LSL #2
    cset x1, NE
    cmp x5, #0
    orr x20, x20, x3, LSL #2
    csel x4, x4, XZR, EQ
    orr x20, x20, x1, LSL #3
    tst w4, #0x7fffffff
    orr x20, x20, x1, LSL #2
    cset x1, NE
    mov x17, x19
    orr x20, x20, x1, LSL #4
    add x16, x19, x2
    orr x20, x20, x1, LSL #3
    orr x20, x20, x1, LSL #2
    tbz x20, #0, label_2
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040c67c)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041c674)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c670)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c668)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840780)  // mova za0h.s[x12], { z28.s-z31.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840681)  // mova za1h.s[x12], { z20.s-z23.s }
    KAI_ASM_INST(0xc0840602)  // mova za2h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xc0840503)  // mova za3h.s[x12], { z8.s-z11.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x15, [x0, #0x10]
    mov x14, #0
    ldr x13, [x0, #0]
    ldr x11, [x0, #0x8]
    add x15, x15, #0x1
    ldr x10, [x0, #0x20]
    lsr x15, x15, #0x1
KAI_ASM_LABEL(label_3)  // M loop
    ldr x9, [x0, #0x30]
    mov x8, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x7, x10
    tbnz x20, #0, label_5
    ldr x2, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x2, label_6
    add x1, x0, #0x94
    fmov z18.h, #0.0
    KAI_ASM_INST(0x256b4510)  // whilelt pn8.h, x8, x11, VLx2
    KAI_ASM_INST(0x8540c02e)  // ld1rw { z14.s }, p0/Z, [x1]
    KAI_ASM_INST(0xa108205f)  // ldnt1h { z23.h, z31.h }, p8/Z, [x2, x8, LSL #1]
    fcvt z14.h, p0/m, z14.s
    zip1 z0.h, z23.h, z18.h
    zip2 z20.h, z23.h, z18.h
    zip1 z26.h, z31.h, z18.h
    zip2 z11.h, z31.h, z18.h
    mov z14.h, z14.h[0]
    KAI_ASM_INST(0x81a001c0)  // fmopa za0.s, p0/M, p0/M, z14.h, z0.h
    KAI_ASM_INST(0x81b401c1)  // fmopa za1.s, p0/M, p0/M, z14.h, z20.h
    KAI_ASM_INST(0x81ba01c2)  // fmopa za2.s, p0/M, p0/M, z14.h, z26.h
    KAI_ASM_INST(0x81ab01c3)  // fmopa za3.s, p0/M, p0/M, z14.h, z11.h
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x8
    mov x2, x14
    incw x1, ALL, MUL #4
    incw x2
    cmp x1, x11
    mov x1, x20
    csel x2, x14, x2, LT
    bfm x20, XZR, #0, #0  // bfc x20, #0, #0x1
    csel x19, x19, x16, LT
    cmp x2, x13
    csel x20, x1, x20, LT
KAI_ASM_LABEL(label_6)  // Prepare accumulators: End
    lsr x2, x15, #0x2
    and x1, x15, #0x3
    cbz x2, label_9
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa040a4e8)  // ld1h { z8.h-z11.h }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa040a524)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa041a534)  // ld1h { z20.h-z23.h }, pn9.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a530)  // ld1h { z16.h-z19.h }, pn9.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a520)  // ld1h { z0.h-z3.h }, pn9.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x81a40100)  // fmopa za0.s, p0/M, p0/M, z8.h, z4.h
    subs x2, x2, #0x1
    KAI_ASM_INST(0x81a50101)  // fmopa za1.s, p0/M, p0/M, z8.h, z5.h
    KAI_ASM_INST(0x81a60102)  // fmopa za2.s, p0/M, p0/M, z8.h, z6.h
    KAI_ASM_INST(0x81a70103)  // fmopa za3.s, p0/M, p0/M, z8.h, z7.h
    KAI_ASM_INST(0xa040a524)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x9]
    KAI_ASM_INST(0x81b40120)  // fmopa za0.s, p0/M, p0/M, z9.h, z20.h
    KAI_ASM_INST(0x81b50121)  // fmopa za1.s, p0/M, p0/M, z9.h, z21.h
    KAI_ASM_INST(0x81b60122)  // fmopa za2.s, p0/M, p0/M, z9.h, z22.h
    KAI_ASM_INST(0x81b70123)  // fmopa za3.s, p0/M, p0/M, z9.h, z23.h
    KAI_ASM_INST(0xa041a534)  // ld1h { z20.h-z23.h }, pn9.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0x81b00140)  // fmopa za0.s, p0/M, p0/M, z10.h, z16.h
    KAI_ASM_INST(0x81b10141)  // fmopa za1.s, p0/M, p0/M, z10.h, z17.h
    KAI_ASM_INST(0x81b20142)  // fmopa za2.s, p0/M, p0/M, z10.h, z18.h
    KAI_ASM_INST(0x81b30143)  // fmopa za3.s, p0/M, p0/M, z10.h, z19.h
    KAI_ASM_INST(0xa042a530)  // ld1h { z16.h-z19.h }, pn9.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0x81a00160)  // fmopa za0.s, p0/M, p0/M, z11.h, z0.h
    KAI_ASM_INST(0x81a10161)  // fmopa za1.s, p0/M, p0/M, z11.h, z1.h
    KAI_ASM_INST(0x81a20162)  // fmopa za2.s, p0/M, p0/M, z11.h, z2.h
    KAI_ASM_INST(0x81a30163)  // fmopa za3.s, p0/M, p0/M, z11.h, z3.h
    KAI_ASM_INST(0xa040a4e8)  // ld1h { z8.h-z11.h }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa043a520)  // ld1h { z0.h-z3.h }, pn9.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x81a40100)  // fmopa za0.s, p0/M, p0/M, z8.h, z4.h
    KAI_ASM_INST(0x81a50101)  // fmopa za1.s, p0/M, p0/M, z8.h, z5.h
    KAI_ASM_INST(0x81a60102)  // fmopa za2.s, p0/M, p0/M, z8.h, z6.h
    KAI_ASM_INST(0x81a70103)  // fmopa za3.s, p0/M, p0/M, z8.h, z7.h
    KAI_ASM_INST(0x81b40120)  // fmopa za0.s, p0/M, p0/M, z9.h, z20.h
    KAI_ASM_INST(0x81b50121)  // fmopa za1.s, p0/M, p0/M, z9.h, z21.h
    KAI_ASM_INST(0x81b60122)  // fmopa za2.s, p0/M, p0/M, z9.h, z22.h
    KAI_ASM_INST(0x81b70123)  // fmopa za3.s, p0/M, p0/M, z9.h, z23.h
    KAI_ASM_INST(0x81b00140)  // fmopa za0.s, p0/M, p0/M, z10.h, z16.h
    KAI_ASM_INST(0x81b10141)  // fmopa za1.s, p0/M, p0/M, z10.h, z17.h
    KAI_ASM_INST(0x81b20142)  // fmopa za2.s, p0/M, p0/M, z10.h, z18.h
    KAI_ASM_INST(0x81b30143)  // fmopa za3.s, p0/M, p0/M, z10.h, z19.h
    KAI_ASM_INST(0x81a00160)  // fmopa za0.s, p0/M, p0/M, z11.h, z0.h
    KAI_ASM_INST(0x81a10161)  // fmopa za1.s, p0/M, p0/M, z11.h, z1.h
    KAI_ASM_INST(0x81a20162)  // fmopa za2.s, p0/M, p0/M, z11.h, z2.h
    KAI_ASM_INST(0x81a30163)  // fmopa za3.s, p0/M, p0/M, z11.h, z3.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1h { z15.h }, p0/Z, [x7]
    subs x1, x1, #0x1
    addvl x7, x7, #1
    KAI_ASM_INST(0xa140a533)  // ld1h { z19.h, z23.h, z27.h, z31.h }, pn9.b/Z, [x9]
    addvl x9, x9, #4
    KAI_ASM_INST(0x81b301e0)  // fmopa za0.s, p0/M, p0/M, z15.h, z19.h
    KAI_ASM_INST(0x81b701e1)  // fmopa za1.s, p0/M, p0/M, z15.h, z23.h
    KAI_ASM_INST(0x81bb01e2)  // fmopa za2.s, p0/M, p0/M, z15.h, z27.h
    KAI_ASM_INST(0x81bf01e3)  // fmopa za3.s, p0/M, p0/M, z15.h, z31.h
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x20, #1, label_15
    tbz x20, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c674)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860420)  // mova { z0.s-z3.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c664)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xc0860450)  // mova { z16.s-z19.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860478)  // mova { z24.s-z27.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c66c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c668)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840680)  // mova za0h.s[x12], { z20.s-z23.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840481)  // mova za1h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xa060c63c)  // st1w { z28.s-z31.s }, pn9.b, [x17]
    KAI_ASM_INST(0xc0840582)  // mova za2h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xa061c620)  // st1w { z0.s-z3.s }, pn9.b, [x17, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840503)  // mova za3h.s[x12], { z8.s-z11.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c630)  // st1w { z16.s-z19.s }, pn9.b, [x17, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c638)  // st1w { z24.s-z27.s }, pn9.b, [x17, #0xc, MUL VL]
    addvl x17, x17, #16
    blt label_12
    b label_41
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860418)  // mova { z24.s-z27.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c638)  // st1w { z24.s-z27.s }, pn9.b, [x17]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c624)  // st1w { z4.s-z7.s }, pn9.b, [x17, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c628)  // st1w { z8.s-z11.s }, pn9.b, [x17, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c62c)  // st1w { z12.s-z15.s }, pn9.b, [x17, #0xc, MUL VL]
    addvl x17, x17, #16
    blt label_14
    b label_41
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x6, [x0, #0x50]
    sub x4, x13, x14
    ldr x5, [x0, #0x58]
    add x6, x6, x8, LSL #1  // C += n
    madd x6, x14, x5, x6  // C += m * ldc
    tbnz x20, #2, label_21
    cntw x1
    KAI_ASM_INST(0x256b4510)  // whilelt pn8.h, x8, x11, VLx2
    cmp x4, x1
    mov x3, #0
    csel x1, x4, x1, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    lsl x12, x3, #0x2
    add x3, x3, #0x4
    KAI_ASM_INST(0xc0060410)  // mova { z16.b-z19.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060428)  // mova { z8.b-z11.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0xc120e207)  // fcvt z7.h, { z16.s-z17.s }
    KAI_ASM_INST(0xc120e24f)  // fcvt z15.h, { z18.s-z19.s }
    KAI_ASM_INST(0xa16020c7)  // st1h { z7.h, z15.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xc0060458)  // mova { z24.b-z27.b }, za0h.b[x12, 8:11]
    KAI_ASM_INST(0xc120e106)  // fcvt z6.h, { z8.s-z9.s }
    KAI_ASM_INST(0xc120e14e)  // fcvt z14.h, { z10.s-z11.s }
    KAI_ASM_INST(0xa16020c6)  // st1h { z6.h, z14.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xc0060460)  // mova { z0.b-z3.b }, za0h.b[x12, 12:15]
    KAI_ASM_INST(0xc120e317)  // fcvt z23.h, { z24.s-z25.s }
    KAI_ASM_INST(0xc120e35f)  // fcvt z31.h, { z26.s-z27.s }
    KAI_ASM_INST(0xa16020d7)  // st1h { z23.h, z31.h }, p8, [x6]
    add x6, x6, x5
    cmp x3, x2, LSL #2
    KAI_ASM_INST(0xc120e013)  // fcvt z19.h, { z0.s-z1.s }
    KAI_ASM_INST(0xc120e05b)  // fcvt z27.h, { z2.s-z3.s }
    KAI_ASM_INST(0xa16020d3)  // st1h { z19.h, z27.h }, p8, [x6]
    add x6, x6, x5
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    lsl x12, x3, #0x2
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc006041c)  // mova { z28.b-z31.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060428)  // mova { z8.b-z11.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0xc0060444)  // mova { z4.b-z7.b }, za0h.b[x12, 8:11]
    KAI_ASM_INST(0xc120e396)  // fcvt z22.h, { z28.s-z29.s }
    KAI_ASM_INST(0xc120e3de)  // fcvt z30.h, { z30.s-z31.s }
    KAI_ASM_INST(0xa16020d6)  // st1h { z22.h, z30.h }, p8, [x6]
    add x6, x6, x5
    beq label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc120e100)  // fcvt z0.h, { z8.s-z9.s }
    KAI_ASM_INST(0xc120e141)  // fcvt z1.h, { z10.s-z11.s }
    KAI_ASM_INST(0xa06020c0)  // st1h { z0.h-z1.h }, p8, [x6]
    add x6, x6, x5
    beq label_19
    KAI_ASM_INST(0xc120e096)  // fcvt z22.h, { z4.s-z5.s }
    KAI_ASM_INST(0xc120e0de)  // fcvt z30.h, { z6.s-z7.s }
    KAI_ASM_INST(0xa16020d6)  // st1h { z22.h, z30.h }, p8, [x6]
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Skip
    tbnz x20, #3, label_27
    cntw x1
    KAI_ASM_INST(0x256b4510)  // whilelt pn8.h, x8, x11, VLx2
    cmp x4, x1
    add x2, x0, #0xa8
    csel x4, x4, x1, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x84c0a054)  // ld1rh { z20.h }, p0/Z, [x2]
    lsr x3, x4, #0x2
    KAI_ASM_INST(0x84c0a035)  // ld1rh { z21.h }, p0/Z, [x1]
    mov x2, #0
    and x1, x4, #0x3
    cbz x3, label_23
KAI_ASM_LABEL(label_22)  // Store to output array: Activation only: Accumulator row 0 Loop: Repeat
    lsl x12, x2, #0x2
    add x2, x2, #0x4
    KAI_ASM_INST(0xc0060418)  // mova { z24.b-z27.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc006042c)  // mova { z12.b-z15.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0xc120e30a)  // fcvt z10.h, { z24.s-z25.s }
    KAI_ASM_INST(0xc120e34b)  // fcvt z11.h, { z26.s-z27.s }
    KAI_ASM_INST(0xc006045c)  // mova { z28.b-z31.b }, za0h.b[x12, 8:11]
    KAI_ASM_INST(0xc175c28a)  // fclamp { z10.h-z11.h }, z20.h, z21.h
    KAI_ASM_INST(0xc120e196)  // fcvt z22.h, { z12.s-z13.s }
    KAI_ASM_INST(0xc120e1d7)  // fcvt z23.h, { z14.s-z15.s }
    KAI_ASM_INST(0xc006046c)  // mova { z12.b-z15.b }, za0h.b[x12, 12:15]
    KAI_ASM_INST(0xc175c296)  // fclamp { z22.h-z23.h }, z20.h, z21.h
    KAI_ASM_INST(0xc120e388)  // fcvt z8.h, { z28.s-z29.s }
    KAI_ASM_INST(0xc120e3c9)  // fcvt z9.h, { z30.s-z31.s }
    KAI_ASM_INST(0xc175c288)  // fclamp { z8.h-z9.h }, z20.h, z21.h
    KAI_ASM_INST(0xc120e19a)  // fcvt z26.h, { z12.s-z13.s }
    KAI_ASM_INST(0xc120e1db)  // fcvt z27.h, { z14.s-z15.s }
    KAI_ASM_INST(0xa06020ca)  // st1h { z10.h-z11.h }, p8, [x6]
    add x6, x6, x5
    cmp x2, x3, LSL #2
    KAI_ASM_INST(0xc175c29a)  // fclamp { z26.h-z27.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020d6)  // st1h { z22.h-z23.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa06020c8)  // st1h { z8.h-z9.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa06020da)  // st1h { z26.h-z27.h }, p8, [x6]
    add x6, x6, x5
    blt label_22
KAI_ASM_LABEL(label_23)  // Store to output array: Activation only: Accumulator row 0 Loop: Skip
    cbz x1, label_25
    lsl x12, x2, #0x2
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0060400)  // mova { z0.b-z3.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060438)  // mova { z24.b-z27.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0xc120e010)  // fcvt z16.h, { z0.s-z1.s }
    KAI_ASM_INST(0xc120e051)  // fcvt z17.h, { z2.s-z3.s }
    KAI_ASM_INST(0xc0060440)  // mova { z0.b-z3.b }, za0h.b[x12, 8:11]
    KAI_ASM_INST(0xc175c290)  // fclamp { z16.h-z17.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020d0)  // st1h { z16.h-z17.h }, p8, [x6]
    add x6, x6, x5
    beq label_25
    KAI_ASM_INST(0xc120e30e)  // fcvt z14.h, { z24.s-z25.s }
    KAI_ASM_INST(0xc120e34f)  // fcvt z15.h, { z26.s-z27.s }
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc175c28e)  // fclamp { z14.h-z15.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020ce)  // st1h { z14.h-z15.h }, p8, [x6]
    add x6, x6, x5
    beq label_25
    KAI_ASM_INST(0xc120e012)  // fcvt z18.h, { z0.s-z1.s }
    KAI_ASM_INST(0xc120e053)  // fcvt z19.h, { z2.s-z3.s }
    KAI_ASM_INST(0xc175c292)  // fclamp { z18.h-z19.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020d2)  // st1h { z18.h-z19.h }, p8, [x6]
KAI_ASM_LABEL(label_25)  // Store to output array: Activation only: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_27)  // Store to output array: Activation only: Skip
    tbnz x20, #4, label_33
    cntw x2
    KAI_ASM_INST(0x256b4510)  // whilelt pn8.h, x8, x11, VLx2
    cmp x4, x2
    add x1, x0, #0x90
    csel x4, x4, x2, LT
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c036)  // ld1rw { z22.s }, p0/Z, [x1]
    add x1, x0, #0xac
    lsr x3, x4, #0x2
    KAI_ASM_INST(0x84c0a054)  // ld1rh { z20.h }, p0/Z, [x2]
    KAI_ASM_INST(0x84c0a035)  // ld1rh { z21.h }, p0/Z, [x1]
    mov x2, #0
    and x1, x4, #0x3
    cbz x3, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    lsl x12, x2, #0x2
    add x2, x2, #0x4
    KAI_ASM_INST(0xc006040c)  // mova { z12.b-z15.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060438)  // mova { z24.b-z27.b }, za0h.b[x12, 4:7]
    fmul z12.s, z12.s, z22.s
    fmul z13.s, z13.s, z22.s
    KAI_ASM_INST(0xc0060440)  // mova { z0.b-z3.b }, za0h.b[x12, 8:11]
    KAI_ASM_INST(0xc0060468)  // mova { z8.b-z11.b }, za0h.b[x12, 12:15]
    fmul z14.s, z14.s, z22.s
    fmul z15.s, z15.s, z22.s
    cmp x2, x3, LSL #2
    fmul z24.s, z24.s, z22.s
    fmul z25.s, z25.s, z22.s
    fmul z26.s, z26.s, z22.s
    fmul z27.s, z27.s, z22.s
    fmul z0.s, z0.s, z22.s
    fmul z1.s, z1.s, z22.s
    KAI_ASM_INST(0xc120e18c)  // fcvt z12.h, { z12.s-z13.s }
    fmul z2.s, z2.s, z22.s
    fmul z3.s, z3.s, z22.s
    KAI_ASM_INST(0xc120e1cd)  // fcvt z13.h, { z14.s-z15.s }
    fmul z8.s, z8.s, z22.s
    fmul z9.s, z9.s, z22.s
    KAI_ASM_INST(0xc120e30e)  // fcvt z14.h, { z24.s-z25.s }
    fmul z10.s, z10.s, z22.s
    fmul z11.s, z11.s, z22.s
    KAI_ASM_INST(0xc120e34f)  // fcvt z15.h, { z26.s-z27.s }
    KAI_ASM_INST(0xc175c28c)  // fclamp { z12.h-z13.h }, z20.h, z21.h
    KAI_ASM_INST(0xc175c28e)  // fclamp { z14.h-z15.h }, z20.h, z21.h
    KAI_ASM_INST(0xc120e010)  // fcvt z16.h, { z0.s-z1.s }
    KAI_ASM_INST(0xc120e051)  // fcvt z17.h, { z2.s-z3.s }
    KAI_ASM_INST(0xc175c290)  // fclamp { z16.h-z17.h }, z20.h, z21.h
    KAI_ASM_INST(0xc120e104)  // fcvt z4.h, { z8.s-z9.s }
    KAI_ASM_INST(0xc120e145)  // fcvt z5.h, { z10.s-z11.s }
    KAI_ASM_INST(0xa06020cc)  // st1h { z12.h-z13.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xc175c284)  // fclamp { z4.h-z5.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020ce)  // st1h { z14.h-z15.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa06020d0)  // st1h { z16.h-z17.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa06020c4)  // st1h { z4.h-z5.h }, p8, [x6]
    add x6, x6, x5
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_31
    lsl x12, x2, #0x2
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0060404)  // mova { z4.b-z7.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060420)  // mova { z0.b-z3.b }, za0h.b[x12, 4:7]
    fmul z4.s, z4.s, z22.s
    fmul z5.s, z5.s, z22.s
    KAI_ASM_INST(0xc0060458)  // mova { z24.b-z27.b }, za0h.b[x12, 8:11]
    fmul z6.s, z6.s, z22.s
    fmul z7.s, z7.s, z22.s
    fmul z0.s, z0.s, z22.s
    fmul z24.s, z24.s, z22.s
    fmul z1.s, z1.s, z22.s
    fmul z25.s, z25.s, z22.s
    KAI_ASM_INST(0xc120e084)  // fcvt z4.h, { z4.s-z5.s }
    fmul z2.s, z2.s, z22.s
    fmul z26.s, z26.s, z22.s
    KAI_ASM_INST(0xc120e0c5)  // fcvt z5.h, { z6.s-z7.s }
    fmul z3.s, z3.s, z22.s
    fmul z27.s, z27.s, z22.s
    KAI_ASM_INST(0xc175c284)  // fclamp { z4.h-z5.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020c4)  // st1h { z4.h-z5.h }, p8, [x6]
    add x6, x6, x5
    beq label_31
    KAI_ASM_INST(0xc120e010)  // fcvt z16.h, { z0.s-z1.s }
    KAI_ASM_INST(0xc120e051)  // fcvt z17.h, { z2.s-z3.s }
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc175c290)  // fclamp { z16.h-z17.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020d0)  // st1h { z16.h-z17.h }, p8, [x6]
    add x6, x6, x5
    beq label_31
    KAI_ASM_INST(0xc120e310)  // fcvt z16.h, { z24.s-z25.s }
    KAI_ASM_INST(0xc120e351)  // fcvt z17.h, { z26.s-z27.s }
    KAI_ASM_INST(0xc175c290)  // fclamp { z16.h-z17.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020d0)  // st1h { z16.h-z17.h }, p8, [x6]
KAI_ASM_LABEL(label_31)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_33)  // Store to output array: No beta: Skip
    cntw x2
    KAI_ASM_INST(0x256b4510)  // whilelt pn8.h, x8, x11, VLx2
    cmp x4, x2
    add x1, x0, #0x90
    csel x4, x4, x2, LT
    add x3, x0, #0x94
    KAI_ASM_INST(0x8540c036)  // ld1rw { z22.s }, p0/Z, [x1]
    add x2, x0, #0xa8
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c066)  // ld1rw { z6.s }, p0/Z, [x3]
    lsr x3, x4, #0x2
    KAI_ASM_INST(0x84c0a054)  // ld1rh { z20.h }, p0/Z, [x2]
    mov x2, #0
    KAI_ASM_INST(0x84c0a035)  // ld1rh { z21.h }, p0/Z, [x1]
    and x1, x4, #0x3
    cbz x3, label_35
KAI_ASM_LABEL(label_34)  // Store to output array: Accumulator row 0 Loop: Repeat
    fmov z17.h, #0.0
    KAI_ASM_INST(0xa04020cc)  // ld1h { z12.h-z13.h }, p8/Z, [x6]
    lsl x12, x2, #0x2
    fmov z16.h, #0.0
    KAI_ASM_INST(0xc0060418)  // mova { z24.b-z27.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060420)  // mova { z0.b-z3.b }, za0h.b[x12, 4:7]
    fmov z4.h, #0.0
    fmov z5.h, #0.0
    fmul z24.s, z24.s, z22.s
    fmul z25.s, z25.s, z22.s
    KAI_ASM_INST(0xc0060448)  // mova { z8.b-z11.b }, za0h.b[x12, 8:11]
    KAI_ASM_INST(0xc006047c)  // mova { z28.b-z31.b }, za0h.b[x12, 12:15]
    fmul z26.s, z26.s, z22.s
    fmul z27.s, z27.s, z22.s
    add x2, x2, #0x4
    zip1 z14.h, z12.h, z17.h
    zip2 z15.h, z12.h, z17.h
    fmul z0.s, z0.s, z22.s
    cmp x2, x3, LSL #2
    zip1 z12.h, z13.h, z17.h
    zip2 z13.h, z13.h, z17.h
    fmul z1.s, z1.s, z22.s
    fmul z2.s, z2.s, z22.s
    fmul z3.s, z3.s, z22.s
    fmul z8.s, z8.s, z22.s
    fmul z9.s, z9.s, z22.s
    fcvt z14.s, p0/m, z14.h
    fcvt z15.s, p0/m, z15.h
    fcvt z12.s, p0/m, z12.h
    fcvt z13.s, p0/m, z13.h
    fmul z10.s, z10.s, z22.s
    fmul z11.s, z11.s, z22.s
    fmul z28.s, z28.s, z22.s
    fmul z29.s, z29.s, z22.s
    fmad z14.s, p0/M, z6.s, z24.s
    fmad z15.s, p0/M, z6.s, z25.s
    fmad z12.s, p0/M, z6.s, z26.s
    fmad z13.s, p0/M, z6.s, z27.s
    fmul z30.s, z30.s, z22.s
    fmul z31.s, z31.s, z22.s
    KAI_ASM_INST(0xc120e1ce)  // fcvt z14.h, { z14.s-z15.s }
    KAI_ASM_INST(0xc120e18f)  // fcvt z15.h, { z12.s-z13.s }
    KAI_ASM_INST(0xc175c28e)  // fclamp { z14.h-z15.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020ce)  // st1h { z14.h-z15.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa04020ce)  // ld1h { z14.h-z15.h }, p8/Z, [x6]
    zip1 z18.h, z14.h, z16.h
    zip2 z19.h, z14.h, z16.h
    zip1 z14.h, z15.h, z16.h
    zip2 z15.h, z15.h, z16.h
    fcvt z18.s, p0/m, z18.h
    fcvt z19.s, p0/m, z19.h
    fcvt z14.s, p0/m, z14.h
    fcvt z15.s, p0/m, z15.h
    fmad z18.s, p0/M, z6.s, z0.s
    fmad z19.s, p0/M, z6.s, z1.s
    fmad z14.s, p0/M, z6.s, z2.s
    fmad z15.s, p0/M, z6.s, z3.s
    KAI_ASM_INST(0xc120e250)  // fcvt z16.h, { z18.s-z19.s }
    KAI_ASM_INST(0xc120e1d1)  // fcvt z17.h, { z14.s-z15.s }
    KAI_ASM_INST(0xc175c290)  // fclamp { z16.h-z17.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020d0)  // st1h { z16.h-z17.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa14020c7)  // ld1h { z7.h, z15.h }, p8/Z, [x6]
    zip1 z12.h, z7.h, z4.h
    zip2 z13.h, z7.h, z4.h
    zip1 z14.h, z15.h, z4.h
    zip2 z15.h, z15.h, z4.h
    fcvt z12.s, p0/m, z12.h
    fcvt z13.s, p0/m, z13.h
    fcvt z14.s, p0/m, z14.h
    fcvt z15.s, p0/m, z15.h
    fmad z12.s, p0/M, z6.s, z8.s
    fmad z13.s, p0/M, z6.s, z9.s
    fmad z14.s, p0/M, z6.s, z10.s
    fmad z15.s, p0/M, z6.s, z11.s
    KAI_ASM_INST(0xc120e192)  // fcvt z18.h, { z12.s-z13.s }
    KAI_ASM_INST(0xc120e1d3)  // fcvt z19.h, { z14.s-z15.s }
    KAI_ASM_INST(0xc175c292)  // fclamp { z18.h-z19.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020d2)  // st1h { z18.h-z19.h }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa04020d0)  // ld1h { z16.h-z17.h }, p8/Z, [x6]
    zip1 z14.h, z16.h, z5.h
    zip2 z15.h, z16.h, z5.h
    zip1 z16.h, z17.h, z5.h
    zip2 z17.h, z17.h, z5.h
    fcvt z14.s, p0/m, z14.h
    fcvt z15.s, p0/m, z15.h
    fcvt z16.s, p0/m, z16.h
    fcvt z17.s, p0/m, z17.h
    fmad z14.s, p0/M, z6.s, z28.s
    fmad z15.s, p0/M, z6.s, z29.s
    fmad z16.s, p0/M, z6.s, z30.s
    fmad z17.s, p0/M, z6.s, z31.s
    KAI_ASM_INST(0xc120e1d2)  // fcvt z18.h, { z14.s-z15.s }
    KAI_ASM_INST(0xc120e213)  // fcvt z19.h, { z16.s-z17.s }
    KAI_ASM_INST(0xc175c292)  // fclamp { z18.h-z19.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020d2)  // st1h { z18.h-z19.h }, p8, [x6]
    add x6, x6, x5
    blt label_34
KAI_ASM_LABEL(label_35)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_37
    fmov z7.h, #0.0
    KAI_ASM_INST(0xa04020d2)  // ld1h { z18.h-z19.h }, p8/Z, [x6]
    lsl x12, x2, #0x2
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc006040c)  // mova { z12.b-z15.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060438)  // mova { z24.b-z27.b }, za0h.b[x12, 4:7]
    fmul z12.s, z12.s, z22.s
    fmul z13.s, z13.s, z22.s
    KAI_ASM_INST(0xc0060440)  // mova { z0.b-z3.b }, za0h.b[x12, 8:11]
    fmul z14.s, z14.s, z22.s
    fmul z15.s, z15.s, z22.s
    zip1 z10.h, z18.h, z7.h
    zip2 z11.h, z18.h, z7.h
    fmul z24.s, z24.s, z22.s
    zip1 z16.h, z19.h, z7.h
    zip2 z17.h, z19.h, z7.h
    fmul z0.s, z0.s, z22.s
    fmul z25.s, z25.s, z22.s
    fmul z1.s, z1.s, z22.s
    fmul z26.s, z26.s, z22.s
    fmul z2.s, z2.s, z22.s
    fcvt z10.s, p0/m, z10.h
    fcvt z11.s, p0/m, z11.h
    fcvt z16.s, p0/m, z16.h
    fcvt z17.s, p0/m, z17.h
    fmul z27.s, z27.s, z22.s
    fmul z3.s, z3.s, z22.s
    fmad z10.s, p0/M, z6.s, z12.s
    fmad z11.s, p0/M, z6.s, z13.s
    fmad z16.s, p0/M, z6.s, z14.s
    fmad z17.s, p0/M, z6.s, z15.s
    KAI_ASM_INST(0xc120e156)  // fcvt z22.h, { z10.s-z11.s }
    KAI_ASM_INST(0xc120e217)  // fcvt z23.h, { z16.s-z17.s }
    KAI_ASM_INST(0xc175c296)  // fclamp { z22.h-z23.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020d6)  // st1h { z22.h-z23.h }, p8, [x6]
    add x6, x6, x5
    beq label_37
    fmov z16.h, #0.0
    KAI_ASM_INST(0xa14020c5)  // ld1h { z5.h, z13.h }, p8/Z, [x6]
    subs x1, x1, #0x1
    zip1 z14.h, z5.h, z16.h
    zip2 z15.h, z5.h, z16.h
    zip1 z10.h, z13.h, z16.h
    zip2 z11.h, z13.h, z16.h
    fcvt z14.s, p0/m, z14.h
    fcvt z15.s, p0/m, z15.h
    fcvt z10.s, p0/m, z10.h
    fcvt z11.s, p0/m, z11.h
    fmad z14.s, p0/M, z6.s, z24.s
    fmad z15.s, p0/M, z6.s, z25.s
    fmad z10.s, p0/M, z6.s, z26.s
    fmad z11.s, p0/M, z6.s, z27.s
    KAI_ASM_INST(0xc120e1ce)  // fcvt z14.h, { z14.s-z15.s }
    KAI_ASM_INST(0xc120e14f)  // fcvt z15.h, { z10.s-z11.s }
    KAI_ASM_INST(0xc175c28e)  // fclamp { z14.h-z15.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020ce)  // st1h { z14.h-z15.h }, p8, [x6]
    add x6, x6, x5
    beq label_37
    fmov z16.h, #0.0
    KAI_ASM_INST(0xa04020ca)  // ld1h { z10.h-z11.h }, p8/Z, [x6]
    zip1 z8.h, z10.h, z16.h
    zip2 z9.h, z10.h, z16.h
    zip1 z30.h, z11.h, z16.h
    zip2 z31.h, z11.h, z16.h
    fcvt z8.s, p0/m, z8.h
    fcvt z9.s, p0/m, z9.h
    fcvt z30.s, p0/m, z30.h
    fcvt z31.s, p0/m, z31.h
    fmad z8.s, p0/M, z6.s, z0.s
    fmad z9.s, p0/M, z6.s, z1.s
    fmad z30.s, p0/M, z6.s, z2.s
    fmad z31.s, p0/M, z6.s, z3.s
    KAI_ASM_INST(0xc120e10e)  // fcvt z14.h, { z8.s-z9.s }
    KAI_ASM_INST(0xc120e3cf)  // fcvt z15.h, { z30.s-z31.s }
    KAI_ASM_INST(0xc175c28e)  // fclamp { z14.h-z15.h }, z20.h, z21.h
    KAI_ASM_INST(0xa06020ce)  // st1h { z14.h-z15.h }, p8, [x6]
KAI_ASM_LABEL(label_37)  // Store to output array: Accumulator row 0 Oddments: Skip
KAI_ASM_LABEL(label_39)  // Store to output array: End
    tbz x20, #0, label_41
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_40)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c66c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041c668)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c670)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c660)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840580)  // mova za0h.s[x12], { z12.s-z15.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840501)  // mova za1h.s[x12], { z8.s-z11.s }
    KAI_ASM_INST(0xc0840602)  // mova za2h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xc0840403)  // mova za3h.s[x12], { z0.s-z3.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_40
KAI_ASM_LABEL(label_41)  // End block
    incw x8, ALL, MUL #4
    cmp x8, x11
    blt label_4
    ldr x1, [x0, #0x70]
    incw x14
    mov x17, x16
    cmp x14, x13
    mov x10, x7
    add x16, x17, x1
    blt label_3
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldp d8, d9, [sp, 16]
    ldp d10, d11, [sp, 32]
    ldp d12, d13, [sp, 48]
    ldp d14, d15, [sp, 64]
    ldp x19, x20, [sp], 80
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)

    KAI_ASM_END
