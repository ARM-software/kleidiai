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

    KAI_ASM_CODE(sme2_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)
    stp x19, x20, [sp, -80]!
    stp d8, d9, [sp, 16]
    stp d10, d11, [sp, 32]
    stp d12, d13, [sp, 48]
    stp d14, d15, [sp, 64]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xff800000
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    mov x20, #0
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
    KAI_ASM_INST(0xa040c678)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041c670)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c664)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c668)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840700)  // mova za0h.s[x12], { z24.s-z27.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840601)  // mova za1h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xc0840482)  // mova za2h.s[x12], { z4.s-z7.s }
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
    KAI_ASM_INST(0x25ab6510)  // whilelt pn8.s, x8, x11, VLx4
    tbnz x20, #0, label_5
    ldr x2, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x2, label_6
    add x1, x0, #0x94
    KAI_ASM_INST(0xa008c04c)  // ld1w { z12.s-z15.s }, p8/Z, [x2, x8, LSL #2]
    KAI_ASM_INST(0x8540c024)  // ld1rw { z4.s }, p0/Z, [x1]
    KAI_ASM_INST(0x808c0080)  // fmopa za0.s, p0/M, p0/M, z4.s, z12.s
    KAI_ASM_INST(0x808d0081)  // fmopa za1.s, p0/M, p0/M, z4.s, z13.s
    KAI_ASM_INST(0x808e0082)  // fmopa za2.s, p0/M, p0/M, z4.s, z14.s
    KAI_ASM_INST(0x808f0083)  // fmopa za3.s, p0/M, p0/M, z4.s, z15.s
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
    KAI_ASM_INST(0xa040a4f4)  // ld1h { z20.h-z23.h }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa040a538)  // ld1h { z24.h-z27.h }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa041a524)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a53c)  // ld1h { z28.h-z31.h }, pn9.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a52c)  // ld1h { z12.h-z15.h }, pn9.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x81980280)  // bfmopa za0.s, p0/M, p0/M, z20.h, z24.h
    subs x2, x2, #0x1
    KAI_ASM_INST(0x81990281)  // bfmopa za1.s, p0/M, p0/M, z20.h, z25.h
    KAI_ASM_INST(0x819a0282)  // bfmopa za2.s, p0/M, p0/M, z20.h, z26.h
    KAI_ASM_INST(0x819b0283)  // bfmopa za3.s, p0/M, p0/M, z20.h, z27.h
    KAI_ASM_INST(0xa040a538)  // ld1h { z24.h-z27.h }, pn9.b/Z, [x9]
    KAI_ASM_INST(0x818402a0)  // bfmopa za0.s, p0/M, p0/M, z21.h, z4.h
    KAI_ASM_INST(0x818502a1)  // bfmopa za1.s, p0/M, p0/M, z21.h, z5.h
    KAI_ASM_INST(0x818602a2)  // bfmopa za2.s, p0/M, p0/M, z21.h, z6.h
    KAI_ASM_INST(0x818702a3)  // bfmopa za3.s, p0/M, p0/M, z21.h, z7.h
    KAI_ASM_INST(0xa041a524)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0x819c02c0)  // bfmopa za0.s, p0/M, p0/M, z22.h, z28.h
    KAI_ASM_INST(0x819d02c1)  // bfmopa za1.s, p0/M, p0/M, z22.h, z29.h
    KAI_ASM_INST(0x819e02c2)  // bfmopa za2.s, p0/M, p0/M, z22.h, z30.h
    KAI_ASM_INST(0x819f02c3)  // bfmopa za3.s, p0/M, p0/M, z22.h, z31.h
    KAI_ASM_INST(0xa042a53c)  // ld1h { z28.h-z31.h }, pn9.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0x818c02e0)  // bfmopa za0.s, p0/M, p0/M, z23.h, z12.h
    KAI_ASM_INST(0x818d02e1)  // bfmopa za1.s, p0/M, p0/M, z23.h, z13.h
    KAI_ASM_INST(0x818e02e2)  // bfmopa za2.s, p0/M, p0/M, z23.h, z14.h
    KAI_ASM_INST(0x818f02e3)  // bfmopa za3.s, p0/M, p0/M, z23.h, z15.h
    KAI_ASM_INST(0xa040a4f4)  // ld1h { z20.h-z23.h }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa043a52c)  // ld1h { z12.h-z15.h }, pn9.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x81980280)  // bfmopa za0.s, p0/M, p0/M, z20.h, z24.h
    KAI_ASM_INST(0x81990281)  // bfmopa za1.s, p0/M, p0/M, z20.h, z25.h
    KAI_ASM_INST(0x819a0282)  // bfmopa za2.s, p0/M, p0/M, z20.h, z26.h
    KAI_ASM_INST(0x819b0283)  // bfmopa za3.s, p0/M, p0/M, z20.h, z27.h
    KAI_ASM_INST(0x818402a0)  // bfmopa za0.s, p0/M, p0/M, z21.h, z4.h
    KAI_ASM_INST(0x818502a1)  // bfmopa za1.s, p0/M, p0/M, z21.h, z5.h
    KAI_ASM_INST(0x818602a2)  // bfmopa za2.s, p0/M, p0/M, z21.h, z6.h
    KAI_ASM_INST(0x818702a3)  // bfmopa za3.s, p0/M, p0/M, z21.h, z7.h
    KAI_ASM_INST(0x819c02c0)  // bfmopa za0.s, p0/M, p0/M, z22.h, z28.h
    KAI_ASM_INST(0x819d02c1)  // bfmopa za1.s, p0/M, p0/M, z22.h, z29.h
    KAI_ASM_INST(0x819e02c2)  // bfmopa za2.s, p0/M, p0/M, z22.h, z30.h
    KAI_ASM_INST(0x819f02c3)  // bfmopa za3.s, p0/M, p0/M, z22.h, z31.h
    KAI_ASM_INST(0x818c02e0)  // bfmopa za0.s, p0/M, p0/M, z23.h, z12.h
    KAI_ASM_INST(0x818d02e1)  // bfmopa za1.s, p0/M, p0/M, z23.h, z13.h
    KAI_ASM_INST(0x818e02e2)  // bfmopa za2.s, p0/M, p0/M, z23.h, z14.h
    KAI_ASM_INST(0x818f02e3)  // bfmopa za3.s, p0/M, p0/M, z23.h, z15.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1h { z0.h }, p0/Z, [x7]
    subs x1, x1, #0x1
    addvl x7, x7, #1
    KAI_ASM_INST(0xa040a524)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x9]
    addvl x9, x9, #4
    KAI_ASM_INST(0x81840000)  // bfmopa za0.s, p0/M, p0/M, z0.h, z4.h
    KAI_ASM_INST(0x81850001)  // bfmopa za1.s, p0/M, p0/M, z0.h, z5.h
    KAI_ASM_INST(0x81860002)  // bfmopa za2.s, p0/M, p0/M, z0.h, z6.h
    KAI_ASM_INST(0x81870003)  // bfmopa za3.s, p0/M, p0/M, z0.h, z7.h
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x20, #1, label_15
    tbz x20, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c67c)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xc086040c)  // mova { z12.s-z15.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c674)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860460)  // mova { z0.s-z3.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c670)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c678)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840780)  // mova za0h.s[x12], { z28.s-z31.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840681)  // mova za1h.s[x12], { z20.s-z23.s }
    KAI_ASM_INST(0xa060c62c)  // st1w { z12.s-z15.s }, pn9.b, [x17]
    KAI_ASM_INST(0xc0840602)  // mova za2h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xa061c624)  // st1w { z4.s-z7.s }, pn9.b, [x17, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840703)  // mova za3h.s[x12], { z24.s-z27.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c628)  // st1w { z8.s-z11.s }, pn9.b, [x17, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c620)  // st1w { z0.s-z3.s }, pn9.b, [x17, #0xc, MUL VL]
    addvl x17, x17, #16
    blt label_12
    b label_41
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860428)  // mova { z8.s-z11.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860470)  // mova { z16.s-z19.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c624)  // st1w { z4.s-z7.s }, pn9.b, [x17]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c628)  // st1w { z8.s-z11.s }, pn9.b, [x17, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c62c)  // st1w { z12.s-z15.s }, pn9.b, [x17, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c630)  // st1w { z16.s-z19.s }, pn9.b, [x17, #0xc, MUL VL]
    addvl x17, x17, #16
    blt label_14
    b label_41
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x6, [x0, #0x50]
    sub x4, x13, x14
    ldr x5, [x0, #0x58]
    add x6, x6, x8, LSL #2  // C += n
    madd x6, x14, x5, x6  // C += m * ldc
    tbnz x20, #2, label_21
    cntw x1
    mov x12, #0
    cmp x4, x1
    csel x1, x4, x1, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xa160c0c0)  // st1w { z0.s, z4.s, z8.s, z12.s }, p8, [x6]
    add x6, x6, x5
    add x12, x12, #0x4
    KAI_ASM_INST(0xa160c0c1)  // st1w { z1.s, z5.s, z9.s, z13.s }, p8, [x6]
    add x6, x6, x5
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa160c0c2)  // st1w { z2.s, z6.s, z10.s, z14.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c3)  // st1w { z3.s, z7.s, z11.s, z15.s }, p8, [x6]
    add x6, x6, x5
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860410)  // mova { z16.s-z19.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860434)  // mova { z20.s-z23.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860458)  // mova { z24.s-z27.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    KAI_ASM_INST(0xa160c0d0)  // st1w { z16.s, z20.s, z24.s, z28.s }, p8, [x6]
    add x6, x6, x5
    beq label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa160c0d1)  // st1w { z17.s, z21.s, z25.s, z29.s }, p8, [x6]
    add x6, x6, x5
    beq label_19
    KAI_ASM_INST(0xa160c0d2)  // st1w { z18.s, z22.s, z26.s, z30.s }, p8, [x6]
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Skip
    tbnz x20, #3, label_27
    cntw x3
    add x1, x0, #0xa8
    cmp x4, x3
    add x2, x0, #0xac
    KAI_ASM_INST(0x8540c035)  // ld1rw { z21.s }, p0/Z, [x1]
    csel x1, x4, x3, LT
    KAI_ASM_INST(0x8540c057)  // ld1rw { z23.s }, p0/Z, [x2]
    mov x12, #0
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_23
KAI_ASM_LABEL(label_22)  // Store to output array: Activation only: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xc1b7caa0)  // fclamp { z0.s-z3.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caa4)  // fclamp { z4.s-z7.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caa8)  // fclamp { z8.s-z11.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caac)  // fclamp { z12.s-z15.s }, z21.s, z23.s
    add x12, x12, #0x4
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa160c0c0)  // st1w { z0.s, z4.s, z8.s, z12.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c1)  // st1w { z1.s, z5.s, z9.s, z13.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c2)  // st1w { z2.s, z6.s, z10.s, z14.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c3)  // st1w { z3.s, z7.s, z11.s, z15.s }, p8, [x6]
    add x6, x6, x5
    blt label_22
KAI_ASM_LABEL(label_23)  // Store to output array: Activation only: Accumulator row 0 Loop: Skip
    cbz x1, label_25
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xc1b7caa0)  // fclamp { z0.s-z3.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caa4)  // fclamp { z4.s-z7.s }, z21.s, z23.s
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc1b7caa8)  // fclamp { z8.s-z11.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caac)  // fclamp { z12.s-z15.s }, z21.s, z23.s
    KAI_ASM_INST(0xa160c0c0)  // st1w { z0.s, z4.s, z8.s, z12.s }, p8, [x6]
    add x6, x6, x5
    beq label_25
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa160c0c1)  // st1w { z1.s, z5.s, z9.s, z13.s }, p8, [x6]
    add x6, x6, x5
    beq label_25
    KAI_ASM_INST(0xa160c0c2)  // st1w { z2.s, z6.s, z10.s, z14.s }, p8, [x6]
KAI_ASM_LABEL(label_25)  // Store to output array: Activation only: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_27)  // Store to output array: Activation only: Skip
    tbnz x20, #4, label_33
    cntw x3
    add x1, x0, #0x90
    cmp x4, x3
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c036)  // ld1rw { z22.s }, p0/Z, [x1]
    csel x3, x4, x3, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c055)  // ld1rw { z21.s }, p0/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540c037)  // ld1rw { z23.s }, p0/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    fmul z0.s, z0.s, z22.s
    fmul z1.s, z1.s, z22.s
    fmul z2.s, z2.s, z22.s
    fmul z3.s, z3.s, z22.s
    add x12, x12, #0x4
    fmul z4.s, z4.s, z22.s
    fmul z5.s, z5.s, z22.s
    cmp x12, x2, LSL #2
    fmul z6.s, z6.s, z22.s
    fmul z7.s, z7.s, z22.s
    fmul z8.s, z8.s, z22.s
    fmul z9.s, z9.s, z22.s
    fmul z10.s, z10.s, z22.s
    fmul z11.s, z11.s, z22.s
    fmul z12.s, z12.s, z22.s
    fmul z13.s, z13.s, z22.s
    fmul z14.s, z14.s, z22.s
    fmul z15.s, z15.s, z22.s
    KAI_ASM_INST(0xc1b7caa0)  // fclamp { z0.s-z3.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caa4)  // fclamp { z4.s-z7.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caa8)  // fclamp { z8.s-z11.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caac)  // fclamp { z12.s-z15.s }, z21.s, z23.s
    KAI_ASM_INST(0xa160c0c0)  // st1w { z0.s, z4.s, z8.s, z12.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c1)  // st1w { z1.s, z5.s, z9.s, z13.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c2)  // st1w { z2.s, z6.s, z10.s, z14.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c3)  // st1w { z3.s, z7.s, z11.s, z15.s }, p8, [x6]
    add x6, x6, x5
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_31
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    fmul z0.s, z0.s, z22.s
    fmul z1.s, z1.s, z22.s
    fmul z2.s, z2.s, z22.s
    fmul z3.s, z3.s, z22.s
    subs x1, x1, #0x1
    fmul z4.s, z4.s, z22.s
    fmul z5.s, z5.s, z22.s
    fmul z6.s, z6.s, z22.s
    fmul z7.s, z7.s, z22.s
    fmul z8.s, z8.s, z22.s
    fmul z9.s, z9.s, z22.s
    fmul z10.s, z10.s, z22.s
    fmul z11.s, z11.s, z22.s
    fmul z12.s, z12.s, z22.s
    fmul z13.s, z13.s, z22.s
    fmul z14.s, z14.s, z22.s
    fmul z15.s, z15.s, z22.s
    KAI_ASM_INST(0xc1b7caa0)  // fclamp { z0.s-z3.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caa4)  // fclamp { z4.s-z7.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caa8)  // fclamp { z8.s-z11.s }, z21.s, z23.s
    KAI_ASM_INST(0xc1b7caac)  // fclamp { z12.s-z15.s }, z21.s, z23.s
    KAI_ASM_INST(0xa160c0c0)  // st1w { z0.s, z4.s, z8.s, z12.s }, p8, [x6]
    add x6, x6, x5
    beq label_31
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa160c0c1)  // st1w { z1.s, z5.s, z9.s, z13.s }, p8, [x6]
    add x6, x6, x5
    beq label_31
    KAI_ASM_INST(0xa160c0c2)  // st1w { z2.s, z6.s, z10.s, z14.s }, p8, [x6]
KAI_ASM_LABEL(label_31)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_33)  // Store to output array: No beta: Skip
    cntw x3
    add x2, x0, #0x90
    cmp x4, x3
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c056)  // ld1rw { z22.s }, p0/Z, [x2]
    csel x4, x4, x3, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c034)  // ld1rw { z20.s }, p0/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c075)  // ld1rw { z21.s }, p0/Z, [x3]
    KAI_ASM_INST(0x8540c037)  // ld1rw { z23.s }, p0/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_35
KAI_ASM_LABEL(label_34)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860420)  // mova { z0.s-z3.s }, za1h.s[x12]
    KAI_ASM_INST(0xa040c0c8)  // ld1w { z8.s-z11.s }, p8/Z, [x6]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    fmul z28.s, z28.s, z22.s
    fmul z0.s, z0.s, z22.s
    fmul z12.s, z12.s, z22.s
    fmul z4.s, z4.s, z22.s
    add x12, x12, #0x4
    fmul z29.s, z29.s, z22.s
    fmul z1.s, z1.s, z22.s
    cmp x12, x2, LSL #2
    fmul z13.s, z13.s, z22.s
    fmul z5.s, z5.s, z22.s
    fmad z8.s, p0/M, z20.s, z28.s
    fmad z9.s, p0/M, z20.s, z0.s
    fmad z10.s, p0/M, z20.s, z12.s
    fmad z11.s, p0/M, z20.s, z4.s
    fmul z30.s, z30.s, z22.s
    fmul z2.s, z2.s, z22.s
    fmul z14.s, z14.s, z22.s
    fmul z6.s, z6.s, z22.s
    fmul z31.s, z31.s, z22.s
    fmul z3.s, z3.s, z22.s
    KAI_ASM_INST(0xc1b7caa8)  // fclamp { z8.s-z11.s }, z21.s, z23.s
    fmul z15.s, z15.s, z22.s
    fmul z7.s, z7.s, z22.s
    KAI_ASM_INST(0xa060c0c8)  // st1w { z8.s-z11.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa040c0d0)  // ld1w { z16.s-z19.s }, p8/Z, [x6]
    fmad z16.s, p0/M, z20.s, z29.s
    fmad z17.s, p0/M, z20.s, z1.s
    fmad z18.s, p0/M, z20.s, z13.s
    fmad z19.s, p0/M, z20.s, z5.s
    KAI_ASM_INST(0xc1b7cab0)  // fclamp { z16.s-z19.s }, z21.s, z23.s
    KAI_ASM_INST(0xa060c0d0)  // st1w { z16.s-z19.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa040c0d8)  // ld1w { z24.s-z27.s }, p8/Z, [x6]
    fmad z24.s, p0/M, z20.s, z30.s
    fmad z25.s, p0/M, z20.s, z2.s
    fmad z26.s, p0/M, z20.s, z14.s
    fmad z27.s, p0/M, z20.s, z6.s
    KAI_ASM_INST(0xc1b7cab8)  // fclamp { z24.s-z27.s }, z21.s, z23.s
    KAI_ASM_INST(0xa060c0d8)  // st1w { z24.s-z27.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa040c0c8)  // ld1w { z8.s-z11.s }, p8/Z, [x6]
    fmad z8.s, p0/M, z20.s, z31.s
    fmad z9.s, p0/M, z20.s, z3.s
    fmad z10.s, p0/M, z20.s, z15.s
    fmad z11.s, p0/M, z20.s, z7.s
    KAI_ASM_INST(0xc1b7caa8)  // fclamp { z8.s-z11.s }, z21.s, z23.s
    KAI_ASM_INST(0xa060c0c8)  // st1w { z8.s-z11.s }, p8, [x6]
    add x6, x6, x5
    blt label_34
KAI_ASM_LABEL(label_35)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_37
    KAI_ASM_INST(0xc0860408)  // mova { z8.s-z11.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860420)  // mova { z0.s-z3.s }, za1h.s[x12]
    KAI_ASM_INST(0xa040c0c4)  // ld1w { z4.s-z7.s }, p8/Z, [x6]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860478)  // mova { z24.s-z27.s }, za3h.s[x12]
    fmul z8.s, z8.s, z22.s
    fmul z0.s, z0.s, z22.s
    fmul z12.s, z12.s, z22.s
    fmul z24.s, z24.s, z22.s
    subs x1, x1, #0x1
    fmul z9.s, z9.s, z22.s
    fmul z10.s, z10.s, z22.s
    fmul z1.s, z1.s, z22.s
    fmul z2.s, z2.s, z22.s
    fmad z4.s, p0/M, z20.s, z8.s
    fmad z5.s, p0/M, z20.s, z0.s
    fmad z6.s, p0/M, z20.s, z12.s
    fmad z7.s, p0/M, z20.s, z24.s
    fmul z13.s, z13.s, z22.s
    fmul z14.s, z14.s, z22.s
    fmul z25.s, z25.s, z22.s
    fmul z26.s, z26.s, z22.s
    KAI_ASM_INST(0xc1b7caa4)  // fclamp { z4.s-z7.s }, z21.s, z23.s
    KAI_ASM_INST(0xa060c0c4)  // st1w { z4.s-z7.s }, p8, [x6]
    add x6, x6, x5
    beq label_37
    KAI_ASM_INST(0xa040c0d0)  // ld1w { z16.s-z19.s }, p8/Z, [x6]
    subs x1, x1, #0x1
    fmad z16.s, p0/M, z20.s, z9.s
    fmad z17.s, p0/M, z20.s, z1.s
    fmad z18.s, p0/M, z20.s, z13.s
    fmad z19.s, p0/M, z20.s, z25.s
    KAI_ASM_INST(0xc1b7cab0)  // fclamp { z16.s-z19.s }, z21.s, z23.s
    KAI_ASM_INST(0xa060c0d0)  // st1w { z16.s-z19.s }, p8, [x6]
    add x6, x6, x5
    beq label_37
    KAI_ASM_INST(0xa040c0c4)  // ld1w { z4.s-z7.s }, p8/Z, [x6]
    fmad z4.s, p0/M, z20.s, z10.s
    fmad z5.s, p0/M, z20.s, z2.s
    fmad z6.s, p0/M, z20.s, z14.s
    fmad z7.s, p0/M, z20.s, z26.s
    KAI_ASM_INST(0xc1b7caa4)  // fclamp { z4.s-z7.s }, z21.s, z23.s
    KAI_ASM_INST(0xa060c0c4)  // st1w { z4.s-z7.s }, p8, [x6]
KAI_ASM_LABEL(label_37)  // Store to output array: Accumulator row 0 Oddments: Skip
KAI_ASM_LABEL(label_39)  // Store to output array: End
    tbz x20, #0, label_41
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_40)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c664)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041c668)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c66c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c660)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840480)  // mova za0h.s[x12], { z4.s-z7.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840501)  // mova za1h.s[x12], { z8.s-z11.s }
    KAI_ASM_INST(0xc0840582)  // mova za2h.s[x12], { z12.s-z15.s }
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_bf16fp32_mopa_1VLx4VL)

    KAI_ASM_END
