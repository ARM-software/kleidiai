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

    KAI_ASM_CODE(sme2_interleaved_nomerge_bf16_mopa_1VLx2VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_bf16_mopa_1VLx2VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_bf16_mopa_1VLx2VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_bf16_mopa_1VLx2VL)
    stp x19, x20, [sp, -96]!
    str x21, [sp, 16]
    stp d8, d9, [sp, 24]
    stp d10, d11, [sp, 40]
    stp d12, d13, [sp, 56]
    stp d14, d15, [sp, 72]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xff80
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    mov x21, #0
    ldr x2, [x0, #0x50]
    mov x8, #0x7f80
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
    KAI_ASM_INST(0xa040a698)  // ld1h { z24.h-z27.h }, pn9.b/Z, [x20]
    KAI_ASM_INST(0xa041a690)  // ld1h { z16.h-z19.h }, pn9.b/Z, [x20, #0x4, MUL VL]
    addvl x20, x20, #8
    KAI_ASM_INST(0xc0440700)  // mova za0h.h[x12, 0:3], { z24.h-z27.h }
    KAI_ASM_INST(0xc0440602)  // mova za1h.h[x12, 0:3], { z16.h-z19.h }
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
    KAI_ASM_INST(0x256d4530)  // whilelt pn8.h, x9, x13, VLx2
    tbnz x21, #0, label_5
    ldr x2, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x2, label_6
    add x1, x0, #0x94
    KAI_ASM_INST(0xa0092054)  // ld1h { z20.h-z21.h }, p8/Z, [x2, x9, LSL #1]
    KAI_ASM_INST(0x8540c037)  // ld1rw { z23.s }, p0/Z, [x1]
    KAI_ASM_INST(0x658aa2f7)  // bfcvt z23.h, p0/M, z23.s
    mov z23.h, z23.h[0]
    KAI_ASM_INST(0x81b402e8)  // bfmopa za0.h, p0/M, p0/M, z23.h, z20.h
    KAI_ASM_INST(0x81b502e9)  // bfmopa za1.h, p0/M, p0/M, z23.h, z21.h
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x9
    mov x2, x15
    inch x1, ALL, MUL #2
    inch x2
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
    KAI_ASM_INST(0xa040a504)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x8]
    addvl x8, x8, #4
    KAI_ASM_INST(0xa140a553)  // ld1h { z19.h, z23.h, z27.h, z31.h }, pn9.b/Z, [x10]
    KAI_ASM_INST(0xa041a54c)  // ld1h { z12.h-z15.h }, pn9.b/Z, [x10, #0x4, MUL VL]
    addvl x10, x10, #8
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x81b30088)  // bfmopa za0.h, p0/M, p0/M, z4.h, z19.h
    subs x2, x2, #0x1
    KAI_ASM_INST(0x81b70089)  // bfmopa za1.h, p0/M, p0/M, z4.h, z23.h
    KAI_ASM_INST(0x81bb00a8)  // bfmopa za0.h, p0/M, p0/M, z5.h, z27.h
    KAI_ASM_INST(0x81bf00a9)  // bfmopa za1.h, p0/M, p0/M, z5.h, z31.h
    KAI_ASM_INST(0xa140a553)  // ld1h { z19.h, z23.h, z27.h, z31.h }, pn9.b/Z, [x10]
    KAI_ASM_INST(0x81ac00c8)  // bfmopa za0.h, p0/M, p0/M, z6.h, z12.h
    KAI_ASM_INST(0x81ad00c9)  // bfmopa za1.h, p0/M, p0/M, z6.h, z13.h
    KAI_ASM_INST(0x81ae00e8)  // bfmopa za0.h, p0/M, p0/M, z7.h, z14.h
    KAI_ASM_INST(0x81af00e9)  // bfmopa za1.h, p0/M, p0/M, z7.h, z15.h
    KAI_ASM_INST(0xa040a504)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x8]
    addvl x8, x8, #4
    KAI_ASM_INST(0xa041a54c)  // ld1h { z12.h-z15.h }, pn9.b/Z, [x10, #0x4, MUL VL]
    addvl x10, x10, #8
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x81b30088)  // bfmopa za0.h, p0/M, p0/M, z4.h, z19.h
    KAI_ASM_INST(0x81b70089)  // bfmopa za1.h, p0/M, p0/M, z4.h, z23.h
    KAI_ASM_INST(0x81bb00a8)  // bfmopa za0.h, p0/M, p0/M, z5.h, z27.h
    KAI_ASM_INST(0x81bf00a9)  // bfmopa za1.h, p0/M, p0/M, z5.h, z31.h
    KAI_ASM_INST(0x81ac00c8)  // bfmopa za0.h, p0/M, p0/M, z6.h, z12.h
    KAI_ASM_INST(0x81ad00c9)  // bfmopa za1.h, p0/M, p0/M, z6.h, z13.h
    KAI_ASM_INST(0x81ae00e8)  // bfmopa za0.h, p0/M, p0/M, z7.h, z14.h
    KAI_ASM_INST(0x81af00e9)  // bfmopa za1.h, p0/M, p0/M, z7.h, z15.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1h { z5.h }, p0/Z, [x8]
    subs x1, x1, #0x1
    addvl x8, x8, #1
    KAI_ASM_INST(0xa040254c)  // ld1h { z12.h-z13.h }, pn9.b/Z, [x10]
    addvl x10, x10, #2
    KAI_ASM_INST(0x81ac00a8)  // bfmopa za0.h, p0/M, p0/M, z5.h, z12.h
    KAI_ASM_INST(0x81ad00a9)  // bfmopa za1.h, p0/M, p0/M, z5.h, z13.h
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x21, #1, label_15
    tbz x21, #0, label_13
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040a68c)  // ld1h { z12.h-z15.h }, pn9.b/Z, [x20]
    KAI_ASM_INST(0xc0460404)  // mova { z4.h-z7.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460440)  // mova { z0.h-z3.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xa041a698)  // ld1h { z24.h-z27.h }, pn9.b/Z, [x20, #0x4, MUL VL]
    addvl x20, x20, #8
    KAI_ASM_INST(0xa060a664)  // st1h { z4.h-z7.h }, pn9.b, [x19]
    KAI_ASM_INST(0xc0440580)  // mova za0h.h[x12, 0:3], { z12.h-z15.h }
    KAI_ASM_INST(0xa061a660)  // st1h { z0.h-z3.h }, pn9.b, [x19, #0x4, MUL VL]
    addvl x19, x19, #8
    KAI_ASM_INST(0xc0440702)  // mova za1h.h[x12, 0:3], { z24.h-z27.h }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_12
    b label_41
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0460400)  // mova { z0.h-z3.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046045c)  // mova { z28.h-z31.h }, za1h.h[x12, 0:3]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa060a660)  // st1h { z0.h-z3.h }, pn9.b, [x19]
    cmp x12, x1
    KAI_ASM_INST(0xa061a67c)  // st1h { z28.h-z31.h }, pn9.b, [x19, #0x4, MUL VL]
    addvl x19, x19, #8
    blt label_14
    b label_41
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x7, [x0, #0x50]
    sub x6, x14, x15
    ldr x5, [x0, #0x58]
    add x7, x7, x9, LSL #1  // C += n
    madd x7, x15, x5, x7  // C += m * ldc
    tbnz x21, #2, label_21
    cnth x1
    mov x3, #0
    cmp x6, x1
    csel x1, x6, x1, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    lsl x12, x3, #0x1
    add x3, x3, #0x4
    KAI_ASM_INST(0xc0060414)  // mova { z20.b-z23.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060430)  // mova { z16.b-z19.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0xa06020f4)  // st1h { z20.h-z21.h }, p8, [x7]
    add x7, x7, x5
    cmp x3, x2, LSL #2
    KAI_ASM_INST(0xa06020f6)  // st1h { z22.h-z23.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa06020f0)  // st1h { z16.h-z17.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa06020f2)  // st1h { z18.h-z19.h }, p8, [x7]
    add x7, x7, x5
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    lsl x12, x3, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0060410)  // mova { z16.b-z19.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc006042c)  // mova { z12.b-z15.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0xa06020f0)  // st1h { z16.h-z17.h }, p8, [x7]
    add x7, x7, x5
    beq label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa06020f2)  // st1h { z18.h-z19.h }, p8, [x7]
    add x7, x7, x5
    beq label_19
    KAI_ASM_INST(0xa06020ec)  // st1h { z12.h-z13.h }, p8, [x7]
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Skip
    tbnz x21, #3, label_27
    cnth x3
    add x1, x0, #0xa8
    cmp x6, x3
    add x2, x0, #0xac
    KAI_ASM_INST(0x84c0a036)  // ld1rh { z22.h }, p0/Z, [x1]
    csel x1, x6, x3, LT
    KAI_ASM_INST(0x84c0a055)  // ld1rh { z21.h }, p0/Z, [x2]
    mov x3, #0
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_23
KAI_ASM_LABEL(label_22)  // Store to output array: Activation only: Accumulator row 0 Loop: Repeat
    lsl x12, x3, #0x1
    add x3, x3, #0x4
    KAI_ASM_INST(0xc0060408)  // mova { z8.b-z11.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060438)  // mova { z24.b-z27.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0xc135cac8)  // bfclamp { z8.h-z11.h }, z22.h, z21.h
    KAI_ASM_INST(0xc135cad8)  // bfclamp { z24.h-z27.h }, z22.h, z21.h
    cmp x3, x2, LSL #2
    KAI_ASM_INST(0xa06020e8)  // st1h { z8.h-z9.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa06020ea)  // st1h { z10.h-z11.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa06020f8)  // st1h { z24.h-z25.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa06020fa)  // st1h { z26.h-z27.h }, p8, [x7]
    add x7, x7, x5
    blt label_22
KAI_ASM_LABEL(label_23)  // Store to output array: Activation only: Accumulator row 0 Loop: Skip
    cbz x1, label_25
    lsl x12, x3, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc006040c)  // mova { z12.b-z15.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060430)  // mova { z16.b-z19.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0xc135cacc)  // bfclamp { z12.h-z15.h }, z22.h, z21.h
    KAI_ASM_INST(0xc135cad0)  // bfclamp { z16.h-z19.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020ec)  // st1h { z12.h-z13.h }, p8, [x7]
    add x7, x7, x5
    beq label_25
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa06020ee)  // st1h { z14.h-z15.h }, p8, [x7]
    add x7, x7, x5
    beq label_25
    KAI_ASM_INST(0xa06020f0)  // st1h { z16.h-z17.h }, p8, [x7]
KAI_ASM_LABEL(label_25)  // Store to output array: Activation only: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_27)  // Store to output array: Activation only: Skip
    tbnz x21, #4, label_33
    add x2, x0, #0x90
    cnth x1
    KAI_ASM_INST(0x8540c054)  // ld1rw { z20.s }, p0/Z, [x2]
    cmp x6, x1
    add x2, x0, #0xa8
    csel x4, x6, x1, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x84c0a056)  // ld1rh { z22.h }, p0/Z, [x2]
    lsr x3, x4, #0x2
    KAI_ASM_INST(0x84c0a035)  // ld1rh { z21.h }, p0/Z, [x1]
    mov x2, #0
    KAI_ASM_INST(0x658aa294)  // bfcvt z20.h, p0/M, z20.s
    and x1, x4, #0x3
    mov z20.h, z20.h[0]
    cbz x3, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    lsl x12, x2, #0x1
    add x2, x2, #0x4
    KAI_ASM_INST(0xc006040c)  // mova { z12.b-z15.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060430)  // mova { z16.b-z19.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0x6514098c)  // bfmul z12.h, z12.h, z20.h
    KAI_ASM_INST(0x651409ce)  // bfmul z14.h, z14.h, z20.h
    cmp x2, x3, LSL #2
    KAI_ASM_INST(0x651409ad)  // bfmul z13.h, z13.h, z20.h
    KAI_ASM_INST(0x651409ef)  // bfmul z15.h, z15.h, z20.h
    KAI_ASM_INST(0x65140a10)  // bfmul z16.h, z16.h, z20.h
    KAI_ASM_INST(0x65140a52)  // bfmul z18.h, z18.h, z20.h
    KAI_ASM_INST(0x65140a31)  // bfmul z17.h, z17.h, z20.h
    KAI_ASM_INST(0x65140a73)  // bfmul z19.h, z19.h, z20.h
    KAI_ASM_INST(0xc135cacc)  // bfclamp { z12.h-z15.h }, z22.h, z21.h
    KAI_ASM_INST(0xc135cad0)  // bfclamp { z16.h-z19.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020ec)  // st1h { z12.h-z13.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa06020ee)  // st1h { z14.h-z15.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa06020f0)  // st1h { z16.h-z17.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa06020f2)  // st1h { z18.h-z19.h }, p8, [x7]
    add x7, x7, x5
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_31
    lsl x12, x2, #0x1
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0060400)  // mova { z0.b-z3.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc006043c)  // mova { z28.b-z31.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0x65140800)  // bfmul z0.h, z0.h, z20.h
    KAI_ASM_INST(0x65140842)  // bfmul z2.h, z2.h, z20.h
    KAI_ASM_INST(0x65140b9c)  // bfmul z28.h, z28.h, z20.h
    KAI_ASM_INST(0x65140bde)  // bfmul z30.h, z30.h, z20.h
    KAI_ASM_INST(0x65140821)  // bfmul z1.h, z1.h, z20.h
    KAI_ASM_INST(0x65140863)  // bfmul z3.h, z3.h, z20.h
    KAI_ASM_INST(0x65140bbd)  // bfmul z29.h, z29.h, z20.h
    KAI_ASM_INST(0x65140bff)  // bfmul z31.h, z31.h, z20.h
    KAI_ASM_INST(0xc135cac0)  // bfclamp { z0.h-z3.h }, z22.h, z21.h
    KAI_ASM_INST(0xc135cadc)  // bfclamp { z28.h-z31.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020e0)  // st1h { z0.h-z1.h }, p8, [x7]
    add x7, x7, x5
    beq label_31
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa06020e2)  // st1h { z2.h-z3.h }, p8, [x7]
    add x7, x7, x5
    beq label_31
    KAI_ASM_INST(0xa06020fc)  // st1h { z28.h-z29.h }, p8, [x7]
KAI_ASM_LABEL(label_31)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_33)  // Store to output array: No beta: Skip
    add x1, x0, #0x90
    add x3, x0, #0x94
    KAI_ASM_INST(0x8540c034)  // ld1rw { z20.s }, p0/Z, [x1]
    cnth x1
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c070)  // ld1rw { z16.s }, p0/Z, [x3]
    cmp x6, x1
    add x4, x0, #0xac
    csel x1, x6, x1, LT
    KAI_ASM_INST(0x84c0a056)  // ld1rh { z22.h }, p0/Z, [x2]
    mov x3, #0
    KAI_ASM_INST(0x658aa294)  // bfcvt z20.h, p0/M, z20.s
    lsr x2, x1, #0x2
    KAI_ASM_INST(0x84c0a095)  // ld1rh { z21.h }, p0/Z, [x4]
    and x1, x1, #0x3
    KAI_ASM_INST(0x658aa210)  // bfcvt z16.h, p0/M, z16.s
    mov z20.h, z20.h[0]
    mov z16.h, z16.h[0]
    cbz x2, label_35
KAI_ASM_LABEL(label_34)  // Store to output array: Accumulator row 0 Loop: Repeat
    lsl x12, x3, #0x1
    KAI_ASM_INST(0xa04020ee)  // ld1h { z14.h-z15.h }, p8/Z, [x7]
    add x3, x3, #0x4
    KAI_ASM_INST(0xc0060408)  // mova { z8.b-z11.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc0060424)  // mova { z4.b-z7.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0x65140908)  // bfmul z8.h, z8.h, z20.h
    KAI_ASM_INST(0x65140929)  // bfmul z9.h, z9.h, z20.h
    cmp x3, x2, LSL #2
    KAI_ASM_INST(0x6514094a)  // bfmul z10.h, z10.h, z20.h
    KAI_ASM_INST(0x6514096b)  // bfmul z11.h, z11.h, z20.h
    KAI_ASM_INST(0x65140884)  // bfmul z4.h, z4.h, z20.h
    KAI_ASM_INST(0x651408a5)  // bfmul z5.h, z5.h, z20.h
    KAI_ASM_INST(0x651408c6)  // bfmul z6.h, z6.h, z20.h
    KAI_ASM_INST(0x651408e7)  // bfmul z7.h, z7.h, z20.h
    KAI_ASM_INST(0x653001c8)  // bfmla z8.h, p0/M, z14.h, z16.h
    KAI_ASM_INST(0x653001e9)  // bfmla z9.h, p0/M, z15.h, z16.h
    KAI_ASM_INST(0xc135c2c8)  // bfclamp { z8.h-z9.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020e8)  // st1h { z8.h-z9.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa04020ee)  // ld1h { z14.h-z15.h }, p8/Z, [x7]
    KAI_ASM_INST(0x653001ca)  // bfmla z10.h, p0/M, z14.h, z16.h
    KAI_ASM_INST(0x653001eb)  // bfmla z11.h, p0/M, z15.h, z16.h
    KAI_ASM_INST(0xc135c2ca)  // bfclamp { z10.h-z11.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020ea)  // st1h { z10.h-z11.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa04020ee)  // ld1h { z14.h-z15.h }, p8/Z, [x7]
    KAI_ASM_INST(0x653001c4)  // bfmla z4.h, p0/M, z14.h, z16.h
    KAI_ASM_INST(0x653001e5)  // bfmla z5.h, p0/M, z15.h, z16.h
    KAI_ASM_INST(0xc135c2c4)  // bfclamp { z4.h-z5.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020e4)  // st1h { z4.h-z5.h }, p8, [x7]
    add x7, x7, x5
    KAI_ASM_INST(0xa04020ee)  // ld1h { z14.h-z15.h }, p8/Z, [x7]
    KAI_ASM_INST(0x653001c6)  // bfmla z6.h, p0/M, z14.h, z16.h
    KAI_ASM_INST(0x653001e7)  // bfmla z7.h, p0/M, z15.h, z16.h
    KAI_ASM_INST(0xc135c2c6)  // bfclamp { z6.h-z7.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020e6)  // st1h { z6.h-z7.h }, p8, [x7]
    add x7, x7, x5
    blt label_34
KAI_ASM_LABEL(label_35)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_37
    lsl x12, x3, #0x1
    KAI_ASM_INST(0xa04020ee)  // ld1h { z14.h-z15.h }, p8/Z, [x7]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0060404)  // mova { z4.b-z7.b }, za0h.b[x12, 0:3]
    KAI_ASM_INST(0xc006043c)  // mova { z28.b-z31.b }, za0h.b[x12, 4:7]
    KAI_ASM_INST(0x65140884)  // bfmul z4.h, z4.h, z20.h
    KAI_ASM_INST(0x651408a5)  // bfmul z5.h, z5.h, z20.h
    KAI_ASM_INST(0x651408c6)  // bfmul z6.h, z6.h, z20.h
    KAI_ASM_INST(0x65140b9c)  // bfmul z28.h, z28.h, z20.h
    KAI_ASM_INST(0x651408e7)  // bfmul z7.h, z7.h, z20.h
    KAI_ASM_INST(0x65140bbd)  // bfmul z29.h, z29.h, z20.h
    KAI_ASM_INST(0x653001c4)  // bfmla z4.h, p0/M, z14.h, z16.h
    KAI_ASM_INST(0x653001e5)  // bfmla z5.h, p0/M, z15.h, z16.h
    KAI_ASM_INST(0xc135c2c4)  // bfclamp { z4.h-z5.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020e4)  // st1h { z4.h-z5.h }, p8, [x7]
    add x7, x7, x5
    beq label_37
    KAI_ASM_INST(0xa14020f3)  // ld1h { z19.h, z27.h }, p8/Z, [x7]
    subs x1, x1, #0x1
    KAI_ASM_INST(0x65300266)  // bfmla z6.h, p0/M, z19.h, z16.h
    KAI_ASM_INST(0x65300367)  // bfmla z7.h, p0/M, z27.h, z16.h
    KAI_ASM_INST(0xc135c2c6)  // bfclamp { z6.h-z7.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020e6)  // st1h { z6.h-z7.h }, p8, [x7]
    add x7, x7, x5
    beq label_37
    KAI_ASM_INST(0xa14020f1)  // ld1h { z17.h, z25.h }, p8/Z, [x7]
    KAI_ASM_INST(0x6530023c)  // bfmla z28.h, p0/M, z17.h, z16.h
    KAI_ASM_INST(0x6530033d)  // bfmla z29.h, p0/M, z25.h, z16.h
    KAI_ASM_INST(0xc135c2dc)  // bfclamp { z28.h-z29.h }, z22.h, z21.h
    KAI_ASM_INST(0xa06020fc)  // st1h { z28.h-z29.h }, p8, [x7]
KAI_ASM_LABEL(label_37)  // Store to output array: Accumulator row 0 Oddments: Skip
KAI_ASM_LABEL(label_39)  // Store to output array: End
    tbz x21, #0, label_41
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_40)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040a68c)  // ld1h { z12.h-z15.h }, pn9.b/Z, [x20]
    KAI_ASM_INST(0xa041a688)  // ld1h { z8.h-z11.h }, pn9.b/Z, [x20, #0x4, MUL VL]
    addvl x20, x20, #8
    KAI_ASM_INST(0xc0440580)  // mova za0h.h[x12, 0:3], { z12.h-z15.h }
    KAI_ASM_INST(0xc0440502)  // mova za1h.h[x12, 0:3], { z8.h-z11.h }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_40
KAI_ASM_LABEL(label_41)  // End block
    inch x9, ALL, MUL #2
    cmp x9, x13
    blt label_4
    ldr x1, [x0, #0x70]
    inch x15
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_bf16_mopa_1VLx2VL)

    KAI_ASM_END
