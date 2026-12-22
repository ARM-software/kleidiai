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

    KAI_ASM_CODE(sme2_gemv_bf16_mla_16VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_gemv_bf16_mla_16VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_gemv_bf16_mla_16VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_gemv_bf16_mla_16VL)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x6, #0xff80
    ldr x1, [x0, #0x40]
    cnth x15, ALL, MUL #4
    mov x14, #0x7f80
    ldr x13, [x0, #0x8]
    mov x12, #0x3f800000
    mov x11, #0
    ldr w2, [x0, #0x94]
    ptrue p1.b
    mov x5, #0x1
    cmp x1, #0
    ldrh w1, [x0, #0xa8]
    add x10, x13, x15
    ldrh w4, [x0, #0xac]
    csel x2, x2, XZR, EQ
    sub x10, x10, #0x1
    ldr w3, [x0, #0x90]
    tst w2, #0x7fffffff
    udiv x10, x10, x15
    ldr x9, [x0, #0x10]
    cset x8, NE
    cmp x1, x6
    ldr x7, [x0, #0x30]
    add x2, x10, #0x3
    cset x1, NE
    ldr x6, [x0, #0x50]
    cmp x4, x14
    and x2, x2, #0xfffffffffffffffc
    orr x8, x8, x1, LSL #1
    cset x1, NE
    cmp x3, x12
    mul x2, x2, x15
    orr x8, x8, x1, LSL #1
    cset x1, NE
    mul x2, x2, x9
    orr x8, x8, x1, LSL #1
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    lsl x2, x2, #0x1
KAI_ASM_LABEL(label_1)  // RHS size check loop
    cmp x2, #0x200, LSL #12
    blt label_2
    tbnz x2, #0, label_3
    lsr x2, x2, #0x1
    lsl x5, x5, #0x1
    b label_1
KAI_ASM_LABEL(label_2)  // RHS do prefetch
    lsl x1, x2, #0x26
    sub x5, x5, #0x1
    lsl x5, x5, #0x16
    orr x2, x2, x1
    orr x2, x2, x5
    KAI_ASM_INST(0xf8a248fa)  // rprfm pldonce, x2, [x7]
KAI_ASM_LABEL(label_3)  // RHS prefetch exit
    ldr x5, [x0, #0x40]
    ldr w1, [x0, #0x94]
    cmp x5, #0
    csel x5, x5, x6, NE
    tst w1, #0x7fffffff
    csel x5, x5, XZR, NE
KAI_ASM_LABEL(label_4)  // Column loop
    cmp x10, #0x4
    bge label_28
    cmp x10, #0x2
    bgt label_20
    beq label_12
    ldr x4, [x0, #0x20]
    lsl x2, x9, #0x1
    mov x1, x13
    mov x3, x9
    KAI_ASM_INST(0x256167f0)  // whilelt p8.h, XZR, x1, VLx4
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_5
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040a0b0)  // ld1h { z16.h-z19.h }, p8.h/Z, [x5]
    KAI_ASM_INST(0x8540c422)  // ld1rw { z2.s }, p1/Z, [x1]
    KAI_ASM_INST(0x658aa442)  // bfcvt z2.h, p1/M, z2.s
    mov z2.h, z2.h[0]
    KAI_ASM_INST(0x65020a10)  // bfmul z16.h, z16.h, z2.h
    KAI_ASM_INST(0x65020a31)  // bfmul z17.h, z17.h, z2.h
    KAI_ASM_INST(0x65020a52)  // bfmul z18.h, z18.h, z2.h
    KAI_ASM_INST(0x65020a73)  // bfmul z19.h, z19.h, z2.h
    KAI_ASM_INST(0xc0046e00)  // mova za.d[x11, #0], { z16.d-z19.d }
    b label_6
KAI_ASM_LABEL(label_5)  // Width 1: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_6)  // Width 1: setup done
    cmp x3, #0x8
    ble label_8
KAI_ASM_LABEL(label_7)  // Width 1: Multiply loop: Main loop head
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    ld1rqh { z1.h }, p0/Z, [x4]
    sub x3, x3, #0x8
    add x4, x4, #0x10
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    cmp x3, #0x8
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc111f1a0)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z1.h[0]
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc111f328)  // bfmla za.h[x11, 0], { z24.h-z27.h }, z1.h[1]
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc111f520)  // bfmla za.h[x11, 0], { z8.h-z11.h }, z1.h[2]
    KAI_ASM_INST(0xc111f5a8)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z1.h[3]
    KAI_ASM_INST(0xc111fa20)  // bfmla za.h[x11, 0], { z16.h-z19.h }, z1.h[4]
    KAI_ASM_INST(0xc111fba8)  // bfmla za.h[x11, 0], { z28.h-z31.h }, z1.h[5]
    KAI_ASM_INST(0xc111fea0)  // bfmla za.h[x11, 0], { z20.h-z23.h }, z1.h[6]
    KAI_ASM_INST(0xc111fca8)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z1.h[7]
    bgt label_7
KAI_ASM_LABEL(label_8)  // Width 1: Multiply loop: Single iteration only
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    ld1rqh { z11.h }, p0/Z, [x4]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf2a0)  // bfmla za.h[x11, 0], { z20.h-z23.h }, z11.h[0]
    ble label_9
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf3a8)  // bfmla za.h[x11, 0], { z28.h-z31.h }, z11.h[1]
    ble label_9
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf7a0)  // bfmla za.h[x11, 0], { z28.h-z31.h }, z11.h[2]
    ble label_9
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf4a8)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z11.h[3]
    ble label_9
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bfa20)  // bfmla za.h[x11, 0], { z16.h-z19.h }, z11.h[4]
    ble label_9
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf8a8)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z11.h[5]
    ble label_9
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bfca0)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z11.h[6]
    ble label_9
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11bfda8)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z11.h[7]
KAI_ASM_LABEL(label_9)  // Width 1: Multiply loop: multiply skip
    tbz x8, #1, label_10
    add x2, x0, #0x90
    KAI_ASM_INST(0xc0066c08)  // mova { z8.d-z11.d }, za.d[x11, #0]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c451)  // ld1rw { z17.s }, p1/Z, [x2]
    add x0, x0, #0xac
    KAI_ASM_INST(0x84c0a43f)  // ld1rh { z31.h }, p1/Z, [x1]
    KAI_ASM_INST(0x84c0a41e)  // ld1rh { z30.h }, p1/Z, [x0]
    KAI_ASM_INST(0x658aa631)  // bfcvt z17.h, p1/M, z17.s
    mov z17.h, z17.h[0]
    KAI_ASM_INST(0x65110908)  // bfmul z8.h, z8.h, z17.h
    KAI_ASM_INST(0x65110929)  // bfmul z9.h, z9.h, z17.h
    KAI_ASM_INST(0x6511094a)  // bfmul z10.h, z10.h, z17.h
    KAI_ASM_INST(0x6511096b)  // bfmul z11.h, z11.h, z17.h
    KAI_ASM_INST(0xc13ecbe8)  // bfclamp { z8.h-z11.h }, z31.h, z30.h
    KAI_ASM_INST(0xa060a0c8)  // st1h { z8.h-z11.h }, p8, [x6]
    b label_11
KAI_ASM_LABEL(label_10)  // Width 1: No activation
    KAI_ASM_INST(0xc0066c18)  // mova { z24.d-z27.d }, za.d[x11, #0]
    KAI_ASM_INST(0xa060a0d8)  // st1h { z24.h-z27.h }, p8, [x6]
KAI_ASM_LABEL(label_11)  // Width 1: Output done
    b label_36
KAI_ASM_LABEL(label_12)  // Width 2
    ldr x4, [x0, #0x20]
    lsl x2, x9, #0x1
    sub x1, x13, x15
    mov x3, x9
    KAI_ASM_INST(0x256167f0)  // whilelt p8.h, XZR, x1, VLx4
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_13
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040a4bc)  // ld1h { z28.h-z31.h }, pn9.b/Z, [x5]
    KAI_ASM_INST(0x8540c421)  // ld1rw { z1.s }, p1/Z, [x1]
    KAI_ASM_INST(0xa041a0ac)  // ld1h { z12.h-z15.h }, p8.h/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0x658aa421)  // bfcvt z1.h, p1/M, z1.s
    mov z1.h, z1.h[0]
    KAI_ASM_INST(0x65010b9c)  // bfmul z28.h, z28.h, z1.h
    KAI_ASM_INST(0x65010bbd)  // bfmul z29.h, z29.h, z1.h
    KAI_ASM_INST(0x65010bde)  // bfmul z30.h, z30.h, z1.h
    KAI_ASM_INST(0x65010bff)  // bfmul z31.h, z31.h, z1.h
    KAI_ASM_INST(0x6501098c)  // bfmul z12.h, z12.h, z1.h
    KAI_ASM_INST(0x650109ad)  // bfmul z13.h, z13.h, z1.h
    KAI_ASM_INST(0x650109ce)  // bfmul z14.h, z14.h, z1.h
    KAI_ASM_INST(0x650109ef)  // bfmul z15.h, z15.h, z1.h
    KAI_ASM_INST(0xc0046f80)  // mova za.d[x11, #0], { z28.d-z31.d }
    KAI_ASM_INST(0xc0046d81)  // mova za.d[x11, #1], { z12.d-z15.d }
    b label_14
KAI_ASM_LABEL(label_13)  // Width 2: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_14)  // Width 2: setup done
    cmp x3, #0x8
    ble label_16
KAI_ASM_LABEL(label_15)  // Width 2: Multiply loop: Main loop head
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    sub x3, x3, #0x8
    ld1rqh { z12.h }, p0/Z, [x4]
    cmp x3, #0x8
    add x4, x4, #0x10
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11cf2a0)  // bfmla za.h[x11, 0], { z20.h-z23.h }, z12.h[0]
    KAI_ASM_INST(0xa041a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11cf321)  // bfmla za.h[x11, 1], { z24.h-z27.h }, z12.h[0]
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11cf0a8)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z12.h[1]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11cf029)  // bfmla za.h[x11, 1], { z0.h-z3.h }, z12.h[1]
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11cf520)  // bfmla za.h[x11, 0], { z8.h-z11.h }, z12.h[2]
    KAI_ASM_INST(0xa041a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11cf6a1)  // bfmla za.h[x11, 1], { z20.h-z23.h }, z12.h[2]
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11cf628)  // bfmla za.h[x11, 0], { z16.h-z19.h }, z12.h[3]
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11cf4a9)  // bfmla za.h[x11, 1], { z4.h-z7.h }, z12.h[3]
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11cfb20)  // bfmla za.h[x11, 0], { z24.h-z27.h }, z12.h[4]
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11cfba1)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z12.h[4]
    KAI_ASM_INST(0xc11cf828)  // bfmla za.h[x11, 0], { z0.h-z3.h }, z12.h[5]
    KAI_ASM_INST(0xc11cf929)  // bfmla za.h[x11, 1], { z8.h-z11.h }, z12.h[5]
    KAI_ASM_INST(0xc11cfea0)  // bfmla za.h[x11, 0], { z20.h-z23.h }, z12.h[6]
    KAI_ASM_INST(0xc11cfe21)  // bfmla za.h[x11, 1], { z16.h-z19.h }, z12.h[6]
    KAI_ASM_INST(0xc11cfca8)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z12.h[7]
    KAI_ASM_INST(0xc11cff29)  // bfmla za.h[x11, 1], { z24.h-z27.h }, z12.h[7]
    bgt label_15
KAI_ASM_LABEL(label_16)  // Width 2: Multiply loop: Single iteration only
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    ld1rqh { z11.h }, p0/Z, [x4]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf0a0)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z11.h[0]
    KAI_ASM_INST(0xc11bf3a1)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z11.h[0]
    ble label_17
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf2a8)  // bfmla za.h[x11, 0], { z20.h-z23.h }, z11.h[1]
    KAI_ASM_INST(0xc11bf3a9)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z11.h[1]
    ble label_17
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf6a0)  // bfmla za.h[x11, 0], { z20.h-z23.h }, z11.h[2]
    KAI_ASM_INST(0xc11bf421)  // bfmla za.h[x11, 1], { z0.h-z3.h }, z11.h[2]
    ble label_17
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf728)  // bfmla za.h[x11, 0], { z24.h-z27.h }, z11.h[3]
    KAI_ASM_INST(0xc11bf7a9)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z11.h[3]
    ble label_17
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bfb20)  // bfmla za.h[x11, 0], { z24.h-z27.h }, z11.h[4]
    KAI_ASM_INST(0xc11bfa21)  // bfmla za.h[x11, 1], { z16.h-z19.h }, z11.h[4]
    ble label_17
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf9a8)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z11.h[5]
    KAI_ASM_INST(0xc11bfb29)  // bfmla za.h[x11, 1], { z24.h-z27.h }, z11.h[5]
    ble label_17
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bff20)  // bfmla za.h[x11, 0], { z24.h-z27.h }, z11.h[6]
    KAI_ASM_INST(0xc11bfea1)  // bfmla za.h[x11, 1], { z20.h-z23.h }, z11.h[6]
    ble label_17
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc11bfe28)  // bfmla za.h[x11, 0], { z16.h-z19.h }, z11.h[7]
    KAI_ASM_INST(0xc11bffa9)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z11.h[7]
KAI_ASM_LABEL(label_17)  // Width 2: Multiply loop: multiply skip
    tbz x8, #1, label_18
    add x2, x0, #0x90
    KAI_ASM_INST(0xc0066c14)  // mova { z20.d-z23.d }, za.d[x11, #0]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c444)  // ld1rw { z4.s }, p1/Z, [x2]
    KAI_ASM_INST(0xc0066c30)  // mova { z16.d-z19.d }, za.d[x11, #1]
    add x0, x0, #0xac
    KAI_ASM_INST(0x84c0a43c)  // ld1rh { z28.h }, p1/Z, [x1]
    KAI_ASM_INST(0x84c0a41f)  // ld1rh { z31.h }, p1/Z, [x0]
    KAI_ASM_INST(0x658aa484)  // bfcvt z4.h, p1/M, z4.s
    mov z4.h, z4.h[0]
    KAI_ASM_INST(0x65040a94)  // bfmul z20.h, z20.h, z4.h
    KAI_ASM_INST(0x65040ab5)  // bfmul z21.h, z21.h, z4.h
    KAI_ASM_INST(0x65040ad6)  // bfmul z22.h, z22.h, z4.h
    KAI_ASM_INST(0x65040af7)  // bfmul z23.h, z23.h, z4.h
    KAI_ASM_INST(0x65040a10)  // bfmul z16.h, z16.h, z4.h
    KAI_ASM_INST(0x65040a31)  // bfmul z17.h, z17.h, z4.h
    KAI_ASM_INST(0x65040a52)  // bfmul z18.h, z18.h, z4.h
    KAI_ASM_INST(0x65040a73)  // bfmul z19.h, z19.h, z4.h
    KAI_ASM_INST(0xc13fcb94)  // bfclamp { z20.h-z23.h }, z28.h, z31.h
    KAI_ASM_INST(0xc13fcb90)  // bfclamp { z16.h-z19.h }, z28.h, z31.h
    KAI_ASM_INST(0xa060a4d4)  // st1h { z20.h-z23.h }, pn9.b, [x6]
    KAI_ASM_INST(0xa061a0d0)  // st1h { z16.h-z19.h }, p8, [x6, #0x4, MUL VL]
    b label_19
KAI_ASM_LABEL(label_18)  // Width 2: No activation
    KAI_ASM_INST(0xc0066c0c)  // mova { z12.d-z15.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc0066c20)  // mova { z0.d-z3.d }, za.d[x11, #1]
    KAI_ASM_INST(0xa060a4cc)  // st1h { z12.h-z15.h }, pn9.b, [x6]
    KAI_ASM_INST(0xa061a0c0)  // st1h { z0.h-z3.h }, p8, [x6, #0x4, MUL VL]
KAI_ASM_LABEL(label_19)  // Width 2: Output done
    b label_36
KAI_ASM_LABEL(label_20)  // Width 3
    ldr x4, [x0, #0x20]
    mov x1, #0x2
    lsl x2, x9, #0x1
    msub x1, x15, x1, x13
    mov x3, x9
    KAI_ASM_INST(0x256167f0)  // whilelt p8.h, XZR, x1, VLx4
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_21
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040a4a0)  // ld1h { z0.h-z3.h }, pn9.b/Z, [x5]
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    KAI_ASM_INST(0xa041a4a4)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a0ac)  // ld1h { z12.h-z15.h }, p8.h/Z, [x5, #0x8, MUL VL]
    KAI_ASM_INST(0x658aa610)  // bfcvt z16.h, p1/M, z16.s
    mov z16.h, z16.h[0]
    KAI_ASM_INST(0x65100800)  // bfmul z0.h, z0.h, z16.h
    KAI_ASM_INST(0x65100821)  // bfmul z1.h, z1.h, z16.h
    KAI_ASM_INST(0x65100842)  // bfmul z2.h, z2.h, z16.h
    KAI_ASM_INST(0x65100863)  // bfmul z3.h, z3.h, z16.h
    KAI_ASM_INST(0x65100884)  // bfmul z4.h, z4.h, z16.h
    KAI_ASM_INST(0x651008a5)  // bfmul z5.h, z5.h, z16.h
    KAI_ASM_INST(0x651008c6)  // bfmul z6.h, z6.h, z16.h
    KAI_ASM_INST(0x651008e7)  // bfmul z7.h, z7.h, z16.h
    KAI_ASM_INST(0x6510098c)  // bfmul z12.h, z12.h, z16.h
    KAI_ASM_INST(0x651009ad)  // bfmul z13.h, z13.h, z16.h
    KAI_ASM_INST(0x651009ce)  // bfmul z14.h, z14.h, z16.h
    KAI_ASM_INST(0x651009ef)  // bfmul z15.h, z15.h, z16.h
    KAI_ASM_INST(0xc0046c00)  // mova za.d[x11, #0], { z0.d-z3.d }
    KAI_ASM_INST(0xc0046c81)  // mova za.d[x11, #1], { z4.d-z7.d }
    KAI_ASM_INST(0xc0046d82)  // mova za.d[x11, #2], { z12.d-z15.d }
    b label_22
KAI_ASM_LABEL(label_21)  // Width 3: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_22)  // Width 3: setup done
    cmp x3, #0x8
    ble label_24
KAI_ASM_LABEL(label_23)  // Width 3: Multiply loop: Main loop head
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    sub x3, x3, #0x8
    ld1rqh { z3.h }, p0/Z, [x4]
    cmp x3, #0x8
    add x4, x4, #0x10
    KAI_ASM_INST(0xa041a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc113f0a0)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z3.h[0]
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc113f121)  // bfmla za.h[x11, 1], { z8.h-z11.h }, z3.h[0]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc113f222)  // bfmla za.h[x11, 2], { z16.h-z19.h }, z3.h[0]
    KAI_ASM_INST(0xa042a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc113f3a8)  // bfmla za.h[x11, 0], { z28.h-z31.h }, z3.h[1]
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc113f0a9)  // bfmla za.h[x11, 1], { z4.h-z7.h }, z3.h[1]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc113f12a)  // bfmla za.h[x11, 2], { z8.h-z11.h }, z3.h[1]
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc113f5a0)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z3.h[2]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc113f6a1)  // bfmla za.h[x11, 1], { z20.h-z23.h }, z3.h[2]
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc113f622)  // bfmla za.h[x11, 2], { z16.h-z19.h }, z3.h[2]
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc113f528)  // bfmla za.h[x11, 0], { z8.h-z11.h }, z3.h[3]
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc113f7a9)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z3.h[3]
    KAI_ASM_INST(0xa041a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc113f72a)  // bfmla za.h[x11, 2], { z24.h-z27.h }, z3.h[3]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc113f8a0)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z3.h[4]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc113faa1)  // bfmla za.h[x11, 1], { z20.h-z23.h }, z3.h[4]
    KAI_ASM_INST(0xa042a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc113fa22)  // bfmla za.h[x11, 2], { z16.h-z19.h }, z3.h[4]
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc113f9a8)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z3.h[5]
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc113f929)  // bfmla za.h[x11, 1], { z8.h-z11.h }, z3.h[5]
    KAI_ASM_INST(0xa042a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc113fb2a)  // bfmla za.h[x11, 2], { z24.h-z27.h }, z3.h[5]
    KAI_ASM_INST(0xc113ffa0)  // bfmla za.h[x11, 0], { z28.h-z31.h }, z3.h[6]
    KAI_ASM_INST(0xc113fca1)  // bfmla za.h[x11, 1], { z4.h-z7.h }, z3.h[6]
    KAI_ASM_INST(0xc113fea2)  // bfmla za.h[x11, 2], { z20.h-z23.h }, z3.h[6]
    KAI_ASM_INST(0xc113fe28)  // bfmla za.h[x11, 0], { z16.h-z19.h }, z3.h[7]
    KAI_ASM_INST(0xc113fda9)  // bfmla za.h[x11, 1], { z12.h-z15.h }, z3.h[7]
    KAI_ASM_INST(0xc113fd2a)  // bfmla za.h[x11, 2], { z8.h-z11.h }, z3.h[7]
    bgt label_23
KAI_ASM_LABEL(label_24)  // Width 3: Multiply loop: Single iteration only
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    ld1rqh { z11.h }, p0/Z, [x4]
    KAI_ASM_INST(0xa041a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf220)  // bfmla za.h[x11, 0], { z16.h-z19.h }, z11.h[0]
    KAI_ASM_INST(0xc11bf021)  // bfmla za.h[x11, 1], { z0.h-z3.h }, z11.h[0]
    KAI_ASM_INST(0xc11bf2a2)  // bfmla za.h[x11, 2], { z20.h-z23.h }, z11.h[0]
    ble label_25
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf1a8)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z11.h[1]
    KAI_ASM_INST(0xc11bf229)  // bfmla za.h[x11, 1], { z16.h-z19.h }, z11.h[1]
    KAI_ASM_INST(0xc11bf3aa)  // bfmla za.h[x11, 2], { z28.h-z31.h }, z11.h[1]
    ble label_25
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf620)  // bfmla za.h[x11, 0], { z16.h-z19.h }, z11.h[2]
    KAI_ASM_INST(0xc11bf4a1)  // bfmla za.h[x11, 1], { z4.h-z7.h }, z11.h[2]
    KAI_ASM_INST(0xc11bf5a2)  // bfmla za.h[x11, 2], { z12.h-z15.h }, z11.h[2]
    ble label_25
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf728)  // bfmla za.h[x11, 0], { z24.h-z27.h }, z11.h[3]
    KAI_ASM_INST(0xc11bf6a9)  // bfmla za.h[x11, 1], { z20.h-z23.h }, z11.h[3]
    KAI_ASM_INST(0xc11bf62a)  // bfmla za.h[x11, 2], { z16.h-z19.h }, z11.h[3]
    ble label_25
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf8a0)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z11.h[4]
    KAI_ASM_INST(0xc11bfaa1)  // bfmla za.h[x11, 1], { z20.h-z23.h }, z11.h[4]
    KAI_ASM_INST(0xc11bfa22)  // bfmla za.h[x11, 2], { z16.h-z19.h }, z11.h[4]
    ble label_25
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bfaa8)  // bfmla za.h[x11, 0], { z20.h-z23.h }, z11.h[5]
    KAI_ASM_INST(0xc11bf9a9)  // bfmla za.h[x11, 1], { z12.h-z15.h }, z11.h[5]
    KAI_ASM_INST(0xc11bfa2a)  // bfmla za.h[x11, 2], { z16.h-z19.h }, z11.h[5]
    ble label_25
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bffa0)  // bfmla za.h[x11, 0], { z28.h-z31.h }, z11.h[6]
    KAI_ASM_INST(0xc11bfea1)  // bfmla za.h[x11, 1], { z20.h-z23.h }, z11.h[6]
    KAI_ASM_INST(0xc11bfe22)  // bfmla za.h[x11, 2], { z16.h-z19.h }, z11.h[6]
    ble label_25
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xc11bfda8)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z11.h[7]
    KAI_ASM_INST(0xc11bfe29)  // bfmla za.h[x11, 1], { z16.h-z19.h }, z11.h[7]
    KAI_ASM_INST(0xc11bff2a)  // bfmla za.h[x11, 2], { z24.h-z27.h }, z11.h[7]
KAI_ASM_LABEL(label_25)  // Width 3: Multiply loop: multiply skip
    tbz x8, #1, label_26
    add x2, x0, #0x90
    KAI_ASM_INST(0xc0066c00)  // mova { z0.d-z3.d }, za.d[x11, #0]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0xc0066c2c)  // mova { z12.d-z15.d }, za.d[x11, #1]
    add x0, x0, #0xac
    KAI_ASM_INST(0xc0066c44)  // mova { z4.d-z7.d }, za.d[x11, #2]
    KAI_ASM_INST(0x84c0a431)  // ld1rh { z17.h }, p1/Z, [x1]
    KAI_ASM_INST(0x84c0a410)  // ld1rh { z16.h }, p1/Z, [x0]
    KAI_ASM_INST(0x658aa652)  // bfcvt z18.h, p1/M, z18.s
    mov z18.h, z18.h[0]
    KAI_ASM_INST(0x65120800)  // bfmul z0.h, z0.h, z18.h
    KAI_ASM_INST(0x65120821)  // bfmul z1.h, z1.h, z18.h
    KAI_ASM_INST(0x65120842)  // bfmul z2.h, z2.h, z18.h
    KAI_ASM_INST(0x65120863)  // bfmul z3.h, z3.h, z18.h
    KAI_ASM_INST(0x6512098c)  // bfmul z12.h, z12.h, z18.h
    KAI_ASM_INST(0x651209ad)  // bfmul z13.h, z13.h, z18.h
    KAI_ASM_INST(0x651209ce)  // bfmul z14.h, z14.h, z18.h
    KAI_ASM_INST(0x651209ef)  // bfmul z15.h, z15.h, z18.h
    KAI_ASM_INST(0x65120884)  // bfmul z4.h, z4.h, z18.h
    KAI_ASM_INST(0x651208a5)  // bfmul z5.h, z5.h, z18.h
    KAI_ASM_INST(0x651208c6)  // bfmul z6.h, z6.h, z18.h
    KAI_ASM_INST(0x651208e7)  // bfmul z7.h, z7.h, z18.h
    KAI_ASM_INST(0xc130ca20)  // bfclamp { z0.h-z3.h }, z17.h, z16.h
    KAI_ASM_INST(0xc130ca2c)  // bfclamp { z12.h-z15.h }, z17.h, z16.h
    KAI_ASM_INST(0xc130ca24)  // bfclamp { z4.h-z7.h }, z17.h, z16.h
    KAI_ASM_INST(0xa060a4c0)  // st1h { z0.h-z3.h }, pn9.b, [x6]
    KAI_ASM_INST(0xa061a4cc)  // st1h { z12.h-z15.h }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xa062a0c4)  // st1h { z4.h-z7.h }, p8, [x6, #0x8, MUL VL]
    b label_27
KAI_ASM_LABEL(label_26)  // Width 3: No activation
    KAI_ASM_INST(0xc0066c18)  // mova { z24.d-z27.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc0066c30)  // mova { z16.d-z19.d }, za.d[x11, #1]
    KAI_ASM_INST(0xc0066c54)  // mova { z20.d-z23.d }, za.d[x11, #2]
    KAI_ASM_INST(0xa060a4d8)  // st1h { z24.h-z27.h }, pn9.b, [x6]
    KAI_ASM_INST(0xa061a4d0)  // st1h { z16.h-z19.h }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xa062a0d4)  // st1h { z20.h-z23.h }, p8, [x6, #0x8, MUL VL]
KAI_ASM_LABEL(label_27)  // Width 3: Output done
    b label_36
KAI_ASM_LABEL(label_28)  // Width 4
    ldr x4, [x0, #0x20]
    mov x1, #0x3
    lsl x2, x9, #0x1
    msub x1, x15, x1, x13
    mov x3, x9
    KAI_ASM_INST(0x256167f0)  // whilelt p8.h, XZR, x1, VLx4
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_29
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040a4ac)  // ld1h { z12.h-z15.h }, pn9.b/Z, [x5]
    KAI_ASM_INST(0x8540c434)  // ld1rw { z20.s }, p1/Z, [x1]
    KAI_ASM_INST(0xa041a4b0)  // ld1h { z16.h-z19.h }, pn9.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4a4)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x5, #0x8, MUL VL]
    KAI_ASM_INST(0x658aa694)  // bfcvt z20.h, p1/M, z20.s
    KAI_ASM_INST(0xa043a0a8)  // ld1h { z8.h-z11.h }, p8.h/Z, [x5, #0xc, MUL VL]
    addvl x5, x5, #16
    mov z20.h, z20.h[0]
    KAI_ASM_INST(0x6514098c)  // bfmul z12.h, z12.h, z20.h
    KAI_ASM_INST(0x651409ad)  // bfmul z13.h, z13.h, z20.h
    KAI_ASM_INST(0x651409ce)  // bfmul z14.h, z14.h, z20.h
    KAI_ASM_INST(0x651409ef)  // bfmul z15.h, z15.h, z20.h
    KAI_ASM_INST(0x65140a10)  // bfmul z16.h, z16.h, z20.h
    KAI_ASM_INST(0x65140a31)  // bfmul z17.h, z17.h, z20.h
    KAI_ASM_INST(0x65140a52)  // bfmul z18.h, z18.h, z20.h
    KAI_ASM_INST(0x65140a73)  // bfmul z19.h, z19.h, z20.h
    KAI_ASM_INST(0x65140884)  // bfmul z4.h, z4.h, z20.h
    KAI_ASM_INST(0x651408a5)  // bfmul z5.h, z5.h, z20.h
    KAI_ASM_INST(0x651408c6)  // bfmul z6.h, z6.h, z20.h
    KAI_ASM_INST(0x651408e7)  // bfmul z7.h, z7.h, z20.h
    KAI_ASM_INST(0xc0046d80)  // mova za.d[x11, #0], { z12.d-z15.d }
    KAI_ASM_INST(0x65140908)  // bfmul z8.h, z8.h, z20.h
    KAI_ASM_INST(0x65140929)  // bfmul z9.h, z9.h, z20.h
    KAI_ASM_INST(0x6514094a)  // bfmul z10.h, z10.h, z20.h
    KAI_ASM_INST(0x6514096b)  // bfmul z11.h, z11.h, z20.h
    KAI_ASM_INST(0xc0046e01)  // mova za.d[x11, #1], { z16.d-z19.d }
    KAI_ASM_INST(0xc0046c82)  // mova za.d[x11, #2], { z4.d-z7.d }
    KAI_ASM_INST(0xc0046d03)  // mova za.d[x11, #3], { z8.d-z11.d }
    b label_30
KAI_ASM_LABEL(label_29)  // Width 4: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_30)  // Width 4: setup done
    cmp x3, #0x8
    ble label_32
KAI_ASM_LABEL(label_31)  // Width 4: Multiply loop: Main loop head
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    sub x3, x3, #0x8
    ld1rqh { z14.h }, p0/Z, [x4]
    cmp x3, #0x8
    add x4, x4, #0x10
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11ef020)  // bfmla za.h[x11, 0], { z0.h-z3.h }, z14.h[0]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11ef3a1)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z14.h[0]
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11ef322)  // bfmla za.h[x11, 2], { z24.h-z27.h }, z14.h[0]
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc11ef0a3)  // bfmla za.h[x11, 3], { z4.h-z7.h }, z14.h[0]
    KAI_ASM_INST(0xa042a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11ef128)  // bfmla za.h[x11, 0], { z8.h-z11.h }, z14.h[1]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11ef229)  // bfmla za.h[x11, 1], { z16.h-z19.h }, z14.h[1]
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11ef0aa)  // bfmla za.h[x11, 2], { z4.h-z7.h }, z14.h[1]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc11ef3ab)  // bfmla za.h[x11, 3], { z28.h-z31.h }, z14.h[1]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11ef520)  // bfmla za.h[x11, 0], { z8.h-z11.h }, z14.h[2]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11ef4a1)  // bfmla za.h[x11, 1], { z4.h-z7.h }, z14.h[2]
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11ef722)  // bfmla za.h[x11, 2], { z24.h-z27.h }, z14.h[2]
    KAI_ASM_INST(0xa041a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc11ef423)  // bfmla za.h[x11, 3], { z0.h-z3.h }, z14.h[2]
    KAI_ASM_INST(0xa042a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11ef6a8)  // bfmla za.h[x11, 0], { z20.h-z23.h }, z14.h[3]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11ef529)  // bfmla za.h[x11, 1], { z8.h-z11.h }, z14.h[3]
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11ef42a)  // bfmla za.h[x11, 2], { z0.h-z3.h }, z14.h[3]
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc11ef62b)  // bfmla za.h[x11, 3], { z16.h-z19.h }, z14.h[3]
    KAI_ASM_INST(0xa042a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11ef8a0)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z14.h[4]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11efb21)  // bfmla za.h[x11, 1], { z24.h-z27.h }, z14.h[4]
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11ef922)  // bfmla za.h[x11, 2], { z8.h-z11.h }, z14.h[4]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc11ef823)  // bfmla za.h[x11, 3], { z0.h-z3.h }, z14.h[4]
    KAI_ASM_INST(0xa042a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11ef8a8)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z14.h[5]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11efba9)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z14.h[5]
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11ef82a)  // bfmla za.h[x11, 2], { z0.h-z3.h }, z14.h[5]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc11ef92b)  // bfmla za.h[x11, 3], { z8.h-z11.h }, z14.h[5]
    KAI_ASM_INST(0xa042a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11efca0)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z14.h[6]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11effa1)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z14.h[6]
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc11efea2)  // bfmla za.h[x11, 2], { z20.h-z23.h }, z14.h[6]
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc11efd23)  // bfmla za.h[x11, 3], { z8.h-z11.h }, z14.h[6]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11efe28)  // bfmla za.h[x11, 0], { z16.h-z19.h }, z14.h[7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11efea9)  // bfmla za.h[x11, 1], { z20.h-z23.h }, z14.h[7]
    KAI_ASM_INST(0xc11eff2a)  // bfmla za.h[x11, 2], { z24.h-z27.h }, z14.h[7]
    KAI_ASM_INST(0xc11efcab)  // bfmla za.h[x11, 3], { z4.h-z7.h }, z14.h[7]
    bgt label_31
KAI_ASM_LABEL(label_32)  // Width 4: Multiply loop: Single iteration only
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    ld1rqh { z11.h }, p0/Z, [x4]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11bf1a0)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z11.h[0]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf3a1)  // bfmla za.h[x11, 1], { z28.h-z31.h }, z11.h[0]
    KAI_ASM_INST(0xc11bf322)  // bfmla za.h[x11, 2], { z24.h-z27.h }, z11.h[0]
    KAI_ASM_INST(0xc11bf223)  // bfmla za.h[x11, 3], { z16.h-z19.h }, z11.h[0]
    ble label_33
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11bf0a8)  // bfmla za.h[x11, 0], { z4.h-z7.h }, z11.h[1]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf2a9)  // bfmla za.h[x11, 1], { z20.h-z23.h }, z11.h[1]
    KAI_ASM_INST(0xc11bf32a)  // bfmla za.h[x11, 2], { z24.h-z27.h }, z11.h[1]
    KAI_ASM_INST(0xc11bf22b)  // bfmla za.h[x11, 3], { z16.h-z19.h }, z11.h[1]
    ble label_33
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11bf420)  // bfmla za.h[x11, 0], { z0.h-z3.h }, z11.h[2]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf4a1)  // bfmla za.h[x11, 1], { z4.h-z7.h }, z11.h[2]
    KAI_ASM_INST(0xc11bf5a2)  // bfmla za.h[x11, 2], { z12.h-z15.h }, z11.h[2]
    KAI_ASM_INST(0xc11bf623)  // bfmla za.h[x11, 3], { z16.h-z19.h }, z11.h[2]
    ble label_33
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11bf728)  // bfmla za.h[x11, 0], { z24.h-z27.h }, z11.h[3]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf5a9)  // bfmla za.h[x11, 1], { z12.h-z15.h }, z11.h[3]
    KAI_ASM_INST(0xc11bf7aa)  // bfmla za.h[x11, 2], { z28.h-z31.h }, z11.h[3]
    KAI_ASM_INST(0xc11bf4ab)  // bfmla za.h[x11, 3], { z4.h-z7.h }, z11.h[3]
    ble label_33
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11bfb20)  // bfmla za.h[x11, 0], { z24.h-z27.h }, z11.h[4]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf8a1)  // bfmla za.h[x11, 1], { z4.h-z7.h }, z11.h[4]
    KAI_ASM_INST(0xc11bf9a2)  // bfmla za.h[x11, 2], { z12.h-z15.h }, z11.h[4]
    KAI_ASM_INST(0xc11bfa23)  // bfmla za.h[x11, 3], { z16.h-z19.h }, z11.h[4]
    ble label_33
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11bfaa8)  // bfmla za.h[x11, 0], { z20.h-z23.h }, z11.h[5]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bf8a9)  // bfmla za.h[x11, 1], { z4.h-z7.h }, z11.h[5]
    KAI_ASM_INST(0xc11bf9aa)  // bfmla za.h[x11, 2], { z12.h-z15.h }, z11.h[5]
    KAI_ASM_INST(0xc11bfbab)  // bfmla za.h[x11, 3], { z28.h-z31.h }, z11.h[5]
    ble label_33
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x1
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11bfda0)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z11.h[6]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bfca1)  // bfmla za.h[x11, 1], { z4.h-z7.h }, z11.h[6]
    KAI_ASM_INST(0xc11bfe22)  // bfmla za.h[x11, 2], { z16.h-z19.h }, z11.h[6]
    KAI_ASM_INST(0xc11bfea3)  // bfmla za.h[x11, 3], { z20.h-z23.h }, z11.h[6]
    ble label_33
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc11bfda8)  // bfmla za.h[x11, 0], { z12.h-z15.h }, z11.h[7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc11bff29)  // bfmla za.h[x11, 1], { z24.h-z27.h }, z11.h[7]
    KAI_ASM_INST(0xc11bfe2a)  // bfmla za.h[x11, 2], { z16.h-z19.h }, z11.h[7]
    KAI_ASM_INST(0xc11bfeab)  // bfmla za.h[x11, 3], { z20.h-z23.h }, z11.h[7]
KAI_ASM_LABEL(label_33)  // Width 4: Multiply loop: multiply skip
    tbz x8, #1, label_34
    add x1, x0, #0x90
    KAI_ASM_INST(0xc0066c0c)  // mova { z12.d-z15.d }, za.d[x11, #0]
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c432)  // ld1rw { z18.s }, p1/Z, [x1]
    KAI_ASM_INST(0xc0066c3c)  // mova { z28.d-z31.d }, za.d[x11, #1]
    add x1, x0, #0xac
    KAI_ASM_INST(0xc0066c40)  // mova { z0.d-z3.d }, za.d[x11, #2]
    KAI_ASM_INST(0x84c0a451)  // ld1rh { z17.h }, p1/Z, [x2]
    KAI_ASM_INST(0xc0066c68)  // mova { z8.d-z11.d }, za.d[x11, #3]
    KAI_ASM_INST(0x84c0a430)  // ld1rh { z16.h }, p1/Z, [x1]
    KAI_ASM_INST(0x658aa652)  // bfcvt z18.h, p1/M, z18.s
    mov z18.h, z18.h[0]
    KAI_ASM_INST(0x6512098c)  // bfmul z12.h, z12.h, z18.h
    KAI_ASM_INST(0x651209ad)  // bfmul z13.h, z13.h, z18.h
    KAI_ASM_INST(0x651209ce)  // bfmul z14.h, z14.h, z18.h
    KAI_ASM_INST(0x651209ef)  // bfmul z15.h, z15.h, z18.h
    KAI_ASM_INST(0x65120b9c)  // bfmul z28.h, z28.h, z18.h
    KAI_ASM_INST(0x65120bbd)  // bfmul z29.h, z29.h, z18.h
    KAI_ASM_INST(0x65120bde)  // bfmul z30.h, z30.h, z18.h
    KAI_ASM_INST(0x65120bff)  // bfmul z31.h, z31.h, z18.h
    KAI_ASM_INST(0x65120800)  // bfmul z0.h, z0.h, z18.h
    KAI_ASM_INST(0x65120821)  // bfmul z1.h, z1.h, z18.h
    KAI_ASM_INST(0x65120842)  // bfmul z2.h, z2.h, z18.h
    KAI_ASM_INST(0x65120863)  // bfmul z3.h, z3.h, z18.h
    KAI_ASM_INST(0x65120908)  // bfmul z8.h, z8.h, z18.h
    KAI_ASM_INST(0x65120929)  // bfmul z9.h, z9.h, z18.h
    KAI_ASM_INST(0x6512094a)  // bfmul z10.h, z10.h, z18.h
    KAI_ASM_INST(0x6512096b)  // bfmul z11.h, z11.h, z18.h
    KAI_ASM_INST(0xc130ca2c)  // bfclamp { z12.h-z15.h }, z17.h, z16.h
    KAI_ASM_INST(0xc130ca3c)  // bfclamp { z28.h-z31.h }, z17.h, z16.h
    KAI_ASM_INST(0xc130ca20)  // bfclamp { z0.h-z3.h }, z17.h, z16.h
    KAI_ASM_INST(0xc130ca28)  // bfclamp { z8.h-z11.h }, z17.h, z16.h
    KAI_ASM_INST(0xa060a4cc)  // st1h { z12.h-z15.h }, pn9.b, [x6]
    KAI_ASM_INST(0xa061a4dc)  // st1h { z28.h-z31.h }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xa062a4c0)  // st1h { z0.h-z3.h }, pn9.b, [x6, #0x8, MUL VL]
    KAI_ASM_INST(0xa063a0c8)  // st1h { z8.h-z11.h }, p8, [x6, #0xc, MUL VL]
    addvl x6, x6, #16
    b label_35
KAI_ASM_LABEL(label_34)  // Width 4: No activation
    KAI_ASM_INST(0xc0066c1c)  // mova { z28.d-z31.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc0066c38)  // mova { z24.d-z27.d }, za.d[x11, #1]
    KAI_ASM_INST(0xc0066c40)  // mova { z0.d-z3.d }, za.d[x11, #2]
    KAI_ASM_INST(0xc0066c64)  // mova { z4.d-z7.d }, za.d[x11, #3]
    KAI_ASM_INST(0xa060a4dc)  // st1h { z28.h-z31.h }, pn9.b, [x6]
    KAI_ASM_INST(0xa061a4d8)  // st1h { z24.h-z27.h }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xa062a4c0)  // st1h { z0.h-z3.h }, pn9.b, [x6, #0x8, MUL VL]
    KAI_ASM_INST(0xa063a0c4)  // st1h { z4.h-z7.h }, p8, [x6, #0xc, MUL VL]
    addvl x6, x6, #16
KAI_ASM_LABEL(label_35)  // Width 4: Output done
    subs x10, x10, #0x4
    sub x13, x13, x15, LSL #2
    bgt label_4
KAI_ASM_LABEL(label_36)  // Exit
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sme2_gemv_bf16_mla_16VL)

    KAI_ASM_END
