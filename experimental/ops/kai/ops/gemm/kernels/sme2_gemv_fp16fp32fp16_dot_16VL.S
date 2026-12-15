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

    KAI_ASM_CODE(sme2_gemv_fp16fp32fp16_dot_16VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_gemv_fp16fp32fp16_dot_16VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_gemv_fp16fp32fp16_dot_16VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_gemv_fp16fp32fp16_dot_16VL)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x6, #0xfc00
    ldr x1, [x0, #0x40]
    cntw x15, ALL, MUL #4
    mov x14, #0x7c00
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
    KAI_ASM_INST(0x256147f0)  // whilelt p8.h, XZR, x1, VLx2
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_5
    KAI_ASM_INST(0xa04020a6)  // ld1h { z6.h-z7.h }, p8.h/Z, [x5]
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540c432)  // ld1rw { z18.s }, p1/Z, [x1]
    fcvt z31.s, p1/m, z6.h
    KAI_ASM_INST(0x6489a4d7)  // fcvtlt z23.s, p1/m, z6.h
    fcvt z6.s, p1/m, z7.h
    KAI_ASM_INST(0x6489a4ef)  // fcvtlt z15.s, p1/m, z7.h
    zip1 z8.s, z31.s, z23.s
    zip2 z9.s, z31.s, z23.s
    zip1 z10.s, z6.s, z15.s
    zip2 z11.s, z6.s, z15.s
    fmul z8.s, z8.s, z18.s
    fmul z9.s, z9.s, z18.s
    fmul z10.s, z10.s, z18.s
    fmul z11.s, z11.s, z18.s
    KAI_ASM_INST(0xc0046d00)  // mova za.d[x11, #0], { z8.d-z11.d }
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
    ld1rqh { z4.h }, p0/Z, [x4]
    sub x3, x3, #0x8
    add x4, x4, #0x10
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    cmp x3, #0x8
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc154f188)  // fdot za.s[x11, 0], { z12.h-z15.h }, z4.h[0]
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc154f408)  // fdot za.s[x11, 0], { z0.h-z3.h }, z4.h[1]
    KAI_ASM_INST(0xc154f908)  // fdot za.s[x11, 0], { z8.h-z11.h }, z4.h[2]
    KAI_ASM_INST(0xc154ff08)  // fdot za.s[x11, 0], { z24.h-z27.h }, z4.h[3]
    bgt label_7
KAI_ASM_LABEL(label_8)  // Width 1: Multiply loop: Single iteration only
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    ld1rqh { z3.h }, p0/Z, [x4]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f188)  // fdot za.s[x11, 0], { z12.h-z15.h }, z3.h[0]
    ble label_9
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f508)  // fdot za.s[x11, 0], { z8.h-z11.h }, z3.h[1]
    ble label_9
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153fb08)  // fdot za.s[x11, 0], { z24.h-z27.h }, z3.h[2]
    ble label_9
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc153fe08)  // fdot za.s[x11, 0], { z16.h-z19.h }, z3.h[3]
KAI_ASM_LABEL(label_9)  // Width 1: Multiply loop: multiply skip
    tbz x8, #1, label_10
    add x2, x0, #0x90
    KAI_ASM_INST(0xc0066c08)  // mova { z8.d-z11.d }, za.d[x11, #0]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c457)  // ld1rw { z23.s }, p1/Z, [x2]
    add x0, x0, #0xac
    KAI_ASM_INST(0x84c0a432)  // ld1rh { z18.h }, p1/Z, [x1]
    KAI_ASM_INST(0x84c0a415)  // ld1rh { z21.h }, p1/Z, [x0]
    fcvt z23.h, p1/m, z23.s
    KAI_ASM_INST(0xc120e108)  // fcvt z8.h, { z8.s-z9.s }
    KAI_ASM_INST(0xc120e149)  // fcvt z9.h, { z10.s-z11.s }
    mov z23.h, z23.h[0]
    fmul z8.h, z8.h, z23.h
    fmul z9.h, z9.h, z23.h
    KAI_ASM_INST(0xc175c248)  // fclamp { z8.h-z9.h }, z18.h, z21.h
    KAI_ASM_INST(0xa06020c8)  // st1h { z8.h-z9.h }, p8, [x6]
    b label_11
KAI_ASM_LABEL(label_10)  // Width 1: No activation
    KAI_ASM_INST(0xc0066c08)  // mova { z8.d-z11.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc120e106)  // fcvt z6.h, { z8.s-z9.s }
    KAI_ASM_INST(0xc120e14e)  // fcvt z14.h, { z10.s-z11.s }
    KAI_ASM_INST(0xa16020c6)  // st1h { z6.h, z14.h }, p8, [x6]
KAI_ASM_LABEL(label_11)  // Width 1: Output done
    b label_36
KAI_ASM_LABEL(label_12)  // Width 2
    ldr x4, [x0, #0x20]
    lsl x2, x9, #0x1
    sub x1, x13, x15
    mov x3, x9
    KAI_ASM_INST(0x256147f0)  // whilelt p8.h, XZR, x1, VLx2
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_13
    KAI_ASM_INST(0xa04120aa)  // ld1h { z10.h-z11.h }, p8.h/Z, [x5, #0x2, MUL VL]
    add x1, x0, #0x94
    ld1h { z20.s }, p1/Z, [x5]
    ld1h { z21.s }, p1/Z, [x5, #1, MUL VL]
    fcvt z2.s, p1/m, z10.h
    KAI_ASM_INST(0x6489a54a)  // fcvtlt z10.s, p1/m, z10.h
    ld1h { z22.s }, p1/Z, [x5, #2, MUL VL]
    fcvt z15.s, p1/m, z11.h
    KAI_ASM_INST(0x6489a568)  // fcvtlt z8.s, p1/m, z11.h
    ld1h { z23.s }, p1/Z, [x5, #3, MUL VL]
    fcvt z20.s, p1/m, z20.h
    fcvt z21.s, p1/m, z21.h
    KAI_ASM_INST(0x8540c431)  // ld1rw { z17.s }, p1/Z, [x1]
    fcvt z22.s, p1/m, z22.h
    fcvt z23.s, p1/m, z23.h
    zip1 z0.s, z2.s, z10.s
    zip2 z1.s, z2.s, z10.s
    zip1 z2.s, z15.s, z8.s
    zip2 z3.s, z15.s, z8.s
    fmul z20.s, z20.s, z17.s
    fmul z21.s, z21.s, z17.s
    fmul z22.s, z22.s, z17.s
    fmul z23.s, z23.s, z17.s
    fmul z0.s, z0.s, z17.s
    fmul z1.s, z1.s, z17.s
    fmul z2.s, z2.s, z17.s
    fmul z3.s, z3.s, z17.s
    KAI_ASM_INST(0xc0046e80)  // mova za.d[x11, #0], { z20.d-z23.d }
    KAI_ASM_INST(0xc0046c01)  // mova za.d[x11, #1], { z0.d-z3.d }
    b label_14
KAI_ASM_LABEL(label_13)  // Width 2: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_14)  // Width 2: setup done
    cmp x3, #0x8
    ble label_16
KAI_ASM_LABEL(label_15)  // Width 2: Multiply loop: Main loop head
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    sub x3, x3, #0x8
    ld1rqh { z11.h }, p0/Z, [x4]
    cmp x3, #0x8
    add x4, x4, #0x10
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc15bf008)  // fdot za.s[x11, 0], { z0.h-z3.h }, z11.h[0]
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15bf209)  // fdot za.s[x11, 1], { z16.h-z19.h }, z11.h[0]
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc15bf488)  // fdot za.s[x11, 0], { z4.h-z7.h }, z11.h[1]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15bf589)  // fdot za.s[x11, 1], { z12.h-z15.h }, z11.h[1]
    KAI_ASM_INST(0xc15bfb88)  // fdot za.s[x11, 0], { z28.h-z31.h }, z11.h[2]
    KAI_ASM_INST(0xc15bfb09)  // fdot za.s[x11, 1], { z24.h-z27.h }, z11.h[2]
    KAI_ASM_INST(0xc15bfc08)  // fdot za.s[x11, 0], { z0.h-z3.h }, z11.h[3]
    KAI_ASM_INST(0xc15bfc89)  // fdot za.s[x11, 1], { z4.h-z7.h }, z11.h[3]
    bgt label_15
KAI_ASM_LABEL(label_16)  // Width 2: Multiply loop: Single iteration only
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    ld1rqh { z3.h }, p0/Z, [x4]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f388)  // fdot za.s[x11, 0], { z28.h-z31.h }, z3.h[0]
    KAI_ASM_INST(0xc153f089)  // fdot za.s[x11, 1], { z4.h-z7.h }, z3.h[0]
    ble label_17
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f508)  // fdot za.s[x11, 0], { z8.h-z11.h }, z3.h[1]
    KAI_ASM_INST(0xc153f689)  // fdot za.s[x11, 1], { z20.h-z23.h }, z3.h[1]
    ble label_17
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f988)  // fdot za.s[x11, 0], { z12.h-z15.h }, z3.h[2]
    KAI_ASM_INST(0xc153fa09)  // fdot za.s[x11, 1], { z16.h-z19.h }, z3.h[2]
    ble label_17
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc153ff88)  // fdot za.s[x11, 0], { z28.h-z31.h }, z3.h[3]
    KAI_ASM_INST(0xc153fe09)  // fdot za.s[x11, 1], { z16.h-z19.h }, z3.h[3]
KAI_ASM_LABEL(label_17)  // Width 2: Multiply loop: multiply skip
    tbz x8, #1, label_18
    add x2, x0, #0x90
    KAI_ASM_INST(0xc0066c04)  // mova { z4.d-z7.d }, za.d[x11, #0]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c45a)  // ld1rw { z26.s }, p1/Z, [x2]
    KAI_ASM_INST(0xc0066c28)  // mova { z8.d-z11.d }, za.d[x11, #1]
    add x0, x0, #0xac
    KAI_ASM_INST(0x84c0a430)  // ld1rh { z16.h }, p1/Z, [x1]
    KAI_ASM_INST(0x84c0a41e)  // ld1rh { z30.h }, p1/Z, [x0]
    fcvt z26.h, p1/m, z26.s
    KAI_ASM_INST(0xc120e09c)  // fcvt z28.h, { z4.s-z5.s }
    KAI_ASM_INST(0xc120e0dd)  // fcvt z29.h, { z6.s-z7.s }
    KAI_ASM_INST(0xc120e100)  // fcvt z0.h, { z8.s-z9.s }
    KAI_ASM_INST(0xc120e141)  // fcvt z1.h, { z10.s-z11.s }
    mov z26.h, z26.h[0]
    fmul z28.h, z28.h, z26.h
    fmul z29.h, z29.h, z26.h
    fmul z0.h, z0.h, z26.h
    fmul z1.h, z1.h, z26.h
    KAI_ASM_INST(0xc17ec21c)  // fclamp { z28.h-z29.h }, z16.h, z30.h
    KAI_ASM_INST(0xc17ec200)  // fclamp { z0.h-z1.h }, z16.h, z30.h
    KAI_ASM_INST(0xa06024dc)  // st1h { z28.h-z29.h }, pn9.b, [x6]
    KAI_ASM_INST(0xa06120c0)  // st1h { z0.h-z1.h }, p8, [x6, #0x2, MUL VL]
    b label_19
KAI_ASM_LABEL(label_18)  // Width 2: No activation
    KAI_ASM_INST(0xc0066c0c)  // mova { z12.d-z15.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc0066c24)  // mova { z4.d-z7.d }, za.d[x11, #1]
    KAI_ASM_INST(0xc120e198)  // fcvt z24.h, { z12.s-z13.s }
    KAI_ASM_INST(0xc120e1d9)  // fcvt z25.h, { z14.s-z15.s }
    KAI_ASM_INST(0xa06024d8)  // st1h { z24.h-z25.h }, pn9.b, [x6]
    KAI_ASM_INST(0xc120e080)  // fcvt z0.h, { z4.s-z5.s }
    KAI_ASM_INST(0xc120e0c8)  // fcvt z8.h, { z6.s-z7.s }
    KAI_ASM_INST(0xa16120c0)  // st1h { z0.h, z8.h }, p8, [x6, #0x2, MUL VL]
KAI_ASM_LABEL(label_19)  // Width 2: Output done
    b label_36
KAI_ASM_LABEL(label_20)  // Width 3
    ldr x4, [x0, #0x20]
    mov x1, #0x2
    lsl x2, x9, #0x1
    msub x1, x15, x1, x13
    mov x3, x9
    KAI_ASM_INST(0x256147f0)  // whilelt p8.h, XZR, x1, VLx2
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_21
    KAI_ASM_INST(0xa14220b4)  // ld1h { z20.h, z28.h }, p8.h/Z, [x5, #0x4, MUL VL]
    add x1, x0, #0x94
    ld1h { z0.s }, p1/Z, [x5]
    ld1h { z1.s }, p1/Z, [x5, #1, MUL VL]
    fcvt z27.s, p1/m, z20.h
    KAI_ASM_INST(0x6489a69a)  // fcvtlt z26.s, p1/m, z20.h
    ld1h { z2.s }, p1/Z, [x5, #2, MUL VL]
    fcvt z24.s, p1/m, z28.h
    KAI_ASM_INST(0x6489a790)  // fcvtlt z16.s, p1/m, z28.h
    ld1h { z3.s }, p1/Z, [x5, #3, MUL VL]
    ld1h { z12.s }, p1/Z, [x5, #4, MUL VL]
    fcvt z0.s, p1/m, z0.h
    fcvt z1.s, p1/m, z1.h
    ld1h { z13.s }, p1/Z, [x5, #5, MUL VL]
    fcvt z2.s, p1/m, z2.h
    ld1h { z14.s }, p1/Z, [x5, #6, MUL VL]
    fcvt z3.s, p1/m, z3.h
    zip1 z8.s, z27.s, z26.s
    ld1h { z15.s }, p1/Z, [x5, #7, MUL VL]
    fcvt z12.s, p1/m, z12.h
    zip2 z9.s, z27.s, z26.s
    fcvt z13.s, p1/m, z13.h
    zip1 z10.s, z24.s, z16.s
    zip2 z11.s, z24.s, z16.s
    fcvt z14.s, p1/m, z14.h
    KAI_ASM_INST(0x8540c436)  // ld1rw { z22.s }, p1/Z, [x1]
    fcvt z15.s, p1/m, z15.h
    fmul z0.s, z0.s, z22.s
    fmul z1.s, z1.s, z22.s
    fmul z2.s, z2.s, z22.s
    fmul z3.s, z3.s, z22.s
    fmul z12.s, z12.s, z22.s
    fmul z13.s, z13.s, z22.s
    fmul z14.s, z14.s, z22.s
    fmul z15.s, z15.s, z22.s
    fmul z8.s, z8.s, z22.s
    fmul z9.s, z9.s, z22.s
    fmul z10.s, z10.s, z22.s
    fmul z11.s, z11.s, z22.s
    KAI_ASM_INST(0xc0046c00)  // mova za.d[x11, #0], { z0.d-z3.d }
    KAI_ASM_INST(0xc0046d81)  // mova za.d[x11, #1], { z12.d-z15.d }
    KAI_ASM_INST(0xc0046d02)  // mova za.d[x11, #2], { z8.d-z11.d }
    b label_22
KAI_ASM_LABEL(label_21)  // Width 3: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_22)  // Width 3: setup done
    cmp x3, #0x8
    ble label_24
KAI_ASM_LABEL(label_23)  // Width 3: Multiply loop: Main loop head
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    sub x3, x3, #0x8
    ld1rqh { z7.h }, p0/Z, [x4]
    cmp x3, #0x8
    add x4, x4, #0x10
    KAI_ASM_INST(0xa041a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc157f188)  // fdot za.s[x11, 0], { z12.h-z15.h }, z7.h[0]
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc157f109)  // fdot za.s[x11, 1], { z8.h-z11.h }, z7.h[0]
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc157f00a)  // fdot za.s[x11, 2], { z0.h-z3.h }, z7.h[0]
    KAI_ASM_INST(0xa042a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc157f688)  // fdot za.s[x11, 0], { z20.h-z23.h }, z7.h[1]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc157f589)  // fdot za.s[x11, 1], { z12.h-z15.h }, z7.h[1]
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc157f40a)  // fdot za.s[x11, 2], { z0.h-z3.h }, z7.h[1]
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc157fb08)  // fdot za.s[x11, 0], { z24.h-z27.h }, z7.h[2]
    KAI_ASM_INST(0xa042a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc157fb89)  // fdot za.s[x11, 1], { z28.h-z31.h }, z7.h[2]
    KAI_ASM_INST(0xc157f98a)  // fdot za.s[x11, 2], { z12.h-z15.h }, z7.h[2]
    KAI_ASM_INST(0xc157fc08)  // fdot za.s[x11, 0], { z0.h-z3.h }, z7.h[3]
    KAI_ASM_INST(0xc157fe09)  // fdot za.s[x11, 1], { z16.h-z19.h }, z7.h[3]
    KAI_ASM_INST(0xc157fd0a)  // fdot za.s[x11, 2], { z8.h-z11.h }, z7.h[3]
    bgt label_23
KAI_ASM_LABEL(label_24)  // Width 3: Multiply loop: Single iteration only
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    ld1rqh { z3.h }, p0/Z, [x4]
    KAI_ASM_INST(0xa041a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f208)  // fdot za.s[x11, 0], { z16.h-z19.h }, z3.h[0]
    KAI_ASM_INST(0xc153f109)  // fdot za.s[x11, 1], { z8.h-z11.h }, z3.h[0]
    KAI_ASM_INST(0xc153f08a)  // fdot za.s[x11, 2], { z4.h-z7.h }, z3.h[0]
    ble label_25
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f508)  // fdot za.s[x11, 0], { z8.h-z11.h }, z3.h[1]
    KAI_ASM_INST(0xc153f489)  // fdot za.s[x11, 1], { z4.h-z7.h }, z3.h[1]
    KAI_ASM_INST(0xc153f68a)  // fdot za.s[x11, 2], { z20.h-z23.h }, z3.h[1]
    ble label_25
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153fb08)  // fdot za.s[x11, 0], { z24.h-z27.h }, z3.h[2]
    KAI_ASM_INST(0xc153f889)  // fdot za.s[x11, 1], { z4.h-z7.h }, z3.h[2]
    KAI_ASM_INST(0xc153fa8a)  // fdot za.s[x11, 2], { z20.h-z23.h }, z3.h[2]
    ble label_25
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xc153ff08)  // fdot za.s[x11, 0], { z24.h-z27.h }, z3.h[3]
    KAI_ASM_INST(0xc153fd89)  // fdot za.s[x11, 1], { z12.h-z15.h }, z3.h[3]
    KAI_ASM_INST(0xc153fe0a)  // fdot za.s[x11, 2], { z16.h-z19.h }, z3.h[3]
KAI_ASM_LABEL(label_25)  // Width 3: Multiply loop: multiply skip
    tbz x8, #1, label_26
    add x2, x0, #0x90
    KAI_ASM_INST(0xc0066c18)  // mova { z24.d-z27.d }, za.d[x11, #0]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c452)  // ld1rw { z18.s }, p1/Z, [x2]
    KAI_ASM_INST(0xc0066c24)  // mova { z4.d-z7.d }, za.d[x11, #1]
    add x0, x0, #0xac
    KAI_ASM_INST(0xc0066c40)  // mova { z0.d-z3.d }, za.d[x11, #2]
    KAI_ASM_INST(0x84c0a431)  // ld1rh { z17.h }, p1/Z, [x1]
    KAI_ASM_INST(0x84c0a410)  // ld1rh { z16.h }, p1/Z, [x0]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc120e30a)  // fcvt z10.h, { z24.s-z25.s }
    KAI_ASM_INST(0xc120e34b)  // fcvt z11.h, { z26.s-z27.s }
    KAI_ASM_INST(0xc120e08c)  // fcvt z12.h, { z4.s-z5.s }
    KAI_ASM_INST(0xc120e0cd)  // fcvt z13.h, { z6.s-z7.s }
    KAI_ASM_INST(0xc120e00e)  // fcvt z14.h, { z0.s-z1.s }
    KAI_ASM_INST(0xc120e04f)  // fcvt z15.h, { z2.s-z3.s }
    mov z18.h, z18.h[0]
    fmul z10.h, z10.h, z18.h
    fmul z11.h, z11.h, z18.h
    fmul z12.h, z12.h, z18.h
    fmul z13.h, z13.h, z18.h
    fmul z14.h, z14.h, z18.h
    fmul z15.h, z15.h, z18.h
    KAI_ASM_INST(0xc170c22a)  // fclamp { z10.h-z11.h }, z17.h, z16.h
    KAI_ASM_INST(0xc170c22c)  // fclamp { z12.h-z13.h }, z17.h, z16.h
    KAI_ASM_INST(0xc170c22e)  // fclamp { z14.h-z15.h }, z17.h, z16.h
    KAI_ASM_INST(0xa06024ca)  // st1h { z10.h-z11.h }, pn9.b, [x6]
    KAI_ASM_INST(0xa06124cc)  // st1h { z12.h-z13.h }, pn9.b, [x6, #0x2, MUL VL]
    KAI_ASM_INST(0xa06220ce)  // st1h { z14.h-z15.h }, p8, [x6, #0x4, MUL VL]
    b label_27
KAI_ASM_LABEL(label_26)  // Width 3: No activation
    KAI_ASM_INST(0xc0066c04)  // mova { z4.d-z7.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc0066c20)  // mova { z0.d-z3.d }, za.d[x11, #1]
    KAI_ASM_INST(0xc0066c48)  // mova { z8.d-z11.d }, za.d[x11, #2]
    KAI_ASM_INST(0xc120e091)  // fcvt z17.h, { z4.s-z5.s }
    KAI_ASM_INST(0xc120e0d9)  // fcvt z25.h, { z6.s-z7.s }
    KAI_ASM_INST(0xa16024d1)  // st1h { z17.h, z25.h }, pn9.b, [x6]
    KAI_ASM_INST(0xc120e011)  // fcvt z17.h, { z0.s-z1.s }
    KAI_ASM_INST(0xc120e059)  // fcvt z25.h, { z2.s-z3.s }
    KAI_ASM_INST(0xa16124d1)  // st1h { z17.h, z25.h }, pn9.b, [x6, #0x2, MUL VL]
    KAI_ASM_INST(0xc120e111)  // fcvt z17.h, { z8.s-z9.s }
    KAI_ASM_INST(0xc120e159)  // fcvt z25.h, { z10.s-z11.s }
    KAI_ASM_INST(0xa16220d1)  // st1h { z17.h, z25.h }, p8, [x6, #0x4, MUL VL]
KAI_ASM_LABEL(label_27)  // Width 3: Output done
    b label_36
KAI_ASM_LABEL(label_28)  // Width 4
    ldr x4, [x0, #0x20]
    mov x1, #0x3
    lsl x2, x9, #0x1
    msub x1, x15, x1, x13
    mov x3, x9
    KAI_ASM_INST(0x256147f0)  // whilelt p8.h, XZR, x1, VLx2
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_29
    KAI_ASM_INST(0xa14320a7)  // ld1h { z7.h, z15.h }, p8.h/Z, [x5, #0x6, MUL VL]
    addvl x2, x5, #4
    add x1, x0, #0x94
    ld1h { z24.s }, p1/Z, [x5]
    ld1h { z25.s }, p1/Z, [x5, #1, MUL VL]
    fcvt z19.s, p1/m, z7.h
    KAI_ASM_INST(0x6489a4f2)  // fcvtlt z18.s, p1/m, z7.h
    ld1h { z26.s }, p1/Z, [x5, #2, MUL VL]
    fcvt z17.s, p1/m, z15.h
    KAI_ASM_INST(0x6489a5f0)  // fcvtlt z16.s, p1/m, z15.h
    ld1h { z27.s }, p1/Z, [x5, #3, MUL VL]
    ld1h { z0.s }, p1/Z, [x5, #4, MUL VL]
    fcvt z24.s, p1/m, z24.h
    fcvt z25.s, p1/m, z25.h
    ld1h { z1.s }, p1/Z, [x5, #5, MUL VL]
    fcvt z26.s, p1/m, z26.h
    ld1h { z2.s }, p1/Z, [x5, #6, MUL VL]
    fcvt z27.s, p1/m, z27.h
    zip1 z12.s, z19.s, z18.s
    ld1h { z3.s }, p1/Z, [x5, #7, MUL VL]
    fcvt z0.s, p1/m, z0.h
    zip2 z13.s, z19.s, z18.s
    addvl x5, x5, #8
    ld1h { z4.s }, p1/Z, [x2]
    fcvt z1.s, p1/m, z1.h
    zip1 z14.s, z17.s, z16.s
    ld1h { z5.s }, p1/Z, [x2, #1, MUL VL]
    fcvt z2.s, p1/m, z2.h
    zip2 z15.s, z17.s, z16.s
    ld1h { z6.s }, p1/Z, [x2, #2, MUL VL]
    fcvt z3.s, p1/m, z3.h
    ld1h { z7.s }, p1/Z, [x2, #3, MUL VL]
    fcvt z4.s, p1/m, z4.h
    fcvt z5.s, p1/m, z5.h
    KAI_ASM_INST(0x8540c430)  // ld1rw { z16.s }, p1/Z, [x1]
    fcvt z6.s, p1/m, z6.h
    fcvt z7.s, p1/m, z7.h
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    fmul z0.s, z0.s, z16.s
    fmul z1.s, z1.s, z16.s
    fmul z2.s, z2.s, z16.s
    fmul z3.s, z3.s, z16.s
    fmul z4.s, z4.s, z16.s
    fmul z5.s, z5.s, z16.s
    fmul z6.s, z6.s, z16.s
    fmul z7.s, z7.s, z16.s
    KAI_ASM_INST(0xc0046f00)  // mova za.d[x11, #0], { z24.d-z27.d }
    fmul z12.s, z12.s, z16.s
    fmul z13.s, z13.s, z16.s
    fmul z14.s, z14.s, z16.s
    fmul z15.s, z15.s, z16.s
    KAI_ASM_INST(0xc0046c01)  // mova za.d[x11, #1], { z0.d-z3.d }
    KAI_ASM_INST(0xc0046c82)  // mova za.d[x11, #2], { z4.d-z7.d }
    KAI_ASM_INST(0xc0046d83)  // mova za.d[x11, #3], { z12.d-z15.d }
    b label_30
KAI_ASM_LABEL(label_29)  // Width 4: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_30)  // Width 4: setup done
    cmp x3, #0x8
    ble label_32
KAI_ASM_LABEL(label_31)  // Width 4: Multiply loop: Main loop head
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    sub x3, x3, #0x8
    ld1rqh { z7.h }, p0/Z, [x4]
    cmp x3, #0x8
    add x4, x4, #0x10
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc157f108)  // fdot za.s[x11, 0], { z8.h-z11.h }, z7.h[0]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc157f309)  // fdot za.s[x11, 1], { z24.h-z27.h }, z7.h[0]
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc157f18a)  // fdot za.s[x11, 2], { z12.h-z15.h }, z7.h[0]
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc157f28b)  // fdot za.s[x11, 3], { z20.h-z23.h }, z7.h[0]
    KAI_ASM_INST(0xa042a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc157f788)  // fdot za.s[x11, 0], { z28.h-z31.h }, z7.h[1]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc157f589)  // fdot za.s[x11, 1], { z12.h-z15.h }, z7.h[1]
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc157f50a)  // fdot za.s[x11, 2], { z8.h-z11.h }, z7.h[1]
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc157f40b)  // fdot za.s[x11, 3], { z0.h-z3.h }, z7.h[1]
    KAI_ASM_INST(0xa042a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc157fa88)  // fdot za.s[x11, 0], { z20.h-z23.h }, z7.h[2]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc157f989)  // fdot za.s[x11, 1], { z12.h-z15.h }, z7.h[2]
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc157f80a)  // fdot za.s[x11, 2], { z0.h-z3.h }, z7.h[2]
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc157f90b)  // fdot za.s[x11, 3], { z8.h-z11.h }, z7.h[2]
    KAI_ASM_INST(0xa042a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc157ff08)  // fdot za.s[x11, 0], { z24.h-z27.h }, z7.h[3]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc157fd89)  // fdot za.s[x11, 1], { z12.h-z15.h }, z7.h[3]
    KAI_ASM_INST(0xc157fe8a)  // fdot za.s[x11, 2], { z20.h-z23.h }, z7.h[3]
    KAI_ASM_INST(0xc157fe0b)  // fdot za.s[x11, 3], { z16.h-z19.h }, z7.h[3]
    bgt label_31
KAI_ASM_LABEL(label_32)  // Width 4: Multiply loop: Single iteration only
    whilelt p0.h, XZR, x3
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    ld1rqh { z3.h }, p0/Z, [x4]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc153f388)  // fdot za.s[x11, 0], { z28.h-z31.h }, z3.h[0]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f089)  // fdot za.s[x11, 1], { z4.h-z7.h }, z3.h[0]
    KAI_ASM_INST(0xc153f18a)  // fdot za.s[x11, 2], { z12.h-z15.h }, z3.h[0]
    KAI_ASM_INST(0xc153f20b)  // fdot za.s[x11, 3], { z16.h-z19.h }, z3.h[0]
    ble label_33
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc153f488)  // fdot za.s[x11, 0], { z4.h-z7.h }, z3.h[1]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f509)  // fdot za.s[x11, 1], { z8.h-z11.h }, z3.h[1]
    KAI_ASM_INST(0xc153f58a)  // fdot za.s[x11, 2], { z12.h-z15.h }, z3.h[1]
    KAI_ASM_INST(0xc153f60b)  // fdot za.s[x11, 3], { z16.h-z19.h }, z3.h[1]
    ble label_33
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc153fb08)  // fdot za.s[x11, 0], { z24.h-z27.h }, z3.h[2]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f889)  // fdot za.s[x11, 1], { z4.h-z7.h }, z3.h[2]
    KAI_ASM_INST(0xc153f90a)  // fdot za.s[x11, 2], { z8.h-z11.h }, z3.h[2]
    KAI_ASM_INST(0xc153fb8b)  // fdot za.s[x11, 3], { z28.h-z31.h }, z3.h[2]
    ble label_33
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc153fc88)  // fdot za.s[x11, 0], { z4.h-z7.h }, z3.h[3]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153fe09)  // fdot za.s[x11, 1], { z16.h-z19.h }, z3.h[3]
    KAI_ASM_INST(0xc153fd8a)  // fdot za.s[x11, 2], { z12.h-z15.h }, z3.h[3]
    KAI_ASM_INST(0xc153fe8b)  // fdot za.s[x11, 3], { z20.h-z23.h }, z3.h[3]
KAI_ASM_LABEL(label_33)  // Width 4: Multiply loop: multiply skip
    tbz x8, #1, label_34
    add x1, x0, #0x90
    KAI_ASM_INST(0xc0066c18)  // mova { z24.d-z27.d }, za.d[x11, #0]
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c432)  // ld1rw { z18.s }, p1/Z, [x1]
    KAI_ASM_INST(0xc0066c24)  // mova { z4.d-z7.d }, za.d[x11, #1]
    add x1, x0, #0xac
    KAI_ASM_INST(0xc0066c4c)  // mova { z12.d-z15.d }, za.d[x11, #2]
    KAI_ASM_INST(0x84c0a451)  // ld1rh { z17.h }, p1/Z, [x2]
    KAI_ASM_INST(0xc0066c60)  // mova { z0.d-z3.d }, za.d[x11, #3]
    KAI_ASM_INST(0x84c0a430)  // ld1rh { z16.h }, p1/Z, [x1]
    fcvt z18.h, p1/m, z18.s
    KAI_ASM_INST(0xc120e308)  // fcvt z8.h, { z24.s-z25.s }
    KAI_ASM_INST(0xc120e349)  // fcvt z9.h, { z26.s-z27.s }
    KAI_ASM_INST(0xc120e08a)  // fcvt z10.h, { z4.s-z5.s }
    KAI_ASM_INST(0xc120e0cb)  // fcvt z11.h, { z6.s-z7.s }
    KAI_ASM_INST(0xc120e18c)  // fcvt z12.h, { z12.s-z13.s }
    KAI_ASM_INST(0xc120e1cd)  // fcvt z13.h, { z14.s-z15.s }
    KAI_ASM_INST(0xc120e00e)  // fcvt z14.h, { z0.s-z1.s }
    KAI_ASM_INST(0xc120e04f)  // fcvt z15.h, { z2.s-z3.s }
    mov z18.h, z18.h[0]
    fmul z8.h, z8.h, z18.h
    fmul z9.h, z9.h, z18.h
    fmul z10.h, z10.h, z18.h
    fmul z11.h, z11.h, z18.h
    fmul z12.h, z12.h, z18.h
    fmul z13.h, z13.h, z18.h
    fmul z14.h, z14.h, z18.h
    fmul z15.h, z15.h, z18.h
    KAI_ASM_INST(0xc170c228)  // fclamp { z8.h-z9.h }, z17.h, z16.h
    KAI_ASM_INST(0xc170c22a)  // fclamp { z10.h-z11.h }, z17.h, z16.h
    KAI_ASM_INST(0xc170c22c)  // fclamp { z12.h-z13.h }, z17.h, z16.h
    KAI_ASM_INST(0xc170c22e)  // fclamp { z14.h-z15.h }, z17.h, z16.h
    KAI_ASM_INST(0xa06024c8)  // st1h { z8.h-z9.h }, pn9.b, [x6]
    KAI_ASM_INST(0xa06124ca)  // st1h { z10.h-z11.h }, pn9.b, [x6, #0x2, MUL VL]
    KAI_ASM_INST(0xa06224cc)  // st1h { z12.h-z13.h }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xa06320ce)  // st1h { z14.h-z15.h }, p8, [x6, #0x6, MUL VL]
    addvl x6, x6, #8
    b label_35
KAI_ASM_LABEL(label_34)  // Width 4: No activation
    KAI_ASM_INST(0xc0066c0c)  // mova { z12.d-z15.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc0066c38)  // mova { z24.d-z27.d }, za.d[x11, #1]
    KAI_ASM_INST(0xc0066c40)  // mova { z0.d-z3.d }, za.d[x11, #2]
    KAI_ASM_INST(0xc0066c7c)  // mova { z28.d-z31.d }, za.d[x11, #3]
    KAI_ASM_INST(0xc120e187)  // fcvt z7.h, { z12.s-z13.s }
    KAI_ASM_INST(0xc120e1cf)  // fcvt z15.h, { z14.s-z15.s }
    KAI_ASM_INST(0xa16024c7)  // st1h { z7.h, z15.h }, pn9.b, [x6]
    KAI_ASM_INST(0xc120e307)  // fcvt z7.h, { z24.s-z25.s }
    KAI_ASM_INST(0xc120e34f)  // fcvt z15.h, { z26.s-z27.s }
    KAI_ASM_INST(0xa16124c7)  // st1h { z7.h, z15.h }, pn9.b, [x6, #0x2, MUL VL]
    KAI_ASM_INST(0xc120e00e)  // fcvt z14.h, { z0.s-z1.s }
    KAI_ASM_INST(0xc120e04f)  // fcvt z15.h, { z2.s-z3.s }
    KAI_ASM_INST(0xa06224ce)  // st1h { z14.h-z15.h }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xc120e393)  // fcvt z19.h, { z28.s-z29.s }
    KAI_ASM_INST(0xc120e3db)  // fcvt z27.h, { z30.s-z31.s }
    KAI_ASM_INST(0xa16320d3)  // st1h { z19.h, z27.h }, p8, [x6, #0x6, MUL VL]
    addvl x6, x6, #8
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_gemv_fp16fp32fp16_dot_16VL)

    KAI_ASM_END
