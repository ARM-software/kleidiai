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

    KAI_ASM_CODE(sme2_gemv_fp32bf16fp32_dot_16VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_gemv_fp32bf16fp32_dot_16VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_gemv_fp32bf16fp32_dot_16VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_gemv_fp32bf16fp32_dot_16VL)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x6, #0xff800000
    ldr x1, [x0, #0x40]
    cntw x16, ALL, MUL #4
    mov x15, #0x7f800000
    ldr x14, [x0, #0x8]
    mov x13, #0x3f800000
    mov x11, #0
    ldr w2, [x0, #0x94]
    mov x12, #0x4
    ptrue p2.b
    cmp x1, #0
    ldr w1, [x0, #0xa8]
    mov x5, #0x1
    add x10, x14, x16
    ldr w4, [x0, #0xac]
    csel x2, x2, XZR, EQ
    sub x10, x10, #0x1
    ldr w3, [x0, #0x90]
    tst w2, #0x7fffffff
    udiv x10, x10, x16
    ldr x9, [x0, #0x10]
    cset x8, NE
    cmp x1, x6
    ldr x7, [x0, #0x30]
    add x2, x10, #0x3
    cset x1, NE
    ldr x6, [x0, #0x50]
    cmp x4, x15
    and x2, x2, #0xfffffffffffffffc
    orr x8, x8, x1, LSL #1
    cset x1, NE
    cmp x3, x13
    mul x2, x2, x16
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
    lsl x2, x9, #0x2
    mov x1, x14
    mov x3, x9
    KAI_ASM_INST(0x25a167f0)  // whilelt p8.s, XZR, x1, VLx4
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_5
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040c0b4)  // ld1w { z20.s-z23.s }, p8.s/Z, [x5]
    KAI_ASM_INST(0x8540c82b)  // ld1rw { z11.s }, p2/Z, [x1]
    fmul z20.s, z20.s, z11.s
    fmul z21.s, z21.s, z11.s
    fmul z22.s, z22.s, z11.s
    fmul z23.s, z23.s, z11.s
    KAI_ASM_INST(0xc0046e80)  // mova za.d[x11, #0], { z20.d-z23.d }
    b label_6
KAI_ASM_LABEL(label_5)  // Width 1: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_6)  // Width 1: setup done
    cmp x3, #0x8
    ble label_8
KAI_ASM_LABEL(label_7)  // Width 1: Multiply loop: Main loop head
    whilelt p1.s, XZR, x3
    whilelt p0.s, x12, x3
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    ld1rqw { z7.s }, p1/Z, [x4]
    addvl x7, x7, #16
    sub x3, x3, #0x8
    ld1rqw { z30.s }, p0/Z, [x4, #16]
    cmp x3, #0x8
    add x4, x4, #0x20
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0x658aa8e7)  // bfcvt z7.h, p2/M, z7.s
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    KAI_ASM_INST(0x658aabde)  // bfcvt z30.h, p2/M, z30.s
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    addvl x7, x7, #16
    uzp1 z7.h, z7.h, z7.h
    uzp1 z30.h, z30.h, z30.h
    trn1 z7.d, z7.d, z30.d
    KAI_ASM_INST(0xc157f118)  // bfdot za.s[x11, 0], { z8.h-z11.h }, z7.h[0]
    KAI_ASM_INST(0xc157f698)  // bfdot za.s[x11, 0], { z20.h-z23.h }, z7.h[1]
    KAI_ASM_INST(0xc157f998)  // bfdot za.s[x11, 0], { z12.h-z15.h }, z7.h[2]
    KAI_ASM_INST(0xc157ff18)  // bfdot za.s[x11, 0], { z24.h-z27.h }, z7.h[3]
    bgt label_7
KAI_ASM_LABEL(label_8)  // Width 1: Multiply loop: Single iteration only
    whilelt p1.s, XZR, x3
    whilelt p0.s, x12, x3
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    ld1rqw { z12.s }, p1/Z, [x4]
    subs x3, x3, #0x2
    addvl x7, x7, #16
    ld1rqw { z9.s }, p0/Z, [x4, #16]
    KAI_ASM_INST(0x658aa98c)  // bfcvt z12.h, p2/M, z12.s
    KAI_ASM_INST(0x658aa929)  // bfcvt z9.h, p2/M, z9.s
    uzp1 z12.h, z12.h, z12.h
    uzp1 z9.h, z9.h, z9.h
    trn1 z12.d, z12.d, z9.d
    KAI_ASM_INST(0xc15cf298)  // bfdot za.s[x11, 0], { z20.h-z23.h }, z12.h[0]
    ble label_9
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15cf418)  // bfdot za.s[x11, 0], { z0.h-z3.h }, z12.h[1]
    ble label_9
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15cfa98)  // bfdot za.s[x11, 0], { z20.h-z23.h }, z12.h[2]
    ble label_9
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc15cfd18)  // bfdot za.s[x11, 0], { z8.h-z11.h }, z12.h[3]
KAI_ASM_LABEL(label_9)  // Width 1: Multiply loop: multiply skip
    tbz x8, #1, label_10
    add x2, x0, #0x90
    KAI_ASM_INST(0xc0066c18)  // mova { z24.d-z27.d }, za.d[x11, #0]
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c84b)  // ld1rw { z11.s }, p2/Z, [x2]
    add x0, x0, #0xac
    KAI_ASM_INST(0x8540c82a)  // ld1rw { z10.s }, p2/Z, [x1]
    KAI_ASM_INST(0x8540c81f)  // ld1rw { z31.s }, p2/Z, [x0]
    fmul z24.s, z24.s, z11.s
    fmul z25.s, z25.s, z11.s
    fmul z26.s, z26.s, z11.s
    fmul z27.s, z27.s, z11.s
    KAI_ASM_INST(0xc1bfc958)  // fclamp { z24.s-z27.s }, z10.s, z31.s
    KAI_ASM_INST(0xa060c0d8)  // st1w { z24.s-z27.s }, p8, [x6]
    b label_11
KAI_ASM_LABEL(label_10)  // Width 1: No activation
    KAI_ASM_INST(0xc0066c08)  // mova { z8.d-z11.d }, za.d[x11, #0]
    KAI_ASM_INST(0xa060c0c8)  // st1w { z8.s-z11.s }, p8, [x6]
KAI_ASM_LABEL(label_11)  // Width 1: Output done
    b label_36
KAI_ASM_LABEL(label_12)  // Width 2
    ldr x4, [x0, #0x20]
    lsl x2, x9, #0x2
    sub x1, x14, x16
    mov x3, x9
    KAI_ASM_INST(0x25a167f0)  // whilelt p8.s, XZR, x1, VLx4
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_13
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040c4a4)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x5]
    KAI_ASM_INST(0x8540c834)  // ld1rw { z20.s }, p2/Z, [x1]
    KAI_ASM_INST(0xa041c0a8)  // ld1w { z8.s-z11.s }, p8.s/Z, [x5, #0x4, MUL VL]
    fmul z4.s, z4.s, z20.s
    fmul z5.s, z5.s, z20.s
    fmul z6.s, z6.s, z20.s
    fmul z7.s, z7.s, z20.s
    fmul z8.s, z8.s, z20.s
    fmul z9.s, z9.s, z20.s
    fmul z10.s, z10.s, z20.s
    fmul z11.s, z11.s, z20.s
    KAI_ASM_INST(0xc0046c80)  // mova za.d[x11, #0], { z4.d-z7.d }
    KAI_ASM_INST(0xc0046d01)  // mova za.d[x11, #1], { z8.d-z11.d }
    b label_14
KAI_ASM_LABEL(label_13)  // Width 2: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_14)  // Width 2: setup done
    cmp x3, #0x8
    ble label_16
KAI_ASM_LABEL(label_15)  // Width 2: Multiply loop: Main loop head
    whilelt p1.s, XZR, x3
    whilelt p0.s, x12, x3
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    ld1rqw { z14.s }, p1/Z, [x4]
    sub x3, x3, #0x8
    ld1rqw { z12.s }, p0/Z, [x4, #16]
    cmp x3, #0x8
    add x4, x4, #0x20
    KAI_ASM_INST(0xa041a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0x658aa9ce)  // bfcvt z14.h, p2/M, z14.s
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0x658aa98c)  // bfcvt z12.h, p2/M, z12.s
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    uzp1 z14.h, z14.h, z14.h
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    uzp1 z12.h, z12.h, z12.h
    trn1 z14.d, z14.d, z12.d
    KAI_ASM_INST(0xc15ef318)  // bfdot za.s[x11, 0], { z24.h-z27.h }, z14.h[0]
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15ef019)  // bfdot za.s[x11, 1], { z0.h-z3.h }, z14.h[0]
    KAI_ASM_INST(0xc15ef698)  // bfdot za.s[x11, 0], { z20.h-z23.h }, z14.h[1]
    KAI_ASM_INST(0xc15ef619)  // bfdot za.s[x11, 1], { z16.h-z19.h }, z14.h[1]
    KAI_ASM_INST(0xc15ef898)  // bfdot za.s[x11, 0], { z4.h-z7.h }, z14.h[2]
    KAI_ASM_INST(0xc15efb99)  // bfdot za.s[x11, 1], { z28.h-z31.h }, z14.h[2]
    KAI_ASM_INST(0xc15efd18)  // bfdot za.s[x11, 0], { z8.h-z11.h }, z14.h[3]
    KAI_ASM_INST(0xc15eff19)  // bfdot za.s[x11, 1], { z24.h-z27.h }, z14.h[3]
    bgt label_15
KAI_ASM_LABEL(label_16)  // Width 2: Multiply loop: Single iteration only
    whilelt p1.s, XZR, x3
    whilelt p0.s, x12, x3
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    ld1rqw { z12.s }, p1/Z, [x4]
    subs x3, x3, #0x2
    ld1rqw { z21.s }, p0/Z, [x4, #16]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0x658aa98c)  // bfcvt z12.h, p2/M, z12.s
    KAI_ASM_INST(0x658aaab5)  // bfcvt z21.h, p2/M, z21.s
    uzp1 z12.h, z12.h, z12.h
    uzp1 z21.h, z21.h, z21.h
    trn1 z12.d, z12.d, z21.d
    KAI_ASM_INST(0xc15cf318)  // bfdot za.s[x11, 0], { z24.h-z27.h }, z12.h[0]
    KAI_ASM_INST(0xc15cf099)  // bfdot za.s[x11, 1], { z4.h-z7.h }, z12.h[0]
    ble label_17
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15cf798)  // bfdot za.s[x11, 0], { z28.h-z31.h }, z12.h[1]
    KAI_ASM_INST(0xc15cf719)  // bfdot za.s[x11, 1], { z24.h-z27.h }, z12.h[1]
    ble label_17
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15cf818)  // bfdot za.s[x11, 0], { z0.h-z3.h }, z12.h[2]
    KAI_ASM_INST(0xc15cfb99)  // bfdot za.s[x11, 1], { z28.h-z31.h }, z12.h[2]
    ble label_17
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc15cfe18)  // bfdot za.s[x11, 0], { z16.h-z19.h }, z12.h[3]
    KAI_ASM_INST(0xc15cff99)  // bfdot za.s[x11, 1], { z28.h-z31.h }, z12.h[3]
KAI_ASM_LABEL(label_17)  // Width 2: Multiply loop: multiply skip
    tbz x8, #1, label_18
    add x2, x0, #0x90
    KAI_ASM_INST(0xc0066c1c)  // mova { z28.d-z31.d }, za.d[x11, #0]
    add x1, x0, #0xa8
    KAI_ASM_INST(0xc0066c28)  // mova { z8.d-z11.d }, za.d[x11, #1]
    KAI_ASM_INST(0x8540c84c)  // ld1rw { z12.s }, p2/Z, [x2]
    add x0, x0, #0xac
    KAI_ASM_INST(0x8540c827)  // ld1rw { z7.s }, p2/Z, [x1]
    KAI_ASM_INST(0x8540c80f)  // ld1rw { z15.s }, p2/Z, [x0]
    fmul z28.s, z28.s, z12.s
    fmul z29.s, z29.s, z12.s
    fmul z30.s, z30.s, z12.s
    fmul z31.s, z31.s, z12.s
    fmul z8.s, z8.s, z12.s
    fmul z9.s, z9.s, z12.s
    fmul z10.s, z10.s, z12.s
    fmul z11.s, z11.s, z12.s
    KAI_ASM_INST(0xc1afc8fc)  // fclamp { z28.s-z31.s }, z7.s, z15.s
    KAI_ASM_INST(0xc1afc8e8)  // fclamp { z8.s-z11.s }, z7.s, z15.s
    KAI_ASM_INST(0xa060c4dc)  // st1w { z28.s-z31.s }, pn9.b, [x6]
    KAI_ASM_INST(0xa061c0c8)  // st1w { z8.s-z11.s }, p8, [x6, #0x4, MUL VL]
    b label_19
KAI_ASM_LABEL(label_18)  // Width 2: No activation
    KAI_ASM_INST(0xc0066c00)  // mova { z0.d-z3.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc0066c2c)  // mova { z12.d-z15.d }, za.d[x11, #1]
    KAI_ASM_INST(0xa060c4c0)  // st1w { z0.s-z3.s }, pn9.b, [x6]
    KAI_ASM_INST(0xa061c0cc)  // st1w { z12.s-z15.s }, p8, [x6, #0x4, MUL VL]
KAI_ASM_LABEL(label_19)  // Width 2: Output done
    b label_36
KAI_ASM_LABEL(label_20)  // Width 3
    ldr x4, [x0, #0x20]
    mov x1, #0x2
    lsl x2, x9, #0x2
    msub x1, x16, x1, x14
    mov x3, x9
    KAI_ASM_INST(0x25a167f0)  // whilelt p8.s, XZR, x1, VLx4
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_21
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040c4b0)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x5]
    KAI_ASM_INST(0x8540c839)  // ld1rw { z25.s }, p2/Z, [x1]
    KAI_ASM_INST(0xa041c4a4)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c0bc)  // ld1w { z28.s-z31.s }, p8.s/Z, [x5, #0x8, MUL VL]
    fmul z16.s, z16.s, z25.s
    fmul z17.s, z17.s, z25.s
    fmul z18.s, z18.s, z25.s
    fmul z19.s, z19.s, z25.s
    fmul z4.s, z4.s, z25.s
    fmul z5.s, z5.s, z25.s
    fmul z6.s, z6.s, z25.s
    fmul z7.s, z7.s, z25.s
    fmul z28.s, z28.s, z25.s
    fmul z29.s, z29.s, z25.s
    fmul z30.s, z30.s, z25.s
    fmul z31.s, z31.s, z25.s
    KAI_ASM_INST(0xc0046e00)  // mova za.d[x11, #0], { z16.d-z19.d }
    KAI_ASM_INST(0xc0046c81)  // mova za.d[x11, #1], { z4.d-z7.d }
    KAI_ASM_INST(0xc0046f82)  // mova za.d[x11, #2], { z28.d-z31.d }
    b label_22
KAI_ASM_LABEL(label_21)  // Width 3: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_22)  // Width 3: setup done
    cmp x3, #0x8
    ble label_24
KAI_ASM_LABEL(label_23)  // Width 3: Multiply loop: Main loop head
    whilelt p1.s, XZR, x3
    whilelt p0.s, x12, x3
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    ld1rqw { z1.s }, p1/Z, [x4]
    sub x3, x3, #0x8
    ld1rqw { z0.s }, p0/Z, [x4, #16]
    cmp x3, #0x8
    add x4, x4, #0x20
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0x658aa821)  // bfcvt z1.h, p2/M, z1.s
    KAI_ASM_INST(0xa042a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0x658aa800)  // bfcvt z0.h, p2/M, z0.s
    KAI_ASM_INST(0xa040a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    uzp1 z1.h, z1.h, z1.h
    KAI_ASM_INST(0xa040a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7]
    uzp1 z0.h, z0.h, z0.h
    trn1 z1.d, z1.d, z0.d
    KAI_ASM_INST(0xc151f218)  // bfdot za.s[x11, 0], { z16.h-z19.h }, z1.h[0]
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc151f099)  // bfdot za.s[x11, 1], { z4.h-z7.h }, z1.h[0]
    KAI_ASM_INST(0xa042a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc151f29a)  // bfdot za.s[x11, 2], { z20.h-z23.h }, z1.h[0]
    KAI_ASM_INST(0xa040a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc151f598)  // bfdot za.s[x11, 0], { z12.h-z15.h }, z1.h[1]
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc151f519)  // bfdot za.s[x11, 1], { z8.h-z11.h }, z1.h[1]
    KAI_ASM_INST(0xa042a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc151f71a)  // bfdot za.s[x11, 2], { z24.h-z27.h }, z1.h[1]
    KAI_ASM_INST(0xc151fb98)  // bfdot za.s[x11, 0], { z28.h-z31.h }, z1.h[2]
    KAI_ASM_INST(0xc151fa19)  // bfdot za.s[x11, 1], { z16.h-z19.h }, z1.h[2]
    KAI_ASM_INST(0xc151f89a)  // bfdot za.s[x11, 2], { z4.h-z7.h }, z1.h[2]
    KAI_ASM_INST(0xc151fe98)  // bfdot za.s[x11, 0], { z20.h-z23.h }, z1.h[3]
    KAI_ASM_INST(0xc151fd99)  // bfdot za.s[x11, 1], { z12.h-z15.h }, z1.h[3]
    KAI_ASM_INST(0xc151fd1a)  // bfdot za.s[x11, 2], { z8.h-z11.h }, z1.h[3]
    bgt label_23
KAI_ASM_LABEL(label_24)  // Width 3: Multiply loop: Single iteration only
    whilelt p1.s, XZR, x3
    whilelt p0.s, x12, x3
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    ld1rqw { z12.s }, p1/Z, [x4]
    subs x3, x3, #0x2
    ld1rqw { z23.s }, p0/Z, [x4, #16]
    KAI_ASM_INST(0xa041a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0x658aa98c)  // bfcvt z12.h, p2/M, z12.s
    KAI_ASM_INST(0xa042a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0x658aaaf7)  // bfcvt z23.h, p2/M, z23.s
    uzp1 z12.h, z12.h, z12.h
    uzp1 z23.h, z23.h, z23.h
    trn1 z12.d, z12.d, z23.d
    KAI_ASM_INST(0xc15cf018)  // bfdot za.s[x11, 0], { z0.h-z3.h }, z12.h[0]
    KAI_ASM_INST(0xc15cf319)  // bfdot za.s[x11, 1], { z24.h-z27.h }, z12.h[0]
    KAI_ASM_INST(0xc15cf39a)  // bfdot za.s[x11, 2], { z28.h-z31.h }, z12.h[0]
    ble label_25
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15cf418)  // bfdot za.s[x11, 0], { z0.h-z3.h }, z12.h[1]
    KAI_ASM_INST(0xc15cf519)  // bfdot za.s[x11, 1], { z8.h-z11.h }, z12.h[1]
    KAI_ASM_INST(0xc15cf71a)  // bfdot za.s[x11, 2], { z24.h-z27.h }, z12.h[1]
    ble label_25
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15cfb18)  // bfdot za.s[x11, 0], { z24.h-z27.h }, z12.h[2]
    KAI_ASM_INST(0xc15cfa19)  // bfdot za.s[x11, 1], { z16.h-z19.h }, z12.h[2]
    KAI_ASM_INST(0xc15cf89a)  // bfdot za.s[x11, 2], { z4.h-z7.h }, z12.h[2]
    ble label_25
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xc15cfe18)  // bfdot za.s[x11, 0], { z16.h-z19.h }, z12.h[3]
    KAI_ASM_INST(0xc15cff99)  // bfdot za.s[x11, 1], { z28.h-z31.h }, z12.h[3]
    KAI_ASM_INST(0xc15cfc9a)  // bfdot za.s[x11, 2], { z4.h-z7.h }, z12.h[3]
KAI_ASM_LABEL(label_25)  // Width 3: Multiply loop: multiply skip
    tbz x8, #1, label_26
    add x2, x0, #0x90
    KAI_ASM_INST(0xc0066c00)  // mova { z0.d-z3.d }, za.d[x11, #0]
    add x1, x0, #0xa8
    KAI_ASM_INST(0xc0066c2c)  // mova { z12.d-z15.d }, za.d[x11, #1]
    KAI_ASM_INST(0x8540c852)  // ld1rw { z18.s }, p2/Z, [x2]
    add x0, x0, #0xac
    KAI_ASM_INST(0xc0066c44)  // mova { z4.d-z7.d }, za.d[x11, #2]
    KAI_ASM_INST(0x8540c831)  // ld1rw { z17.s }, p2/Z, [x1]
    KAI_ASM_INST(0x8540c810)  // ld1rw { z16.s }, p2/Z, [x0]
    fmul z0.s, z0.s, z18.s
    fmul z1.s, z1.s, z18.s
    fmul z2.s, z2.s, z18.s
    fmul z3.s, z3.s, z18.s
    fmul z12.s, z12.s, z18.s
    fmul z13.s, z13.s, z18.s
    fmul z14.s, z14.s, z18.s
    fmul z15.s, z15.s, z18.s
    fmul z4.s, z4.s, z18.s
    fmul z5.s, z5.s, z18.s
    fmul z6.s, z6.s, z18.s
    fmul z7.s, z7.s, z18.s
    KAI_ASM_INST(0xc1b0ca20)  // fclamp { z0.s-z3.s }, z17.s, z16.s
    KAI_ASM_INST(0xc1b0ca2c)  // fclamp { z12.s-z15.s }, z17.s, z16.s
    KAI_ASM_INST(0xc1b0ca24)  // fclamp { z4.s-z7.s }, z17.s, z16.s
    KAI_ASM_INST(0xa060c4c0)  // st1w { z0.s-z3.s }, pn9.b, [x6]
    KAI_ASM_INST(0xa061c4cc)  // st1w { z12.s-z15.s }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xa062c0c4)  // st1w { z4.s-z7.s }, p8, [x6, #0x8, MUL VL]
    b label_27
KAI_ASM_LABEL(label_26)  // Width 3: No activation
    KAI_ASM_INST(0xc0066c0c)  // mova { z12.d-z15.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc0066c38)  // mova { z24.d-z27.d }, za.d[x11, #1]
    KAI_ASM_INST(0xc0066c50)  // mova { z16.d-z19.d }, za.d[x11, #2]
    KAI_ASM_INST(0xa060c4cc)  // st1w { z12.s-z15.s }, pn9.b, [x6]
    KAI_ASM_INST(0xa061c4d8)  // st1w { z24.s-z27.s }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xa062c0d0)  // st1w { z16.s-z19.s }, p8, [x6, #0x8, MUL VL]
KAI_ASM_LABEL(label_27)  // Width 3: Output done
    b label_36
KAI_ASM_LABEL(label_28)  // Width 4
    ldr x4, [x0, #0x20]
    mov x1, #0x3
    lsl x2, x9, #0x2
    msub x1, x16, x1, x14
    mov x3, x9
    KAI_ASM_INST(0x25a167f0)  // whilelt p8.s, XZR, x1, VLx4
    KAI_ASM_INST(0xf8a24898)  // rprfm pldmany, x2, [x4]
    cbz x5, label_29
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040c4a8)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x5]
    KAI_ASM_INST(0x8540c830)  // ld1rw { z16.s }, p2/Z, [x1]
    KAI_ASM_INST(0xa041c4b4)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c4ac)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x5, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c0b8)  // ld1w { z24.s-z27.s }, p8.s/Z, [x5, #0xc, MUL VL]
    fmul z8.s, z8.s, z16.s
    fmul z9.s, z9.s, z16.s
    addvl x5, x5, #16
    fmul z10.s, z10.s, z16.s
    fmul z11.s, z11.s, z16.s
    fmul z20.s, z20.s, z16.s
    fmul z21.s, z21.s, z16.s
    fmul z22.s, z22.s, z16.s
    fmul z23.s, z23.s, z16.s
    fmul z12.s, z12.s, z16.s
    fmul z13.s, z13.s, z16.s
    fmul z14.s, z14.s, z16.s
    fmul z15.s, z15.s, z16.s
    KAI_ASM_INST(0xc0046d00)  // mova za.d[x11, #0], { z8.d-z11.d }
    fmul z24.s, z24.s, z16.s
    fmul z25.s, z25.s, z16.s
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
    KAI_ASM_INST(0xc0046e81)  // mova za.d[x11, #1], { z20.d-z23.d }
    KAI_ASM_INST(0xc0046d82)  // mova za.d[x11, #2], { z12.d-z15.d }
    KAI_ASM_INST(0xc0046f03)  // mova za.d[x11, #3], { z24.d-z27.d }
    b label_30
KAI_ASM_LABEL(label_29)  // Width 4: no bias
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
KAI_ASM_LABEL(label_30)  // Width 4: setup done
    cmp x3, #0x8
    ble label_32
KAI_ASM_LABEL(label_31)  // Width 4: Multiply loop: Main loop head
    whilelt p1.s, XZR, x3
    whilelt p0.s, x12, x3
    KAI_ASM_INST(0xa040a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7]
    ld1rqw { z3.s }, p1/Z, [x4]
    sub x3, x3, #0x8
    ld1rqw { z0.s }, p0/Z, [x4, #16]
    cmp x3, #0x8
    add x4, x4, #0x20
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0x658aa863)  // bfcvt z3.h, p2/M, z3.s
    KAI_ASM_INST(0xa042a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0x658aa800)  // bfcvt z0.h, p2/M, z0.s
    KAI_ASM_INST(0xa043a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xa040a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    uzp1 z3.h, z3.h, z3.h
    KAI_ASM_INST(0xa042a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    uzp1 z0.h, z0.h, z0.h
    trn1 z3.d, z3.d, z0.d
    KAI_ASM_INST(0xc153f118)  // bfdot za.s[x11, 0], { z8.h-z11.h }, z3.h[0]
    KAI_ASM_INST(0xa043a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f219)  // bfdot za.s[x11, 1], { z16.h-z19.h }, z3.h[0]
    KAI_ASM_INST(0xa040a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc153f39a)  // bfdot za.s[x11, 2], { z28.h-z31.h }, z3.h[0]
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc153f29b)  // bfdot za.s[x11, 3], { z20.h-z23.h }, z3.h[0]
    KAI_ASM_INST(0xa042a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xc153f718)  // bfdot za.s[x11, 0], { z24.h-z27.h }, z3.h[1]
    KAI_ASM_INST(0xa043a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153f499)  // bfdot za.s[x11, 1], { z4.h-z7.h }, z3.h[1]
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xc153f59a)  // bfdot za.s[x11, 2], { z12.h-z15.h }, z3.h[1]
    KAI_ASM_INST(0xa041a4ed)  // ldnt1h { z12.h-z15.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc153f51b)  // bfdot za.s[x11, 3], { z8.h-z11.h }, z3.h[1]
    KAI_ASM_INST(0xa042a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xc153fa18)  // bfdot za.s[x11, 0], { z16.h-z19.h }, z3.h[2]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc153fb99)  // bfdot za.s[x11, 1], { z28.h-z31.h }, z3.h[2]
    KAI_ASM_INST(0xc153fa9a)  // bfdot za.s[x11, 2], { z20.h-z23.h }, z3.h[2]
    KAI_ASM_INST(0xc153fb1b)  // bfdot za.s[x11, 3], { z24.h-z27.h }, z3.h[2]
    KAI_ASM_INST(0xc153fc98)  // bfdot za.s[x11, 0], { z4.h-z7.h }, z3.h[3]
    KAI_ASM_INST(0xc153fd99)  // bfdot za.s[x11, 1], { z12.h-z15.h }, z3.h[3]
    KAI_ASM_INST(0xc153fd1a)  // bfdot za.s[x11, 2], { z8.h-z11.h }, z3.h[3]
    KAI_ASM_INST(0xc153fe1b)  // bfdot za.s[x11, 3], { z16.h-z19.h }, z3.h[3]
    bgt label_31
KAI_ASM_LABEL(label_32)  // Width 4: Multiply loop: Single iteration only
    whilelt p1.s, XZR, x3
    whilelt p0.s, x12, x3
    KAI_ASM_INST(0xa040a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7]
    ld1rqw { z12.s }, p1/Z, [x4]
    subs x3, x3, #0x2
    ld1rqw { z14.s }, p0/Z, [x4, #16]
    KAI_ASM_INST(0xa041a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0x658aa98c)  // bfcvt z12.h, p2/M, z12.s
    KAI_ASM_INST(0xa042a4f5)  // ldnt1h { z20.h-z23.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0x658aa9ce)  // bfcvt z14.h, p2/M, z14.s
    KAI_ASM_INST(0xa043a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    addvl x7, x7, #16
    uzp1 z12.h, z12.h, z12.h
    uzp1 z14.h, z14.h, z14.h
    trn1 z12.d, z12.d, z14.d
    KAI_ASM_INST(0xc15cf098)  // bfdot za.s[x11, 0], { z4.h-z7.h }, z12.h[0]
    KAI_ASM_INST(0xc15cf219)  // bfdot za.s[x11, 1], { z16.h-z19.h }, z12.h[0]
    KAI_ASM_INST(0xc15cf29a)  // bfdot za.s[x11, 2], { z20.h-z23.h }, z12.h[0]
    KAI_ASM_INST(0xc15cf01b)  // bfdot za.s[x11, 3], { z0.h-z3.h }, z12.h[0]
    ble label_33
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4e9)  // ldnt1h { z8.h-z11.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc15cf418)  // bfdot za.s[x11, 0], { z0.h-z3.h }, z12.h[1]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15cf499)  // bfdot za.s[x11, 1], { z4.h-z7.h }, z12.h[1]
    KAI_ASM_INST(0xc15cf51a)  // bfdot za.s[x11, 2], { z8.h-z11.h }, z12.h[1]
    KAI_ASM_INST(0xc15cf61b)  // bfdot za.s[x11, 3], { z16.h-z19.h }, z12.h[1]
    ble label_33
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    subs x3, x3, #0x2
    KAI_ASM_INST(0xa041a4fd)  // ldnt1h { z28.h-z31.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc15cf818)  // bfdot za.s[x11, 0], { z0.h-z3.h }, z12.h[2]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15cfb99)  // bfdot za.s[x11, 1], { z28.h-z31.h }, z12.h[2]
    KAI_ASM_INST(0xc15cf89a)  // bfdot za.s[x11, 2], { z4.h-z7.h }, z12.h[2]
    KAI_ASM_INST(0xc15cfa1b)  // bfdot za.s[x11, 3], { z16.h-z19.h }, z12.h[2]
    ble label_33
    KAI_ASM_INST(0xa040a4e1)  // ldnt1h { z0.h-z3.h }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa041a4e5)  // ldnt1h { z4.h-z7.h }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa042a4f1)  // ldnt1h { z16.h-z19.h }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa043a4f9)  // ldnt1h { z24.h-z27.h }, pn9.b/Z, [x7, #0xc, MUL VL]
    KAI_ASM_INST(0xc15cfc18)  // bfdot za.s[x11, 0], { z0.h-z3.h }, z12.h[3]
    addvl x7, x7, #16
    KAI_ASM_INST(0xc15cfc99)  // bfdot za.s[x11, 1], { z4.h-z7.h }, z12.h[3]
    KAI_ASM_INST(0xc15cfe1a)  // bfdot za.s[x11, 2], { z16.h-z19.h }, z12.h[3]
    KAI_ASM_INST(0xc15cff1b)  // bfdot za.s[x11, 3], { z24.h-z27.h }, z12.h[3]
KAI_ASM_LABEL(label_33)  // Width 4: Multiply loop: multiply skip
    tbz x8, #1, label_34
    add x1, x0, #0x90
    KAI_ASM_INST(0xc0066c18)  // mova { z24.d-z27.d }, za.d[x11, #0]
    add x2, x0, #0xa8
    KAI_ASM_INST(0xc0066c3c)  // mova { z28.d-z31.d }, za.d[x11, #1]
    KAI_ASM_INST(0x8540c832)  // ld1rw { z18.s }, p2/Z, [x1]
    add x1, x0, #0xac
    KAI_ASM_INST(0xc0066c44)  // mova { z4.d-z7.d }, za.d[x11, #2]
    KAI_ASM_INST(0x8540c851)  // ld1rw { z17.s }, p2/Z, [x2]
    KAI_ASM_INST(0xc0066c60)  // mova { z0.d-z3.d }, za.d[x11, #3]
    KAI_ASM_INST(0x8540c830)  // ld1rw { z16.s }, p2/Z, [x1]
    fmul z24.s, z24.s, z18.s
    fmul z25.s, z25.s, z18.s
    fmul z26.s, z26.s, z18.s
    fmul z27.s, z27.s, z18.s
    fmul z28.s, z28.s, z18.s
    fmul z29.s, z29.s, z18.s
    fmul z30.s, z30.s, z18.s
    fmul z31.s, z31.s, z18.s
    fmul z4.s, z4.s, z18.s
    fmul z5.s, z5.s, z18.s
    fmul z6.s, z6.s, z18.s
    fmul z7.s, z7.s, z18.s
    fmul z0.s, z0.s, z18.s
    fmul z1.s, z1.s, z18.s
    fmul z2.s, z2.s, z18.s
    fmul z3.s, z3.s, z18.s
    KAI_ASM_INST(0xc1b0ca38)  // fclamp { z24.s-z27.s }, z17.s, z16.s
    KAI_ASM_INST(0xc1b0ca3c)  // fclamp { z28.s-z31.s }, z17.s, z16.s
    KAI_ASM_INST(0xc1b0ca24)  // fclamp { z4.s-z7.s }, z17.s, z16.s
    KAI_ASM_INST(0xc1b0ca20)  // fclamp { z0.s-z3.s }, z17.s, z16.s
    KAI_ASM_INST(0xa060c4d8)  // st1w { z24.s-z27.s }, pn9.b, [x6]
    KAI_ASM_INST(0xa061c4dc)  // st1w { z28.s-z31.s }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xa062c4c4)  // st1w { z4.s-z7.s }, pn9.b, [x6, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c0c0)  // st1w { z0.s-z3.s }, p8, [x6, #0xc, MUL VL]
    addvl x6, x6, #16
    b label_35
KAI_ASM_LABEL(label_34)  // Width 4: No activation
    KAI_ASM_INST(0xc0066c00)  // mova { z0.d-z3.d }, za.d[x11, #0]
    KAI_ASM_INST(0xc0066c28)  // mova { z8.d-z11.d }, za.d[x11, #1]
    KAI_ASM_INST(0xc0066c4c)  // mova { z12.d-z15.d }, za.d[x11, #2]
    KAI_ASM_INST(0xc0066c78)  // mova { z24.d-z27.d }, za.d[x11, #3]
    KAI_ASM_INST(0xa060c4c0)  // st1w { z0.s-z3.s }, pn9.b, [x6]
    KAI_ASM_INST(0xa061c4c8)  // st1w { z8.s-z11.s }, pn9.b, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xa062c4cc)  // st1w { z12.s-z15.s }, pn9.b, [x6, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c0d8)  // st1w { z24.s-z27.s }, p8, [x6, #0xc, MUL VL]
    addvl x6, x6, #16
KAI_ASM_LABEL(label_35)  // Width 4: Output done
    subs x10, x10, #0x4
    sub x14, x14, x16, LSL #2
    bgt label_4
KAI_ASM_LABEL(label_36)  // Exit
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sme2_gemv_fp32bf16fp32_dot_16VL)

    KAI_ASM_END
