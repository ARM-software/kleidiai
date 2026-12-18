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

    KAI_ASM_CODE(dwconv_clamp_qai8_qai8_qai8cxp4vsx1_i32_i32_i32_i32_f32_5x5_s1_4xc_sme2_dot)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_kernel_dwconv_clamp_qai8_qai8_qai8cxp4vsx1_i32_i32_i32_i32_f32_5x5_s1_4xc_sme2_dot)

KAI_ASM_FUNCTION_TYPE(kai_kernel_dwconv_clamp_qai8_qai8_qai8cxp4vsx1_i32_i32_i32_i32_f32_5x5_s1_4xc_sme2_dot)
KAI_ASM_FUNCTION_LABEL(kai_kernel_dwconv_clamp_qai8_qai8_qai8cxp4vsx1_i32_i32_i32_i32_f32_5x5_s1_4xc_sme2_dot)
    stp x19, x20, [sp, -144]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    stp x25, x26, [sp, 48]
    stp x27, x28, [sp, 64]
    stp d8, d9, [sp, 80]
    stp d10, d11, [sp, 96]
    stp d12, d13, [sp, 112]
    stp d14, d15, [sp, 128]
    KAI_ASM_INST(0xd503477f)  // SMSTART
    mov x8, SP
    ldr x16, [x0, #0x18]
    ptrue p2.b
    sub x4, x8, #0x8
    ldr x14, [x0, #0x10]
    mov x27, #0x8
    KAI_ASM_INST(0x84c0a878)  // ld1rh { z24.h }, p2/Z, [x3]
    and x4, x4, #-0x400
    ldr x15, [x0, #0x68]
    KAI_ASM_INST(0x25207812)  // ptrue pn10.b
    mov SP, x4
    KAI_ASM_INST(0x8541c860)  // ld1rw { z0.s }, p2/Z, [x3, #4]
    sub x27, x27, x16
    str x8, [SP]
    addvl SP, SP, #-30
    ldr x17, [x0, #0x60]
    neg z24.h, p2/M, z24.h
    KAI_ASM_INST(0x8546c875)  // ld1rw { z21.s }, p2/Z, [x3, #24]
    whilelt p1.s, XZR, x15
    whilelt p9.b, XZR, x27
    KAI_ASM_INST(0x8547c874)  // ld1rw { z20.s }, p2/Z, [x3, #28]
    whilelt p8.b, XZR, x14
    eor p8.b, p2/Z, p8.b, p9.b
    ldr x19, [x0, #0x70]
KAI_ASM_LABEL(label_1)  // Channel loop
    ldr x4, [x0, #0x30]
    mov z16.s, #0
    cbz x4, label_2
    ld1w { z16.s }, p1/Z, [x4, x17, LSL #2]
KAI_ASM_LABEL(label_2)  // Load bias: Done
    ldr x4, [x3, #0x10]
    mov z17.d, z16.d
    mov z28.h, #0
    ldr x21, [x0, #0x28]
    mov z10.h, #0
    cbz x4, label_3
    ld1w { z3.s }, p1/Z, [x4, x17, LSL #2]
    // Converts per-channel weight bias to zero point.
    neg z3.s, p1/M, z3.s
    KAI_ASM_INST(0x4530406a)  // sqxtnb z10.h, z3.s
    KAI_ASM_INST(0x4530446a)  // sqxtnt z10.h, z3.s
KAI_ASM_LABEL(label_3)  // Load per-channel wzp: NoWZP
    mov x6, x21
    incw x21
    ldr x20, [x0, #0x38]
    ld1sb { z15.s }, p2/Z, [x6]
    incw x6, ALL, MUL #5
    addvl x27, SP, #30
    ldr x5, [x3, #0x8]
    ld1sb { z3.s }, p2/Z, [x6]
    incw x6, ALL, MUL #5
    addvl x27, x27, #-6
    ldr x13, [x0, #0]
    ld1sb { z5.s }, p2/Z, [x6]
    incw x6, ALL, MUL #5
    sub x4, x20, #0x1
    ldr x11, [x0, #0x40]
    ld1sb { z14.s }, p2/Z, [x6]
    incw x6, ALL, MUL #5
    sub z15.h, z15.h, z10.h
    orr x8, x4, x2, LSL #16
    sub z3.h, z3.h, z10.h
    ld1sb { z26.s }, p2/Z, [x6]
    mov x7, x21
    incw x21
    sub z5.h, z5.h, z10.h
    orr x8, x15, x8, LSL #22
    mov x6, #0x8
    ld1w { z18.s }, p1/Z, [x5, x17, LSL #2]
    sub z14.h, z14.h, z10.h
    add x4, x14, x16
    lsl x5, x1, #0
    sub z26.h, z26.h, z10.h
    trn1 z11.h, z28.h, z15.h
    mov x10, #0
    mov x9, #0x8
    trn1 z30.h, z15.h, z3.h
    ld1sb { z13.s }, p2/Z, [x7]
    incw x7, ALL, MUL #5
    lsl x8, x8, #0
    trn1 z4.h, z3.h, z5.h
    ld1sb { z12.s }, p2/Z, [x7]
    incw x7, ALL, MUL #5
    sub x6, x6, x4
    trn1 z29.h, z5.h, z14.h
    ld1sb { z8.s }, p2/Z, [x7]
    incw x7, ALL, MUL #5
    madd x5, x5, x14, x13
    trn1 z14.h, z14.h, z26.h
    ld1sb { z1.s }, p2/Z, [x7]
    incw x7, ALL, MUL #5
    trn1 z19.h, z26.h, z28.h
    sub z13.h, z13.h, z10.h
    sub z12.h, z12.h, z10.h
    ld1sb { z2.s }, p2/Z, [x7]
    mov x4, x21
    sub z8.h, z8.h, z10.h
    st1h { z11.h }, p2, [x27]
    incw x21
    sub z1.h, z1.h, z10.h
    st1h { z30.h }, p2, [x27, #1, MUL VL]
    sub z2.h, z2.h, z10.h
    st1h { z4.h }, p2, [x27, #2, MUL VL]
    trn1 z5.h, z28.h, z13.h
    trn1 z26.h, z13.h, z12.h
    ld1sb { z27.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    trn1 z31.h, z12.h, z8.h
    ld1sb { z4.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    st1h { z29.h }, p2, [x27, #3, MUL VL]
    trn1 z23.h, z8.h, z1.h
    ld1sb { z29.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    st1h { z14.h }, p2, [x27, #4, MUL VL]
    trn1 z6.h, z1.h, z2.h
    ld1sb { z7.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    st1h { z19.h }, p2, [x27, #5, MUL VL]
    trn1 z13.h, z2.h, z28.h
    sub z27.h, z27.h, z10.h
    sub z4.h, z4.h, z10.h
    addvl x27, x27, #-6
    ld1sb { z25.s }, p2/Z, [x4]
    sub z29.h, z29.h, z10.h
    mov x4, x21
    st1h { z5.h }, p2, [x27]
    sub z7.h, z7.h, z10.h
    st1h { z26.h }, p2, [x27, #1, MUL VL]
    incw x21
    st1h { z31.h }, p2, [x27, #2, MUL VL]
    sub z25.h, z25.h, z10.h
    trn1 z8.h, z28.h, z27.h
    trn1 z2.h, z27.h, z4.h
    ld1sb { z1.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    trn1 z31.h, z4.h, z29.h
    st1h { z23.h }, p2, [x27, #3, MUL VL]
    ld1sb { z11.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    trn1 z14.h, z29.h, z7.h
    st1h { z6.h }, p2, [x27, #4, MUL VL]
    ld1sb { z26.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    st1h { z13.h }, p2, [x27, #5, MUL VL]
    addvl x27, x27, #-6
    trn1 z9.h, z7.h, z25.h
    ld1sb { z27.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    trn1 z30.h, z25.h, z28.h
    sub z1.h, z1.h, z10.h
    sub z11.h, z11.h, z10.h
    ld1sb { z23.s }, p2/Z, [x4]
    mov x4, x21
    sub z26.h, z26.h, z10.h
    st1h { z8.h }, p2, [x27]
    sub z27.h, z27.h, z10.h
    st1h { z2.h }, p2, [x27, #1, MUL VL]
    sub z23.h, z23.h, z10.h
    st1h { z31.h }, p2, [x27, #2, MUL VL]
    trn1 z3.h, z28.h, z1.h
    trn1 z5.h, z1.h, z11.h
    ld1sb { z29.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    trn1 z7.h, z11.h, z26.h
    ld1sb { z25.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    st1h { z14.h }, p2, [x27, #3, MUL VL]
    trn1 z19.h, z26.h, z27.h
    ld1sb { z8.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    st1h { z9.h }, p2, [x27, #4, MUL VL]
    trn1 z31.h, z27.h, z23.h
    ld1sb { z6.s }, p2/Z, [x4]
    incw x4, ALL, MUL #5
    st1h { z30.h }, p2, [x27, #5, MUL VL]
    trn1 z2.h, z23.h, z28.h
    ld1sb { z12.s }, p2/Z, [x4]
    sub z29.h, z29.h, z10.h
    addvl x27, x27, #-6
    sub z25.h, z25.h, z10.h
    sub z8.h, z8.h, z10.h
    st1h { z3.h }, p2, [x27]
    sub z6.h, z6.h, z10.h
    st1h { z5.h }, p2, [x27, #1, MUL VL]
    sub z12.h, z12.h, z10.h
    st1h { z7.h }, p2, [x27, #2, MUL VL]
    st1h { z19.h }, p2, [x27, #3, MUL VL]
    trn1 z11.h, z28.h, z29.h
    st1h { z31.h }, p2, [x27, #4, MUL VL]
    trn1 z15.h, z29.h, z25.h
    trn1 z3.h, z25.h, z8.h
    st1h { z2.h }, p2, [x27, #5, MUL VL]
    addvl x27, x27, #-6
    trn1 z8.h, z8.h, z6.h
    trn1 z7.h, z6.h, z12.h
    trn1 z10.h, z12.h, z28.h
    st1h { z11.h }, p2, [x27]
    st1h { z15.h }, p2, [x27, #1, MUL VL]
    st1h { z3.h }, p2, [x27, #2, MUL VL]
    st1h { z8.h }, p2, [x27, #3, MUL VL]
    st1h { z7.h }, p2, [x27, #4, MUL VL]
    st1h { z10.h }, p2, [x27, #5, MUL VL]
KAI_ASM_LABEL(label_4)  // Issue prefetches
    subs x6, x6, #0x1
    KAI_ASM_INST(0xf8a848bc)  // rprfm pldstrm, x8, [x5]
    add x5, x5, x2
    bgt label_4
    ldr x7, [x0, #0x48]
    lsl x5, x1, #0
    KAI_ASM_INST(0xc0044a00)  // mova za.d[x10, #0], { z16.d-z17.d }
    mov x6, #0x4
    ldr x4, [x0, #0x50]
    msub x13, x14, x5, x13
    KAI_ASM_INST(0xc0044a01)  // mova za.d[x10, #1], { z16.d-z17.d }
    ldr x5, [x0, #0x20]
    KAI_ASM_INST(0xc0044a02)  // mova za.d[x10, #2], { z16.d-z17.d }
    ldp x28, x27, [x7], #0x10
    KAI_ASM_INST(0xc0044a03)  // mova za.d[x10, #3], { z16.d-z17.d }
    ldp x26, x25, [x4], #0x10
    KAI_ASM_INST(0xc0044a04)  // mova za.d[x10, #4], { z16.d-z17.d }
    KAI_ASM_INST(0xc0044a05)  // mova za.d[x10, #5], { z16.d-z17.d }
    ldp x24, x23, [x7], #0x10
    KAI_ASM_INST(0xc0044a06)  // mova za.d[x10, #6], { z16.d-z17.d }
    ldp x22, x21, [x4], #0x10
    KAI_ASM_INST(0xc0044a07)  // mova za.d[x10, #7], { z16.d-z17.d }
    KAI_ASM_INST(0xc0042a00)  // mova za.d[x9, #0], { z16.d-z17.d }
    KAI_ASM_INST(0xc0042a01)  // mova za.d[x9, #1], { z16.d-z17.d }
    cbz x5, label_6
    cmp x5, x6
    csel x4, x5, x6, LT
    sub x5, x5, x4
    sub x6, x6, x4
    cbz x5, label_6
    KAI_ASM_INST(0xc006481c)  // mova { z28.d-z29.d }, za.d[x10, #0]
    sub x11, x11, x5
    KAI_ASM_INST(0xc006482c)  // mova { z12.d-z13.d }, za.d[x10, #1]
    scvtf z9.s, p2/m, z28.s
    scvtf z8.s, p2/m, z29.s
    scvtf z25.s, p2/m, z12.s
    scvtf z27.s, p2/m, z13.s
    fmul z9.s, z9.s, z18.s
    fmul z8.s, z8.s, z18.s
    fmul z25.s, z25.s, z18.s
    fmul z27.s, z27.s, z18.s
    frintn z9.s, p2/m, z9.s
    frintn z8.s, p2/m, z8.s
    frintn z25.s, p2/m, z25.s
    frintn z27.s, p2/m, z27.s
    fcvtzs z12.s, p2/m, z9.s
    fcvtzs z13.s, p2/m, z8.s
    fcvtzs z14.s, p2/m, z25.s
    fcvtzs z15.s, p2/m, z27.s
    KAI_ASM_INST(0xc1a0ab0c)  // add { z12.s-z15.s }, { z12.s-z15.s }, z0.s
    KAI_ASM_INST(0xc1b4ceac)  // sclamp { z12.s-z15.s }, z21.s, z20.s
KAI_ASM_LABEL(label_5)  // Left padding
    subs x5, x5, #0x1
    st1b { z12.s }, p1, [x28]
    add x28, x28, x26
    st1b { z14.s }, p1, [x27]
    add x27, x27, x25
    st1b { z13.s }, p1, [x24]
    add x24, x24, x22
    st1b { z15.s }, p1, [x23]
    add x23, x23, x21
    bgt label_5
KAI_ASM_LABEL(label_6)  // Left padding: End
    adds XZR, x14, x16
    bne label_13
    cbz x6, label_11
    cmp x6, #0x1
    sub x20, x20, x6
    beq label_10
    cmp x6, #0x2
    beq label_9
    cmp x6, #0x3
    beq label_8
    add x5, x13, x1
    ld1sb { z3.s }, p1/Z, [x13]
    addvl x4, SP, #24
    ld1sb { z2.s }, p1/Z, [x5]
    add x5, x5, x1
    add x13, x13, x2
    ld1sb { z12.s }, p1/Z, [x5]
    add x5, x5, x1
    ld1sb { z27.s }, p1/Z, [x5]
    add x5, x5, x1
    ld1sb { z22.s }, p1/Z, [x5]
    add x5, x5, x1
    trn1 z8.h, z3.h, z2.h
    ld1sb { z19.s }, p1/Z, [x5]
    add x5, x5, x1
    trn1 z9.h, z12.h, z27.h
    ld1sb { z27.s }, p1/Z, [x5]
    add x5, x5, x1
    KAI_ASM_INST(0xa0402882)  // ld1h { z2.h-z3.h }, pn10.b/Z, [x4]
    add z8.h, z8.h, z24.h
    trn1 z10.h, z22.h, z19.h
    ld1sb { z13.s }, p1/Z, [x5]
    KAI_ASM_INST(0xa0412886)  // ld1h { z6.h-z7.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    add z9.h, z9.h, z24.h
    KAI_ASM_INST(0xa0422884)  // ld1h { z4.h-z5.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    trn1 z11.h, z27.h, z13.h
    add z10.h, z10.h, z24.h
    KAI_ASM_INST(0xc1635508)  // sdot za.s[x10, 0], { z8.h-z9.h }, z3.h
    KAI_ASM_INST(0xc1625509)  // sdot za.s[x10, 1], { z8.h-z9.h }, z2.h
    add z11.h, z11.h, z24.h
    KAI_ASM_INST(0xc1675528)  // sdot za.s[x10, 0], { z9.h-z10.h }, z7.h
    KAI_ASM_INST(0xc1665529)  // sdot za.s[x10, 1], { z9.h-z10.h }, z6.h
    KAI_ASM_INST(0xc1655548)  // sdot za.s[x10, 0], { z10.h-z11.h }, z5.h
    KAI_ASM_INST(0xc1645549)  // sdot za.s[x10, 1], { z10.h-z11.h }, z4.h
KAI_ASM_LABEL(label_8)  // Unpadded: 3 priming loads
    add x6, x13, x1
    ld1sb { z1.s }, p1/Z, [x13]
    addvl x5, SP, #18
    ld1sb { z14.s }, p1/Z, [x6]
    add x6, x6, x1
    addvl x4, SP, #24
    ld1sb { z29.s }, p1/Z, [x6]
    add x6, x6, x1
    add x13, x13, x2
    ld1sb { z31.s }, p1/Z, [x6]
    add x6, x6, x1
    ld1sb { z8.s }, p1/Z, [x6]
    add x6, x6, x1
    trn1 z10.h, z1.h, z14.h
    ld1sb { z5.s }, p1/Z, [x6]
    add x6, x6, x1
    trn1 z11.h, z29.h, z31.h
    ld1sb { z23.s }, p1/Z, [x6]
    add x6, x6, x1
    KAI_ASM_INST(0xa04028a2)  // ld1h { z2.h-z3.h }, pn10.b/Z, [x5]
    add z10.h, z10.h, z24.h
    trn1 z12.h, z8.h, z5.h
    ld1sb { z7.s }, p1/Z, [x6]
    KAI_ASM_INST(0xa04128a4)  // ld1h { z4.h-z5.h }, pn10.b/Z, [x5, #0x2, MUL VL]
    add z11.h, z11.h, z24.h
    KAI_ASM_INST(0xa14228a6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x5, #0x4, MUL VL]
    trn1 z13.h, z23.h, z7.h
    add z12.h, z12.h, z24.h
    KAI_ASM_INST(0xc1635548)  // sdot za.s[x10, 0], { z10.h-z11.h }, z3.h
    KAI_ASM_INST(0xc1625549)  // sdot za.s[x10, 1], { z10.h-z11.h }, z2.h
    KAI_ASM_INST(0xa1402887)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x4]
    add z13.h, z13.h, z24.h
    KAI_ASM_INST(0xc16f554a)  // sdot za.s[x10, 2], { z10.h-z11.h }, z15.h
    KAI_ASM_INST(0xc167554b)  // sdot za.s[x10, 3], { z10.h-z11.h }, z7.h
    KAI_ASM_INST(0xc1655568)  // sdot za.s[x10, 0], { z11.h-z12.h }, z5.h
    KAI_ASM_INST(0xc1645569)  // sdot za.s[x10, 1], { z11.h-z12.h }, z4.h
    KAI_ASM_INST(0xa1412881)  // ld1h { z1.h, z9.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    KAI_ASM_INST(0xc169556a)  // sdot za.s[x10, 2], { z11.h-z12.h }, z9.h
    KAI_ASM_INST(0xc161556b)  // sdot za.s[x10, 3], { z11.h-z12.h }, z1.h
    KAI_ASM_INST(0xc16e5588)  // sdot za.s[x10, 0], { z12.h-z13.h }, z14.h
    KAI_ASM_INST(0xc1665589)  // sdot za.s[x10, 1], { z12.h-z13.h }, z6.h
    KAI_ASM_INST(0xa0422882)  // ld1h { z2.h-z3.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    KAI_ASM_INST(0xc163558a)  // sdot za.s[x10, 2], { z12.h-z13.h }, z3.h
    KAI_ASM_INST(0xc162558b)  // sdot za.s[x10, 3], { z12.h-z13.h }, z2.h
KAI_ASM_LABEL(label_9)  // Unpadded: 2 priming loads
    add x7, x13, x1
    ld1sb { z12.s }, p1/Z, [x13]
    addvl x6, SP, #12
    ld1sb { z5.s }, p1/Z, [x7]
    add x7, x7, x1
    addvl x5, SP, #18
    ld1sb { z13.s }, p1/Z, [x7]
    add x7, x7, x1
    addvl x4, SP, #24
    ld1sb { z8.s }, p1/Z, [x7]
    add x7, x7, x1
    add x13, x13, x2
    ld1sb { z7.s }, p1/Z, [x7]
    add x7, x7, x1
    trn1 z26.h, z12.h, z5.h
    ld1sb { z31.s }, p1/Z, [x7]
    add x7, x7, x1
    trn1 z27.h, z13.h, z8.h
    ld1sb { z15.s }, p1/Z, [x7]
    add x7, x7, x1
    KAI_ASM_INST(0xa14028c3)  // ld1h { z3.h, z11.h }, pn10.b/Z, [x6]
    add z26.h, z26.h, z24.h
    trn1 z28.h, z7.h, z31.h
    ld1sb { z29.s }, p1/Z, [x7]
    KAI_ASM_INST(0xa04128c6)  // ld1h { z6.h-z7.h }, pn10.b/Z, [x6, #0x2, MUL VL]
    add z27.h, z27.h, z24.h
    KAI_ASM_INST(0xa04228cc)  // ld1h { z12.h-z13.h }, pn10.b/Z, [x6, #0x4, MUL VL]
    trn1 z29.h, z15.h, z29.h
    add z28.h, z28.h, z24.h
    KAI_ASM_INST(0xc16b5748)  // sdot za.s[x10, 0], { z26.h-z27.h }, z11.h
    KAI_ASM_INST(0xc1635749)  // sdot za.s[x10, 1], { z26.h-z27.h }, z3.h
    KAI_ASM_INST(0xa14028a1)  // ld1h { z1.h, z9.h }, pn10.b/Z, [x5]
    add z29.h, z29.h, z24.h
    KAI_ASM_INST(0xc169574a)  // sdot za.s[x10, 2], { z26.h-z27.h }, z9.h
    KAI_ASM_INST(0xc161574b)  // sdot za.s[x10, 3], { z26.h-z27.h }, z1.h
    KAI_ASM_INST(0xa040288e)  // ld1h { z14.h-z15.h }, pn10.b/Z, [x4]
    KAI_ASM_INST(0xc1675768)  // sdot za.s[x10, 0], { z27.h-z28.h }, z7.h
    KAI_ASM_INST(0xc1665769)  // sdot za.s[x10, 1], { z27.h-z28.h }, z6.h
    KAI_ASM_INST(0xa04128a6)  // ld1h { z6.h-z7.h }, pn10.b/Z, [x5, #0x2, MUL VL]
    KAI_ASM_INST(0xc16f574c)  // sdot za.s[x10, 4], { z26.h-z27.h }, z15.h
    KAI_ASM_INST(0xc16e574d)  // sdot za.s[x10, 5], { z26.h-z27.h }, z14.h
    KAI_ASM_INST(0xc167576a)  // sdot za.s[x10, 2], { z27.h-z28.h }, z7.h
    KAI_ASM_INST(0xc166576b)  // sdot za.s[x10, 3], { z27.h-z28.h }, z6.h
    KAI_ASM_INST(0xa0412886)  // ld1h { z6.h-z7.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    KAI_ASM_INST(0xc16d5788)  // sdot za.s[x10, 0], { z28.h-z29.h }, z13.h
    KAI_ASM_INST(0xc16c5789)  // sdot za.s[x10, 1], { z28.h-z29.h }, z12.h
    KAI_ASM_INST(0xa14228a4)  // ld1h { z4.h, z12.h }, pn10.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xc167576c)  // sdot za.s[x10, 4], { z27.h-z28.h }, z7.h
    KAI_ASM_INST(0xc166576d)  // sdot za.s[x10, 5], { z27.h-z28.h }, z6.h
    KAI_ASM_INST(0xc16c578a)  // sdot za.s[x10, 2], { z28.h-z29.h }, z12.h
    KAI_ASM_INST(0xc164578b)  // sdot za.s[x10, 3], { z28.h-z29.h }, z4.h
    KAI_ASM_INST(0xa1422883)  // ld1h { z3.h, z11.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    KAI_ASM_INST(0xc16b578c)  // sdot za.s[x10, 4], { z28.h-z29.h }, z11.h
    KAI_ASM_INST(0xc163578d)  // sdot za.s[x10, 5], { z28.h-z29.h }, z3.h
KAI_ASM_LABEL(label_10)  // Unpadded: 1 priming loads
    add x8, x13, x1
    ld1sb { z13.s }, p1/Z, [x13]
    addvl x7, SP, #6
    ld1sb { z27.s }, p1/Z, [x8]
    add x8, x8, x1
    addvl x6, SP, #12
    ld1sb { z29.s }, p1/Z, [x8]
    add x8, x8, x1
    addvl x5, SP, #18
    ld1sb { z28.s }, p1/Z, [x8]
    add x8, x8, x1
    addvl x4, SP, #24
    ld1sb { z19.s }, p1/Z, [x8]
    add x8, x8, x1
    trn1 z26.h, z13.h, z27.h
    add x13, x13, x2
    ld1sb { z5.s }, p1/Z, [x8]
    add x8, x8, x1
    trn1 z27.h, z29.h, z28.h
    ld1sb { z25.s }, p1/Z, [x8]
    add x8, x8, x1
    KAI_ASM_INST(0xa14028e4)  // ld1h { z4.h, z12.h }, pn10.b/Z, [x7]
    add z26.h, z26.h, z24.h
    trn1 z28.h, z19.h, z5.h
    ld1sb { z6.s }, p1/Z, [x8]
    KAI_ASM_INST(0xa14128e1)  // ld1h { z1.h, z9.h }, pn10.b/Z, [x7, #0x2, MUL VL]
    add z27.h, z27.h, z24.h
    KAI_ASM_INST(0xa14228e2)  // ld1h { z2.h, z10.h }, pn10.b/Z, [x7, #0x4, MUL VL]
    trn1 z29.h, z25.h, z6.h
    add z28.h, z28.h, z24.h
    KAI_ASM_INST(0xc16c5748)  // sdot za.s[x10, 0], { z26.h-z27.h }, z12.h
    KAI_ASM_INST(0xc1645749)  // sdot za.s[x10, 1], { z26.h-z27.h }, z4.h
    KAI_ASM_INST(0xa04028c4)  // ld1h { z4.h-z5.h }, pn10.b/Z, [x6]
    add z29.h, z29.h, z24.h
    KAI_ASM_INST(0xc165574a)  // sdot za.s[x10, 2], { z26.h-z27.h }, z5.h
    KAI_ASM_INST(0xc164574b)  // sdot za.s[x10, 3], { z26.h-z27.h }, z4.h
    KAI_ASM_INST(0xa14028a6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x5]
    KAI_ASM_INST(0xc1695768)  // sdot za.s[x10, 0], { z27.h-z28.h }, z9.h
    KAI_ASM_INST(0xc1615769)  // sdot za.s[x10, 1], { z27.h-z28.h }, z1.h
    KAI_ASM_INST(0xa04128cc)  // ld1h { z12.h-z13.h }, pn10.b/Z, [x6, #0x2, MUL VL]
    KAI_ASM_INST(0xc16e574c)  // sdot za.s[x10, 4], { z26.h-z27.h }, z14.h
    KAI_ASM_INST(0xc166574d)  // sdot za.s[x10, 5], { z26.h-z27.h }, z6.h
    KAI_ASM_INST(0xa0402888)  // ld1h { z8.h-z9.h }, pn10.b/Z, [x4]
    KAI_ASM_INST(0xc16d576a)  // sdot za.s[x10, 2], { z27.h-z28.h }, z13.h
    KAI_ASM_INST(0xc16c576b)  // sdot za.s[x10, 3], { z27.h-z28.h }, z12.h
    KAI_ASM_INST(0xa04128a6)  // ld1h { z6.h-z7.h }, pn10.b/Z, [x5, #0x2, MUL VL]
    KAI_ASM_INST(0xc16a5788)  // sdot za.s[x10, 0], { z28.h-z29.h }, z10.h
    KAI_ASM_INST(0xc1625789)  // sdot za.s[x10, 1], { z28.h-z29.h }, z2.h
    KAI_ASM_INST(0xa14228c5)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xc169574e)  // sdot za.s[x10, 6], { z26.h-z27.h }, z9.h
    KAI_ASM_INST(0xc168574f)  // sdot za.s[x10, 7], { z26.h-z27.h }, z8.h
    KAI_ASM_INST(0xc167576c)  // sdot za.s[x10, 4], { z27.h-z28.h }, z7.h
    KAI_ASM_INST(0xc166576d)  // sdot za.s[x10, 5], { z27.h-z28.h }, z6.h
    KAI_ASM_INST(0xa1412886)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    KAI_ASM_INST(0xc16d578a)  // sdot za.s[x10, 2], { z28.h-z29.h }, z13.h
    KAI_ASM_INST(0xc165578b)  // sdot za.s[x10, 3], { z28.h-z29.h }, z5.h
    KAI_ASM_INST(0xa14228a5)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xc16e576e)  // sdot za.s[x10, 6], { z27.h-z28.h }, z14.h
    KAI_ASM_INST(0xc166576f)  // sdot za.s[x10, 7], { z27.h-z28.h }, z6.h
    KAI_ASM_INST(0xc16d578c)  // sdot za.s[x10, 4], { z28.h-z29.h }, z13.h
    KAI_ASM_INST(0xc165578d)  // sdot za.s[x10, 5], { z28.h-z29.h }, z5.h
    KAI_ASM_INST(0xa0422888)  // ld1h { z8.h-z9.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    KAI_ASM_INST(0xc169578e)  // sdot za.s[x10, 6], { z28.h-z29.h }, z9.h
    KAI_ASM_INST(0xc168578f)  // sdot za.s[x10, 7], { z28.h-z29.h }, z8.h
KAI_ASM_LABEL(label_11)  // Unpadded: 0 priming loads
    KAI_ASM_INST(0xa0402be6)  // ld1h { z6.h-z7.h }, pn10.b/Z, [SP]
    KAI_ASM_INST(0xa0412be4)  // ld1h { z4.h-z5.h }, pn10.b/Z, [SP, #0x2, MUL VL]
    KAI_ASM_INST(0xa0422be2)  // ld1h { z2.h-z3.h }, pn10.b/Z, [SP, #0x4, MUL VL]
    cbz x20, label_21
    add x4, x13, x1
    ld1sb { z22.s }, p1/Z, [x13]
    sub x20, x20, #0x1
    ld1sb { z29.s }, p1/Z, [x4]
    add x4, x4, x1
    sub x11, x11, #0x1
    ld1sb { z27.s }, p1/Z, [x4]
    add x4, x4, x1
    cmp x20, x11
    ld1sb { z30.s }, p1/Z, [x4]
    add x4, x4, x1
    csel x20, x20, x11, LT
    ld1sb { z31.s }, p1/Z, [x4]
    add x4, x4, x1
    trn1 z25.h, z22.h, z29.h
    add x13, x13, x2
    ld1sb { z1.s }, p1/Z, [x4]
    add x4, x4, x1
    sub x11, x11, x20
    ld1sb { z29.s }, p1/Z, [x4]
    add x4, x4, x1
    trn1 z26.h, z27.h, z30.h
    ld1sb { z10.s }, p1/Z, [x4]
    trn1 z27.h, z31.h, z1.h
    add z25.h, z25.h, z24.h
    trn1 z28.h, z29.h, z10.h
    add z26.h, z26.h, z24.h
    add z27.h, z27.h, z24.h
    add z28.h, z28.h, z24.h
    cbz x20, label_20
KAI_ASM_LABEL(label_12)  // Unpadded: Main loop
    addvl x8, SP, #6
    KAI_ASM_INST(0xc1675728)  // sdot za.s[x10, 0], { z25.h-z26.h }, z7.h
    addvl x7, SP, #12
    ld1sb { z29.s }, p1/Z, [x13]
    KAI_ASM_INST(0xc1665729)  // sdot za.s[x10, 1], { z25.h-z26.h }, z6.h
    KAI_ASM_INST(0xa0402908)  // ld1h { z8.h-z9.h }, pn10.b/Z, [x8]
    addvl x6, SP, #18
    addvl x5, SP, #24
    add x4, x13, x1
    subs x20, x20, #0x1
    ld1sb { z22.s }, p1/Z, [x4]
    add x4, x4, x1
    add x13, x13, x2
    KAI_ASM_INST(0xc169572a)  // sdot za.s[x10, 2], { z25.h-z26.h }, z9.h
    ld1sb { z19.s }, p1/Z, [x4]
    add x4, x4, x1
    KAI_ASM_INST(0xc168572b)  // sdot za.s[x10, 3], { z25.h-z26.h }, z8.h
    KAI_ASM_INST(0xa04028ec)  // ld1h { z12.h-z13.h }, pn10.b/Z, [x7]
    KAI_ASM_INST(0xc1655748)  // sdot za.s[x10, 0], { z26.h-z27.h }, z5.h
    ld1sb { z31.s }, p1/Z, [x4]
    add x4, x4, x1
    KAI_ASM_INST(0xc1645749)  // sdot za.s[x10, 1], { z26.h-z27.h }, z4.h
    KAI_ASM_INST(0xa041290a)  // ld1h { z10.h-z11.h }, pn10.b/Z, [x8, #0x2, MUL VL]
    KAI_ASM_INST(0xc16d572c)  // sdot za.s[x10, 4], { z25.h-z26.h }, z13.h
    ld1sb { z23.s }, p1/Z, [x4]
    add x4, x4, x1
    KAI_ASM_INST(0xc16c572d)  // sdot za.s[x10, 5], { z25.h-z26.h }, z12.h
    KAI_ASM_INST(0xa14028c5)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x6]
    KAI_ASM_INST(0xc16b574a)  // sdot za.s[x10, 2], { z26.h-z27.h }, z11.h
    ld1sb { z30.s }, p1/Z, [x4]
    add x4, x4, x1
    KAI_ASM_INST(0xc16a574b)  // sdot za.s[x10, 3], { z26.h-z27.h }, z10.h
    KAI_ASM_INST(0xa14128e6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x7, #0x2, MUL VL]
    KAI_ASM_INST(0xc1635768)  // sdot za.s[x10, 0], { z27.h-z28.h }, z3.h
    ld1sb { z1.s }, p1/Z, [x4]
    add x4, x4, x1
    KAI_ASM_INST(0xc1625769)  // sdot za.s[x10, 1], { z27.h-z28.h }, z2.h
    KAI_ASM_INST(0xa1422907)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x8, #0x4, MUL VL]
    KAI_ASM_INST(0xc16d572e)  // sdot za.s[x10, 6], { z25.h-z26.h }, z13.h
    ld1sb { z3.s }, p1/Z, [x4]
    KAI_ASM_INST(0xc165572f)  // sdot za.s[x10, 7], { z25.h-z26.h }, z5.h
    KAI_ASM_INST(0xa04028aa)  // ld1h { z10.h-z11.h }, pn10.b/Z, [x5]
    KAI_ASM_INST(0xc16e574c)  // sdot za.s[x10, 4], { z26.h-z27.h }, z14.h
    KAI_ASM_INST(0xc166574d)  // sdot za.s[x10, 5], { z26.h-z27.h }, z6.h
    KAI_ASM_INST(0xa14128c6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x6, #0x2, MUL VL]
    KAI_ASM_INST(0xc16f576a)  // sdot za.s[x10, 2], { z27.h-z28.h }, z15.h
    KAI_ASM_INST(0xc167576b)  // sdot za.s[x10, 3], { z27.h-z28.h }, z7.h
    KAI_ASM_INST(0xa14228e7)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc16e574e)  // sdot za.s[x10, 6], { z26.h-z27.h }, z14.h
    KAI_ASM_INST(0xc166574f)  // sdot za.s[x10, 7], { z26.h-z27.h }, z6.h
    KAI_ASM_INST(0xa14128a5)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x5, #0x2, MUL VL]
    KAI_ASM_INST(0xc16f576c)  // sdot za.s[x10, 4], { z27.h-z28.h }, z15.h
    KAI_ASM_INST(0xc167576d)  // sdot za.s[x10, 5], { z27.h-z28.h }, z7.h
    KAI_ASM_INST(0xa04228ce)  // ld1h { z14.h-z15.h }, pn10.b/Z, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xc16f576e)  // sdot za.s[x10, 6], { z27.h-z28.h }, z15.h
    KAI_ASM_INST(0xc16e576f)  // sdot za.s[x10, 7], { z27.h-z28.h }, z14.h
    KAI_ASM_INST(0xa04228a8)  // ld1h { z8.h-z9.h }, pn10.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xc16b3728)  // sdot za.s[x9, 0], { z25.h-z26.h }, z11.h
    KAI_ASM_INST(0xc16a3729)  // sdot za.s[x9, 1], { z25.h-z26.h }, z10.h
    trn1 z25.h, z29.h, z22.h
    KAI_ASM_INST(0xa0402be6)  // ld1h { z6.h-z7.h }, pn10.b/Z, [SP]
    KAI_ASM_INST(0xc16d3748)  // sdot za.s[x9, 0], { z26.h-z27.h }, z13.h
    KAI_ASM_INST(0xc1653749)  // sdot za.s[x9, 1], { z26.h-z27.h }, z5.h
    trn1 z26.h, z19.h, z31.h
    KAI_ASM_INST(0xa0412be4)  // ld1h { z4.h-z5.h }, pn10.b/Z, [SP, #0x2, MUL VL]
    add z25.h, z25.h, z24.h
    KAI_ASM_INST(0xc1693768)  // sdot za.s[x9, 0], { z27.h-z28.h }, z9.h
    KAI_ASM_INST(0xc1683769)  // sdot za.s[x9, 1], { z27.h-z28.h }, z8.h
    trn1 z27.h, z23.h, z30.h
    trn1 z28.h, z1.h, z3.h
    add x9, x9, #0x2
    KAI_ASM_INST(0xa0422be2)  // ld1h { z2.h-z3.h }, pn10.b/Z, [SP, #0x4, MUL VL]
    add z26.h, z26.h, z24.h
    KAI_ASM_INST(0xc006480a)  // mova { z10.d-z11.d }, za.d[x10, #0]
    add z27.h, z27.h, z24.h
    add z28.h, z28.h, z24.h
    KAI_ASM_INST(0xc0064836)  // mova { z22.d-z23.d }, za.d[x10, #1]
    add x10, x10, #0x2
    KAI_ASM_INST(0xc0042a00)  // mova za.d[x9, #0], { z16.d-z17.d }
    KAI_ASM_INST(0xc0042a01)  // mova za.d[x9, #1], { z16.d-z17.d }
    scvtf z19.s, p2/m, z10.s
    scvtf z11.s, p2/m, z11.s
    scvtf z9.s, p2/m, z22.s
    scvtf z30.s, p2/m, z23.s
    fmul z19.s, z19.s, z18.s
    fmul z11.s, z11.s, z18.s
    fmul z9.s, z9.s, z18.s
    fmul z30.s, z30.s, z18.s
    frintn z19.s, p2/m, z19.s
    frintn z11.s, p2/m, z11.s
    frintn z9.s, p2/m, z9.s
    frintn z30.s, p2/m, z30.s
    fcvtzs z12.s, p2/m, z19.s
    fcvtzs z13.s, p2/m, z11.s
    fcvtzs z14.s, p2/m, z9.s
    fcvtzs z15.s, p2/m, z30.s
    KAI_ASM_INST(0xc1a0ab0c)  // add { z12.s-z15.s }, { z12.s-z15.s }, z0.s
    KAI_ASM_INST(0xc1b4ceac)  // sclamp { z12.s-z15.s }, z21.s, z20.s
    st1b { z12.s }, p1, [x28]
    add x28, x28, x26
    st1b { z14.s }, p1, [x27]
    add x27, x27, x25
    st1b { z13.s }, p1, [x24]
    add x24, x24, x22
    st1b { z15.s }, p1, [x23]
    add x23, x23, x21
    bgt label_12
    b label_20
KAI_ASM_LABEL(label_13)  // Padded
    cbz x6, label_18
    cmp x6, #0x1
    sub x20, x20, x6
    beq label_17
    cmp x6, #0x2
    beq label_16
    cmp x6, #0x3
    beq label_15
    mov x12, #0
    add x5, x13, x1
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    addvl x4, SP, #24
    KAI_ASM_INST(0xa1402887)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x4]
    KAI_ASM_INST(0xa1412883)  // ld1h { z3.h, z11.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    ld1sb { z13.s }, p0/Z, [x13]
    add x13, x13, x2
    KAI_ASM_INST(0xa1422884)  // ld1h { z4.h, z12.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    add z13.h, p0/M, z13.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    ld1sb { z23.s }, p0/Z, [x5]
    add x5, x5, x1
    add z23.h, p0/M, z23.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    ld1sb { z31.s }, p0/Z, [x5]
    add x5, x5, x1
    trn1 z5.h, z13.h, z23.h
    add z31.h, p0/M, z31.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    mov x12, #0x4
    ld1sb { z29.s }, p0/Z, [x5]
    add x5, x5, x1
    add z29.h, p0/M, z29.h, z24.h
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    ld1sb { z1.s }, p0/Z, [x5]
    add x5, x5, x1
    trn1 z6.h, z31.h, z29.h
    add z1.h, p0/M, z1.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    KAI_ASM_INST(0xc16f54a8)  // sdot za.s[x10, 0], { z5.h-z6.h }, z15.h
    ld1sb { z13.s }, p0/Z, [x5]
    add x5, x5, x1
    KAI_ASM_INST(0xc16754a9)  // sdot za.s[x10, 1], { z5.h-z6.h }, z7.h
    add z13.h, p0/M, z13.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    ld1sb { z15.s }, p0/Z, [x5]
    add x5, x5, x1
    trn1 z7.h, z1.h, z13.h
    add z15.h, p0/M, z15.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    KAI_ASM_INST(0xc16b54c8)  // sdot za.s[x10, 0], { z6.h-z7.h }, z11.h
    ld1sb { z9.s }, p0/Z, [x5]
    KAI_ASM_INST(0xc16354c9)  // sdot za.s[x10, 1], { z6.h-z7.h }, z3.h
    add z9.h, p0/M, z9.h, z24.h
    trn1 z8.h, z15.h, z9.h
    KAI_ASM_INST(0xc16c54e8)  // sdot za.s[x10, 0], { z7.h-z8.h }, z12.h
    KAI_ASM_INST(0xc16454e9)  // sdot za.s[x10, 1], { z7.h-z8.h }, z4.h
KAI_ASM_LABEL(label_15)  // Padded: 3 priming loads
    mov x12, #0
    add x6, x13, x1
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    addvl x5, SP, #18
    KAI_ASM_INST(0xa14028a7)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x5]
    addvl x4, SP, #24
    KAI_ASM_INST(0xa14128a4)  // ld1h { z4.h, z12.h }, pn10.b/Z, [x5, #0x2, MUL VL]
    ld1sb { z22.s }, p0/Z, [x13]
    add x13, x13, x2
    KAI_ASM_INST(0xa14228a3)  // ld1h { z3.h, z11.h }, pn10.b/Z, [x5, #0x4, MUL VL]
    add z22.h, p0/M, z22.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    ld1sb { z8.s }, p0/Z, [x6]
    add x6, x6, x1
    add z8.h, p0/M, z8.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    ld1sb { z23.s }, p0/Z, [x6]
    add x6, x6, x1
    trn1 z5.h, z22.h, z8.h
    add z23.h, p0/M, z23.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    mov x12, #0x4
    ld1sb { z8.s }, p0/Z, [x6]
    add x6, x6, x1
    add z8.h, p0/M, z8.h, z24.h
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    ld1sb { z22.s }, p0/Z, [x6]
    add x6, x6, x1
    trn1 z6.h, z23.h, z8.h
    add z22.h, p0/M, z22.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    KAI_ASM_INST(0xc16f54a8)  // sdot za.s[x10, 0], { z5.h-z6.h }, z15.h
    ld1sb { z14.s }, p0/Z, [x6]
    add x6, x6, x1
    KAI_ASM_INST(0xc16754a9)  // sdot za.s[x10, 1], { z5.h-z6.h }, z7.h
    KAI_ASM_INST(0xa1402887)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x4]
    add z14.h, p0/M, z14.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    KAI_ASM_INST(0xc16f54aa)  // sdot za.s[x10, 2], { z5.h-z6.h }, z15.h
    KAI_ASM_INST(0xc16754ab)  // sdot za.s[x10, 3], { z5.h-z6.h }, z7.h
    ld1sb { z29.s }, p0/Z, [x6]
    add x6, x6, x1
    trn1 z7.h, z22.h, z14.h
    add z29.h, p0/M, z29.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    KAI_ASM_INST(0xc16c54c8)  // sdot za.s[x10, 0], { z6.h-z7.h }, z12.h
    ld1sb { z15.s }, p0/Z, [x6]
    KAI_ASM_INST(0xc16454c9)  // sdot za.s[x10, 1], { z6.h-z7.h }, z4.h
    KAI_ASM_INST(0xa1412884)  // ld1h { z4.h, z12.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    add z15.h, p0/M, z15.h, z24.h
    KAI_ASM_INST(0xc16c54ca)  // sdot za.s[x10, 2], { z6.h-z7.h }, z12.h
    KAI_ASM_INST(0xc16454cb)  // sdot za.s[x10, 3], { z6.h-z7.h }, z4.h
    trn1 z8.h, z29.h, z15.h
    KAI_ASM_INST(0xc16b54e8)  // sdot za.s[x10, 0], { z7.h-z8.h }, z11.h
    KAI_ASM_INST(0xc16354e9)  // sdot za.s[x10, 1], { z7.h-z8.h }, z3.h
    KAI_ASM_INST(0xa1422883)  // ld1h { z3.h, z11.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    KAI_ASM_INST(0xc16b54ea)  // sdot za.s[x10, 2], { z7.h-z8.h }, z11.h
    KAI_ASM_INST(0xc16354eb)  // sdot za.s[x10, 3], { z7.h-z8.h }, z3.h
KAI_ASM_LABEL(label_16)  // Padded: 2 priming loads
    mov x12, #0
    add x7, x13, x1
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    addvl x6, SP, #12
    KAI_ASM_INST(0xa14028c5)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x6]
    addvl x5, SP, #18
    addvl x4, SP, #24
    KAI_ASM_INST(0xa14128c6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x6, #0x2, MUL VL]
    ld1sb { z8.s }, p0/Z, [x13]
    add x13, x13, x2
    KAI_ASM_INST(0xa14228c7)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x6, #0x4, MUL VL]
    add z8.h, p0/M, z8.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    ld1sb { z23.s }, p0/Z, [x7]
    add x7, x7, x1
    add z23.h, p0/M, z23.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    ld1sb { z22.s }, p0/Z, [x7]
    add x7, x7, x1
    trn1 z26.h, z8.h, z23.h
    add z22.h, p0/M, z22.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    mov x12, #0x4
    ld1sb { z8.s }, p0/Z, [x7]
    add x7, x7, x1
    add z8.h, p0/M, z8.h, z24.h
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    ld1sb { z23.s }, p0/Z, [x7]
    add x7, x7, x1
    trn1 z27.h, z22.h, z8.h
    add z23.h, p0/M, z23.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    KAI_ASM_INST(0xc16d5748)  // sdot za.s[x10, 0], { z26.h-z27.h }, z13.h
    ld1sb { z2.s }, p0/Z, [x7]
    add x7, x7, x1
    KAI_ASM_INST(0xc1655749)  // sdot za.s[x10, 1], { z26.h-z27.h }, z5.h
    KAI_ASM_INST(0xa04028a8)  // ld1h { z8.h-z9.h }, pn10.b/Z, [x5]
    add z2.h, p0/M, z2.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    KAI_ASM_INST(0xc169574a)  // sdot za.s[x10, 2], { z26.h-z27.h }, z9.h
    KAI_ASM_INST(0xc168574b)  // sdot za.s[x10, 3], { z26.h-z27.h }, z8.h
    KAI_ASM_INST(0xa1402881)  // ld1h { z1.h, z9.h }, pn10.b/Z, [x4]
    ld1sb { z13.s }, p0/Z, [x7]
    add x7, x7, x1
    trn1 z28.h, z23.h, z2.h
    KAI_ASM_INST(0xc169574c)  // sdot za.s[x10, 4], { z26.h-z27.h }, z9.h
    add z13.h, p0/M, z13.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    KAI_ASM_INST(0xc161574d)  // sdot za.s[x10, 5], { z26.h-z27.h }, z1.h
    KAI_ASM_INST(0xc16e5768)  // sdot za.s[x10, 0], { z27.h-z28.h }, z14.h
    ld1sb { z19.s }, p0/Z, [x7]
    KAI_ASM_INST(0xc1665769)  // sdot za.s[x10, 1], { z27.h-z28.h }, z6.h
    KAI_ASM_INST(0xa14128a1)  // ld1h { z1.h, z9.h }, pn10.b/Z, [x5, #0x2, MUL VL]
    add z19.h, p0/M, z19.h, z24.h
    KAI_ASM_INST(0xc169576a)  // sdot za.s[x10, 2], { z27.h-z28.h }, z9.h
    KAI_ASM_INST(0xc161576b)  // sdot za.s[x10, 3], { z27.h-z28.h }, z1.h
    KAI_ASM_INST(0xa1412883)  // ld1h { z3.h, z11.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    trn1 z29.h, z13.h, z19.h
    KAI_ASM_INST(0xc16b576c)  // sdot za.s[x10, 4], { z27.h-z28.h }, z11.h
    KAI_ASM_INST(0xc163576d)  // sdot za.s[x10, 5], { z27.h-z28.h }, z3.h
    KAI_ASM_INST(0xc16f5788)  // sdot za.s[x10, 0], { z28.h-z29.h }, z15.h
    KAI_ASM_INST(0xc1675789)  // sdot za.s[x10, 1], { z28.h-z29.h }, z7.h
    KAI_ASM_INST(0xa14228a4)  // ld1h { z4.h, z12.h }, pn10.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xc16c578a)  // sdot za.s[x10, 2], { z28.h-z29.h }, z12.h
    KAI_ASM_INST(0xc164578b)  // sdot za.s[x10, 3], { z28.h-z29.h }, z4.h
    KAI_ASM_INST(0xa1422887)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    KAI_ASM_INST(0xc16f578c)  // sdot za.s[x10, 4], { z28.h-z29.h }, z15.h
    KAI_ASM_INST(0xc167578d)  // sdot za.s[x10, 5], { z28.h-z29.h }, z7.h
KAI_ASM_LABEL(label_17)  // Padded: 1 priming loads
    mov x12, #0
    add x8, x13, x1
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    addvl x7, SP, #6
    KAI_ASM_INST(0xa14028e6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x7]
    addvl x6, SP, #12
    addvl x5, SP, #18
    KAI_ASM_INST(0xa14128e7)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x7, #0x2, MUL VL]
    addvl x4, SP, #24
    ld1sb { z26.s }, p0/Z, [x13]
    add x13, x13, x2
    KAI_ASM_INST(0xa04228ec)  // ld1h { z12.h-z13.h }, pn10.b/Z, [x7, #0x4, MUL VL]
    add z26.h, p0/M, z26.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    ld1sb { z1.s }, p0/Z, [x8]
    add x8, x8, x1
    add z1.h, p0/M, z1.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    ld1sb { z11.s }, p0/Z, [x8]
    add x8, x8, x1
    trn1 z8.h, z26.h, z1.h
    add z11.h, p0/M, z11.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    mov x12, #0x4
    ld1sb { z3.s }, p0/Z, [x8]
    add x8, x8, x1
    add z3.h, p0/M, z3.h, z24.h
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    ld1sb { z22.s }, p0/Z, [x8]
    add x8, x8, x1
    trn1 z9.h, z11.h, z3.h
    add z22.h, p0/M, z22.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    KAI_ASM_INST(0xc16e5508)  // sdot za.s[x10, 0], { z8.h-z9.h }, z14.h
    ld1sb { z23.s }, p0/Z, [x8]
    add x8, x8, x1
    KAI_ASM_INST(0xc1665509)  // sdot za.s[x10, 1], { z8.h-z9.h }, z6.h
    KAI_ASM_INST(0xa14028c6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x6]
    add z23.h, p0/M, z23.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    KAI_ASM_INST(0xc16e550a)  // sdot za.s[x10, 2], { z8.h-z9.h }, z14.h
    KAI_ASM_INST(0xc166550b)  // sdot za.s[x10, 3], { z8.h-z9.h }, z6.h
    KAI_ASM_INST(0xa14028a6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x5]
    ld1sb { z1.s }, p0/Z, [x8]
    add x8, x8, x1
    trn1 z10.h, z22.h, z23.h
    KAI_ASM_INST(0xc16e550c)  // sdot za.s[x10, 4], { z8.h-z9.h }, z14.h
    add z1.h, p0/M, z1.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    KAI_ASM_INST(0xc166550d)  // sdot za.s[x10, 5], { z8.h-z9.h }, z6.h
    KAI_ASM_INST(0xa1402886)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x4]
    KAI_ASM_INST(0xc16f5528)  // sdot za.s[x10, 0], { z9.h-z10.h }, z15.h
    ld1sb { z2.s }, p0/Z, [x8]
    KAI_ASM_INST(0xc1675529)  // sdot za.s[x10, 1], { z9.h-z10.h }, z7.h
    KAI_ASM_INST(0xa14128c7)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x6, #0x2, MUL VL]
    KAI_ASM_INST(0xc16e550e)  // sdot za.s[x10, 6], { z8.h-z9.h }, z14.h
    KAI_ASM_INST(0xc166550f)  // sdot za.s[x10, 7], { z8.h-z9.h }, z6.h
    add z2.h, p0/M, z2.h, z24.h
    KAI_ASM_INST(0xc16f552a)  // sdot za.s[x10, 2], { z9.h-z10.h }, z15.h
    KAI_ASM_INST(0xc167552b)  // sdot za.s[x10, 3], { z9.h-z10.h }, z7.h
    KAI_ASM_INST(0xa14128a7)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x5, #0x2, MUL VL]
    trn1 z11.h, z1.h, z2.h
    KAI_ASM_INST(0xc16f552c)  // sdot za.s[x10, 4], { z9.h-z10.h }, z15.h
    KAI_ASM_INST(0xc167552d)  // sdot za.s[x10, 5], { z9.h-z10.h }, z7.h
    KAI_ASM_INST(0xa1412887)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    KAI_ASM_INST(0xc16d5548)  // sdot za.s[x10, 0], { z10.h-z11.h }, z13.h
    KAI_ASM_INST(0xc16c5549)  // sdot za.s[x10, 1], { z10.h-z11.h }, z12.h
    KAI_ASM_INST(0xa04228c4)  // ld1h { z4.h-z5.h }, pn10.b/Z, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xc16f552e)  // sdot za.s[x10, 6], { z9.h-z10.h }, z15.h
    KAI_ASM_INST(0xc167552f)  // sdot za.s[x10, 7], { z9.h-z10.h }, z7.h
    KAI_ASM_INST(0xc165554a)  // sdot za.s[x10, 2], { z10.h-z11.h }, z5.h
    KAI_ASM_INST(0xc164554b)  // sdot za.s[x10, 3], { z10.h-z11.h }, z4.h
    KAI_ASM_INST(0xa14228a5)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xc16d554c)  // sdot za.s[x10, 4], { z10.h-z11.h }, z13.h
    KAI_ASM_INST(0xc165554d)  // sdot za.s[x10, 5], { z10.h-z11.h }, z5.h
    KAI_ASM_INST(0xa1422881)  // ld1h { z1.h, z9.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    KAI_ASM_INST(0xc169554e)  // sdot za.s[x10, 6], { z10.h-z11.h }, z9.h
    KAI_ASM_INST(0xc161554f)  // sdot za.s[x10, 7], { z10.h-z11.h }, z1.h
KAI_ASM_LABEL(label_18)  // Padded: 0 priming loads
    KAI_ASM_INST(0xa0402be6)  // ld1h { z6.h-z7.h }, pn10.b/Z, [SP]
    KAI_ASM_INST(0xa0412be4)  // ld1h { z4.h-z5.h }, pn10.b/Z, [SP, #0x2, MUL VL]
    KAI_ASM_INST(0xa0422be2)  // ld1h { z2.h-z3.h }, pn10.b/Z, [SP, #0x4, MUL VL]
    cbz x20, label_21
    mov x12, #0
    add x4, x13, x1
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    sub x20, x20, #0x1
    sub x11, x11, #0x1
    cmp x20, x11
    ld1sb { z1.s }, p0/Z, [x13]
    csel x20, x20, x11, LT
    add x13, x13, x2
    sub x11, x11, x20
    add z1.h, p0/M, z1.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    ld1sb { z8.s }, p0/Z, [x4]
    add x4, x4, x1
    add z8.h, p0/M, z8.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    ld1sb { z23.s }, p0/Z, [x4]
    add x4, x4, x1
    trn1 z25.h, z1.h, z8.h
    add z23.h, p0/M, z23.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    mov x12, #0x4
    ld1sb { z22.s }, p0/Z, [x4]
    add x4, x4, x1
    add z22.h, p0/M, z22.h, z24.h
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    ld1sb { z8.s }, p0/Z, [x4]
    add x4, x4, x1
    trn1 z26.h, z23.h, z22.h
    add z8.h, p0/M, z8.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    ld1sb { z23.s }, p0/Z, [x4]
    add x4, x4, x1
    add z23.h, p0/M, z23.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    ld1sb { z22.s }, p0/Z, [x4]
    add x4, x4, x1
    trn1 z27.h, z8.h, z23.h
    add z22.h, p0/M, z22.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    ld1sb { z8.s }, p0/Z, [x4]
    add z8.h, p0/M, z8.h, z24.h
    trn1 z28.h, z22.h, z8.h
    cbz x20, label_20
KAI_ASM_LABEL(label_19)  // Padded: Main loop
    mov x12, #0
    addvl x8, SP, #6
    KAI_ASM_INST(0xc1675728)  // sdot za.s[x10, 0], { z25.h-z26.h }, z7.h
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    KAI_ASM_INST(0xc1665729)  // sdot za.s[x10, 1], { z25.h-z26.h }, z6.h
    KAI_ASM_INST(0xa040290c)  // ld1h { z12.h-z13.h }, pn10.b/Z, [x8]
    addvl x7, SP, #12
    add x6, x13, x1
    addvl x5, SP, #18
    addvl x4, SP, #24
    subs x20, x20, #0x1
    ld1sb { z29.s }, p0/Z, [x13]
    KAI_ASM_INST(0xc16d572a)  // sdot za.s[x10, 2], { z25.h-z26.h }, z13.h
    add x13, x13, x2
    KAI_ASM_INST(0xc16c572b)  // sdot za.s[x10, 3], { z25.h-z26.h }, z12.h
    KAI_ASM_INST(0xa14028e6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x7]
    KAI_ASM_INST(0xc1655748)  // sdot za.s[x10, 0], { z26.h-z27.h }, z5.h
    add z29.h, p0/M, z29.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    KAI_ASM_INST(0xc1645749)  // sdot za.s[x10, 1], { z26.h-z27.h }, z4.h
    KAI_ASM_INST(0xa1412907)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x8, #0x2, MUL VL]
    KAI_ASM_INST(0xc16e572c)  // sdot za.s[x10, 4], { z25.h-z26.h }, z14.h
    KAI_ASM_INST(0xc166572d)  // sdot za.s[x10, 5], { z25.h-z26.h }, z6.h
    KAI_ASM_INST(0xa14028a5)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x5]
    ld1sb { z8.s }, p0/Z, [x6]
    KAI_ASM_INST(0xc16f574a)  // sdot za.s[x10, 2], { z26.h-z27.h }, z15.h
    add x6, x6, x1
    KAI_ASM_INST(0xc167574b)  // sdot za.s[x10, 3], { z26.h-z27.h }, z7.h
    KAI_ASM_INST(0xa04128ee)  // ld1h { z14.h-z15.h }, pn10.b/Z, [x7, #0x2, MUL VL]
    KAI_ASM_INST(0xc1635768)  // sdot za.s[x10, 0], { z27.h-z28.h }, z3.h
    add z8.h, p0/M, z8.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    KAI_ASM_INST(0xc1625769)  // sdot za.s[x10, 1], { z27.h-z28.h }, z2.h
    KAI_ASM_INST(0xa1422903)  // ld1h { z3.h, z11.h }, pn10.b/Z, [x8, #0x4, MUL VL]
    KAI_ASM_INST(0xc16d572e)  // sdot za.s[x10, 6], { z25.h-z26.h }, z13.h
    KAI_ASM_INST(0xc165572f)  // sdot za.s[x10, 7], { z25.h-z26.h }, z5.h
    KAI_ASM_INST(0xa1402884)  // ld1h { z4.h, z12.h }, pn10.b/Z, [x4]
    KAI_ASM_INST(0xc16f574c)  // sdot za.s[x10, 4], { z26.h-z27.h }, z15.h
    ld1sb { z2.s }, p0/Z, [x6]
    add x6, x6, x1
    KAI_ASM_INST(0xc16e574d)  // sdot za.s[x10, 5], { z26.h-z27.h }, z14.h
    KAI_ASM_INST(0xa04128ae)  // ld1h { z14.h-z15.h }, pn10.b/Z, [x5, #0x2, MUL VL]
    KAI_ASM_INST(0xc16b576a)  // sdot za.s[x10, 2], { z27.h-z28.h }, z11.h
    KAI_ASM_INST(0xc163576b)  // sdot za.s[x10, 3], { z27.h-z28.h }, z3.h
    KAI_ASM_INST(0xa14228e3)  // ld1h { z3.h, z11.h }, pn10.b/Z, [x7, #0x4, MUL VL]
    add z2.h, p0/M, z2.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    KAI_ASM_INST(0xc16f574e)  // sdot za.s[x10, 6], { z26.h-z27.h }, z15.h
    mov x12, #0x4
    KAI_ASM_INST(0xc16e574f)  // sdot za.s[x10, 7], { z26.h-z27.h }, z14.h
    KAI_ASM_INST(0xa1412885)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    KAI_ASM_INST(0xc16b576c)  // sdot za.s[x10, 4], { z27.h-z28.h }, z11.h
    ld1sb { z30.s }, p0/Z, [x6]
    add x6, x6, x1
    KAI_ASM_INST(0xc163576d)  // sdot za.s[x10, 5], { z27.h-z28.h }, z3.h
    KAI_ASM_INST(0xa14228a6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x5, #0x4, MUL VL]
    add z30.h, p0/M, z30.h, z24.h
    KAI_ASM_INST(0x25244500)  // psel p0.b, p1.b/Z, p8.b[w12]
    KAI_ASM_INST(0xc16e576e)  // sdot za.s[x10, 6], { z27.h-z28.h }, z14.h
    KAI_ASM_INST(0xc166576f)  // sdot za.s[x10, 7], { z27.h-z28.h }, z6.h
    KAI_ASM_INST(0xa042288a)  // ld1h { z10.h-z11.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    ld1sb { z14.s }, p0/Z, [x6]
    add x6, x6, x1
    KAI_ASM_INST(0xc16c3728)  // sdot za.s[x9, 0], { z25.h-z26.h }, z12.h
    add z14.h, p0/M, z14.h, z24.h
    KAI_ASM_INST(0x252c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #1]
    KAI_ASM_INST(0xc1643729)  // sdot za.s[x9, 1], { z25.h-z26.h }, z4.h
    KAI_ASM_INST(0xa0402be6)  // ld1h { z6.h-z7.h }, pn10.b/Z, [SP]
    trn1 z25.h, z29.h, z8.h
    ld1sb { z8.s }, p0/Z, [x6]
    add x6, x6, x1
    KAI_ASM_INST(0xc16d3748)  // sdot za.s[x9, 0], { z26.h-z27.h }, z13.h
    KAI_ASM_INST(0xc1653749)  // sdot za.s[x9, 1], { z26.h-z27.h }, z5.h
    trn1 z26.h, z2.h, z30.h
    KAI_ASM_INST(0xa0412be4)  // ld1h { z4.h-z5.h }, pn10.b/Z, [SP, #0x2, MUL VL]
    add z8.h, p0/M, z8.h, z24.h
    KAI_ASM_INST(0x25344500)  // psel p0.b, p1.b/Z, p8.b[w12, #2]
    KAI_ASM_INST(0xc16b3768)  // sdot za.s[x9, 0], { z27.h-z28.h }, z11.h
    KAI_ASM_INST(0xc16a3769)  // sdot za.s[x9, 1], { z27.h-z28.h }, z10.h
    ld1sb { z31.s }, p0/Z, [x6]
    add x6, x6, x1
    add x9, x9, #0x2
    KAI_ASM_INST(0xa0422be2)  // ld1h { z2.h-z3.h }, pn10.b/Z, [SP, #0x4, MUL VL]
    trn1 z27.h, z14.h, z8.h
    add z31.h, p0/M, z31.h, z24.h
    KAI_ASM_INST(0x253c4500)  // psel p0.b, p1.b/Z, p8.b[w12, #3]
    KAI_ASM_INST(0xc006481c)  // mova { z28.d-z29.d }, za.d[x10, #0]
    KAI_ASM_INST(0xc006482e)  // mova { z14.d-z15.d }, za.d[x10, #1]
    add x10, x10, #0x2
    ld1sb { z10.s }, p0/Z, [x6]
    KAI_ASM_INST(0xc0042a00)  // mova za.d[x9, #0], { z16.d-z17.d }
    KAI_ASM_INST(0xc0042a01)  // mova za.d[x9, #1], { z16.d-z17.d }
    scvtf z12.s, p2/m, z28.s
    scvtf z13.s, p2/m, z29.s
    scvtf z1.s, p2/m, z14.s
    scvtf z19.s, p2/m, z15.s
    add z10.h, p0/M, z10.h, z24.h
    fmul z12.s, z12.s, z18.s
    fmul z13.s, z13.s, z18.s
    fmul z1.s, z1.s, z18.s
    fmul z19.s, z19.s, z18.s
    trn1 z28.h, z31.h, z10.h
    frintn z12.s, p2/m, z12.s
    frintn z13.s, p2/m, z13.s
    frintn z1.s, p2/m, z1.s
    frintn z19.s, p2/m, z19.s
    fcvtzs z8.s, p2/m, z12.s
    fcvtzs z9.s, p2/m, z13.s
    fcvtzs z10.s, p2/m, z1.s
    fcvtzs z11.s, p2/m, z19.s
    KAI_ASM_INST(0xc1a0ab08)  // add { z8.s-z11.s }, { z8.s-z11.s }, z0.s
    KAI_ASM_INST(0xc1b4cea8)  // sclamp { z8.s-z11.s }, z21.s, z20.s
    st1b { z8.s }, p1, [x28]
    add x28, x28, x26
    st1b { z10.s }, p1, [x27]
    add x27, x27, x25
    st1b { z9.s }, p1, [x24]
    add x24, x24, x22
    st1b { z11.s }, p1, [x23]
    add x23, x23, x21
    bgt label_19
KAI_ASM_LABEL(label_20)  // Main loop tail
    addvl x7, SP, #6
    KAI_ASM_INST(0xc1675728)  // sdot za.s[x10, 0], { z25.h-z26.h }, z7.h
    addvl x6, SP, #12
    KAI_ASM_INST(0xc1665729)  // sdot za.s[x10, 1], { z25.h-z26.h }, z6.h
    KAI_ASM_INST(0xa04028ee)  // ld1h { z14.h-z15.h }, pn10.b/Z, [x7]
    addvl x5, SP, #18
    addvl x4, SP, #24
    KAI_ASM_INST(0xc16f572a)  // sdot za.s[x10, 2], { z25.h-z26.h }, z15.h
    KAI_ASM_INST(0xc16e572b)  // sdot za.s[x10, 3], { z25.h-z26.h }, z14.h
    KAI_ASM_INST(0xa14028c6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x6]
    KAI_ASM_INST(0xc1655748)  // sdot za.s[x10, 0], { z26.h-z27.h }, z5.h
    KAI_ASM_INST(0xc1645749)  // sdot za.s[x10, 1], { z26.h-z27.h }, z4.h
    KAI_ASM_INST(0xa14128e7)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x7, #0x2, MUL VL]
    KAI_ASM_INST(0xc16e572c)  // sdot za.s[x10, 4], { z25.h-z26.h }, z14.h
    KAI_ASM_INST(0xc166572d)  // sdot za.s[x10, 5], { z25.h-z26.h }, z6.h
    KAI_ASM_INST(0xa14028a5)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x5]
    KAI_ASM_INST(0xc16f574a)  // sdot za.s[x10, 2], { z26.h-z27.h }, z15.h
    KAI_ASM_INST(0xc167574b)  // sdot za.s[x10, 3], { z26.h-z27.h }, z7.h
    KAI_ASM_INST(0xa14128c7)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x6, #0x2, MUL VL]
    KAI_ASM_INST(0xc1635768)  // sdot za.s[x10, 0], { z27.h-z28.h }, z3.h
    KAI_ASM_INST(0xc1625769)  // sdot za.s[x10, 1], { z27.h-z28.h }, z2.h
    KAI_ASM_INST(0xa14228e6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xc16d572e)  // sdot za.s[x10, 6], { z25.h-z26.h }, z13.h
    KAI_ASM_INST(0xc165572f)  // sdot za.s[x10, 7], { z25.h-z26.h }, z5.h
    KAI_ASM_INST(0xa1402885)  // ld1h { z5.h, z13.h }, pn10.b/Z, [x4]
    KAI_ASM_INST(0xc16f574c)  // sdot za.s[x10, 4], { z26.h-z27.h }, z15.h
    KAI_ASM_INST(0xc167574d)  // sdot za.s[x10, 5], { z26.h-z27.h }, z7.h
    KAI_ASM_INST(0xa14128a7)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x5, #0x2, MUL VL]
    KAI_ASM_INST(0xc16e576a)  // sdot za.s[x10, 2], { z27.h-z28.h }, z14.h
    KAI_ASM_INST(0xc166576b)  // sdot za.s[x10, 3], { z27.h-z28.h }, z6.h
    KAI_ASM_INST(0xa14228c6)  // ld1h { z6.h, z14.h }, pn10.b/Z, [x6, #0x4, MUL VL]
    KAI_ASM_INST(0xc16f574e)  // sdot za.s[x10, 6], { z26.h-z27.h }, z15.h
    KAI_ASM_INST(0xc167574f)  // sdot za.s[x10, 7], { z26.h-z27.h }, z7.h
    KAI_ASM_INST(0xa1412887)  // ld1h { z7.h, z15.h }, pn10.b/Z, [x4, #0x2, MUL VL]
    KAI_ASM_INST(0xc16e576c)  // sdot za.s[x10, 4], { z27.h-z28.h }, z14.h
    KAI_ASM_INST(0xc166576d)  // sdot za.s[x10, 5], { z27.h-z28.h }, z6.h
    KAI_ASM_INST(0xa14228a4)  // ld1h { z4.h, z12.h }, pn10.b/Z, [x5, #0x4, MUL VL]
    KAI_ASM_INST(0xc16c576e)  // sdot za.s[x10, 6], { z27.h-z28.h }, z12.h
    KAI_ASM_INST(0xc164576f)  // sdot za.s[x10, 7], { z27.h-z28.h }, z4.h
    KAI_ASM_INST(0xa0422888)  // ld1h { z8.h-z9.h }, pn10.b/Z, [x4, #0x4, MUL VL]
    KAI_ASM_INST(0xc16d3728)  // sdot za.s[x9, 0], { z25.h-z26.h }, z13.h
    KAI_ASM_INST(0xc1653729)  // sdot za.s[x9, 1], { z25.h-z26.h }, z5.h
    KAI_ASM_INST(0xc16f3748)  // sdot za.s[x9, 0], { z26.h-z27.h }, z15.h
    KAI_ASM_INST(0xc1673749)  // sdot za.s[x9, 1], { z26.h-z27.h }, z7.h
    KAI_ASM_INST(0xc1693768)  // sdot za.s[x9, 0], { z27.h-z28.h }, z9.h
    KAI_ASM_INST(0xc1683769)  // sdot za.s[x9, 1], { z27.h-z28.h }, z8.h
    add x9, x9, #0x2
    KAI_ASM_INST(0xc0064808)  // mova { z8.d-z9.d }, za.d[x10, #0]
    KAI_ASM_INST(0xc0064822)  // mova { z2.d-z3.d }, za.d[x10, #1]
    add x10, x10, #0x2
    KAI_ASM_INST(0xc0042a00)  // mova za.d[x9, #0], { z16.d-z17.d }
    KAI_ASM_INST(0xc0042a01)  // mova za.d[x9, #1], { z16.d-z17.d }
    scvtf z8.s, p2/m, z8.s
    scvtf z6.s, p2/m, z9.s
    scvtf z13.s, p2/m, z2.s
    scvtf z19.s, p2/m, z3.s
    fmul z8.s, z8.s, z18.s
    fmul z6.s, z6.s, z18.s
    fmul z13.s, z13.s, z18.s
    fmul z19.s, z19.s, z18.s
    frintn z8.s, p2/m, z8.s
    frintn z6.s, p2/m, z6.s
    frintn z13.s, p2/m, z13.s
    frintn z19.s, p2/m, z19.s
    fcvtzs z4.s, p2/m, z8.s
    fcvtzs z5.s, p2/m, z6.s
    fcvtzs z6.s, p2/m, z13.s
    fcvtzs z7.s, p2/m, z19.s
    KAI_ASM_INST(0xc1a0ab04)  // add { z4.s-z7.s }, { z4.s-z7.s }, z0.s
    KAI_ASM_INST(0xc1b4cea4)  // sclamp { z4.s-z7.s }, z21.s, z20.s
    st1b { z4.s }, p1, [x28]
    add x28, x28, x26
    st1b { z6.s }, p1, [x27]
    add x27, x27, x25
    st1b { z5.s }, p1, [x24]
    add x24, x24, x22
    st1b { z7.s }, p1, [x23]
    add x23, x23, x21
KAI_ASM_LABEL(label_21)  // Main loop skip tail
    cbz x11, label_23
KAI_ASM_LABEL(label_22)  // Right padding loop
    KAI_ASM_INST(0xc006481c)  // mova { z28.d-z29.d }, za.d[x10, #0]
    add x9, x9, #0x2
    subs x11, x11, #0x1
    KAI_ASM_INST(0xc0064826)  // mova { z6.d-z7.d }, za.d[x10, #1]
    add x10, x10, #0x2
    KAI_ASM_INST(0xc0042a00)  // mova za.d[x9, #0], { z16.d-z17.d }
    KAI_ASM_INST(0xc0042a01)  // mova za.d[x9, #1], { z16.d-z17.d }
    scvtf z19.s, p2/m, z28.s
    scvtf z22.s, p2/m, z29.s
    scvtf z12.s, p2/m, z6.s
    scvtf z23.s, p2/m, z7.s
    fmul z19.s, z19.s, z18.s
    fmul z22.s, z22.s, z18.s
    fmul z12.s, z12.s, z18.s
    fmul z23.s, z23.s, z18.s
    frintn z19.s, p2/m, z19.s
    frintn z22.s, p2/m, z22.s
    frintn z12.s, p2/m, z12.s
    frintn z23.s, p2/m, z23.s
    fcvtzs z4.s, p2/m, z19.s
    fcvtzs z5.s, p2/m, z22.s
    fcvtzs z6.s, p2/m, z12.s
    fcvtzs z7.s, p2/m, z23.s
    KAI_ASM_INST(0xc1a0ab04)  // add { z4.s-z7.s }, { z4.s-z7.s }, z0.s
    KAI_ASM_INST(0xc1b4cea4)  // sclamp { z4.s-z7.s }, z21.s, z20.s
    st1b { z4.s }, p1, [x28]
    add x28, x28, x26
    st1b { z6.s }, p1, [x27]
    add x27, x27, x25
    st1b { z5.s }, p1, [x24]
    add x24, x24, x22
    st1b { z7.s }, p1, [x23]
    add x23, x23, x21
    bgt label_22
KAI_ASM_LABEL(label_23)  // End
    ldr x4, [x0, #0x28]
    incw x17
    whilelt p1.s, x17, x15
    add x4, x4, x19
    str x4, [x0, #0x28]
    ldr x5, [x0, #0x8]
    ldr x4, [x0, #0]
    add x4, x4, x5
    str x4, [x0, #0]
    ldr x20, [x0, #0x48]
    ldr x8, [x0, #0x58]
    ldp x7, x6, [x20, #0]
    ldp x5, x4, [x8, #0]
    add x7, x7, x5
    add x6, x6, x4
    stp x7, x6, [x20, #0]
    ldp x7, x6, [x20, #0x10]
    ldp x5, x4, [x8, #0x10]
    add x7, x7, x5
    add x6, x6, x4
    stp x7, x6, [x20, #0x10]
    b.ne label_1
    addvl SP, SP, #30
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldr x1, [SP, #0]
    mov SP, x1
    ldp x21, x22, [sp, 16]
    ldp x23, x24, [sp, 32]
    ldp x25, x26, [sp, 48]
    ldp x27, x28, [sp, 64]
    ldp d8, d9, [sp, 80]
    ldp d10, d11, [sp, 96]
    ldp d12, d13, [sp, 112]
    ldp d14, d15, [sp, 128]
    ldp x19, x20, [sp], 144
    ret

    KAI_ASM_FUNCTION_END(kai_kernel_dwconv_clamp_qai8_qai8_qai8cxp4vsx1_i32_i32_i32_i32_f32_5x5_s1_4xc_sme2_dot)

    KAI_ASM_END
