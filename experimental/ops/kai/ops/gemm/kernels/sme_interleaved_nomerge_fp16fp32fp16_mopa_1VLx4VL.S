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

    KAI_ASM_CODE(sme_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)
    stp x19, x20, [sp, -112]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    stp d8, d9, [sp, 48]
    stp d10, d11, [sp, 64]
    stp d12, d13, [sp, 80]
    stp d14, d15, [sp, 96]
    mov x6, #0xfc00
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    ldr x2, [x0, #0x60]
    mov x8, #0x7c00
    mov x24, #0
    ldr x1, [x0, #0x50]
    mov x7, #0x3f800000
    ptrue p2.b
    ldrh w5, [x0, #0xa8]
    cmp x2, XZR
    ldrh w4, [x0, #0xac]
    cset x3, NE
    cmp x1, XZR
    ldr w2, [x0, #0x90]
    cset x1, EQ
    cmp x5, x6
    ldr x6, [x0, #0x40]
    cset x5, NE
    cmp x4, x8
    ldr w4, [x0, #0x94]
    orr x24, x24, x3
    cset x3, NE
    ldr x23, [x0, #0x68]
    cmp x2, x7
    orr x24, x24, x1, LSL #1
    ldr x2, [x0, #0x70]
    cset x1, NE
    cmp x6, #0
    orr x24, x24, x5, LSL #2
    csel x4, x4, XZR, EQ
    orr x24, x24, x3, LSL #2
    tst w4, #0x7fffffff
    orr x24, x24, x1, LSL #2
    cset x1, NE
    orr x24, x24, x1, LSL #3
    mov x22, x23
    orr x24, x24, x1, LSL #2
    add x21, x23, x2
    tbz x24, #0, label_2
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    addvl x3, x23, #4
    addvl x2, x23, #8
    KAI_ASM_INST(0xe09f0ae0)  // ld1w { za0h.s[x12] }, p2/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f0864)  // ld1w { za1h.s[x12] }, p2/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0848)  // ld1w { za2h.s[x12] }, p2/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f082c)  // ld1w { za3h.s[x12] }, p2/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0860ae1)  // ld1w { za0h.s[x12, #1] }, p2/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0860865)  // ld1w { za1h.s[x12, #1] }, p2/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0860849)  // ld1w { za2h.s[x12, #1] }, p2/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086082d)  // ld1w { za3h.s[x12, #1] }, p2/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0850ae2)  // ld1w { za0h.s[x12, #2] }, p2/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0850866)  // ld1w { za1h.s[x12, #2] }, p2/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085084a)  // ld1w { za2h.s[x12, #2] }, p2/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085082e)  // ld1w { za3h.s[x12, #2] }, p2/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0840ae3)  // ld1w { za0h.s[x12, #3] }, p2/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0840867)  // ld1w { za1h.s[x12, #3] }, p2/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084084b)  // ld1w { za2h.s[x12, #3] }, p2/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084082f)  // ld1w { za3h.s[x12, #3] }, p2/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x20, [x0, #0x10]
    mov x19, #0
    ldr x17, [x0, #0]
    ldr x16, [x0, #0x8]
    add x20, x20, #0x1
    ldr x15, [x0, #0x20]
    lsr x20, x20, #0x1
KAI_ASM_LABEL(label_3)  // M loop
    ldr x14, [x0, #0x30]
    mov x13, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x1, x13
    whilelt p8.s, x13, x16
    incw x1
    mov x11, x15
    whilelt p8.s, x1, x16
    incw x1
    whilelt p8.s, x1, x16
    incw x1
    whilelt p8.s, x1, x16
    tbnz x24, #0, label_5
    ldr x3, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x3, label_6
    add x2, x0, #0x94
    mov x1, x13
    fmov z21.h, #0.0
    KAI_ASM_INST(0x8540c854)  // ld1rw { z20.s }, p2/Z, [x2]
    whilelt p1.h, x1, x16
    inch x1
    whilelt p0.h, x1, x16
    add x1, x3, x13, LSL #1
    ldnt1h { z17.h }, p1/Z, [x1]
    fcvt z20.h, p2/m, z20.s
    ldnt1h { z16.h }, p0/Z, [x1, #1, MUL VL]
    zip1 z19.h, z17.h, z21.h
    zip2 z18.h, z17.h, z21.h
    zip1 z17.h, z16.h, z21.h
    zip2 z16.h, z16.h, z21.h
    mov z20.h, z20.h[0]
    KAI_ASM_INST(0x81b34a80)  // fmopa za0.s, p2/M, p2/M, z20.h, z19.h
    KAI_ASM_INST(0x81b24a81)  // fmopa za1.s, p2/M, p2/M, z20.h, z18.h
    KAI_ASM_INST(0x81b14a82)  // fmopa za2.s, p2/M, p2/M, z20.h, z17.h
    KAI_ASM_INST(0x81b04a83)  // fmopa za3.s, p2/M, p2/M, z20.h, z16.h
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x13
    mov x2, x19
    incw x1, ALL, MUL #4
    incw x2
    cmp x1, x16
    mov x1, x24
    csel x2, x19, x2, LT
    bfm x24, XZR, #0, #0  // bfc x24, #0, #0x1
    csel x23, x23, x21, LT
    cmp x2, x17
    csel x24, x1, x24, LT
KAI_ASM_LABEL(label_6)  // Prepare accumulators: End
    lsr x4, x20, #0x2
    and x3, x20, #0x3
    cbz x4, label_9
    addvl x2, x14, #8
    addvl x1, x14, #12
    ld1h { z3.h }, p2/Z, [x11]
    subs x4, x4, #0x1
    ld1h { z2.h }, p2/Z, [x11, #1, MUL VL]
    ld1h { z1.h }, p2/Z, [x11, #2, MUL VL]
    ld1h { z0.h }, p2/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1h { z31.h }, p2/Z, [x14]
    ld1h { z30.h }, p2/Z, [x14, #1, MUL VL]
    ld1h { z29.h }, p2/Z, [x14, #2, MUL VL]
    ld1h { z28.h }, p2/Z, [x14, #3, MUL VL]
    ld1h { z27.h }, p2/Z, [x14, #4, MUL VL]
    ld1h { z26.h }, p2/Z, [x14, #5, MUL VL]
    ld1h { z25.h }, p2/Z, [x14, #6, MUL VL]
    ld1h { z24.h }, p2/Z, [x14, #7, MUL VL]
    addvl x14, x14, #16
    ld1h { z23.h }, p2/Z, [x2]
    ld1h { z22.h }, p2/Z, [x2, #1, MUL VL]
    ld1h { z21.h }, p2/Z, [x2, #2, MUL VL]
    ld1h { z20.h }, p2/Z, [x2, #3, MUL VL]
    ld1h { z19.h }, p2/Z, [x1]
    ld1h { z18.h }, p2/Z, [x1, #1, MUL VL]
    ld1h { z17.h }, p2/Z, [x1, #2, MUL VL]
    ld1h { z16.h }, p2/Z, [x1, #3, MUL VL]
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x81bf4860)  // fmopa za0.s, p2/M, p2/M, z3.h, z31.h
    addvl x2, x14, #8
    addvl x1, x14, #12
    ld1h { z31.h }, p2/Z, [x14]
    KAI_ASM_INST(0x81be4861)  // fmopa za1.s, p2/M, p2/M, z3.h, z30.h
    subs x4, x4, #0x1
    ld1h { z30.h }, p2/Z, [x14, #1, MUL VL]
    KAI_ASM_INST(0x81bd4862)  // fmopa za2.s, p2/M, p2/M, z3.h, z29.h
    ld1h { z29.h }, p2/Z, [x14, #2, MUL VL]
    KAI_ASM_INST(0x81bc4863)  // fmopa za3.s, p2/M, p2/M, z3.h, z28.h
    ld1h { z3.h }, p2/Z, [x11]
    KAI_ASM_INST(0x81bb4840)  // fmopa za0.s, p2/M, p2/M, z2.h, z27.h
    ld1h { z28.h }, p2/Z, [x14, #3, MUL VL]
    KAI_ASM_INST(0x81ba4841)  // fmopa za1.s, p2/M, p2/M, z2.h, z26.h
    ld1h { z27.h }, p2/Z, [x14, #4, MUL VL]
    KAI_ASM_INST(0x81b94842)  // fmopa za2.s, p2/M, p2/M, z2.h, z25.h
    ld1h { z26.h }, p2/Z, [x14, #5, MUL VL]
    KAI_ASM_INST(0x81b84843)  // fmopa za3.s, p2/M, p2/M, z2.h, z24.h
    ld1h { z2.h }, p2/Z, [x11, #1, MUL VL]
    KAI_ASM_INST(0x81b74820)  // fmopa za0.s, p2/M, p2/M, z1.h, z23.h
    ld1h { z25.h }, p2/Z, [x14, #6, MUL VL]
    KAI_ASM_INST(0x81b64821)  // fmopa za1.s, p2/M, p2/M, z1.h, z22.h
    ld1h { z24.h }, p2/Z, [x14, #7, MUL VL]
    addvl x14, x14, #16
    KAI_ASM_INST(0x81b54822)  // fmopa za2.s, p2/M, p2/M, z1.h, z21.h
    ld1h { z23.h }, p2/Z, [x2]
    KAI_ASM_INST(0x81b44823)  // fmopa za3.s, p2/M, p2/M, z1.h, z20.h
    ld1h { z1.h }, p2/Z, [x11, #2, MUL VL]
    KAI_ASM_INST(0x81b34800)  // fmopa za0.s, p2/M, p2/M, z0.h, z19.h
    ld1h { z22.h }, p2/Z, [x2, #1, MUL VL]
    KAI_ASM_INST(0x81b24801)  // fmopa za1.s, p2/M, p2/M, z0.h, z18.h
    ld1h { z21.h }, p2/Z, [x2, #2, MUL VL]
    KAI_ASM_INST(0x81b14802)  // fmopa za2.s, p2/M, p2/M, z0.h, z17.h
    ld1h { z20.h }, p2/Z, [x2, #3, MUL VL]
    KAI_ASM_INST(0x81b04803)  // fmopa za3.s, p2/M, p2/M, z0.h, z16.h
    ld1h { z0.h }, p2/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    ld1h { z19.h }, p2/Z, [x1]
    ld1h { z18.h }, p2/Z, [x1, #1, MUL VL]
    ld1h { z17.h }, p2/Z, [x1, #2, MUL VL]
    ld1h { z16.h }, p2/Z, [x1, #3, MUL VL]
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x81bf4860)  // fmopa za0.s, p2/M, p2/M, z3.h, z31.h
    KAI_ASM_INST(0x81be4861)  // fmopa za1.s, p2/M, p2/M, z3.h, z30.h
    KAI_ASM_INST(0x81bd4862)  // fmopa za2.s, p2/M, p2/M, z3.h, z29.h
    KAI_ASM_INST(0x81bc4863)  // fmopa za3.s, p2/M, p2/M, z3.h, z28.h
    KAI_ASM_INST(0x81bb4840)  // fmopa za0.s, p2/M, p2/M, z2.h, z27.h
    KAI_ASM_INST(0x81ba4841)  // fmopa za1.s, p2/M, p2/M, z2.h, z26.h
    KAI_ASM_INST(0x81b94842)  // fmopa za2.s, p2/M, p2/M, z2.h, z25.h
    KAI_ASM_INST(0x81b84843)  // fmopa za3.s, p2/M, p2/M, z2.h, z24.h
    KAI_ASM_INST(0x81b74820)  // fmopa za0.s, p2/M, p2/M, z1.h, z23.h
    KAI_ASM_INST(0x81b64821)  // fmopa za1.s, p2/M, p2/M, z1.h, z22.h
    KAI_ASM_INST(0x81b54822)  // fmopa za2.s, p2/M, p2/M, z1.h, z21.h
    KAI_ASM_INST(0x81b44823)  // fmopa za3.s, p2/M, p2/M, z1.h, z20.h
    KAI_ASM_INST(0x81b34800)  // fmopa za0.s, p2/M, p2/M, z0.h, z19.h
    KAI_ASM_INST(0x81b24801)  // fmopa za1.s, p2/M, p2/M, z0.h, z18.h
    KAI_ASM_INST(0x81b14802)  // fmopa za2.s, p2/M, p2/M, z0.h, z17.h
    KAI_ASM_INST(0x81b04803)  // fmopa za3.s, p2/M, p2/M, z0.h, z16.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x3, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1h { z20.h }, p2/Z, [x11]
    subs x3, x3, #0x1
    addvl x11, x11, #1
    ld1h { z19.h }, p2/Z, [x14]
    ld1h { z18.h }, p2/Z, [x14, #1, MUL VL]
    ld1h { z17.h }, p2/Z, [x14, #2, MUL VL]
    ld1h { z16.h }, p2/Z, [x14, #3, MUL VL]
    addvl x14, x14, #4
    KAI_ASM_INST(0x81b34a80)  // fmopa za0.s, p2/M, p2/M, z20.h, z19.h
    KAI_ASM_INST(0x81b24a81)  // fmopa za1.s, p2/M, p2/M, z20.h, z18.h
    KAI_ASM_INST(0x81b14a82)  // fmopa za2.s, p2/M, p2/M, z20.h, z17.h
    KAI_ASM_INST(0x81b04a83)  // fmopa za3.s, p2/M, p2/M, z20.h, z16.h
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x24, #1, label_15
    tbz x24, #0, label_13
    mov x12, #0
    cntw x10
    cntw x9
    cntw x8, ALL, MUL #2
    cntw x7, ALL, MUL #3
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xe0bf0ac0)  // st1w { za0h.s[x12] }, p2/Z, [x22, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0ae0)  // ld1w { za0h.s[x12] }, p2/Z, [x23, XZR, LSL #2]
    addvl x6, x22, #4
    addvl x5, x23, #4
    KAI_ASM_INST(0xe0a90ac1)  // st1w { za0h.s[x12, #1] }, p2/Z, [x22, x9, LSL #2]
    KAI_ASM_INST(0xe0890ae1)  // ld1w { za0h.s[x12, #1] }, p2/Z, [x23, x9, LSL #2]
    addvl x4, x22, #8
    addvl x3, x23, #8
    KAI_ASM_INST(0xe0a80ac2)  // st1w { za0h.s[x12, #2] }, p2/Z, [x22, x8, LSL #2]
    KAI_ASM_INST(0xe0880ae2)  // ld1w { za0h.s[x12, #2] }, p2/Z, [x23, x8, LSL #2]
    addvl x2, x22, #12
    addvl x1, x23, #12
    KAI_ASM_INST(0xe0a70ac3)  // st1w { za0h.s[x12, #3] }, p2/Z, [x22, x7, LSL #2]
    KAI_ASM_INST(0xe0870ae3)  // ld1w { za0h.s[x12, #3] }, p2/Z, [x23, x7, LSL #2]
    addvl x22, x22, #16
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0bf08c4)  // st1w { za1h.s[x12] }, p2/Z, [x6, XZR, LSL #2]
    KAI_ASM_INST(0xe09f08a4)  // ld1w { za1h.s[x12] }, p2/Z, [x5, XZR, LSL #2]
    KAI_ASM_INST(0xe0a908c5)  // st1w { za1h.s[x12, #1] }, p2/Z, [x6, x9, LSL #2]
    KAI_ASM_INST(0xe08908a5)  // ld1w { za1h.s[x12, #1] }, p2/Z, [x5, x9, LSL #2]
    KAI_ASM_INST(0xe0a808c6)  // st1w { za1h.s[x12, #2] }, p2/Z, [x6, x8, LSL #2]
    KAI_ASM_INST(0xe08808a6)  // ld1w { za1h.s[x12, #2] }, p2/Z, [x5, x8, LSL #2]
    KAI_ASM_INST(0xe0a708c7)  // st1w { za1h.s[x12, #3] }, p2/Z, [x6, x7, LSL #2]
    KAI_ASM_INST(0xe08708a7)  // ld1w { za1h.s[x12, #3] }, p2/Z, [x5, x7, LSL #2]
    KAI_ASM_INST(0xe0bf0888)  // st1w { za2h.s[x12] }, p2/Z, [x4, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0868)  // ld1w { za2h.s[x12] }, p2/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a90889)  // st1w { za2h.s[x12, #1] }, p2/Z, [x4, x9, LSL #2]
    KAI_ASM_INST(0xe0890869)  // ld1w { za2h.s[x12, #1] }, p2/Z, [x3, x9, LSL #2]
    KAI_ASM_INST(0xe0a8088a)  // st1w { za2h.s[x12, #2] }, p2/Z, [x4, x8, LSL #2]
    KAI_ASM_INST(0xe088086a)  // ld1w { za2h.s[x12, #2] }, p2/Z, [x3, x8, LSL #2]
    KAI_ASM_INST(0xe0a7088b)  // st1w { za2h.s[x12, #3] }, p2/Z, [x4, x7, LSL #2]
    KAI_ASM_INST(0xe087086b)  // ld1w { za2h.s[x12, #3] }, p2/Z, [x3, x7, LSL #2]
    KAI_ASM_INST(0xe0bf084c)  // st1w { za3h.s[x12] }, p2/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f082c)  // ld1w { za3h.s[x12] }, p2/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a9084d)  // st1w { za3h.s[x12, #1] }, p2/Z, [x2, x9, LSL #2]
    KAI_ASM_INST(0xe089082d)  // ld1w { za3h.s[x12, #1] }, p2/Z, [x1, x9, LSL #2]
    KAI_ASM_INST(0xe0a8084e)  // st1w { za3h.s[x12, #2] }, p2/Z, [x2, x8, LSL #2]
    KAI_ASM_INST(0xe088082e)  // ld1w { za3h.s[x12, #2] }, p2/Z, [x1, x8, LSL #2]
    KAI_ASM_INST(0xe0a7084f)  // st1w { za3h.s[x12, #3] }, p2/Z, [x2, x7, LSL #2]
    KAI_ASM_INST(0xe087082f)  // ld1w { za3h.s[x12, #3] }, p2/Z, [x1, x7, LSL #2]
    add x12, x12, #0x4
    cmp x12, x10
    blt label_12
    b label_35
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xe0bf0ac0)  // st1w { za0h.s[x12] }, p2/Z, [x22, XZR, LSL #2]
    addvl x3, x22, #4
    addvl x2, x22, #8
    KAI_ASM_INST(0xe0a60ac1)  // st1w { za0h.s[x12, #1] }, p2/Z, [x22, x6, LSL #2]
    addvl x1, x22, #12
    KAI_ASM_INST(0xe0a50ac2)  // st1w { za0h.s[x12, #2] }, p2/Z, [x22, x5, LSL #2]
    KAI_ASM_INST(0xe0a40ac3)  // st1w { za0h.s[x12, #3] }, p2/Z, [x22, x4, LSL #2]
    addvl x22, x22, #16
    KAI_ASM_INST(0xe0bf0864)  // st1w { za1h.s[x12] }, p2/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe0a60865)  // st1w { za1h.s[x12, #1] }, p2/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0a50866)  // st1w { za1h.s[x12, #2] }, p2/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe0a40867)  // st1w { za1h.s[x12, #3] }, p2/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe0bf0848)  // st1w { za2h.s[x12] }, p2/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe0a60849)  // st1w { za2h.s[x12, #1] }, p2/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe0a5084a)  // st1w { za2h.s[x12, #2] }, p2/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe0a4084b)  // st1w { za2h.s[x12, #3] }, p2/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe0bf082c)  // st1w { za3h.s[x12] }, p2/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0a6082d)  // st1w { za3h.s[x12, #1] }, p2/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0a5082e)  // st1w { za3h.s[x12, #2] }, p2/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0a4082f)  // st1w { za3h.s[x12, #3] }, p2/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_14
    b label_35
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x7, [x0, #0x50]
    sub x3, x17, x19
    ldr x6, [x0, #0x58]
    add x7, x7, x13, LSL #1  // C += n
    madd x7, x19, x6, x7  // C += m * ldc
    tbnz x24, #2, label_21
    mov x2, x13
    cntw x1
    whilelt p1.h, x2, x16
    inch x2
    whilelt p0.h, x2, x16
    cmp x3, x1
    csel x1, x3, x1, LT
    mov x12, #0
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0820814)  // mova z20.s, p2/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820890)  // mova z16.s, p2/M, za1h.s[x12]
    fcvt z31.h, p2/m, z20.s
    KAI_ASM_INST(0xc0820913)  // mova z19.s, p2/M, za2h.s[x12]
    fcvt z16.h, p2/m, z16.s
    KAI_ASM_INST(0xc0820991)  // mova z17.s, p2/M, za3h.s[x12]
    fcvt z19.h, p2/m, z19.s
    KAI_ASM_INST(0xc0820836)  // mova z22.s, p2/M, za0h.s[x12, #1]
    fcvt z17.h, p2/m, z17.s
    KAI_ASM_INST(0xc08208b2)  // mova z18.s, p2/M, za1h.s[x12, #1]
    fcvt z22.h, p2/m, z22.s
    KAI_ASM_INST(0xc0820935)  // mova z21.s, p2/M, za2h.s[x12, #1]
    fcvt z18.h, p2/m, z18.s
    KAI_ASM_INST(0xc08209b4)  // mova z20.s, p2/M, za3h.s[x12, #1]
    fcvt z21.h, p2/m, z21.s
    uzp1 z16.h, z31.h, z16.h
    KAI_ASM_INST(0xc0820858)  // mova z24.s, p2/M, za0h.s[x12, #2]
    fcvt z20.h, p2/m, z20.s
    uzp1 z17.h, z19.h, z17.h
    KAI_ASM_INST(0xc08208de)  // mova z30.s, p2/M, za1h.s[x12, #2]
    fcvt z24.h, p2/m, z24.s
    KAI_ASM_INST(0xc0820957)  // mova z23.s, p2/M, za2h.s[x12, #2]
    fcvt z19.h, p2/m, z30.s
    uzp1 z18.h, z22.h, z18.h
    KAI_ASM_INST(0xc08209dd)  // mova z29.s, p2/M, za3h.s[x12, #2]
    fcvt z23.h, p2/m, z23.s
    st1h { z16.h }, p1, [x7]
    KAI_ASM_INST(0xc082087c)  // mova z28.s, p2/M, za0h.s[x12, #3]
    fcvt z16.h, p2/m, z29.s
    st1h { z17.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    KAI_ASM_INST(0xc08208fb)  // mova z27.s, p2/M, za1h.s[x12, #3]
    fcvt z22.h, p2/m, z28.s
    uzp1 z21.h, z21.h, z20.h
    KAI_ASM_INST(0xc082097a)  // mova z26.s, p2/M, za2h.s[x12, #3]
    fcvt z17.h, p2/m, z27.s
    st1h { z18.h }, p1, [x7]
    KAI_ASM_INST(0xc08209f9)  // mova z25.s, p2/M, za3h.s[x12, #3]
    fcvt z20.h, p2/m, z26.s
    add x12, x12, #0x4
    uzp1 z19.h, z24.h, z19.h
    fcvt z18.h, p2/m, z25.s
    uzp1 z16.h, z23.h, z16.h
    cmp x12, x2, LSL #2
    st1h { z21.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    uzp1 z17.h, z22.h, z17.h
    st1h { z19.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    uzp1 z16.h, z20.h, z18.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    KAI_ASM_INST(0xc0820813)  // mova z19.s, p2/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820891)  // mova z17.s, p2/M, za1h.s[x12]
    fcvt z27.h, p2/m, z19.s
    KAI_ASM_INST(0xc0820912)  // mova z18.s, p2/M, za2h.s[x12]
    fcvt z17.h, p2/m, z17.s
    KAI_ASM_INST(0xc0820990)  // mova z16.s, p2/M, za3h.s[x12]
    fcvt z19.h, p2/m, z18.s
    fcvt z16.h, p2/m, z16.s
    KAI_ASM_INST(0xc082083a)  // mova z26.s, p2/M, za0h.s[x12, #1]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0820859)  // mova z25.s, p2/M, za0h.s[x12, #2]
    KAI_ASM_INST(0xc08208b8)  // mova z24.s, p2/M, za1h.s[x12, #1]
    uzp1 z17.h, z27.h, z17.h
    KAI_ASM_INST(0xc08208d7)  // mova z23.s, p2/M, za1h.s[x12, #2]
    KAI_ASM_INST(0xc0820932)  // mova z18.s, p2/M, za2h.s[x12, #1]
    uzp1 z16.h, z19.h, z16.h
    KAI_ASM_INST(0xc0820956)  // mova z22.s, p2/M, za2h.s[x12, #2]
    KAI_ASM_INST(0xc08209b5)  // mova z21.s, p2/M, za3h.s[x12, #1]
    st1h { z17.h }, p1, [x7]
    KAI_ASM_INST(0xc08209d4)  // mova z20.s, p2/M, za3h.s[x12, #2]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    beq label_19
    fcvt z19.h, p2/m, z26.s
    fcvt z17.h, p2/m, z24.s
    subs x1, x1, #0x1
    fcvt z18.h, p2/m, z18.s
    fcvt z16.h, p2/m, z21.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    beq label_19
    fcvt z19.h, p2/m, z25.s
    fcvt z17.h, p2/m, z23.s
    fcvt z18.h, p2/m, z22.s
    fcvt z16.h, p2/m, z20.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    b label_33
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Skip
    tbnz x24, #3, label_27
    mov x2, x13
    cntw x1
    whilelt p1.h, x2, x16
    inch x2
    whilelt p0.h, x2, x16
    cmp x3, x1
    csel x4, x3, x1, LT
    add x2, x0, #0x90
    add x3, x0, #0xa8
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c849)  // ld1rw { z9.s }, p2/Z, [x2]
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x84c0a868)  // ld1rh { z8.h }, p2/Z, [x3]
    mov x12, #0
    KAI_ASM_INST(0x84c0a827)  // ld1rh { z7.h }, p2/Z, [x1]
    and x1, x4, #0x3
    cbz x2, label_23
KAI_ASM_LABEL(label_22)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0820818)  // mova z24.s, p2/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820892)  // mova z18.s, p2/M, za1h.s[x12]
    fmul z24.s, z24.s, z9.s
    KAI_ASM_INST(0xc0820917)  // mova z23.s, p2/M, za2h.s[x12]
    fmul z18.s, z18.s, z9.s
    KAI_ASM_INST(0xc0820991)  // mova z17.s, p2/M, za3h.s[x12]
    fmul z23.s, z23.s, z9.s
    KAI_ASM_INST(0xc0820836)  // mova z22.s, p2/M, za0h.s[x12, #1]
    fmul z17.s, z17.s, z9.s
    KAI_ASM_INST(0xc08208b5)  // mova z21.s, p2/M, za1h.s[x12, #1]
    fmul z22.s, z22.s, z9.s
    KAI_ASM_INST(0xc0820934)  // mova z20.s, p2/M, za2h.s[x12, #1]
    fmul z21.s, z21.s, z9.s
    KAI_ASM_INST(0xc08209b0)  // mova z16.s, p2/M, za3h.s[x12, #1]
    fmul z20.s, z20.s, z9.s
    fcvt z24.h, p2/m, z24.s
    KAI_ASM_INST(0xc082085a)  // mova z26.s, p2/M, za0h.s[x12, #2]
    fmul z16.s, z16.s, z9.s
    fcvt z18.h, p2/m, z18.s
    KAI_ASM_INST(0xc08208d3)  // mova z19.s, p2/M, za1h.s[x12, #2]
    fmul z26.s, z26.s, z9.s
    fcvt z23.h, p2/m, z23.s
    KAI_ASM_INST(0xc0820959)  // mova z25.s, p2/M, za2h.s[x12, #2]
    fmul z19.s, z19.s, z9.s
    fcvt z17.h, p2/m, z17.s
    KAI_ASM_INST(0xc08209c0)  // mova z0.s, p2/M, za3h.s[x12, #2]
    fmul z25.s, z25.s, z9.s
    fcvt z22.h, p2/m, z22.s
    KAI_ASM_INST(0xc082087f)  // mova z31.s, p2/M, za0h.s[x12, #3]
    fmul z0.s, z0.s, z9.s
    fcvt z21.h, p2/m, z21.s
    KAI_ASM_INST(0xc08208fe)  // mova z30.s, p2/M, za1h.s[x12, #3]
    fmul z31.s, z31.s, z9.s
    fcvt z20.h, p2/m, z20.s
    KAI_ASM_INST(0xc082097d)  // mova z29.s, p2/M, za2h.s[x12, #3]
    fmul z30.s, z30.s, z9.s
    fcvt z16.h, p2/m, z16.s
    KAI_ASM_INST(0xc08209fc)  // mova z28.s, p2/M, za3h.s[x12, #3]
    fmul z29.s, z29.s, z9.s
    fcvt z27.h, p2/m, z26.s
    add x12, x12, #0x4
    fmul z28.s, z28.s, z9.s
    fcvt z19.h, p2/m, z19.s
    uzp1 z26.h, z24.h, z18.h
    cmp x12, x2, LSL #2
    fcvt z25.h, p2/m, z25.s
    fcvt z18.h, p2/m, z0.s
    uzp1 z24.h, z23.h, z17.h
    fcvt z23.h, p2/m, z31.s
    fcvt z17.h, p2/m, z30.s
    uzp1 z22.h, z22.h, z21.h
    fcvt z21.h, p2/m, z29.s
    uzp1 z20.h, z20.h, z16.h
    fcvt z16.h, p2/m, z28.s
    uzp1 z19.h, z27.h, z19.h
    fmin z26.h, p2/M, z26.h, z7.h
    uzp1 z18.h, z25.h, z18.h
    fmin z24.h, p2/M, z24.h, z7.h
    uzp1 z17.h, z23.h, z17.h
    fmin z22.h, p2/M, z22.h, z7.h
    fmin z20.h, p2/M, z20.h, z7.h
    uzp1 z16.h, z21.h, z16.h
    fmin z19.h, p2/M, z19.h, z7.h
    fmax z26.h, p2/M, z26.h, z8.h
    fmin z18.h, p2/M, z18.h, z7.h
    fmax z24.h, p2/M, z24.h, z8.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmax z22.h, p2/M, z22.h, z8.h
    fmax z20.h, p2/M, z20.h, z8.h
    fmin z16.h, p2/M, z16.h, z7.h
    st1h { z26.h }, p1, [x7]
    fmax z19.h, p2/M, z19.h, z8.h
    st1h { z24.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    fmax z18.h, p2/M, z18.h, z8.h
    st1h { z22.h }, p1, [x7]
    fmax z17.h, p2/M, z17.h, z8.h
    st1h { z20.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    st1h { z19.h }, p1, [x7]
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z18.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    blt label_22
KAI_ASM_LABEL(label_23)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_25
    KAI_ASM_INST(0xc0820813)  // mova z19.s, p2/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820891)  // mova z17.s, p2/M, za1h.s[x12]
    fmul z19.s, z19.s, z9.s
    KAI_ASM_INST(0xc0820912)  // mova z18.s, p2/M, za2h.s[x12]
    fmul z17.s, z17.s, z9.s
    KAI_ASM_INST(0xc0820990)  // mova z16.s, p2/M, za3h.s[x12]
    fmul z18.s, z18.s, z9.s
    fmul z16.s, z16.s, z9.s
    KAI_ASM_INST(0xc082083b)  // mova z27.s, p2/M, za0h.s[x12, #1]
    fcvt z19.h, p2/m, z19.s
    KAI_ASM_INST(0xc082085a)  // mova z26.s, p2/M, za0h.s[x12, #2]
    subs x1, x1, #0x1
    fmul z27.s, z27.s, z9.s
    fcvt z17.h, p2/m, z17.s
    KAI_ASM_INST(0xc08208b9)  // mova z25.s, p2/M, za1h.s[x12, #1]
    fmul z26.s, z26.s, z9.s
    fcvt z18.h, p2/m, z18.s
    KAI_ASM_INST(0xc08208d8)  // mova z24.s, p2/M, za1h.s[x12, #2]
    fmul z25.s, z25.s, z9.s
    fcvt z16.h, p2/m, z16.s
    KAI_ASM_INST(0xc0820937)  // mova z23.s, p2/M, za2h.s[x12, #1]
    fmul z24.s, z24.s, z9.s
    KAI_ASM_INST(0xc0820956)  // mova z22.s, p2/M, za2h.s[x12, #2]
    fmul z23.s, z23.s, z9.s
    uzp1 z17.h, z19.h, z17.h
    KAI_ASM_INST(0xc08209b5)  // mova z21.s, p2/M, za3h.s[x12, #1]
    fmul z22.s, z22.s, z9.s
    KAI_ASM_INST(0xc08209d4)  // mova z20.s, p2/M, za3h.s[x12, #2]
    fmul z21.s, z21.s, z9.s
    uzp1 z16.h, z18.h, z16.h
    fmul z20.s, z20.s, z9.s
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    beq label_25
    fcvt z19.h, p2/m, z27.s
    fcvt z17.h, p2/m, z25.s
    subs x1, x1, #0x1
    fcvt z18.h, p2/m, z23.s
    fcvt z16.h, p2/m, z21.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    beq label_25
    fcvt z19.h, p2/m, z26.s
    fcvt z17.h, p2/m, z24.s
    fcvt z18.h, p2/m, z22.s
    fcvt z16.h, p2/m, z20.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
KAI_ASM_LABEL(label_25)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    b label_33
KAI_ASM_LABEL(label_27)  // Store to output array: No beta: Skip
    mov x2, x13
    cntw x1
    whilelt p1.h, x2, x16
    inch x2
    whilelt p0.h, x2, x16
    cmp x3, x1
    csel x5, x3, x1, LT
    add x2, x0, #0x90
    add x4, x0, #0x94
    add x1, x0, #0xa8
    KAI_ASM_INST(0x8540c849)  // ld1rw { z9.s }, p2/Z, [x2]
    add x3, x0, #0xac
    lsr x2, x5, #0x2
    KAI_ASM_INST(0x8540c886)  // ld1rw { z6.s }, p2/Z, [x4]
    KAI_ASM_INST(0x84c0a828)  // ld1rh { z8.h }, p2/Z, [x1]
    mov x12, #0
    and x1, x5, #0x3
    KAI_ASM_INST(0x84c0a867)  // ld1rh { z7.h }, p2/Z, [x3]
    cbz x2, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: Accumulator row 0 Loop: Repeat
    fmov z21.h, #0.0
    ld1h { z17.h }, p1/Z, [x7]
    ld1h { z16.h }, p0/Z, [x7, #1, MUL VL]
    KAI_ASM_INST(0xc0820805)  // mova z5.s, p2/M, za0h.s[x12]
    KAI_ASM_INST(0xc0820884)  // mova z4.s, p2/M, za1h.s[x12]
    fmul z5.s, z5.s, z9.s
    fmov z2.h, #0.0
    KAI_ASM_INST(0xc0820903)  // mova z3.s, p2/M, za2h.s[x12]
    fmul z4.s, z4.s, z9.s
    zip1 z19.h, z17.h, z21.h
    zip2 z17.h, z17.h, z21.h
    KAI_ASM_INST(0xc0820994)  // mova z20.s, p2/M, za3h.s[x12]
    zip1 z18.h, z16.h, z21.h
    zip2 z16.h, z16.h, z21.h
    fmul z3.s, z3.s, z9.s
    fmul z20.s, z20.s, z9.s
    KAI_ASM_INST(0xc0820821)  // mova z1.s, p2/M, za0h.s[x12, #1]
    fmov z28.h, #0.0
    KAI_ASM_INST(0xc08208a0)  // mova z0.s, p2/M, za1h.s[x12, #1]
    fmul z1.s, z1.s, z9.s
    fcvt z19.s, p2/m, z19.h
    fcvt z17.s, p2/m, z17.h
    KAI_ASM_INST(0xc082093f)  // mova z31.s, p2/M, za2h.s[x12, #1]
    fcvt z18.s, p2/m, z18.h
    fcvt z16.s, p2/m, z16.h
    KAI_ASM_INST(0xc08209be)  // mova z30.s, p2/M, za3h.s[x12, #1]
    fmul z0.s, z0.s, z9.s
    fmul z31.s, z31.s, z9.s
    KAI_ASM_INST(0xc082085d)  // mova z29.s, p2/M, za0h.s[x12, #2]
    fmul z30.s, z30.s, z9.s
    KAI_ASM_INST(0xc08208db)  // mova z27.s, p2/M, za1h.s[x12, #2]
    fmul z29.s, z29.s, z9.s
    fmad z19.s, p2/M, z6.s, z5.s
    fmad z17.s, p2/M, z6.s, z4.s
    KAI_ASM_INST(0xc082095a)  // mova z26.s, p2/M, za2h.s[x12, #2]
    fmad z18.s, p2/M, z6.s, z3.s
    fmad z16.s, p2/M, z6.s, z20.s
    KAI_ASM_INST(0xc08209d9)  // mova z25.s, p2/M, za3h.s[x12, #2]
    fmul z27.s, z27.s, z9.s
    fmul z26.s, z26.s, z9.s
    KAI_ASM_INST(0xc0820878)  // mova z24.s, p2/M, za0h.s[x12, #3]
    fmul z25.s, z25.s, z9.s
    fmov z20.h, #0.0
    KAI_ASM_INST(0xc08208f7)  // mova z23.s, p2/M, za1h.s[x12, #3]
    fcvt z19.h, p2/m, z19.s
    fcvt z17.h, p2/m, z17.s
    KAI_ASM_INST(0xc0820976)  // mova z22.s, p2/M, za2h.s[x12, #3]
    fcvt z18.h, p2/m, z18.s
    fcvt z16.h, p2/m, z16.s
    KAI_ASM_INST(0xc08209f5)  // mova z21.s, p2/M, za3h.s[x12, #3]
    add x12, x12, #0x4
    fmul z24.s, z24.s, z9.s
    fmul z23.s, z23.s, z9.s
    cmp x12, x2, LSL #2
    fmul z22.s, z22.s, z9.s
    fmul z21.s, z21.s, z9.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    ld1h { z17.h }, p1/Z, [x7]
    ld1h { z16.h }, p0/Z, [x7, #1, MUL VL]
    zip1 z19.h, z17.h, z2.h
    zip2 z17.h, z17.h, z2.h
    zip1 z18.h, z16.h, z2.h
    zip2 z16.h, z16.h, z2.h
    fcvt z19.s, p2/m, z19.h
    fcvt z17.s, p2/m, z17.h
    fcvt z18.s, p2/m, z18.h
    fcvt z16.s, p2/m, z16.h
    fmad z19.s, p2/M, z6.s, z1.s
    fmad z17.s, p2/M, z6.s, z0.s
    fmad z18.s, p2/M, z6.s, z31.s
    fmad z16.s, p2/M, z6.s, z30.s
    fcvt z19.h, p2/m, z19.s
    fcvt z17.h, p2/m, z17.s
    fcvt z18.h, p2/m, z18.s
    fcvt z16.h, p2/m, z16.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    ld1h { z17.h }, p1/Z, [x7]
    ld1h { z16.h }, p0/Z, [x7, #1, MUL VL]
    zip1 z19.h, z17.h, z28.h
    zip2 z17.h, z17.h, z28.h
    zip1 z18.h, z16.h, z28.h
    zip2 z16.h, z16.h, z28.h
    fcvt z19.s, p2/m, z19.h
    fcvt z17.s, p2/m, z17.h
    fcvt z18.s, p2/m, z18.h
    fcvt z16.s, p2/m, z16.h
    fmad z19.s, p2/M, z6.s, z29.s
    fmad z17.s, p2/M, z6.s, z27.s
    fmad z18.s, p2/M, z6.s, z26.s
    fmad z16.s, p2/M, z6.s, z25.s
    fcvt z19.h, p2/m, z19.s
    fcvt z17.h, p2/m, z17.s
    fcvt z18.h, p2/m, z18.s
    fcvt z16.h, p2/m, z16.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    ld1h { z17.h }, p1/Z, [x7]
    ld1h { z16.h }, p0/Z, [x7, #1, MUL VL]
    zip1 z19.h, z17.h, z20.h
    zip2 z17.h, z17.h, z20.h
    zip1 z18.h, z16.h, z20.h
    zip2 z16.h, z16.h, z20.h
    fcvt z19.s, p2/m, z19.h
    fcvt z17.s, p2/m, z17.h
    fcvt z18.s, p2/m, z18.h
    fcvt z16.s, p2/m, z16.h
    fmad z19.s, p2/M, z6.s, z24.s
    fmad z17.s, p2/M, z6.s, z23.s
    fmad z18.s, p2/M, z6.s, z22.s
    fmad z16.s, p2/M, z6.s, z21.s
    fcvt z19.h, p2/m, z19.s
    fcvt z17.h, p2/m, z17.s
    fcvt z18.h, p2/m, z18.s
    fcvt z16.h, p2/m, z16.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_31
    fmov z21.h, #0.0
    ld1h { z17.h }, p1/Z, [x7]
    ld1h { z16.h }, p0/Z, [x7, #1, MUL VL]
    KAI_ASM_INST(0xc082081f)  // mova z31.s, p2/M, za0h.s[x12]
    KAI_ASM_INST(0xc082089e)  // mova z30.s, p2/M, za1h.s[x12]
    fmul z31.s, z31.s, z9.s
    KAI_ASM_INST(0xc082091d)  // mova z29.s, p2/M, za2h.s[x12]
    fmul z30.s, z30.s, z9.s
    zip1 z19.h, z17.h, z21.h
    zip2 z17.h, z17.h, z21.h
    KAI_ASM_INST(0xc0820994)  // mova z20.s, p2/M, za3h.s[x12]
    zip1 z18.h, z16.h, z21.h
    zip2 z16.h, z16.h, z21.h
    fmul z29.s, z29.s, z9.s
    fmul z20.s, z20.s, z9.s
    KAI_ASM_INST(0xc082083c)  // mova z28.s, p2/M, za0h.s[x12, #1]
    KAI_ASM_INST(0xc082085b)  // mova z27.s, p2/M, za0h.s[x12, #2]
    subs x1, x1, #0x1
    fmul z28.s, z28.s, z9.s
    fcvt z19.s, p2/m, z19.h
    fcvt z17.s, p2/m, z17.h
    KAI_ASM_INST(0xc08208ba)  // mova z26.s, p2/M, za1h.s[x12, #1]
    fcvt z18.s, p2/m, z18.h
    fcvt z16.s, p2/m, z16.h
    KAI_ASM_INST(0xc08208d9)  // mova z25.s, p2/M, za1h.s[x12, #2]
    KAI_ASM_INST(0xc0820938)  // mova z24.s, p2/M, za2h.s[x12, #1]
    fmul z27.s, z27.s, z9.s
    fmul z26.s, z26.s, z9.s
    KAI_ASM_INST(0xc0820957)  // mova z23.s, p2/M, za2h.s[x12, #2]
    fmul z25.s, z25.s, z9.s
    fmul z24.s, z24.s, z9.s
    fmad z19.s, p2/M, z6.s, z31.s
    fmad z17.s, p2/M, z6.s, z30.s
    KAI_ASM_INST(0xc08209b6)  // mova z22.s, p2/M, za3h.s[x12, #1]
    fmad z18.s, p2/M, z6.s, z29.s
    fmad z16.s, p2/M, z6.s, z20.s
    KAI_ASM_INST(0xc08209d5)  // mova z21.s, p2/M, za3h.s[x12, #2]
    fmul z23.s, z23.s, z9.s
    fmul z22.s, z22.s, z9.s
    fmul z21.s, z21.s, z9.s
    fcvt z19.h, p2/m, z19.s
    fcvt z17.h, p2/m, z17.s
    fcvt z18.h, p2/m, z18.s
    fcvt z16.h, p2/m, z16.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    beq label_31
    fmov z20.h, #0.0
    ld1h { z17.h }, p1/Z, [x7]
    subs x1, x1, #0x1
    ld1h { z16.h }, p0/Z, [x7, #1, MUL VL]
    zip1 z19.h, z17.h, z20.h
    zip2 z17.h, z17.h, z20.h
    zip1 z18.h, z16.h, z20.h
    zip2 z16.h, z16.h, z20.h
    fcvt z19.s, p2/m, z19.h
    fcvt z17.s, p2/m, z17.h
    fcvt z18.s, p2/m, z18.h
    fcvt z16.s, p2/m, z16.h
    fmad z19.s, p2/M, z6.s, z28.s
    fmad z17.s, p2/M, z6.s, z26.s
    fmad z18.s, p2/M, z6.s, z24.s
    fmad z16.s, p2/M, z6.s, z22.s
    fcvt z19.h, p2/m, z19.s
    fcvt z17.h, p2/m, z17.s
    fcvt z18.h, p2/m, z18.s
    fcvt z16.h, p2/m, z16.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
    add x7, x7, x6
    beq label_31
    fmov z20.h, #0.0
    ld1h { z17.h }, p1/Z, [x7]
    ld1h { z16.h }, p0/Z, [x7, #1, MUL VL]
    zip1 z19.h, z17.h, z20.h
    zip2 z17.h, z17.h, z20.h
    zip1 z18.h, z16.h, z20.h
    zip2 z16.h, z16.h, z20.h
    fcvt z19.s, p2/m, z19.h
    fcvt z17.s, p2/m, z17.h
    fcvt z18.s, p2/m, z18.h
    fcvt z16.s, p2/m, z16.h
    fmad z19.s, p2/M, z6.s, z27.s
    fmad z17.s, p2/M, z6.s, z25.s
    fmad z18.s, p2/M, z6.s, z23.s
    fmad z16.s, p2/M, z6.s, z21.s
    fcvt z19.h, p2/m, z19.s
    fcvt z17.h, p2/m, z17.s
    fcvt z18.h, p2/m, z18.s
    fcvt z16.h, p2/m, z16.s
    uzp1 z17.h, z19.h, z17.h
    uzp1 z16.h, z18.h, z16.h
    fmin z17.h, p2/M, z17.h, z7.h
    fmin z16.h, p2/M, z16.h, z7.h
    fmax z17.h, p2/M, z17.h, z8.h
    fmax z16.h, p2/M, z16.h, z8.h
    st1h { z17.h }, p1, [x7]
    st1h { z16.h }, p0, [x7, #1, MUL VL]
KAI_ASM_LABEL(label_31)  // Store to output array: Accumulator row 0 Oddments: Skip
KAI_ASM_LABEL(label_33)  // Store to output array: End
    tbz x24, #0, label_35
    mov x12, #0
    cntw x7
    cntw x6
    cntw x5, ALL, MUL #2
    cntw x4, ALL, MUL #3
KAI_ASM_LABEL(label_34)  // Store to output array: Refill accumulators: Loop
    addvl x3, x23, #4
    addvl x2, x23, #8
    KAI_ASM_INST(0xe09f0ae0)  // ld1w { za0h.s[x12] }, p2/Z, [x23, XZR, LSL #2]
    addvl x1, x23, #12
    KAI_ASM_INST(0xe09f0864)  // ld1w { za1h.s[x12] }, p2/Z, [x3, XZR, LSL #2]
    KAI_ASM_INST(0xe09f0848)  // ld1w { za2h.s[x12] }, p2/Z, [x2, XZR, LSL #2]
    KAI_ASM_INST(0xe09f082c)  // ld1w { za3h.s[x12] }, p2/Z, [x1, XZR, LSL #2]
    KAI_ASM_INST(0xe0860ae1)  // ld1w { za0h.s[x12, #1] }, p2/Z, [x23, x6, LSL #2]
    KAI_ASM_INST(0xe0860865)  // ld1w { za1h.s[x12, #1] }, p2/Z, [x3, x6, LSL #2]
    KAI_ASM_INST(0xe0860849)  // ld1w { za2h.s[x12, #1] }, p2/Z, [x2, x6, LSL #2]
    KAI_ASM_INST(0xe086082d)  // ld1w { za3h.s[x12, #1] }, p2/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xe0850ae2)  // ld1w { za0h.s[x12, #2] }, p2/Z, [x23, x5, LSL #2]
    KAI_ASM_INST(0xe0850866)  // ld1w { za1h.s[x12, #2] }, p2/Z, [x3, x5, LSL #2]
    KAI_ASM_INST(0xe085084a)  // ld1w { za2h.s[x12, #2] }, p2/Z, [x2, x5, LSL #2]
    KAI_ASM_INST(0xe085082e)  // ld1w { za3h.s[x12, #2] }, p2/Z, [x1, x5, LSL #2]
    KAI_ASM_INST(0xe0840ae3)  // ld1w { za0h.s[x12, #3] }, p2/Z, [x23, x4, LSL #2]
    addvl x23, x23, #16
    KAI_ASM_INST(0xe0840867)  // ld1w { za1h.s[x12, #3] }, p2/Z, [x3, x4, LSL #2]
    KAI_ASM_INST(0xe084084b)  // ld1w { za2h.s[x12, #3] }, p2/Z, [x2, x4, LSL #2]
    KAI_ASM_INST(0xe084082f)  // ld1w { za3h.s[x12, #3] }, p2/Z, [x1, x4, LSL #2]
    add x12, x12, #0x4
    cmp x12, x7
    blt label_34
KAI_ASM_LABEL(label_35)  // End block
    incw x13, ALL, MUL #4
    cmp x13, x16
    blt label_4
    ldr x1, [x0, #0x70]
    incw x19
    mov x22, x21
    cmp x19, x17
    mov x15, x11
    add x21, x22, x1
    blt label_3
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldp x21, x22, [sp, 16]
    ldp x23, x24, [sp, 32]
    ldp d8, d9, [sp, 48]
    ldp d10, d11, [sp, 64]
    ldp d12, d13, [sp, 80]
    ldp d14, d15, [sp, 96]
    ldp x19, x20, [sp], 112
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sme_interleaved_nomerge_fp16fp32fp16_mopa_1VLx4VL)

    KAI_ASM_END
