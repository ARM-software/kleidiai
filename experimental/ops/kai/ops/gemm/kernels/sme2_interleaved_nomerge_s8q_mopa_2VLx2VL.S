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

    KAI_ASM_CODE(sme2_interleaved_nomerge_s8q_mopa_2VLx2VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_s8q_mopa_2VLx2VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_s8q_mopa_2VLx2VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_s8q_mopa_2VLx2VL)
    stp x19, x20, [sp, -96]!
    stp x21, x22, [sp, 16]
    stp d8, d9, [sp, 32]
    stp d10, d11, [sp, 48]
    stp d12, d13, [sp, 64]
    stp d14, d15, [sp, 80]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x22, #0
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    ptrue p1.b
    ldr x2, [x0, #0x50]
    ldr x3, [x0, #0x78]
    cmp x1, XZR
    ldr x21, [x0, #0x68]
    cset x1, NE
    cmp x2, XZR
    ldr x2, [x0, #0x70]
    orr x22, x22, x1
    cset x1, EQ
    cmp x3, XZR
    orr x22, x22, x1, LSL #1
    cset x1, NE
    mov x20, x21
    orr x22, x22, x1, LSL #2
    add x19, x21, x2
    tbz x22, #0, label_2
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040c6a8)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x21]
    KAI_ASM_INST(0xa041c6b4)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c6a4)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c6a0)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840500)  // mova za0h.s[x12], { z8.s-z11.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840681)  // mova za1h.s[x12], { z20.s-z23.s }
    KAI_ASM_INST(0xc0840482)  // mova za2h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xc0840403)  // mova za3h.s[x12], { z0.s-z3.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x17, [x0, #0x10]
    mov x16, #0
    ldr x15, [x0, #0]
    ldr x14, [x0, #0x8]
    add x17, x17, #0x3
    ldr x13, [x0, #0x20]
    lsr x17, x17, #0x2
KAI_ASM_LABEL(label_3)  // M loop
    ldr x11, [x0, #0x30]
    mov x10, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x9, x13
    KAI_ASM_INST(0x25ae4550)  // whilelt pn8.s, x10, x14, VLx2
    tbnz x22, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    KAI_ASM_INST(0xa00a4026)  // ld1w { z6.s-z7.s }, p8/Z, [x1, x10, LSL #2]
    KAI_ASM_INST(0xc09024c0)  // addha za0.s, p1/M, p1/M, z6.s
    KAI_ASM_INST(0xc09024e2)  // addha za2.s, p1/M, p1/M, z7.s
    KAI_ASM_INST(0xc09024c1)  // addha za1.s, p1/M, p1/M, z6.s
    KAI_ASM_INST(0xc09024e3)  // addha za3.s, p1/M, p1/M, z7.s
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
    KAI_ASM_INST(0xa1408520)  // ld1b { z0.b, z4.b, z8.b, z12.b }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa0418534)  // ld1b { z20.b-z23.b }, pn9.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    KAI_ASM_INST(0xa0408570)  // ld1b { z16.b-z19.b }, pn9.b/Z, [x11]
    KAI_ASM_INST(0xa1418563)  // ld1b { z3.b, z7.b, z11.b, z15.b }, pn9.b/Z, [x11, #0x4, MUL VL]
    addvl x11, x11, #8
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0902400)  // smopa za0.s, p1/M, p1/M, z0.b, z16.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa0912402)  // smopa za2.s, p1/M, p1/M, z0.b, z17.b
    KAI_ASM_INST(0xa0902481)  // smopa za1.s, p1/M, p1/M, z4.b, z16.b
    KAI_ASM_INST(0xa0912483)  // smopa za3.s, p1/M, p1/M, z4.b, z17.b
    KAI_ASM_INST(0xa0922500)  // smopa za0.s, p1/M, p1/M, z8.b, z18.b
    KAI_ASM_INST(0xa0932502)  // smopa za2.s, p1/M, p1/M, z8.b, z19.b
    KAI_ASM_INST(0xa0922581)  // smopa za1.s, p1/M, p1/M, z12.b, z18.b
    KAI_ASM_INST(0xa0932583)  // smopa za3.s, p1/M, p1/M, z12.b, z19.b
    KAI_ASM_INST(0xa1408520)  // ld1b { z0.b, z4.b, z8.b, z12.b }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa0832680)  // smopa za0.s, p1/M, p1/M, z20.b, z3.b
    KAI_ASM_INST(0xa0408570)  // ld1b { z16.b-z19.b }, pn9.b/Z, [x11]
    KAI_ASM_INST(0xa0872682)  // smopa za2.s, p1/M, p1/M, z20.b, z7.b
    KAI_ASM_INST(0xa08326a1)  // smopa za1.s, p1/M, p1/M, z21.b, z3.b
    KAI_ASM_INST(0xa08726a3)  // smopa za3.s, p1/M, p1/M, z21.b, z7.b
    KAI_ASM_INST(0xa08b26c0)  // smopa za0.s, p1/M, p1/M, z22.b, z11.b
    KAI_ASM_INST(0xa08f26c2)  // smopa za2.s, p1/M, p1/M, z22.b, z15.b
    KAI_ASM_INST(0xa08b26e1)  // smopa za1.s, p1/M, p1/M, z23.b, z11.b
    KAI_ASM_INST(0xa08f26e3)  // smopa za3.s, p1/M, p1/M, z23.b, z15.b
    KAI_ASM_INST(0xa0418534)  // ld1b { z20.b-z23.b }, pn9.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    KAI_ASM_INST(0xa1418563)  // ld1b { z3.b, z7.b, z11.b, z15.b }, pn9.b/Z, [x11, #0x4, MUL VL]
    addvl x11, x11, #8
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0902400)  // smopa za0.s, p1/M, p1/M, z0.b, z16.b
    KAI_ASM_INST(0xa0912402)  // smopa za2.s, p1/M, p1/M, z0.b, z17.b
    KAI_ASM_INST(0xa0902481)  // smopa za1.s, p1/M, p1/M, z4.b, z16.b
    KAI_ASM_INST(0xa0912483)  // smopa za3.s, p1/M, p1/M, z4.b, z17.b
    KAI_ASM_INST(0xa0922500)  // smopa za0.s, p1/M, p1/M, z8.b, z18.b
    KAI_ASM_INST(0xa0932502)  // smopa za2.s, p1/M, p1/M, z8.b, z19.b
    KAI_ASM_INST(0xa0922581)  // smopa za1.s, p1/M, p1/M, z12.b, z18.b
    KAI_ASM_INST(0xa0932583)  // smopa za3.s, p1/M, p1/M, z12.b, z19.b
    KAI_ASM_INST(0xa0832680)  // smopa za0.s, p1/M, p1/M, z20.b, z3.b
    KAI_ASM_INST(0xa0872682)  // smopa za2.s, p1/M, p1/M, z20.b, z7.b
    KAI_ASM_INST(0xa08326a1)  // smopa za1.s, p1/M, p1/M, z21.b, z3.b
    KAI_ASM_INST(0xa08726a3)  // smopa za3.s, p1/M, p1/M, z21.b, z7.b
    KAI_ASM_INST(0xa08b26c0)  // smopa za0.s, p1/M, p1/M, z22.b, z11.b
    KAI_ASM_INST(0xa08f26c2)  // smopa za2.s, p1/M, p1/M, z22.b, z15.b
    KAI_ASM_INST(0xa08b26e1)  // smopa za1.s, p1/M, p1/M, z23.b, z11.b
    KAI_ASM_INST(0xa08f26e3)  // smopa za3.s, p1/M, p1/M, z23.b, z15.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    KAI_ASM_INST(0xa040053c)  // ld1b { z28.b-z29.b }, pn9.b/Z, [x9]
    subs x1, x1, #0x1
    addvl x9, x9, #2
    KAI_ASM_INST(0xa0400574)  // ld1b { z20.b-z21.b }, pn9.b/Z, [x11]
    addvl x11, x11, #2
    KAI_ASM_INST(0xa0942780)  // smopa za0.s, p1/M, p1/M, z28.b, z20.b
    KAI_ASM_INST(0xa0952782)  // smopa za2.s, p1/M, p1/M, z28.b, z21.b
    KAI_ASM_INST(0xa09427a1)  // smopa za1.s, p1/M, p1/M, z29.b, z20.b
    KAI_ASM_INST(0xa09527a3)  // smopa za3.s, p1/M, p1/M, z29.b, z21.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    KAI_ASM_INST(0xa040453a)  // ld1w { z26.s-z27.s }, pn9.b/Z, [x9]
    addvl x9, x9, #2
    KAI_ASM_INST(0xc0912740)  // addva za0.s, p1/M, p1/M, z26.s
    KAI_ASM_INST(0xc0912742)  // addva za2.s, p1/M, p1/M, z26.s
    KAI_ASM_INST(0xc0912761)  // addva za1.s, p1/M, p1/M, z27.s
    KAI_ASM_INST(0xc0912763)  // addva za3.s, p1/M, p1/M, z27.s
    tbz x22, #1, label_15
    tbz x22, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c6a4)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x21]
    KAI_ASM_INST(0xc0860414)  // mova { z20.s-z23.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c6bc)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860468)  // mova { z8.s-z11.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c6a0)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c6b8)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840480)  // mova za0h.s[x12], { z4.s-z7.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840781)  // mova za1h.s[x12], { z28.s-z31.s }
    KAI_ASM_INST(0xa060c694)  // st1w { z20.s-z23.s }, pn9.b, [x20]
    KAI_ASM_INST(0xc0840402)  // mova za2h.s[x12], { z0.s-z3.s }
    KAI_ASM_INST(0xa061c690)  // st1w { z16.s-z19.s }, pn9.b, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840703)  // mova za3h.s[x12], { z24.s-z27.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c68c)  // st1w { z12.s-z15.s }, pn9.b, [x20, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c688)  // st1w { z8.s-z11.s }, pn9.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_12
    b label_29
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860434)  // mova { z20.s-z23.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860450)  // mova { z16.s-z19.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860460)  // mova { z0.s-z3.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c684)  // st1w { z4.s-z7.s }, pn9.b, [x20]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c694)  // st1w { z20.s-z23.s }, pn9.b, [x20, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c690)  // st1w { z16.s-z19.s }, pn9.b, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c680)  // st1w { z0.s-z3.s }, pn9.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_14
    b label_29
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x15, x16
    cntw x6
    ldr x5, [x0, #0x58]
    whilelt p0.h, x10, x14
    add x8, x8, x10  // C += n
    madd x8, x16, x5, x8  // C += m * ldc
    tbz x22, #2, label_16
    ldr x2, [x0, #0x78]
    ldr x1, [x0, #0x88]
    add x2, x2, x10, LSL #2
    add x1, x1, x10, LSL #2
    KAI_ASM_INST(0xa1404042)  // ld1w { z2.s, z10.s }, p8/Z, [x2]
    KAI_ASM_INST(0xa1404023)  // ld1w { z3.s, z11.s }, p8/Z, [x1]
    b label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Load quantization parameters: Per tensor
    add x2, x0, #0xa0
    add x1, x0, #0xa4
    KAI_ASM_INST(0x8540c442)  // ld1rw { z2.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c423)  // ld1rw { z3.s }, p1/Z, [x1]
    mov z10.d, z2.d
    mov z11.d, z3.d
KAI_ASM_LABEL(label_17)  // Store to output array: Load quantization parameters: Done
    cmp x7, x6
    add x1, x0, #0x9c
    csel x4, x7, x6, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c420)  // ld1rw { z0.s }, p1/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c475)  // ld1rw { z21.s }, p1/Z, [x3]
    KAI_ASM_INST(0x8540c434)  // ld1rw { z20.s }, p1/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_19
KAI_ASM_LABEL(label_18)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860418)  // mova { z24.s-z27.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    KAI_ASM_INST(0xc1a2ac18)  // sqdmulh { z24.s-z27.s }, { z24.s-z27.s }, z2.s
    add x12, x12, #0x4
    KAI_ASM_INST(0xc1aaac1c)  // sqdmulh { z28.s-z31.s }, { z28.s-z31.s }, z10.s
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xc1a3aa38)  // srshl { z24.s-z27.s }, { z24.s-z27.s }, z3.s
    KAI_ASM_INST(0xc1abaa3c)  // srshl { z28.s-z31.s }, { z28.s-z31.s }, z11.s
    KAI_ASM_INST(0xc1a0ab18)  // add { z24.s-z27.s }, { z24.s-z27.s }, z0.s
    KAI_ASM_INST(0xc1a0ab1c)  // add { z28.s-z31.s }, { z28.s-z31.s }, z0.s
    KAI_ASM_INST(0xc1b4ceb8)  // sclamp { z24.s-z27.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4cebc)  // sclamp { z28.s-z31.s }, z21.s, z20.s
    uzp1 z19.b, z24.b, z28.b
    uzp1 z18.b, z25.b, z29.b
    uzp1 z17.b, z26.b, z30.b
    uzp1 z16.b, z27.b, z31.b
    st1b { z19.h }, p0, [x8]
    add x8, x8, x5
    st1b { z18.h }, p0, [x8]
    add x8, x8, x5
    st1b { z17.h }, p0, [x8]
    add x8, x8, x5
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    blt label_18
KAI_ASM_LABEL(label_19)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_21
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    KAI_ASM_INST(0xc1a2ac04)  // sqdmulh { z4.s-z7.s }, { z4.s-z7.s }, z2.s
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc1aaac1c)  // sqdmulh { z28.s-z31.s }, { z28.s-z31.s }, z10.s
    KAI_ASM_INST(0xc1a3aa24)  // srshl { z4.s-z7.s }, { z4.s-z7.s }, z3.s
    KAI_ASM_INST(0xc1abaa3c)  // srshl { z28.s-z31.s }, { z28.s-z31.s }, z11.s
    KAI_ASM_INST(0xc1a0ab04)  // add { z4.s-z7.s }, { z4.s-z7.s }, z0.s
    KAI_ASM_INST(0xc1a0ab1c)  // add { z28.s-z31.s }, { z28.s-z31.s }, z0.s
    KAI_ASM_INST(0xc1b4cea4)  // sclamp { z4.s-z7.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4cebc)  // sclamp { z28.s-z31.s }, z21.s, z20.s
    uzp1 z16.b, z4.b, z28.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    beq label_21
    subs x1, x1, #0x1
    uzp1 z16.b, z5.b, z29.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    beq label_21
    uzp1 z16.b, z6.b, z30.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
KAI_ASM_LABEL(label_21)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_26
    cmp x7, x6
    mov x12, #0
    csel x1, x7, x6, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_23
KAI_ASM_LABEL(label_22)  // Store to output array: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc086042c)  // mova { z12.s-z15.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    KAI_ASM_INST(0xc1a2ac0c)  // sqdmulh { z12.s-z15.s }, { z12.s-z15.s }, z2.s
    add x12, x12, #0x4
    KAI_ASM_INST(0xc1aaac1c)  // sqdmulh { z28.s-z31.s }, { z28.s-z31.s }, z10.s
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xc1a3aa2c)  // srshl { z12.s-z15.s }, { z12.s-z15.s }, z3.s
    KAI_ASM_INST(0xc1abaa3c)  // srshl { z28.s-z31.s }, { z28.s-z31.s }, z11.s
    KAI_ASM_INST(0xc1a0ab0c)  // add { z12.s-z15.s }, { z12.s-z15.s }, z0.s
    KAI_ASM_INST(0xc1a0ab1c)  // add { z28.s-z31.s }, { z28.s-z31.s }, z0.s
    KAI_ASM_INST(0xc1b4ceac)  // sclamp { z12.s-z15.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4cebc)  // sclamp { z28.s-z31.s }, z21.s, z20.s
    uzp1 z19.b, z12.b, z28.b
    uzp1 z18.b, z13.b, z29.b
    uzp1 z17.b, z14.b, z30.b
    uzp1 z16.b, z15.b, z31.b
    st1b { z19.h }, p0, [x8]
    add x8, x8, x5
    st1b { z18.h }, p0, [x8]
    add x8, x8, x5
    st1b { z17.h }, p0, [x8]
    add x8, x8, x5
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    blt label_22
KAI_ASM_LABEL(label_23)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_25
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860470)  // mova { z16.s-z19.s }, za3h.s[x12]
    KAI_ASM_INST(0xc1a2ac04)  // sqdmulh { z4.s-z7.s }, { z4.s-z7.s }, z2.s
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc1aaac10)  // sqdmulh { z16.s-z19.s }, { z16.s-z19.s }, z10.s
    KAI_ASM_INST(0xc1a3aa24)  // srshl { z4.s-z7.s }, { z4.s-z7.s }, z3.s
    KAI_ASM_INST(0xc1abaa30)  // srshl { z16.s-z19.s }, { z16.s-z19.s }, z11.s
    KAI_ASM_INST(0xc1a0ab04)  // add { z4.s-z7.s }, { z4.s-z7.s }, z0.s
    KAI_ASM_INST(0xc1a0ab10)  // add { z16.s-z19.s }, { z16.s-z19.s }, z0.s
    KAI_ASM_INST(0xc1b4cea4)  // sclamp { z4.s-z7.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4ceb0)  // sclamp { z16.s-z19.s }, z21.s, z20.s
    uzp1 z16.b, z4.b, z16.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    beq label_25
    subs x1, x1, #0x1
    uzp1 z16.b, z5.b, z17.b
    st1b { z16.h }, p0, [x8]
    add x8, x8, x5
    beq label_25
    uzp1 z16.b, z6.b, z18.b
    st1b { z16.h }, p0, [x8]
KAI_ASM_LABEL(label_25)  // Store to output array: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_26)  // Store to output array: No more blocks
    tbz x22, #0, label_29
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_28)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c6a0)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x21]
    KAI_ASM_INST(0xa041c6ac)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c6bc)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c6a4)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840400)  // mova za0h.s[x12], { z0.s-z3.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840581)  // mova za1h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840782)  // mova za2h.s[x12], { z28.s-z31.s }
    KAI_ASM_INST(0xc0840483)  // mova za3h.s[x12], { z4.s-z7.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_28
KAI_ASM_LABEL(label_29)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_s8q_mopa_2VLx2VL)

    KAI_ASM_END
