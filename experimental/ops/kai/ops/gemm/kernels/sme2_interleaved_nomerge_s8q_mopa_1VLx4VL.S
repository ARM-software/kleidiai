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

    KAI_ASM_CODE(sme2_interleaved_nomerge_s8q_mopa_1VLx4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_s8q_mopa_1VLx4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_s8q_mopa_1VLx4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_s8q_mopa_1VLx4VL)
    stp x19, x20, [sp, -80]!
    stp d8, d9, [sp, 16]
    stp d10, d11, [sp, 32]
    stp d12, d13, [sp, 48]
    stp d14, d15, [sp, 64]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x20, #0
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    ptrue p1.b
    ldr x2, [x0, #0x50]
    ldr x3, [x0, #0x78]
    cmp x1, XZR
    ldr x19, [x0, #0x68]
    cset x1, NE
    cmp x2, XZR
    ldr x2, [x0, #0x70]
    orr x20, x20, x1
    cset x1, EQ
    cmp x3, XZR
    orr x20, x20, x1, LSL #1
    cset x1, NE
    mov x17, x19
    orr x20, x20, x1, LSL #2
    add x16, x19, x2
    tbz x20, #0, label_2
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040c678)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041c67c)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c674)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c660)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840700)  // mova za0h.s[x12], { z24.s-z27.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840781)  // mova za1h.s[x12], { z28.s-z31.s }
    KAI_ASM_INST(0xc0840682)  // mova za2h.s[x12], { z20.s-z23.s }
    KAI_ASM_INST(0xc0840403)  // mova za3h.s[x12], { z0.s-z3.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x15, [x0, #0x10]
    mov x14, #0
    ldr x13, [x0, #0]
    ldr x11, [x0, #0x8]
    add x15, x15, #0x3
    ldr x10, [x0, #0x20]
    lsr x15, x15, #0x2
KAI_ASM_LABEL(label_3)  // M loop
    ldr x9, [x0, #0x30]
    mov x8, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x7, x10
    KAI_ASM_INST(0x25ab6510)  // whilelt pn8.s, x8, x11, VLx4
    tbnz x20, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    KAI_ASM_INST(0xa008c030)  // ld1w { z16.s-z19.s }, p8/Z, [x1, x8, LSL #2]
    KAI_ASM_INST(0xc0902600)  // addha za0.s, p1/M, p1/M, z16.s
    KAI_ASM_INST(0xc0902621)  // addha za1.s, p1/M, p1/M, z17.s
    KAI_ASM_INST(0xc0902642)  // addha za2.s, p1/M, p1/M, z18.s
    KAI_ASM_INST(0xc0902663)  // addha za3.s, p1/M, p1/M, z19.s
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
    KAI_ASM_INST(0xa14084e1)  // ld1b { z1.b, z5.b, z9.b, z13.b }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa1408530)  // ld1b { z16.b, z20.b, z24.b, z28.b }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa1418533)  // ld1b { z19.b, z23.b, z27.b, z31.b }, pn9.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0xa1428522)  // ld1b { z2.b, z6.b, z10.b, z14.b }, pn9.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0xa1438532)  // ld1b { z18.b, z22.b, z26.b, z30.b }, pn9.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0902420)  // smopa za0.s, p1/M, p1/M, z1.b, z16.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa0942421)  // smopa za1.s, p1/M, p1/M, z1.b, z20.b
    KAI_ASM_INST(0xa0982422)  // smopa za2.s, p1/M, p1/M, z1.b, z24.b
    KAI_ASM_INST(0xa09c2423)  // smopa za3.s, p1/M, p1/M, z1.b, z28.b
    KAI_ASM_INST(0xa1408530)  // ld1b { z16.b, z20.b, z24.b, z28.b }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa09324a0)  // smopa za0.s, p1/M, p1/M, z5.b, z19.b
    KAI_ASM_INST(0xa09724a1)  // smopa za1.s, p1/M, p1/M, z5.b, z23.b
    KAI_ASM_INST(0xa09b24a2)  // smopa za2.s, p1/M, p1/M, z5.b, z27.b
    KAI_ASM_INST(0xa09f24a3)  // smopa za3.s, p1/M, p1/M, z5.b, z31.b
    KAI_ASM_INST(0xa1418533)  // ld1b { z19.b, z23.b, z27.b, z31.b }, pn9.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0xa0822520)  // smopa za0.s, p1/M, p1/M, z9.b, z2.b
    KAI_ASM_INST(0xa0862521)  // smopa za1.s, p1/M, p1/M, z9.b, z6.b
    KAI_ASM_INST(0xa08a2522)  // smopa za2.s, p1/M, p1/M, z9.b, z10.b
    KAI_ASM_INST(0xa08e2523)  // smopa za3.s, p1/M, p1/M, z9.b, z14.b
    KAI_ASM_INST(0xa1428522)  // ld1b { z2.b, z6.b, z10.b, z14.b }, pn9.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0xa09225a0)  // smopa za0.s, p1/M, p1/M, z13.b, z18.b
    KAI_ASM_INST(0xa09625a1)  // smopa za1.s, p1/M, p1/M, z13.b, z22.b
    KAI_ASM_INST(0xa09a25a2)  // smopa za2.s, p1/M, p1/M, z13.b, z26.b
    KAI_ASM_INST(0xa09e25a3)  // smopa za3.s, p1/M, p1/M, z13.b, z30.b
    KAI_ASM_INST(0xa14084e1)  // ld1b { z1.b, z5.b, z9.b, z13.b }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa1438532)  // ld1b { z18.b, z22.b, z26.b, z30.b }, pn9.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0902420)  // smopa za0.s, p1/M, p1/M, z1.b, z16.b
    KAI_ASM_INST(0xa0942421)  // smopa za1.s, p1/M, p1/M, z1.b, z20.b
    KAI_ASM_INST(0xa0982422)  // smopa za2.s, p1/M, p1/M, z1.b, z24.b
    KAI_ASM_INST(0xa09c2423)  // smopa za3.s, p1/M, p1/M, z1.b, z28.b
    KAI_ASM_INST(0xa09324a0)  // smopa za0.s, p1/M, p1/M, z5.b, z19.b
    KAI_ASM_INST(0xa09724a1)  // smopa za1.s, p1/M, p1/M, z5.b, z23.b
    KAI_ASM_INST(0xa09b24a2)  // smopa za2.s, p1/M, p1/M, z5.b, z27.b
    KAI_ASM_INST(0xa09f24a3)  // smopa za3.s, p1/M, p1/M, z5.b, z31.b
    KAI_ASM_INST(0xa0822520)  // smopa za0.s, p1/M, p1/M, z9.b, z2.b
    KAI_ASM_INST(0xa0862521)  // smopa za1.s, p1/M, p1/M, z9.b, z6.b
    KAI_ASM_INST(0xa08a2522)  // smopa za2.s, p1/M, p1/M, z9.b, z10.b
    KAI_ASM_INST(0xa08e2523)  // smopa za3.s, p1/M, p1/M, z9.b, z14.b
    KAI_ASM_INST(0xa09225a0)  // smopa za0.s, p1/M, p1/M, z13.b, z18.b
    KAI_ASM_INST(0xa09625a1)  // smopa za1.s, p1/M, p1/M, z13.b, z22.b
    KAI_ASM_INST(0xa09a25a2)  // smopa za2.s, p1/M, p1/M, z13.b, z26.b
    KAI_ASM_INST(0xa09e25a3)  // smopa za3.s, p1/M, p1/M, z13.b, z30.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1b { z16.b }, p1/Z, [x7]
    subs x1, x1, #0x1
    addvl x7, x7, #1
    KAI_ASM_INST(0xa0408524)  // ld1b { z4.b-z7.b }, pn9.b/Z, [x9]
    addvl x9, x9, #4
    KAI_ASM_INST(0xa0842600)  // smopa za0.s, p1/M, p1/M, z16.b, z4.b
    KAI_ASM_INST(0xa0852601)  // smopa za1.s, p1/M, p1/M, z16.b, z5.b
    KAI_ASM_INST(0xa0862602)  // smopa za2.s, p1/M, p1/M, z16.b, z6.b
    KAI_ASM_INST(0xa0872603)  // smopa za3.s, p1/M, p1/M, z16.b, z7.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    ld1w { z15.s }, p1/Z, [x7]
    addvl x7, x7, #1
    KAI_ASM_INST(0xc09125e0)  // addva za0.s, p1/M, p1/M, z15.s
    KAI_ASM_INST(0xc09125e1)  // addva za1.s, p1/M, p1/M, z15.s
    KAI_ASM_INST(0xc09125e2)  // addva za2.s, p1/M, p1/M, z15.s
    KAI_ASM_INST(0xc09125e3)  // addva za3.s, p1/M, p1/M, z15.s
    tbz x20, #1, label_15
    tbz x20, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c664)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860438)  // mova { z24.s-z27.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c670)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xc0860454)  // mova { z20.s-z23.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860468)  // mova { z8.s-z11.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c66c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c660)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840480)  // mova za0h.s[x12], { z4.s-z7.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840601)  // mova za1h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xa060c63c)  // st1w { z28.s-z31.s }, pn9.b, [x17]
    KAI_ASM_INST(0xc0840582)  // mova za2h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xa061c638)  // st1w { z24.s-z27.s }, pn9.b, [x17, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840403)  // mova za3h.s[x12], { z0.s-z3.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c634)  // st1w { z20.s-z23.s }, pn9.b, [x17, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c628)  // st1w { z8.s-z11.s }, pn9.b, [x17, #0xc, MUL VL]
    addvl x17, x17, #16
    blt label_12
    b label_25
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860408)  // mova { z8.s-z11.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860470)  // mova { z16.s-z19.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c628)  // st1w { z8.s-z11.s }, pn9.b, [x17]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c624)  // st1w { z4.s-z7.s }, pn9.b, [x17, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c62c)  // st1w { z12.s-z15.s }, pn9.b, [x17, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c630)  // st1w { z16.s-z19.s }, pn9.b, [x17, #0xc, MUL VL]
    addvl x17, x17, #16
    blt label_14
    b label_25
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x6, [x0, #0x50]
    sub x4, x13, x14
    cntw x3
    ldr x5, [x0, #0x58]
    whilelt p0.b, x8, x11
    add x6, x6, x8  // C += n
    madd x6, x14, x5, x6  // C += m * ldc
    tbz x20, #2, label_16
    ldr x2, [x0, #0x78]
    ldr x1, [x0, #0x88]
    add x2, x2, x8, LSL #2
    add x1, x1, x8, LSL #2
    KAI_ASM_INST(0xa040c044)  // ld1w { z4.s-z7.s }, p8/Z, [x2]
    KAI_ASM_INST(0xa040c020)  // ld1w { z0.s-z3.s }, p8/Z, [x1]
    b label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Load quantization parameters: Per tensor
    add x2, x0, #0xa0
    add x1, x0, #0xa4
    KAI_ASM_INST(0x8540c444)  // ld1rw { z4.s }, p1/Z, [x2]
    KAI_ASM_INST(0x8540c420)  // ld1rw { z0.s }, p1/Z, [x1]
    mov z5.d, z4.d
    mov z6.d, z4.d
    mov z7.d, z4.d
    mov z1.d, z0.d
    mov z2.d, z0.d
    mov z3.d, z0.d
KAI_ASM_LABEL(label_17)  // Store to output array: Load quantization parameters: Done
    cmp x4, x3
    add x1, x0, #0x9c
    csel x4, x4, x3, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c428)  // ld1rw { z8.s }, p1/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x1
    KAI_ASM_INST(0x8540c475)  // ld1rw { z21.s }, p1/Z, [x3]
    KAI_ASM_INST(0x8540c434)  // ld1rw { z20.s }, p1/Z, [x1]
    mov x12, #0
    and x1, x4, #0x1
    cbz x2, label_19
KAI_ASM_LABEL(label_18)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860010)  // mova { z16.s-z17.s }, za0h.s[x12, 0:1]
    KAI_ASM_INST(0xc086005e)  // mova { z30.s-z31.s }, za1h.s[x12, 0:1]
    KAI_ASM_INST(0xc086009a)  // mova { z26.s-z27.s }, za2h.s[x12, 0:1]
    KAI_ASM_INST(0xc08600cc)  // mova { z12.s-z13.s }, za3h.s[x12, 0:1]
    KAI_ASM_INST(0xc1a4a410)  // sqdmulh { z16.s-z17.s }, { z16.s-z17.s }, z4.s
    KAI_ASM_INST(0xc1a5a41e)  // sqdmulh { z30.s-z31.s }, { z30.s-z31.s }, z5.s
    add x12, x12, #0x2
    KAI_ASM_INST(0xc1a6a41a)  // sqdmulh { z26.s-z27.s }, { z26.s-z27.s }, z6.s
    cmp x12, x2, LSL #1
    KAI_ASM_INST(0xc1a7a40c)  // sqdmulh { z12.s-z13.s }, { z12.s-z13.s }, z7.s
    KAI_ASM_INST(0xc1a0a230)  // srshl { z16.s-z17.s }, { z16.s-z17.s }, z0.s
    KAI_ASM_INST(0xc1a1a23e)  // srshl { z30.s-z31.s }, { z30.s-z31.s }, z1.s
    KAI_ASM_INST(0xc1a2a23a)  // srshl { z26.s-z27.s }, { z26.s-z27.s }, z2.s
    KAI_ASM_INST(0xc1a3a22c)  // srshl { z12.s-z13.s }, { z12.s-z13.s }, z3.s
    KAI_ASM_INST(0xc1a8a310)  // add { z16.s-z17.s }, { z16.s-z17.s }, z8.s
    KAI_ASM_INST(0xc1a8a31e)  // add { z30.s-z31.s }, { z30.s-z31.s }, z8.s
    KAI_ASM_INST(0xc1a8a31a)  // add { z26.s-z27.s }, { z26.s-z27.s }, z8.s
    KAI_ASM_INST(0xc1a8a30c)  // add { z12.s-z13.s }, { z12.s-z13.s }, z8.s
    KAI_ASM_INST(0xc1b4c6b0)  // sclamp { z16.s-z17.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4c6be)  // sclamp { z30.s-z31.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4c6ba)  // sclamp { z26.s-z27.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4c6ac)  // sclamp { z12.s-z13.s }, z21.s, z20.s
    uzp1 z19.b, z16.b, z30.b
    uzp1 z18.b, z17.b, z31.b
    uzp1 z17.b, z26.b, z12.b
    uzp1 z16.b, z27.b, z13.b
    uzp1 z17.b, z19.b, z17.b
    uzp1 z16.b, z18.b, z16.b
    st1b { z17.b }, p0, [x6]
    add x6, x6, x5
    st1b { z16.b }, p0, [x6]
    add x6, x6, x5
    blt label_18
KAI_ASM_LABEL(label_19)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_21
    KAI_ASM_INST(0xc086000a)  // mova { z10.s-z11.s }, za0h.s[x12, 0:1]
    KAI_ASM_INST(0xc086005a)  // mova { z26.s-z27.s }, za1h.s[x12, 0:1]
    KAI_ASM_INST(0xc086008e)  // mova { z14.s-z15.s }, za2h.s[x12, 0:1]
    KAI_ASM_INST(0xc08600d6)  // mova { z22.s-z23.s }, za3h.s[x12, 0:1]
    KAI_ASM_INST(0xc1a4a40a)  // sqdmulh { z10.s-z11.s }, { z10.s-z11.s }, z4.s
    KAI_ASM_INST(0xc1a5a41a)  // sqdmulh { z26.s-z27.s }, { z26.s-z27.s }, z5.s
    KAI_ASM_INST(0xc1a6a40e)  // sqdmulh { z14.s-z15.s }, { z14.s-z15.s }, z6.s
    KAI_ASM_INST(0xc1a7a416)  // sqdmulh { z22.s-z23.s }, { z22.s-z23.s }, z7.s
    KAI_ASM_INST(0xc1a0a22a)  // srshl { z10.s-z11.s }, { z10.s-z11.s }, z0.s
    KAI_ASM_INST(0xc1a1a23a)  // srshl { z26.s-z27.s }, { z26.s-z27.s }, z1.s
    KAI_ASM_INST(0xc1a2a22e)  // srshl { z14.s-z15.s }, { z14.s-z15.s }, z2.s
    KAI_ASM_INST(0xc1a3a236)  // srshl { z22.s-z23.s }, { z22.s-z23.s }, z3.s
    KAI_ASM_INST(0xc1a8a30a)  // add { z10.s-z11.s }, { z10.s-z11.s }, z8.s
    KAI_ASM_INST(0xc1a8a31a)  // add { z26.s-z27.s }, { z26.s-z27.s }, z8.s
    KAI_ASM_INST(0xc1a8a30e)  // add { z14.s-z15.s }, { z14.s-z15.s }, z8.s
    KAI_ASM_INST(0xc1a8a316)  // add { z22.s-z23.s }, { z22.s-z23.s }, z8.s
    KAI_ASM_INST(0xc1b4c6aa)  // sclamp { z10.s-z11.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4c6ba)  // sclamp { z26.s-z27.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4c6ae)  // sclamp { z14.s-z15.s }, z21.s, z20.s
    KAI_ASM_INST(0xc1b4c6b6)  // sclamp { z22.s-z23.s }, z21.s, z20.s
    uzp1 z17.b, z10.b, z26.b
    uzp1 z16.b, z14.b, z22.b
    uzp1 z16.b, z17.b, z16.b
    st1b { z16.b }, p0, [x6]
KAI_ASM_LABEL(label_21)  // Store to output array: Accumulator row 0 Oddments: Skip
    tbz x20, #0, label_25
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_24)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c678)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041c66c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c664)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c660)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840700)  // mova za0h.s[x12], { z24.s-z27.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840581)  // mova za1h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840482)  // mova za2h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xc0840403)  // mova za3h.s[x12], { z0.s-z3.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_24
KAI_ASM_LABEL(label_25)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_s8q_mopa_1VLx4VL)

    KAI_ASM_END
