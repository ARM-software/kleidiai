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

    KAI_ASM_CODE(sme2_interleaved_nomerge_s8s32_mopa_2VLx2VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_2VLx2VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_2VLx2VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_2VLx2VL)
    stp x19, x20, [sp, -96]!
    str x21, [sp, 16]
    stp d8, d9, [sp, 24]
    stp d10, d11, [sp, 40]
    stp d12, d13, [sp, 56]
    stp d14, d15, [sp, 72]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x21, #0
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    ptrue p0.b
    ldr x3, [x0, #0x50]
    ldr x20, [x0, #0x68]
    cmp x1, XZR
    ldr x2, [x0, #0x70]
    cset x1, NE
    cmp x3, XZR
    orr x21, x21, x1
    cset x1, EQ
    orr x21, x21, x1, LSL #1
    mov x19, x20
    add x17, x20, x2
    tbz x21, #0, label_2
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040c694)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x20]
    KAI_ASM_INST(0xa041c684)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c68c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c680)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x20, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840680)  // mova za0h.s[x12], { z20.s-z23.s }
    addvl x20, x20, #16
    KAI_ASM_INST(0xc0840481)  // mova za1h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xc0840582)  // mova za2h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840403)  // mova za3h.s[x12], { z0.s-z3.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x16, [x0, #0x10]
    mov x15, #0
    ldr x14, [x0, #0]
    ldr x13, [x0, #0x8]
    add x16, x16, #0x3
    ldr x11, [x0, #0x20]
    lsr x16, x16, #0x2
KAI_ASM_LABEL(label_3)  // M loop
    ldr x10, [x0, #0x30]
    mov x9, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x8, x11
    KAI_ASM_INST(0x25ad4530)  // whilelt pn8.s, x9, x13, VLx2
    tbnz x21, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    KAI_ASM_INST(0xa1094036)  // ld1w { z22.s, z30.s }, p8/Z, [x1, x9, LSL #2]
    KAI_ASM_INST(0xc09002c0)  // addha za0.s, p0/M, p0/M, z22.s
    KAI_ASM_INST(0xc09003c2)  // addha za2.s, p0/M, p0/M, z30.s
    KAI_ASM_INST(0xc09002c1)  // addha za1.s, p0/M, p0/M, z22.s
    KAI_ASM_INST(0xc09003c3)  // addha za3.s, p0/M, p0/M, z30.s
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x9
    mov x2, x15
    incw x1, ALL, MUL #2
    incw x2, ALL, MUL #2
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
    KAI_ASM_INST(0xa0408518)  // ld1b { z24.b-z27.b }, pn9.b/Z, [x8]
    KAI_ASM_INST(0xa0418514)  // ld1b { z20.b-z23.b }, pn9.b/Z, [x8, #0x4, MUL VL]
    addvl x8, x8, #8
    KAI_ASM_INST(0xa0408548)  // ld1b { z8.b-z11.b }, pn9.b/Z, [x10]
    KAI_ASM_INST(0xa0418550)  // ld1b { z16.b-z19.b }, pn9.b/Z, [x10, #0x4, MUL VL]
    addvl x10, x10, #8
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0880300)  // smopa za0.s, p0/M, p0/M, z24.b, z8.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa0890302)  // smopa za2.s, p0/M, p0/M, z24.b, z9.b
    KAI_ASM_INST(0xa0880321)  // smopa za1.s, p0/M, p0/M, z25.b, z8.b
    KAI_ASM_INST(0xa0890323)  // smopa za3.s, p0/M, p0/M, z25.b, z9.b
    KAI_ASM_INST(0xa08a0340)  // smopa za0.s, p0/M, p0/M, z26.b, z10.b
    KAI_ASM_INST(0xa08b0342)  // smopa za2.s, p0/M, p0/M, z26.b, z11.b
    KAI_ASM_INST(0xa08a0361)  // smopa za1.s, p0/M, p0/M, z27.b, z10.b
    KAI_ASM_INST(0xa08b0363)  // smopa za3.s, p0/M, p0/M, z27.b, z11.b
    KAI_ASM_INST(0xa0408518)  // ld1b { z24.b-z27.b }, pn9.b/Z, [x8]
    KAI_ASM_INST(0xa0900280)  // smopa za0.s, p0/M, p0/M, z20.b, z16.b
    KAI_ASM_INST(0xa0408548)  // ld1b { z8.b-z11.b }, pn9.b/Z, [x10]
    KAI_ASM_INST(0xa0910282)  // smopa za2.s, p0/M, p0/M, z20.b, z17.b
    KAI_ASM_INST(0xa09002a1)  // smopa za1.s, p0/M, p0/M, z21.b, z16.b
    KAI_ASM_INST(0xa09102a3)  // smopa za3.s, p0/M, p0/M, z21.b, z17.b
    KAI_ASM_INST(0xa09202c0)  // smopa za0.s, p0/M, p0/M, z22.b, z18.b
    KAI_ASM_INST(0xa09302c2)  // smopa za2.s, p0/M, p0/M, z22.b, z19.b
    KAI_ASM_INST(0xa09202e1)  // smopa za1.s, p0/M, p0/M, z23.b, z18.b
    KAI_ASM_INST(0xa09302e3)  // smopa za3.s, p0/M, p0/M, z23.b, z19.b
    KAI_ASM_INST(0xa0418514)  // ld1b { z20.b-z23.b }, pn9.b/Z, [x8, #0x4, MUL VL]
    addvl x8, x8, #8
    KAI_ASM_INST(0xa0418550)  // ld1b { z16.b-z19.b }, pn9.b/Z, [x10, #0x4, MUL VL]
    addvl x10, x10, #8
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0880300)  // smopa za0.s, p0/M, p0/M, z24.b, z8.b
    KAI_ASM_INST(0xa0890302)  // smopa za2.s, p0/M, p0/M, z24.b, z9.b
    KAI_ASM_INST(0xa0880321)  // smopa za1.s, p0/M, p0/M, z25.b, z8.b
    KAI_ASM_INST(0xa0890323)  // smopa za3.s, p0/M, p0/M, z25.b, z9.b
    KAI_ASM_INST(0xa08a0340)  // smopa za0.s, p0/M, p0/M, z26.b, z10.b
    KAI_ASM_INST(0xa08b0342)  // smopa za2.s, p0/M, p0/M, z26.b, z11.b
    KAI_ASM_INST(0xa08a0361)  // smopa za1.s, p0/M, p0/M, z27.b, z10.b
    KAI_ASM_INST(0xa08b0363)  // smopa za3.s, p0/M, p0/M, z27.b, z11.b
    KAI_ASM_INST(0xa0900280)  // smopa za0.s, p0/M, p0/M, z20.b, z16.b
    KAI_ASM_INST(0xa0910282)  // smopa za2.s, p0/M, p0/M, z20.b, z17.b
    KAI_ASM_INST(0xa09002a1)  // smopa za1.s, p0/M, p0/M, z21.b, z16.b
    KAI_ASM_INST(0xa09102a3)  // smopa za3.s, p0/M, p0/M, z21.b, z17.b
    KAI_ASM_INST(0xa09202c0)  // smopa za0.s, p0/M, p0/M, z22.b, z18.b
    KAI_ASM_INST(0xa09302c2)  // smopa za2.s, p0/M, p0/M, z22.b, z19.b
    KAI_ASM_INST(0xa09202e1)  // smopa za1.s, p0/M, p0/M, z23.b, z18.b
    KAI_ASM_INST(0xa09302e3)  // smopa za3.s, p0/M, p0/M, z23.b, z19.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    KAI_ASM_INST(0xa1400517)  // ld1b { z23.b, z31.b }, pn9.b/Z, [x8]
    subs x1, x1, #0x1
    addvl x8, x8, #2
    KAI_ASM_INST(0xa1400547)  // ld1b { z7.b, z15.b }, pn9.b/Z, [x10]
    addvl x10, x10, #2
    KAI_ASM_INST(0xa08702e0)  // smopa za0.s, p0/M, p0/M, z23.b, z7.b
    KAI_ASM_INST(0xa08f02e2)  // smopa za2.s, p0/M, p0/M, z23.b, z15.b
    KAI_ASM_INST(0xa08703e1)  // smopa za1.s, p0/M, p0/M, z31.b, z7.b
    KAI_ASM_INST(0xa08f03e3)  // smopa za3.s, p0/M, p0/M, z31.b, z15.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x21, #1, label_15
    tbz x21, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c698)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x20]
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860420)  // mova { z0.s-z3.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c684)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c694)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c690)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x20, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840700)  // mova za0h.s[x12], { z24.s-z27.s }
    addvl x20, x20, #16
    KAI_ASM_INST(0xc0840481)  // mova za1h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xa060c67c)  // st1w { z28.s-z31.s }, pn9.b, [x19]
    KAI_ASM_INST(0xc0840682)  // mova za2h.s[x12], { z20.s-z23.s }
    KAI_ASM_INST(0xa061c660)  // st1w { z0.s-z3.s }, pn9.b, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840603)  // mova za3h.s[x12], { z16.s-z19.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c668)  // st1w { z8.s-z11.s }, pn9.b, [x19, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c66c)  // st1w { z12.s-z15.s }, pn9.b, [x19, #0xc, MUL VL]
    addvl x19, x19, #16
    blt label_12
    b label_27
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860428)  // mova { z8.s-z11.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860440)  // mova { z0.s-z3.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860478)  // mova { z24.s-z27.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c664)  // st1w { z4.s-z7.s }, pn9.b, [x19]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c668)  // st1w { z8.s-z11.s }, pn9.b, [x19, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c660)  // st1w { z0.s-z3.s }, pn9.b, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c678)  // st1w { z24.s-z27.s }, pn9.b, [x19, #0xc, MUL VL]
    addvl x19, x19, #16
    blt label_14
    b label_27
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x7, [x0, #0x50]
    sub x6, x14, x15
    cntw x5
    ldr x4, [x0, #0x58]
    cmp x6, x5
    mov x12, #0
    csel x3, x6, x5, LT
    add x7, x7, x9, LSL #2  // C += n
    lsr x2, x3, #0x2
    madd x7, x15, x4, x7  // C += m * ldc
    and x1, x3, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860410)  // mova { z16.s-z19.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860458)  // mova { z24.s-z27.s }, za2h.s[x12]
    KAI_ASM_INST(0xa16040f0)  // st1w { z16.s, z24.s }, p8, [x7]
    add x7, x7, x4
    add x12, x12, #0x4
    KAI_ASM_INST(0xa16040f1)  // st1w { z17.s, z25.s }, p8, [x7]
    add x7, x7, x4
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa16040f2)  // st1w { z18.s, z26.s }, p8, [x7]
    add x7, x7, x4
    KAI_ASM_INST(0xa16040f3)  // st1w { z19.s, z27.s }, p8, [x7]
    add x7, x7, x4
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xa16040e4)  // st1w { z4.s, z12.s }, p8, [x7]
    add x7, x7, x4
    beq label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa16040e5)  // st1w { z5.s, z13.s }, p8, [x7]
    add x7, x7, x4
    beq label_19
    KAI_ASM_INST(0xa16040e6)  // st1w { z6.s, z14.s }, p8, [x7]
    add x7, x7, x4
KAI_ASM_LABEL(label_19)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x6, x6, x3
    beq label_24
    cmp x6, x5
    mov x12, #0
    csel x1, x6, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_21
KAI_ASM_LABEL(label_20)  // Store to output array: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860478)  // mova { z24.s-z27.s }, za3h.s[x12]
    KAI_ASM_INST(0xa16040f0)  // st1w { z16.s, z24.s }, p8, [x7]
    add x7, x7, x4
    add x12, x12, #0x4
    KAI_ASM_INST(0xa16040f1)  // st1w { z17.s, z25.s }, p8, [x7]
    add x7, x7, x4
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa16040f2)  // st1w { z18.s, z26.s }, p8, [x7]
    add x7, x7, x4
    KAI_ASM_INST(0xa16040f3)  // st1w { z19.s, z27.s }, p8, [x7]
    add x7, x7, x4
    blt label_20
KAI_ASM_LABEL(label_21)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_23
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860478)  // mova { z24.s-z27.s }, za3h.s[x12]
    KAI_ASM_INST(0xa16040f0)  // st1w { z16.s, z24.s }, p8, [x7]
    add x7, x7, x4
    beq label_23
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa16040f1)  // st1w { z17.s, z25.s }, p8, [x7]
    add x7, x7, x4
    beq label_23
    KAI_ASM_INST(0xa16040f2)  // st1w { z18.s, z26.s }, p8, [x7]
KAI_ASM_LABEL(label_23)  // Store to output array: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_24)  // Store to output array: No more blocks
    tbz x21, #0, label_27
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_26)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c688)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x20]
    KAI_ASM_INST(0xa041c680)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c68c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c684)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x20, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840500)  // mova za0h.s[x12], { z8.s-z11.s }
    addvl x20, x20, #16
    KAI_ASM_INST(0xc0840401)  // mova za1h.s[x12], { z0.s-z3.s }
    KAI_ASM_INST(0xc0840582)  // mova za2h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840483)  // mova za3h.s[x12], { z4.s-z7.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_26
KAI_ASM_LABEL(label_27)  // End block
    incw x9, ALL, MUL #2
    cmp x9, x13
    blt label_4
    ldr x1, [x0, #0x70]
    incw x15, ALL, MUL #2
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_2VLx2VL)

    KAI_ASM_END
