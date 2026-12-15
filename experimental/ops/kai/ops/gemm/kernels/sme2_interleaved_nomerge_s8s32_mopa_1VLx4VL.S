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

    KAI_ASM_CODE(sme2_interleaved_nomerge_s8s32_mopa_1VLx4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_1VLx4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_1VLx4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_1VLx4VL)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x17, #0
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    ptrue p0.b
    ldr x3, [x0, #0x50]
    ldr x16, [x0, #0x68]
    cmp x1, XZR
    ldr x2, [x0, #0x70]
    cset x1, NE
    cmp x3, XZR
    orr x17, x17, x1
    cset x1, EQ
    orr x17, x17, x1, LSL #1
    mov x15, x16
    add x14, x16, x2
    tbz x17, #0, label_2
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040c604)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x16]
    KAI_ASM_INST(0xa041c60c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x16, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c614)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x16, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c600)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x16, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840480)  // mova za0h.s[x12], { z4.s-z7.s }
    addvl x16, x16, #16
    KAI_ASM_INST(0xc0840581)  // mova za1h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840682)  // mova za2h.s[x12], { z20.s-z23.s }
    KAI_ASM_INST(0xc0840403)  // mova za3h.s[x12], { z0.s-z3.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x13, [x0, #0x10]
    mov x11, #0
    ldr x10, [x0, #0]
    ldr x9, [x0, #0x8]
    add x13, x13, #0x3
    ldr x8, [x0, #0x20]
    lsr x13, x13, #0x2
KAI_ASM_LABEL(label_3)  // M loop
    ldr x7, [x0, #0x30]
    mov x6, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x5, x8
    KAI_ASM_INST(0x25a964d0)  // whilelt pn8.s, x6, x9, VLx4
    tbnz x17, #0, label_5
    ldr x1, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x1, label_6
    KAI_ASM_INST(0xa106c030)  // ld1w { z16.s, z20.s, z24.s, z28.s }, p8/Z, [x1, x6, LSL #2]
    KAI_ASM_INST(0xc0900200)  // addha za0.s, p0/M, p0/M, z16.s
    KAI_ASM_INST(0xc0900281)  // addha za1.s, p0/M, p0/M, z20.s
    KAI_ASM_INST(0xc0900302)  // addha za2.s, p0/M, p0/M, z24.s
    KAI_ASM_INST(0xc0900383)  // addha za3.s, p0/M, p0/M, z28.s
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x6
    mov x2, x11
    incw x1, ALL, MUL #4
    incw x2
    cmp x1, x9
    mov x1, x17
    csel x2, x11, x2, LT
    bfm x17, XZR, #0, #0  // bfc x17, #0, #0x1
    csel x16, x16, x14, LT
    cmp x2, x10
    csel x17, x1, x17, LT
KAI_ASM_LABEL(label_6)  // Prepare accumulators: End
    lsr x2, x13, #0x2
    and x1, x13, #0x3
    cbz x2, label_9
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa04084ac)  // ld1b { z12.b-z15.b }, pn9.b/Z, [x5]
    addvl x5, x5, #4
    KAI_ASM_INST(0xa04084f0)  // ld1b { z16.b-z19.b }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa04184f8)  // ld1b { z24.b-z27.b }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa04284fc)  // ld1b { z28.b-z31.b }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa04384e4)  // ld1b { z4.b-z7.b }, pn9.b/Z, [x7, #0xc, MUL VL]
    addvl x7, x7, #16
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0900180)  // smopa za0.s, p0/M, p0/M, z12.b, z16.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa0910181)  // smopa za1.s, p0/M, p0/M, z12.b, z17.b
    KAI_ASM_INST(0xa0920182)  // smopa za2.s, p0/M, p0/M, z12.b, z18.b
    KAI_ASM_INST(0xa0930183)  // smopa za3.s, p0/M, p0/M, z12.b, z19.b
    KAI_ASM_INST(0xa04084f0)  // ld1b { z16.b-z19.b }, pn9.b/Z, [x7]
    KAI_ASM_INST(0xa09801a0)  // smopa za0.s, p0/M, p0/M, z13.b, z24.b
    KAI_ASM_INST(0xa09901a1)  // smopa za1.s, p0/M, p0/M, z13.b, z25.b
    KAI_ASM_INST(0xa09a01a2)  // smopa za2.s, p0/M, p0/M, z13.b, z26.b
    KAI_ASM_INST(0xa09b01a3)  // smopa za3.s, p0/M, p0/M, z13.b, z27.b
    KAI_ASM_INST(0xa04184f8)  // ld1b { z24.b-z27.b }, pn9.b/Z, [x7, #0x4, MUL VL]
    KAI_ASM_INST(0xa09c01c0)  // smopa za0.s, p0/M, p0/M, z14.b, z28.b
    KAI_ASM_INST(0xa09d01c1)  // smopa za1.s, p0/M, p0/M, z14.b, z29.b
    KAI_ASM_INST(0xa09e01c2)  // smopa za2.s, p0/M, p0/M, z14.b, z30.b
    KAI_ASM_INST(0xa09f01c3)  // smopa za3.s, p0/M, p0/M, z14.b, z31.b
    KAI_ASM_INST(0xa04284fc)  // ld1b { z28.b-z31.b }, pn9.b/Z, [x7, #0x8, MUL VL]
    KAI_ASM_INST(0xa08401e0)  // smopa za0.s, p0/M, p0/M, z15.b, z4.b
    KAI_ASM_INST(0xa08501e1)  // smopa za1.s, p0/M, p0/M, z15.b, z5.b
    KAI_ASM_INST(0xa08601e2)  // smopa za2.s, p0/M, p0/M, z15.b, z6.b
    KAI_ASM_INST(0xa08701e3)  // smopa za3.s, p0/M, p0/M, z15.b, z7.b
    KAI_ASM_INST(0xa04084ac)  // ld1b { z12.b-z15.b }, pn9.b/Z, [x5]
    addvl x5, x5, #4
    KAI_ASM_INST(0xa04384e4)  // ld1b { z4.b-z7.b }, pn9.b/Z, [x7, #0xc, MUL VL]
    addvl x7, x7, #16
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0900180)  // smopa za0.s, p0/M, p0/M, z12.b, z16.b
    KAI_ASM_INST(0xa0910181)  // smopa za1.s, p0/M, p0/M, z12.b, z17.b
    KAI_ASM_INST(0xa0920182)  // smopa za2.s, p0/M, p0/M, z12.b, z18.b
    KAI_ASM_INST(0xa0930183)  // smopa za3.s, p0/M, p0/M, z12.b, z19.b
    KAI_ASM_INST(0xa09801a0)  // smopa za0.s, p0/M, p0/M, z13.b, z24.b
    KAI_ASM_INST(0xa09901a1)  // smopa za1.s, p0/M, p0/M, z13.b, z25.b
    KAI_ASM_INST(0xa09a01a2)  // smopa za2.s, p0/M, p0/M, z13.b, z26.b
    KAI_ASM_INST(0xa09b01a3)  // smopa za3.s, p0/M, p0/M, z13.b, z27.b
    KAI_ASM_INST(0xa09c01c0)  // smopa za0.s, p0/M, p0/M, z14.b, z28.b
    KAI_ASM_INST(0xa09d01c1)  // smopa za1.s, p0/M, p0/M, z14.b, z29.b
    KAI_ASM_INST(0xa09e01c2)  // smopa za2.s, p0/M, p0/M, z14.b, z30.b
    KAI_ASM_INST(0xa09f01c3)  // smopa za3.s, p0/M, p0/M, z14.b, z31.b
    KAI_ASM_INST(0xa08401e0)  // smopa za0.s, p0/M, p0/M, z15.b, z4.b
    KAI_ASM_INST(0xa08501e1)  // smopa za1.s, p0/M, p0/M, z15.b, z5.b
    KAI_ASM_INST(0xa08601e2)  // smopa za2.s, p0/M, p0/M, z15.b, z6.b
    KAI_ASM_INST(0xa08701e3)  // smopa za3.s, p0/M, p0/M, z15.b, z7.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1b { z4.b }, p0/Z, [x5]
    subs x1, x1, #0x1
    addvl x5, x5, #1
    KAI_ASM_INST(0xa04084f0)  // ld1b { z16.b-z19.b }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa0900080)  // smopa za0.s, p0/M, p0/M, z4.b, z16.b
    KAI_ASM_INST(0xa0910081)  // smopa za1.s, p0/M, p0/M, z4.b, z17.b
    KAI_ASM_INST(0xa0920082)  // smopa za2.s, p0/M, p0/M, z4.b, z18.b
    KAI_ASM_INST(0xa0930083)  // smopa za3.s, p0/M, p0/M, z4.b, z19.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x17, #1, label_15
    tbz x17, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c614)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x16]
    KAI_ASM_INST(0xc0860418)  // mova { z24.s-z27.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c60c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x16, #0x4, MUL VL]
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860468)  // mova { z8.s-z11.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c600)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x16, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c604)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x16, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840680)  // mova za0h.s[x12], { z20.s-z23.s }
    addvl x16, x16, #16
    KAI_ASM_INST(0xc0840581)  // mova za1h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xa060c5f8)  // st1w { z24.s-z27.s }, pn9.b, [x15]
    KAI_ASM_INST(0xc0840402)  // mova za2h.s[x12], { z0.s-z3.s }
    KAI_ASM_INST(0xa061c5f0)  // st1w { z16.s-z19.s }, pn9.b, [x15, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840483)  // mova za3h.s[x12], { z4.s-z7.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c5fc)  // st1w { z28.s-z31.s }, pn9.b, [x15, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c5e8)  // st1w { z8.s-z11.s }, pn9.b, [x15, #0xc, MUL VL]
    addvl x15, x15, #16
    blt label_12
    b label_23
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086042c)  // mova { z12.s-z15.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860458)  // mova { z24.s-z27.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860470)  // mova { z16.s-z19.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c5e0)  // st1w { z0.s-z3.s }, pn9.b, [x15]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c5ec)  // st1w { z12.s-z15.s }, pn9.b, [x15, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c5f8)  // st1w { z24.s-z27.s }, pn9.b, [x15, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c5f0)  // st1w { z16.s-z19.s }, pn9.b, [x15, #0xc, MUL VL]
    addvl x15, x15, #16
    blt label_14
    b label_23
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x4, [x0, #0x50]
    sub x2, x10, x11
    cntw x1
    ldr x3, [x0, #0x58]
    cmp x2, x1
    mov x12, #0
    csel x1, x2, x1, LT
    add x4, x4, x6, LSL #2  // C += n
    lsr x2, x1, #0x2
    madd x4, x11, x3, x4  // C += m * ldc
    and x1, x1, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xa160c080)  // st1w { z0.s, z4.s, z8.s, z12.s }, p8, [x4]
    add x4, x4, x3
    add x12, x12, #0x4
    KAI_ASM_INST(0xa160c081)  // st1w { z1.s, z5.s, z9.s, z13.s }, p8, [x4]
    add x4, x4, x3
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa160c082)  // st1w { z2.s, z6.s, z10.s, z14.s }, p8, [x4]
    add x4, x4, x3
    KAI_ASM_INST(0xa160c083)  // st1w { z3.s, z7.s, z11.s, z15.s }, p8, [x4]
    add x4, x4, x3
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xa160c080)  // st1w { z0.s, z4.s, z8.s, z12.s }, p8, [x4]
    add x4, x4, x3
    beq label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa160c081)  // st1w { z1.s, z5.s, z9.s, z13.s }, p8, [x4]
    add x4, x4, x3
    beq label_19
    KAI_ASM_INST(0xa160c082)  // st1w { z2.s, z6.s, z10.s, z14.s }, p8, [x4]
KAI_ASM_LABEL(label_19)  // Store to output array: Accumulator row 0 Oddments: Skip
    tbz x17, #0, label_23
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_22)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c600)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x16]
    KAI_ASM_INST(0xa041c61c)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x16, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c604)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x16, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c608)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x16, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840400)  // mova za0h.s[x12], { z0.s-z3.s }
    addvl x16, x16, #16
    KAI_ASM_INST(0xc0840781)  // mova za1h.s[x12], { z28.s-z31.s }
    KAI_ASM_INST(0xc0840482)  // mova za2h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xc0840503)  // mova za3h.s[x12], { z8.s-z11.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_22
KAI_ASM_LABEL(label_23)  // End block
    incw x6, ALL, MUL #4
    cmp x6, x9
    blt label_4
    ldr x1, [x0, #0x70]
    incw x11
    mov x15, x14
    cmp x11, x10
    mov x8, x5
    add x14, x15, x1
    blt label_3
    KAI_ASM_INST(0xd503467f)  // SMSTOP
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_s8s32_mopa_1VLx4VL)

    KAI_ASM_END
