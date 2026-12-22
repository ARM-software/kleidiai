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

    KAI_ASM_CODE(sme2_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)
    stp x19, x20, [sp, -80]!
    stp d8, d9, [sp, 16]
    stp d10, d11, [sp, 32]
    stp d12, d13, [sp, 48]
    stp d14, d15, [sp, 64]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xff800000
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    mov x20, #0
    ldr x2, [x0, #0x50]
    mov x8, #0x7f800000
    mov x7, #0x3f800000
    ldr w4, [x0, #0xa8]
    ptrue p0.b
    cmp x1, XZR
    ldr w3, [x0, #0xac]
    cset x1, NE
    cmp x2, XZR
    ldr w6, [x0, #0x90]
    cset x2, EQ
    cmp x4, x5
    ldr x5, [x0, #0x48]
    orr x20, x20, x1
    cset x1, NE
    ldr w4, [x0, #0x94]
    cmp x3, x8
    orr x20, x20, x2, LSL #1
    ldr x19, [x0, #0x68]
    cset x3, NE
    cmp x6, x7
    ldr x2, [x0, #0x70]
    orr x20, x20, x1, LSL #2
    cset x1, NE
    cmp x5, #0
    orr x20, x20, x3, LSL #2
    csel x4, x4, XZR, EQ
    orr x20, x20, x1, LSL #3
    tst w4, #0x7fffffff
    orr x20, x20, x1, LSL #2
    cset x1, NE
    mov x17, x19
    orr x20, x20, x1, LSL #4
    add x16, x19, x2
    orr x20, x20, x1, LSL #3
    orr x20, x20, x1, LSL #2
    tbz x20, #0, label_2
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040c674)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041c670)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c66c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c668)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840680)  // mova za0h.s[x12], { z20.s-z23.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840601)  // mova za1h.s[x12], { z16.s-z19.s }
    KAI_ASM_INST(0xc0840582)  // mova za2h.s[x12], { z12.s-z15.s }
    KAI_ASM_INST(0xc0840503)  // mova za3h.s[x12], { z8.s-z11.s }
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
    KAI_ASM_INST(0xa008c038)  // ld1w { z24.s-z27.s }, p8/Z, [x1, x8, LSL #2]
    KAI_ASM_INST(0xc0900300)  // addha za0.s, p0/M, p0/M, z24.s
    KAI_ASM_INST(0xc0900321)  // addha za1.s, p0/M, p0/M, z25.s
    KAI_ASM_INST(0xc0900342)  // addha za2.s, p0/M, p0/M, z26.s
    KAI_ASM_INST(0xc0900363)  // addha za3.s, p0/M, p0/M, z27.s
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
    KAI_ASM_INST(0xa04084e4)  // ld1b { z4.b-z7.b }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa040852c)  // ld1b { z12.b-z15.b }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa0418528)  // ld1b { z8.b-z11.b }, pn9.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0xa0428530)  // ld1b { z16.b-z19.b }, pn9.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0xa043853c)  // ld1b { z28.b-z31.b }, pn9.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa08c0080)  // smopa za0.s, p0/M, p0/M, z4.b, z12.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa08d0081)  // smopa za1.s, p0/M, p0/M, z4.b, z13.b
    KAI_ASM_INST(0xa08e0082)  // smopa za2.s, p0/M, p0/M, z4.b, z14.b
    KAI_ASM_INST(0xa08f0083)  // smopa za3.s, p0/M, p0/M, z4.b, z15.b
    KAI_ASM_INST(0xa040852c)  // ld1b { z12.b-z15.b }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa08800a0)  // smopa za0.s, p0/M, p0/M, z5.b, z8.b
    KAI_ASM_INST(0xa08900a1)  // smopa za1.s, p0/M, p0/M, z5.b, z9.b
    KAI_ASM_INST(0xa08a00a2)  // smopa za2.s, p0/M, p0/M, z5.b, z10.b
    KAI_ASM_INST(0xa08b00a3)  // smopa za3.s, p0/M, p0/M, z5.b, z11.b
    KAI_ASM_INST(0xa0418528)  // ld1b { z8.b-z11.b }, pn9.b/Z, [x9, #0x4, MUL VL]
    KAI_ASM_INST(0xa09000c0)  // smopa za0.s, p0/M, p0/M, z6.b, z16.b
    KAI_ASM_INST(0xa09100c1)  // smopa za1.s, p0/M, p0/M, z6.b, z17.b
    KAI_ASM_INST(0xa09200c2)  // smopa za2.s, p0/M, p0/M, z6.b, z18.b
    KAI_ASM_INST(0xa09300c3)  // smopa za3.s, p0/M, p0/M, z6.b, z19.b
    KAI_ASM_INST(0xa0428530)  // ld1b { z16.b-z19.b }, pn9.b/Z, [x9, #0x8, MUL VL]
    KAI_ASM_INST(0xa09c00e0)  // smopa za0.s, p0/M, p0/M, z7.b, z28.b
    KAI_ASM_INST(0xa09d00e1)  // smopa za1.s, p0/M, p0/M, z7.b, z29.b
    KAI_ASM_INST(0xa09e00e2)  // smopa za2.s, p0/M, p0/M, z7.b, z30.b
    KAI_ASM_INST(0xa09f00e3)  // smopa za3.s, p0/M, p0/M, z7.b, z31.b
    KAI_ASM_INST(0xa04084e4)  // ld1b { z4.b-z7.b }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa043853c)  // ld1b { z28.b-z31.b }, pn9.b/Z, [x9, #0xc, MUL VL]
    addvl x9, x9, #16
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa08c0080)  // smopa za0.s, p0/M, p0/M, z4.b, z12.b
    KAI_ASM_INST(0xa08d0081)  // smopa za1.s, p0/M, p0/M, z4.b, z13.b
    KAI_ASM_INST(0xa08e0082)  // smopa za2.s, p0/M, p0/M, z4.b, z14.b
    KAI_ASM_INST(0xa08f0083)  // smopa za3.s, p0/M, p0/M, z4.b, z15.b
    KAI_ASM_INST(0xa08800a0)  // smopa za0.s, p0/M, p0/M, z5.b, z8.b
    KAI_ASM_INST(0xa08900a1)  // smopa za1.s, p0/M, p0/M, z5.b, z9.b
    KAI_ASM_INST(0xa08a00a2)  // smopa za2.s, p0/M, p0/M, z5.b, z10.b
    KAI_ASM_INST(0xa08b00a3)  // smopa za3.s, p0/M, p0/M, z5.b, z11.b
    KAI_ASM_INST(0xa09000c0)  // smopa za0.s, p0/M, p0/M, z6.b, z16.b
    KAI_ASM_INST(0xa09100c1)  // smopa za1.s, p0/M, p0/M, z6.b, z17.b
    KAI_ASM_INST(0xa09200c2)  // smopa za2.s, p0/M, p0/M, z6.b, z18.b
    KAI_ASM_INST(0xa09300c3)  // smopa za3.s, p0/M, p0/M, z6.b, z19.b
    KAI_ASM_INST(0xa09c00e0)  // smopa za0.s, p0/M, p0/M, z7.b, z28.b
    KAI_ASM_INST(0xa09d00e1)  // smopa za1.s, p0/M, p0/M, z7.b, z29.b
    KAI_ASM_INST(0xa09e00e2)  // smopa za2.s, p0/M, p0/M, z7.b, z30.b
    KAI_ASM_INST(0xa09f00e3)  // smopa za3.s, p0/M, p0/M, z7.b, z31.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1b { z0.b }, p0/Z, [x7]
    subs x1, x1, #0x1
    addvl x7, x7, #1
    KAI_ASM_INST(0xa1408530)  // ld1b { z16.b, z20.b, z24.b, z28.b }, pn9.b/Z, [x9]
    addvl x9, x9, #4
    KAI_ASM_INST(0xa0900000)  // smopa za0.s, p0/M, p0/M, z0.b, z16.b
    KAI_ASM_INST(0xa0940001)  // smopa za1.s, p0/M, p0/M, z0.b, z20.b
    KAI_ASM_INST(0xa0980002)  // smopa za2.s, p0/M, p0/M, z0.b, z24.b
    KAI_ASM_INST(0xa09c0003)  // smopa za3.s, p0/M, p0/M, z0.b, z28.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x20, #1, label_15
    tbz x20, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c66c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xc086041c)  // mova { z28.s-z31.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860420)  // mova { z0.s-z3.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c678)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860470)  // mova { z16.s-z19.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c664)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c674)  // ld1w { z20.s-z23.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840580)  // mova za0h.s[x12], { z12.s-z15.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840701)  // mova za1h.s[x12], { z24.s-z27.s }
    KAI_ASM_INST(0xa060c63c)  // st1w { z28.s-z31.s }, pn9.b, [x17]
    KAI_ASM_INST(0xc0840482)  // mova za2h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xa061c620)  // st1w { z0.s-z3.s }, pn9.b, [x17, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840683)  // mova za3h.s[x12], { z20.s-z23.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c628)  // st1w { z8.s-z11.s }, pn9.b, [x17, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c630)  // st1w { z16.s-z19.s }, pn9.b, [x17, #0xc, MUL VL]
    addvl x17, x17, #16
    blt label_12
    b label_31
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860408)  // mova { z8.s-z11.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860438)  // mova { z24.s-z27.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860450)  // mova { z16.s-z19.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860474)  // mova { z20.s-z23.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c628)  // st1w { z8.s-z11.s }, pn9.b, [x17]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c638)  // st1w { z24.s-z27.s }, pn9.b, [x17, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c630)  // st1w { z16.s-z19.s }, pn9.b, [x17, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c634)  // st1w { z20.s-z23.s }, pn9.b, [x17, #0xc, MUL VL]
    addvl x17, x17, #16
    blt label_14
    b label_31
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x6, [x0, #0x50]
    sub x4, x13, x14
    ldr x5, [x0, #0x58]
    add x6, x6, x8, LSL #2  // C += n
    madd x6, x14, x5, x6  // C += m * ldc
    tbnz x20, #4, label_22
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x3
    mov z17.s, #0
    KAI_ASM_INST(0x8540c032)  // ld1rw { z18.s }, p0/Z, [x1]
    mov z21.s, #0
    mov z25.s, #0
    mov z29.s, #0
    cbz x2, label_16
    add x2, x2, x8, LSL #2
    add x1, x0, #0x94
    KAI_ASM_INST(0xa140c051)  // ld1w { z17.s, z21.s, z25.s, z29.s }, p8/Z, [x2]
    KAI_ASM_INST(0x8540c03c)  // ld1rw { z28.s }, p0/Z, [x1]
    fmul z17.s, z17.s, z28.s
    fmul z21.s, z21.s, z28.s
    fmul z25.s, z25.s, z28.s
    fmul z29.s, z29.s, z28.s
KAI_ASM_LABEL(label_16)  // Store to output array: No beta: no late bias
    cmp x4, x3
    add x2, x0, #0xa8
    csel x3, x4, x3, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c053)  // ld1rw { z19.s }, p0/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540c03a)  // ld1rw { z26.s }, p0/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_18
KAI_ASM_LABEL(label_17)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xc132e000)  // scvtf { z0.s-z3.s }, { z0.s-z3.s }
    KAI_ASM_INST(0xc132e084)  // scvtf { z4.s-z7.s }, { z4.s-z7.s }
    KAI_ASM_INST(0xc132e108)  // scvtf { z8.s-z11.s }, { z8.s-z11.s }
    KAI_ASM_INST(0xc132e18c)  // scvtf { z12.s-z15.s }, { z12.s-z15.s }
    fmad z0.s, p0/M, z18.s, z17.s
    fmad z1.s, p0/M, z18.s, z17.s
    fmad z2.s, p0/M, z18.s, z17.s
    fmad z3.s, p0/M, z18.s, z17.s
    add x12, x12, #0x4
    fmad z4.s, p0/M, z18.s, z21.s
    fmad z5.s, p0/M, z18.s, z21.s
    cmp x12, x2, LSL #2
    fmad z6.s, p0/M, z18.s, z21.s
    fmad z7.s, p0/M, z18.s, z21.s
    fmad z8.s, p0/M, z18.s, z25.s
    fmad z9.s, p0/M, z18.s, z25.s
    fmad z10.s, p0/M, z18.s, z25.s
    fmad z11.s, p0/M, z18.s, z25.s
    fmad z12.s, p0/M, z18.s, z29.s
    fmad z13.s, p0/M, z18.s, z29.s
    fmad z14.s, p0/M, z18.s, z29.s
    fmad z15.s, p0/M, z18.s, z29.s
    KAI_ASM_INST(0xc1baca60)  // fclamp { z0.s-z3.s }, z19.s, z26.s
    KAI_ASM_INST(0xc1baca64)  // fclamp { z4.s-z7.s }, z19.s, z26.s
    KAI_ASM_INST(0xc1baca68)  // fclamp { z8.s-z11.s }, z19.s, z26.s
    KAI_ASM_INST(0xc1baca6c)  // fclamp { z12.s-z15.s }, z19.s, z26.s
    KAI_ASM_INST(0xa160c0c0)  // st1w { z0.s, z4.s, z8.s, z12.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c1)  // st1w { z1.s, z5.s, z9.s, z13.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c2)  // st1w { z2.s, z6.s, z10.s, z14.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa160c0c3)  // st1w { z3.s, z7.s, z11.s, z15.s }, p8, [x6]
    add x6, x6, x5
    blt label_17
KAI_ASM_LABEL(label_18)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_20
    KAI_ASM_INST(0xc0860400)  // mova { z0.s-z3.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860448)  // mova { z8.s-z11.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xc132e000)  // scvtf { z0.s-z3.s }, { z0.s-z3.s }
    KAI_ASM_INST(0xc132e084)  // scvtf { z4.s-z7.s }, { z4.s-z7.s }
    KAI_ASM_INST(0xc132e108)  // scvtf { z8.s-z11.s }, { z8.s-z11.s }
    KAI_ASM_INST(0xc132e18c)  // scvtf { z12.s-z15.s }, { z12.s-z15.s }
    fmad z0.s, p0/M, z18.s, z17.s
    fmad z1.s, p0/M, z18.s, z17.s
    fmad z2.s, p0/M, z18.s, z17.s
    fmad z3.s, p0/M, z18.s, z17.s
    subs x1, x1, #0x1
    fmad z4.s, p0/M, z18.s, z21.s
    fmad z5.s, p0/M, z18.s, z21.s
    fmad z6.s, p0/M, z18.s, z21.s
    fmad z7.s, p0/M, z18.s, z21.s
    fmad z8.s, p0/M, z18.s, z25.s
    fmad z9.s, p0/M, z18.s, z25.s
    fmad z10.s, p0/M, z18.s, z25.s
    fmad z11.s, p0/M, z18.s, z25.s
    fmad z12.s, p0/M, z18.s, z29.s
    fmad z13.s, p0/M, z18.s, z29.s
    fmad z14.s, p0/M, z18.s, z29.s
    fmad z15.s, p0/M, z18.s, z29.s
    KAI_ASM_INST(0xc1baca60)  // fclamp { z0.s-z3.s }, z19.s, z26.s
    KAI_ASM_INST(0xc1baca64)  // fclamp { z4.s-z7.s }, z19.s, z26.s
    KAI_ASM_INST(0xc1baca68)  // fclamp { z8.s-z11.s }, z19.s, z26.s
    KAI_ASM_INST(0xc1baca6c)  // fclamp { z12.s-z15.s }, z19.s, z26.s
    KAI_ASM_INST(0xa160c0c0)  // st1w { z0.s, z4.s, z8.s, z12.s }, p8, [x6]
    add x6, x6, x5
    beq label_20
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa160c0c1)  // st1w { z1.s, z5.s, z9.s, z13.s }, p8, [x6]
    add x6, x6, x5
    beq label_20
    KAI_ASM_INST(0xa160c0c2)  // st1w { z2.s, z6.s, z10.s, z14.s }, p8, [x6]
KAI_ASM_LABEL(label_20)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    b label_29
KAI_ASM_LABEL(label_22)  // Store to output array: No beta: Skip
    ldr x3, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x2
    mov z12.s, #0
    KAI_ASM_INST(0x8540c032)  // ld1rw { z18.s }, p0/Z, [x1]
    mov z13.s, #0
    mov z14.s, #0
    mov z15.s, #0
    cbz x3, label_23
    add x3, x3, x8, LSL #2
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040c06c)  // ld1w { z12.s-z15.s }, p8/Z, [x3]
    KAI_ASM_INST(0x8540c030)  // ld1rw { z16.s }, p0/Z, [x1]
    fmul z12.s, z12.s, z16.s
    fmul z13.s, z13.s, z16.s
    fmul z14.s, z14.s, z16.s
    fmul z15.s, z15.s, z16.s
KAI_ASM_LABEL(label_23)  // Store to output array: no late bias
    cmp x4, x2
    add x1, x0, #0x94
    csel x4, x4, x2, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c031)  // ld1rw { z17.s }, p0/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c073)  // ld1rw { z19.s }, p0/Z, [x3]
    KAI_ASM_INST(0x8540c03a)  // ld1rw { z26.s }, p0/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_25
KAI_ASM_LABEL(label_24)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860408)  // mova { z8.s-z11.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xa040c0d4)  // ld1w { z20.s-z23.s }, p8/Z, [x6]
    KAI_ASM_INST(0xc0860440)  // mova { z0.s-z3.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    KAI_ASM_INST(0xc132e108)  // scvtf { z8.s-z11.s }, { z8.s-z11.s }
    KAI_ASM_INST(0xc132e084)  // scvtf { z4.s-z7.s }, { z4.s-z7.s }
    KAI_ASM_INST(0xc132e000)  // scvtf { z0.s-z3.s }, { z0.s-z3.s }
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    fmad z8.s, p0/M, z18.s, z12.s
    fmad z4.s, p0/M, z18.s, z13.s
    fmad z0.s, p0/M, z18.s, z14.s
    fmad z28.s, p0/M, z18.s, z15.s
    add x12, x12, #0x4
    fmad z9.s, p0/M, z18.s, z12.s
    fmad z5.s, p0/M, z18.s, z13.s
    cmp x12, x2, LSL #2
    fmad z1.s, p0/M, z18.s, z14.s
    fmad z29.s, p0/M, z18.s, z15.s
    fmad z20.s, p0/M, z17.s, z8.s
    fmad z21.s, p0/M, z17.s, z4.s
    fmad z22.s, p0/M, z17.s, z0.s
    fmad z23.s, p0/M, z17.s, z28.s
    fmad z10.s, p0/M, z18.s, z12.s
    fmad z6.s, p0/M, z18.s, z13.s
    fmad z2.s, p0/M, z18.s, z14.s
    fmad z30.s, p0/M, z18.s, z15.s
    fmad z11.s, p0/M, z18.s, z12.s
    fmad z7.s, p0/M, z18.s, z13.s
    KAI_ASM_INST(0xc1baca74)  // fclamp { z20.s-z23.s }, z19.s, z26.s
    fmad z3.s, p0/M, z18.s, z14.s
    fmad z31.s, p0/M, z18.s, z15.s
    KAI_ASM_INST(0xa060c0d4)  // st1w { z20.s-z23.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa040c0d4)  // ld1w { z20.s-z23.s }, p8/Z, [x6]
    fmad z20.s, p0/M, z17.s, z9.s
    fmad z21.s, p0/M, z17.s, z5.s
    fmad z22.s, p0/M, z17.s, z1.s
    fmad z23.s, p0/M, z17.s, z29.s
    KAI_ASM_INST(0xc1baca74)  // fclamp { z20.s-z23.s }, z19.s, z26.s
    KAI_ASM_INST(0xa060c0d4)  // st1w { z20.s-z23.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa040c0d4)  // ld1w { z20.s-z23.s }, p8/Z, [x6]
    fmad z20.s, p0/M, z17.s, z10.s
    fmad z21.s, p0/M, z17.s, z6.s
    fmad z22.s, p0/M, z17.s, z2.s
    fmad z23.s, p0/M, z17.s, z30.s
    KAI_ASM_INST(0xc1baca74)  // fclamp { z20.s-z23.s }, z19.s, z26.s
    KAI_ASM_INST(0xa060c0d4)  // st1w { z20.s-z23.s }, p8, [x6]
    add x6, x6, x5
    KAI_ASM_INST(0xa040c0d4)  // ld1w { z20.s-z23.s }, p8/Z, [x6]
    fmad z20.s, p0/M, z17.s, z11.s
    fmad z21.s, p0/M, z17.s, z7.s
    fmad z22.s, p0/M, z17.s, z3.s
    fmad z23.s, p0/M, z17.s, z31.s
    KAI_ASM_INST(0xc1baca74)  // fclamp { z20.s-z23.s }, z19.s, z26.s
    KAI_ASM_INST(0xa060c0d4)  // st1w { z20.s-z23.s }, p8, [x6]
    add x6, x6, x5
    blt label_24
KAI_ASM_LABEL(label_25)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_27
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860428)  // mova { z8.s-z11.s }, za1h.s[x12]
    KAI_ASM_INST(0xa040c0d4)  // ld1w { z20.s-z23.s }, p8/Z, [x6]
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860460)  // mova { z0.s-z3.s }, za3h.s[x12]
    KAI_ASM_INST(0xc132e084)  // scvtf { z4.s-z7.s }, { z4.s-z7.s }
    KAI_ASM_INST(0xc132e108)  // scvtf { z8.s-z11.s }, { z8.s-z11.s }
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    KAI_ASM_INST(0xc132e000)  // scvtf { z0.s-z3.s }, { z0.s-z3.s }
    fmad z4.s, p0/M, z18.s, z12.s
    fmad z8.s, p0/M, z18.s, z13.s
    fmad z28.s, p0/M, z18.s, z14.s
    fmad z0.s, p0/M, z18.s, z15.s
    subs x1, x1, #0x1
    fmad z5.s, p0/M, z18.s, z12.s
    fmad z6.s, p0/M, z18.s, z12.s
    fmad z9.s, p0/M, z18.s, z13.s
    fmad z10.s, p0/M, z18.s, z13.s
    fmad z20.s, p0/M, z17.s, z4.s
    fmad z21.s, p0/M, z17.s, z8.s
    fmad z22.s, p0/M, z17.s, z28.s
    fmad z23.s, p0/M, z17.s, z0.s
    fmad z29.s, p0/M, z18.s, z14.s
    fmad z30.s, p0/M, z18.s, z14.s
    fmad z1.s, p0/M, z18.s, z15.s
    fmad z2.s, p0/M, z18.s, z15.s
    KAI_ASM_INST(0xc1baca74)  // fclamp { z20.s-z23.s }, z19.s, z26.s
    KAI_ASM_INST(0xa060c0d4)  // st1w { z20.s-z23.s }, p8, [x6]
    add x6, x6, x5
    beq label_27
    KAI_ASM_INST(0xa040c0cc)  // ld1w { z12.s-z15.s }, p8/Z, [x6]
    subs x1, x1, #0x1
    fmad z12.s, p0/M, z17.s, z5.s
    fmad z13.s, p0/M, z17.s, z9.s
    fmad z14.s, p0/M, z17.s, z29.s
    fmad z15.s, p0/M, z17.s, z1.s
    KAI_ASM_INST(0xc1baca6c)  // fclamp { z12.s-z15.s }, z19.s, z26.s
    KAI_ASM_INST(0xa060c0cc)  // st1w { z12.s-z15.s }, p8, [x6]
    add x6, x6, x5
    beq label_27
    KAI_ASM_INST(0xa040c0cc)  // ld1w { z12.s-z15.s }, p8/Z, [x6]
    fmad z12.s, p0/M, z17.s, z6.s
    fmad z13.s, p0/M, z17.s, z10.s
    fmad z14.s, p0/M, z17.s, z30.s
    fmad z15.s, p0/M, z17.s, z2.s
    KAI_ASM_INST(0xc1baca6c)  // fclamp { z12.s-z15.s }, z19.s, z26.s
    KAI_ASM_INST(0xa060c0cc)  // st1w { z12.s-z15.s }, p8, [x6]
KAI_ASM_LABEL(label_27)  // Store to output array: Accumulator row 0 Oddments: Skip
KAI_ASM_LABEL(label_29)  // Store to output array: End
    tbz x20, #0, label_31
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_30)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c66c)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041c678)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x19, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c660)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x19, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c668)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x19, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840580)  // mova za0h.s[x12], { z12.s-z15.s }
    addvl x19, x19, #16
    KAI_ASM_INST(0xc0840701)  // mova za1h.s[x12], { z24.s-z27.s }
    KAI_ASM_INST(0xc0840402)  // mova za2h.s[x12], { z0.s-z3.s }
    KAI_ASM_INST(0xc0840503)  // mova za3h.s[x12], { z8.s-z11.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_30
KAI_ASM_LABEL(label_31)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_1VLx4VL)

    KAI_ASM_END
