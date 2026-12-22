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

    KAI_ASM_CODE(sme2_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)
    stp x19, x20, [sp, -96]!
    stp x21, x22, [sp, 16]
    stp d8, d9, [sp, 32]
    stp d10, d11, [sp, 48]
    stp d12, d13, [sp, 64]
    stp d14, d15, [sp, 80]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xff800000
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    mov x22, #0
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
    orr x22, x22, x1
    cset x1, NE
    ldr w4, [x0, #0x94]
    cmp x3, x8
    orr x22, x22, x2, LSL #1
    ldr x21, [x0, #0x68]
    cset x3, NE
    cmp x6, x7
    ldr x2, [x0, #0x70]
    orr x22, x22, x1, LSL #2
    cset x1, NE
    cmp x5, #0
    orr x22, x22, x3, LSL #2
    csel x4, x4, XZR, EQ
    orr x22, x22, x1, LSL #3
    tst w4, #0x7fffffff
    orr x22, x22, x1, LSL #2
    cset x1, NE
    mov x20, x21
    orr x22, x22, x1, LSL #4
    add x19, x21, x2
    orr x22, x22, x1, LSL #3
    orr x22, x22, x1, LSL #2
    tbz x22, #0, label_2
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040c6a8)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x21]
    KAI_ASM_INST(0xa041c6b8)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c6ac)  // ld1w { z12.s-z15.s }, pn9.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c6a0)  // ld1w { z0.s-z3.s }, pn9.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840500)  // mova za0h.s[x12], { z8.s-z11.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840701)  // mova za1h.s[x12], { z24.s-z27.s }
    KAI_ASM_INST(0xc0840582)  // mova za2h.s[x12], { z12.s-z15.s }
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
    KAI_ASM_INST(0xa00a4034)  // ld1w { z20.s-z21.s }, p8/Z, [x1, x10, LSL #2]
    KAI_ASM_INST(0xc0900280)  // addha za0.s, p0/M, p0/M, z20.s
    KAI_ASM_INST(0xc09002a2)  // addha za2.s, p0/M, p0/M, z21.s
    KAI_ASM_INST(0xc0900281)  // addha za1.s, p0/M, p0/M, z20.s
    KAI_ASM_INST(0xc09002a3)  // addha za3.s, p0/M, p0/M, z21.s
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
    KAI_ASM_INST(0xa040852c)  // ld1b { z12.b-z15.b }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa1418530)  // ld1b { z16.b, z20.b, z24.b, z28.b }, pn9.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    KAI_ASM_INST(0xa1408573)  // ld1b { z19.b, z23.b, z27.b, z31.b }, pn9.b/Z, [x11]
    KAI_ASM_INST(0xa0418564)  // ld1b { z4.b-z7.b }, pn9.b/Z, [x11, #0x4, MUL VL]
    addvl x11, x11, #8
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0xa0930180)  // smopa za0.s, p0/M, p0/M, z12.b, z19.b
    subs x2, x2, #0x1
    KAI_ASM_INST(0xa0970182)  // smopa za2.s, p0/M, p0/M, z12.b, z23.b
    KAI_ASM_INST(0xa09301a1)  // smopa za1.s, p0/M, p0/M, z13.b, z19.b
    KAI_ASM_INST(0xa09701a3)  // smopa za3.s, p0/M, p0/M, z13.b, z23.b
    KAI_ASM_INST(0xa09b01c0)  // smopa za0.s, p0/M, p0/M, z14.b, z27.b
    KAI_ASM_INST(0xa09f01c2)  // smopa za2.s, p0/M, p0/M, z14.b, z31.b
    KAI_ASM_INST(0xa09b01e1)  // smopa za1.s, p0/M, p0/M, z15.b, z27.b
    KAI_ASM_INST(0xa09f01e3)  // smopa za3.s, p0/M, p0/M, z15.b, z31.b
    KAI_ASM_INST(0xa040852c)  // ld1b { z12.b-z15.b }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa0840200)  // smopa za0.s, p0/M, p0/M, z16.b, z4.b
    KAI_ASM_INST(0xa1408573)  // ld1b { z19.b, z23.b, z27.b, z31.b }, pn9.b/Z, [x11]
    KAI_ASM_INST(0xa0850202)  // smopa za2.s, p0/M, p0/M, z16.b, z5.b
    KAI_ASM_INST(0xa0840281)  // smopa za1.s, p0/M, p0/M, z20.b, z4.b
    KAI_ASM_INST(0xa0850283)  // smopa za3.s, p0/M, p0/M, z20.b, z5.b
    KAI_ASM_INST(0xa0860300)  // smopa za0.s, p0/M, p0/M, z24.b, z6.b
    KAI_ASM_INST(0xa0870302)  // smopa za2.s, p0/M, p0/M, z24.b, z7.b
    KAI_ASM_INST(0xa0860381)  // smopa za1.s, p0/M, p0/M, z28.b, z6.b
    KAI_ASM_INST(0xa0870383)  // smopa za3.s, p0/M, p0/M, z28.b, z7.b
    KAI_ASM_INST(0xa1418530)  // ld1b { z16.b, z20.b, z24.b, z28.b }, pn9.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    KAI_ASM_INST(0xa0418564)  // ld1b { z4.b-z7.b }, pn9.b/Z, [x11, #0x4, MUL VL]
    addvl x11, x11, #8
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0xa0930180)  // smopa za0.s, p0/M, p0/M, z12.b, z19.b
    KAI_ASM_INST(0xa0970182)  // smopa za2.s, p0/M, p0/M, z12.b, z23.b
    KAI_ASM_INST(0xa09301a1)  // smopa za1.s, p0/M, p0/M, z13.b, z19.b
    KAI_ASM_INST(0xa09701a3)  // smopa za3.s, p0/M, p0/M, z13.b, z23.b
    KAI_ASM_INST(0xa09b01c0)  // smopa za0.s, p0/M, p0/M, z14.b, z27.b
    KAI_ASM_INST(0xa09f01c2)  // smopa za2.s, p0/M, p0/M, z14.b, z31.b
    KAI_ASM_INST(0xa09b01e1)  // smopa za1.s, p0/M, p0/M, z15.b, z27.b
    KAI_ASM_INST(0xa09f01e3)  // smopa za3.s, p0/M, p0/M, z15.b, z31.b
    KAI_ASM_INST(0xa0840200)  // smopa za0.s, p0/M, p0/M, z16.b, z4.b
    KAI_ASM_INST(0xa0850202)  // smopa za2.s, p0/M, p0/M, z16.b, z5.b
    KAI_ASM_INST(0xa0840281)  // smopa za1.s, p0/M, p0/M, z20.b, z4.b
    KAI_ASM_INST(0xa0850283)  // smopa za3.s, p0/M, p0/M, z20.b, z5.b
    KAI_ASM_INST(0xa0860300)  // smopa za0.s, p0/M, p0/M, z24.b, z6.b
    KAI_ASM_INST(0xa0870302)  // smopa za2.s, p0/M, p0/M, z24.b, z7.b
    KAI_ASM_INST(0xa0860381)  // smopa za1.s, p0/M, p0/M, z28.b, z6.b
    KAI_ASM_INST(0xa0870383)  // smopa za3.s, p0/M, p0/M, z28.b, z7.b
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    KAI_ASM_INST(0xa1400521)  // ld1b { z1.b, z9.b }, pn9.b/Z, [x9]
    subs x1, x1, #0x1
    addvl x9, x9, #2
    KAI_ASM_INST(0xa1400565)  // ld1b { z5.b, z13.b }, pn9.b/Z, [x11]
    addvl x11, x11, #2
    KAI_ASM_INST(0xa0850020)  // smopa za0.s, p0/M, p0/M, z1.b, z5.b
    KAI_ASM_INST(0xa08d0022)  // smopa za2.s, p0/M, p0/M, z1.b, z13.b
    KAI_ASM_INST(0xa0850121)  // smopa za1.s, p0/M, p0/M, z9.b, z5.b
    KAI_ASM_INST(0xa08d0123)  // smopa za3.s, p0/M, p0/M, z9.b, z13.b
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x22, #1, label_15
    tbz x22, #0, label_13
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040c6b8)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x21]
    KAI_ASM_INST(0xc0860414)  // mova { z20.s-z23.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860424)  // mova { z4.s-z7.s }, za1h.s[x12]
    KAI_ASM_INST(0xa041c6bc)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xc0860440)  // mova { z0.s-z3.s }, za2h.s[x12]
    KAI_ASM_INST(0xc086046c)  // mova { z12.s-z15.s }, za3h.s[x12]
    KAI_ASM_INST(0xa042c6a8)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c6b0)  // ld1w { z16.s-z19.s }, pn9.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840700)  // mova za0h.s[x12], { z24.s-z27.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840781)  // mova za1h.s[x12], { z28.s-z31.s }
    KAI_ASM_INST(0xa060c694)  // st1w { z20.s-z23.s }, pn9.b, [x20]
    KAI_ASM_INST(0xc0840502)  // mova za2h.s[x12], { z8.s-z11.s }
    KAI_ASM_INST(0xa061c684)  // st1w { z4.s-z7.s }, pn9.b, [x20, #0x4, MUL VL]
    KAI_ASM_INST(0xc0840603)  // mova za3h.s[x12], { z16.s-z19.s }
    add x12, x12, #0x4
    KAI_ASM_INST(0xa062c680)  // st1w { z0.s-z3.s }, pn9.b, [x20, #0x8, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa063c68c)  // st1w { z12.s-z15.s }, pn9.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_12
    b label_39
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0860410)  // mova { z16.s-z19.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086042c)  // mova { z12.s-z15.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860454)  // mova { z20.s-z23.s }, za2h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    KAI_ASM_INST(0xa060c690)  // st1w { z16.s-z19.s }, pn9.b, [x20]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa061c68c)  // st1w { z12.s-z15.s }, pn9.b, [x20, #0x4, MUL VL]
    cmp x12, x1
    KAI_ASM_INST(0xa062c694)  // st1w { z20.s-z23.s }, pn9.b, [x20, #0x8, MUL VL]
    KAI_ASM_INST(0xa063c684)  // st1w { z4.s-z7.s }, pn9.b, [x20, #0xc, MUL VL]
    addvl x20, x20, #16
    blt label_14
    b label_39
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x8, [x0, #0x50]
    sub x7, x15, x16
    ldr x6, [x0, #0x58]
    add x8, x8, x10, LSL #2  // C += n
    madd x8, x16, x6, x8  // C += m * ldc
    tbnz x22, #4, label_26
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x4
    mov z8.s, #0
    KAI_ASM_INST(0x8540c023)  // ld1rw { z3.s }, p0/Z, [x1]
    mov z9.s, #0
    cbz x2, label_16
    add x2, x2, x10, LSL #2
    add x1, x0, #0x94
    KAI_ASM_INST(0xa0404048)  // ld1w { z8.s-z9.s }, p8/Z, [x2]
    KAI_ASM_INST(0x8540c033)  // ld1rw { z19.s }, p0/Z, [x1]
    fmul z8.s, z8.s, z19.s
    fmul z9.s, z9.s, z19.s
KAI_ASM_LABEL(label_16)  // Store to output array: No beta: no late bias
    cmp x7, x4
    add x2, x0, #0xa8
    csel x3, x7, x4, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x8540c040)  // ld1rw { z0.s }, p0/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x8540c021)  // ld1rw { z1.s }, p0/Z, [x1]
    mov x12, #0
    and x1, x3, #0x3
    cbz x2, label_18
KAI_ASM_LABEL(label_17)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0860414)  // mova { z20.s-z23.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086045c)  // mova { z28.s-z31.s }, za2h.s[x12]
    KAI_ASM_INST(0xc132e294)  // scvtf { z20.s-z23.s }, { z20.s-z23.s }
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    fmad z20.s, p0/M, z3.s, z8.s
    fmad z21.s, p0/M, z3.s, z8.s
    add x12, x12, #0x4
    fmad z22.s, p0/M, z3.s, z8.s
    fmad z23.s, p0/M, z3.s, z8.s
    cmp x12, x2, LSL #2
    fmad z28.s, p0/M, z3.s, z9.s
    fmad z29.s, p0/M, z3.s, z9.s
    fmad z30.s, p0/M, z3.s, z9.s
    fmad z31.s, p0/M, z3.s, z9.s
    KAI_ASM_INST(0xc1a1c814)  // fclamp { z20.s-z23.s }, z0.s, z1.s
    KAI_ASM_INST(0xc1a1c81c)  // fclamp { z28.s-z31.s }, z0.s, z1.s
    KAI_ASM_INST(0xa1604114)  // st1w { z20.s, z28.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604115)  // st1w { z21.s, z29.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604116)  // st1w { z22.s, z30.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604117)  // st1w { z23.s, z31.s }, p8, [x8]
    add x8, x8, x6
    blt label_17
KAI_ASM_LABEL(label_18)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_20
    KAI_ASM_INST(0xc0860404)  // mova { z4.s-z7.s }, za0h.s[x12]
    KAI_ASM_INST(0xc086044c)  // mova { z12.s-z15.s }, za2h.s[x12]
    KAI_ASM_INST(0xc132e084)  // scvtf { z4.s-z7.s }, { z4.s-z7.s }
    KAI_ASM_INST(0xc132e18c)  // scvtf { z12.s-z15.s }, { z12.s-z15.s }
    fmad z4.s, p0/M, z3.s, z8.s
    fmad z5.s, p0/M, z3.s, z8.s
    subs x1, x1, #0x1
    fmad z6.s, p0/M, z3.s, z8.s
    fmad z7.s, p0/M, z3.s, z8.s
    fmad z12.s, p0/M, z3.s, z9.s
    fmad z13.s, p0/M, z3.s, z9.s
    fmad z14.s, p0/M, z3.s, z9.s
    fmad z15.s, p0/M, z3.s, z9.s
    KAI_ASM_INST(0xc1a1c804)  // fclamp { z4.s-z7.s }, z0.s, z1.s
    KAI_ASM_INST(0xc1a1c80c)  // fclamp { z12.s-z15.s }, z0.s, z1.s
    KAI_ASM_INST(0xa1604104)  // st1w { z4.s, z12.s }, p8, [x8]
    add x8, x8, x6
    beq label_20
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa1604105)  // st1w { z5.s, z13.s }, p8, [x8]
    add x8, x8, x6
    beq label_20
    KAI_ASM_INST(0xa1604106)  // st1w { z6.s, z14.s }, p8, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_20)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    subs x7, x7, x3
    beq label_25
    cmp x7, x4
    mov x12, #0
    csel x1, x7, x4, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_22
KAI_ASM_LABEL(label_21)  // Store to output array: No beta: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc0860430)  // mova { z16.s-z19.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860478)  // mova { z24.s-z27.s }, za3h.s[x12]
    KAI_ASM_INST(0xc132e210)  // scvtf { z16.s-z19.s }, { z16.s-z19.s }
    KAI_ASM_INST(0xc132e318)  // scvtf { z24.s-z27.s }, { z24.s-z27.s }
    fmad z16.s, p0/M, z3.s, z8.s
    fmad z17.s, p0/M, z3.s, z8.s
    add x12, x12, #0x4
    fmad z18.s, p0/M, z3.s, z8.s
    fmad z19.s, p0/M, z3.s, z8.s
    cmp x12, x2, LSL #2
    fmad z24.s, p0/M, z3.s, z9.s
    fmad z25.s, p0/M, z3.s, z9.s
    fmad z26.s, p0/M, z3.s, z9.s
    fmad z27.s, p0/M, z3.s, z9.s
    KAI_ASM_INST(0xc1a1c810)  // fclamp { z16.s-z19.s }, z0.s, z1.s
    KAI_ASM_INST(0xc1a1c818)  // fclamp { z24.s-z27.s }, z0.s, z1.s
    KAI_ASM_INST(0xa1604110)  // st1w { z16.s, z24.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604111)  // st1w { z17.s, z25.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604112)  // st1w { z18.s, z26.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa1604113)  // st1w { z19.s, z27.s }, p8, [x8]
    add x8, x8, x6
    blt label_21
KAI_ASM_LABEL(label_22)  // Store to output array: No beta: Accumulator row 1 Loop: Skip
    cbz x1, label_24
    KAI_ASM_INST(0xc0860434)  // mova { z20.s-z23.s }, za1h.s[x12]
    KAI_ASM_INST(0xc086047c)  // mova { z28.s-z31.s }, za3h.s[x12]
    KAI_ASM_INST(0xc132e294)  // scvtf { z20.s-z23.s }, { z20.s-z23.s }
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    fmad z20.s, p0/M, z3.s, z8.s
    fmad z21.s, p0/M, z3.s, z8.s
    subs x1, x1, #0x1
    fmad z22.s, p0/M, z3.s, z8.s
    fmad z23.s, p0/M, z3.s, z8.s
    fmad z28.s, p0/M, z3.s, z9.s
    fmad z29.s, p0/M, z3.s, z9.s
    fmad z30.s, p0/M, z3.s, z9.s
    fmad z31.s, p0/M, z3.s, z9.s
    KAI_ASM_INST(0xc1a1c814)  // fclamp { z20.s-z23.s }, z0.s, z1.s
    KAI_ASM_INST(0xc1a1c81c)  // fclamp { z28.s-z31.s }, z0.s, z1.s
    KAI_ASM_INST(0xa1604114)  // st1w { z20.s, z28.s }, p8, [x8]
    add x8, x8, x6
    beq label_24
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa1604115)  // st1w { z21.s, z29.s }, p8, [x8]
    add x8, x8, x6
    beq label_24
    KAI_ASM_INST(0xa1604116)  // st1w { z22.s, z30.s }, p8, [x8]
KAI_ASM_LABEL(label_24)  // Store to output array: No beta: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_25)  // Store to output array: No beta: No more blocks
    b label_37
KAI_ASM_LABEL(label_26)  // Store to output array: No beta: Skip
    ldr x2, [x0, #0x48]
    add x1, x0, #0xa0
    cntw x5
    mov z26.s, #0
    KAI_ASM_INST(0x8540c023)  // ld1rw { z3.s }, p0/Z, [x1]
    mov z27.s, #0
    cbz x2, label_27
    add x2, x2, x10, LSL #2
    add x1, x0, #0x94
    KAI_ASM_INST(0xa040405a)  // ld1w { z26.s-z27.s }, p8/Z, [x2]
    KAI_ASM_INST(0x8540c030)  // ld1rw { z16.s }, p0/Z, [x1]
    fmul z26.s, z26.s, z16.s
    fmul z27.s, z27.s, z16.s
KAI_ASM_LABEL(label_27)  // Store to output array: no late bias
    cmp x7, x5
    add x1, x0, #0x94
    csel x4, x7, x5, LT
    add x3, x0, #0xa8
    KAI_ASM_INST(0x8540c038)  // ld1rw { z24.s }, p0/Z, [x1]
    add x1, x0, #0xac
    lsr x2, x4, #0x2
    KAI_ASM_INST(0x8540c060)  // ld1rw { z0.s }, p0/Z, [x3]
    KAI_ASM_INST(0x8540c021)  // ld1rw { z1.s }, p0/Z, [x1]
    mov x12, #0
    and x1, x4, #0x3
    cbz x2, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc086040c)  // mova { z12.s-z15.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860450)  // mova { z16.s-z19.s }, za2h.s[x12]
    KAI_ASM_INST(0xa0404108)  // ld1w { z8.s-z9.s }, p8/Z, [x8]
    KAI_ASM_INST(0xc132e18c)  // scvtf { z12.s-z15.s }, { z12.s-z15.s }
    KAI_ASM_INST(0xc132e210)  // scvtf { z16.s-z19.s }, { z16.s-z19.s }
    fmad z12.s, p0/M, z3.s, z26.s
    fmad z16.s, p0/M, z3.s, z27.s
    add x12, x12, #0x4
    fmad z13.s, p0/M, z3.s, z26.s
    fmad z17.s, p0/M, z3.s, z27.s
    cmp x12, x2, LSL #2
    fmad z14.s, p0/M, z3.s, z26.s
    fmad z18.s, p0/M, z3.s, z27.s
    fmad z15.s, p0/M, z3.s, z26.s
    fmad z19.s, p0/M, z3.s, z27.s
    fmad z8.s, p0/M, z24.s, z12.s
    fmad z9.s, p0/M, z24.s, z16.s
    KAI_ASM_INST(0xc1a1c008)  // fclamp { z8.s-z9.s }, z0.s, z1.s
    KAI_ASM_INST(0xa0604108)  // st1w { z8.s-z9.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa040411c)  // ld1w { z28.s-z29.s }, p8/Z, [x8]
    fmad z28.s, p0/M, z24.s, z13.s
    fmad z29.s, p0/M, z24.s, z17.s
    KAI_ASM_INST(0xc1a1c01c)  // fclamp { z28.s-z29.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060411c)  // st1w { z28.s-z29.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa0404110)  // ld1w { z16.s-z17.s }, p8/Z, [x8]
    fmad z16.s, p0/M, z24.s, z14.s
    fmad z17.s, p0/M, z24.s, z18.s
    KAI_ASM_INST(0xc1a1c010)  // fclamp { z16.s-z17.s }, z0.s, z1.s
    KAI_ASM_INST(0xa0604110)  // st1w { z16.s-z17.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa040410c)  // ld1w { z12.s-z13.s }, p8/Z, [x8]
    fmad z12.s, p0/M, z24.s, z15.s
    fmad z13.s, p0/M, z24.s, z19.s
    KAI_ASM_INST(0xc1a1c00c)  // fclamp { z12.s-z13.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060410c)  // st1w { z12.s-z13.s }, p8, [x8]
    add x8, x8, x6
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_31
    KAI_ASM_INST(0xc086040c)  // mova { z12.s-z15.s }, za0h.s[x12]
    KAI_ASM_INST(0xc0860450)  // mova { z16.s-z19.s }, za2h.s[x12]
    KAI_ASM_INST(0xa040411c)  // ld1w { z28.s-z29.s }, p8/Z, [x8]
    KAI_ASM_INST(0xc132e18c)  // scvtf { z12.s-z15.s }, { z12.s-z15.s }
    KAI_ASM_INST(0xc132e210)  // scvtf { z16.s-z19.s }, { z16.s-z19.s }
    fmad z12.s, p0/M, z3.s, z26.s
    fmad z16.s, p0/M, z3.s, z27.s
    subs x1, x1, #0x1
    fmad z13.s, p0/M, z3.s, z26.s
    fmad z14.s, p0/M, z3.s, z26.s
    fmad z17.s, p0/M, z3.s, z27.s
    fmad z18.s, p0/M, z3.s, z27.s
    fmad z28.s, p0/M, z24.s, z12.s
    fmad z29.s, p0/M, z24.s, z16.s
    KAI_ASM_INST(0xc1a1c01c)  // fclamp { z28.s-z29.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060411c)  // st1w { z28.s-z29.s }, p8, [x8]
    add x8, x8, x6
    beq label_31
    KAI_ASM_INST(0xa040411c)  // ld1w { z28.s-z29.s }, p8/Z, [x8]
    subs x1, x1, #0x1
    fmad z28.s, p0/M, z24.s, z13.s
    fmad z29.s, p0/M, z24.s, z17.s
    KAI_ASM_INST(0xc1a1c01c)  // fclamp { z28.s-z29.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060411c)  // st1w { z28.s-z29.s }, p8, [x8]
    add x8, x8, x6
    beq label_31
    KAI_ASM_INST(0xa040411c)  // ld1w { z28.s-z29.s }, p8/Z, [x8]
    fmad z28.s, p0/M, z24.s, z14.s
    fmad z29.s, p0/M, z24.s, z18.s
    KAI_ASM_INST(0xc1a1c01c)  // fclamp { z28.s-z29.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060411c)  // st1w { z28.s-z29.s }, p8, [x8]
    add x8, x8, x6
KAI_ASM_LABEL(label_31)  // Store to output array: Accumulator row 0 Oddments: Skip
    subs x7, x7, x4
    beq label_36
    cmp x7, x5
    mov x12, #0
    csel x1, x7, x5, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_33
KAI_ASM_LABEL(label_32)  // Store to output array: Accumulator row 1 Loop: Repeat
    KAI_ASM_INST(0xc086043c)  // mova { z28.s-z31.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860468)  // mova { z8.s-z11.s }, za3h.s[x12]
    KAI_ASM_INST(0xa040410e)  // ld1w { z14.s-z15.s }, p8/Z, [x8]
    KAI_ASM_INST(0xc132e39c)  // scvtf { z28.s-z31.s }, { z28.s-z31.s }
    KAI_ASM_INST(0xc132e108)  // scvtf { z8.s-z11.s }, { z8.s-z11.s }
    fmad z28.s, p0/M, z3.s, z26.s
    fmad z8.s, p0/M, z3.s, z27.s
    add x12, x12, #0x4
    fmad z29.s, p0/M, z3.s, z26.s
    fmad z9.s, p0/M, z3.s, z27.s
    cmp x12, x2, LSL #2
    fmad z30.s, p0/M, z3.s, z26.s
    fmad z10.s, p0/M, z3.s, z27.s
    fmad z31.s, p0/M, z3.s, z26.s
    fmad z11.s, p0/M, z3.s, z27.s
    fmad z14.s, p0/M, z24.s, z28.s
    fmad z15.s, p0/M, z24.s, z8.s
    KAI_ASM_INST(0xc1a1c00e)  // fclamp { z14.s-z15.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060410e)  // st1w { z14.s-z15.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa040410e)  // ld1w { z14.s-z15.s }, p8/Z, [x8]
    fmad z14.s, p0/M, z24.s, z29.s
    fmad z15.s, p0/M, z24.s, z9.s
    KAI_ASM_INST(0xc1a1c00e)  // fclamp { z14.s-z15.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060410e)  // st1w { z14.s-z15.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa040410e)  // ld1w { z14.s-z15.s }, p8/Z, [x8]
    fmad z14.s, p0/M, z24.s, z30.s
    fmad z15.s, p0/M, z24.s, z10.s
    KAI_ASM_INST(0xc1a1c00e)  // fclamp { z14.s-z15.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060410e)  // st1w { z14.s-z15.s }, p8, [x8]
    add x8, x8, x6
    KAI_ASM_INST(0xa0404112)  // ld1w { z18.s-z19.s }, p8/Z, [x8]
    fmad z18.s, p0/M, z24.s, z31.s
    fmad z19.s, p0/M, z24.s, z11.s
    KAI_ASM_INST(0xc1a1c012)  // fclamp { z18.s-z19.s }, z0.s, z1.s
    KAI_ASM_INST(0xa0604112)  // st1w { z18.s-z19.s }, p8, [x8]
    add x8, x8, x6
    blt label_32
KAI_ASM_LABEL(label_33)  // Store to output array: Accumulator row 1 Loop: Skip
    cbz x1, label_35
    KAI_ASM_INST(0xc0860434)  // mova { z20.s-z23.s }, za1h.s[x12]
    KAI_ASM_INST(0xc0860464)  // mova { z4.s-z7.s }, za3h.s[x12]
    KAI_ASM_INST(0xa040410c)  // ld1w { z12.s-z13.s }, p8/Z, [x8]
    KAI_ASM_INST(0xc132e294)  // scvtf { z20.s-z23.s }, { z20.s-z23.s }
    KAI_ASM_INST(0xc132e084)  // scvtf { z4.s-z7.s }, { z4.s-z7.s }
    fmad z20.s, p0/M, z3.s, z26.s
    fmad z4.s, p0/M, z3.s, z27.s
    subs x1, x1, #0x1
    fmad z21.s, p0/M, z3.s, z26.s
    fmad z22.s, p0/M, z3.s, z26.s
    fmad z5.s, p0/M, z3.s, z27.s
    fmad z6.s, p0/M, z3.s, z27.s
    fmad z12.s, p0/M, z24.s, z20.s
    fmad z13.s, p0/M, z24.s, z4.s
    KAI_ASM_INST(0xc1a1c00c)  // fclamp { z12.s-z13.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060410c)  // st1w { z12.s-z13.s }, p8, [x8]
    add x8, x8, x6
    beq label_35
    KAI_ASM_INST(0xa040410e)  // ld1w { z14.s-z15.s }, p8/Z, [x8]
    subs x1, x1, #0x1
    fmad z14.s, p0/M, z24.s, z21.s
    fmad z15.s, p0/M, z24.s, z5.s
    KAI_ASM_INST(0xc1a1c00e)  // fclamp { z14.s-z15.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060410e)  // st1w { z14.s-z15.s }, p8, [x8]
    add x8, x8, x6
    beq label_35
    KAI_ASM_INST(0xa040410e)  // ld1w { z14.s-z15.s }, p8/Z, [x8]
    fmad z14.s, p0/M, z24.s, z22.s
    fmad z15.s, p0/M, z24.s, z6.s
    KAI_ASM_INST(0xc1a1c00e)  // fclamp { z14.s-z15.s }, z0.s, z1.s
    KAI_ASM_INST(0xa060410e)  // st1w { z14.s-z15.s }, p8, [x8]
KAI_ASM_LABEL(label_35)  // Store to output array: Accumulator row 1 Oddments: Skip
KAI_ASM_LABEL(label_36)  // Store to output array: No more blocks
KAI_ASM_LABEL(label_37)  // Store to output array: End
    tbz x22, #0, label_39
    mov x12, #0
    cntw x1
KAI_ASM_LABEL(label_38)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040c6b8)  // ld1w { z24.s-z27.s }, pn9.b/Z, [x21]
    KAI_ASM_INST(0xa041c6a4)  // ld1w { z4.s-z7.s }, pn9.b/Z, [x21, #0x4, MUL VL]
    KAI_ASM_INST(0xa042c6bc)  // ld1w { z28.s-z31.s }, pn9.b/Z, [x21, #0x8, MUL VL]
    KAI_ASM_INST(0xa043c6a8)  // ld1w { z8.s-z11.s }, pn9.b/Z, [x21, #0xc, MUL VL]
    KAI_ASM_INST(0xc0840700)  // mova za0h.s[x12], { z24.s-z27.s }
    addvl x21, x21, #16
    KAI_ASM_INST(0xc0840481)  // mova za1h.s[x12], { z4.s-z7.s }
    KAI_ASM_INST(0xc0840782)  // mova za2h.s[x12], { z28.s-z31.s }
    KAI_ASM_INST(0xc0840503)  // mova za3h.s[x12], { z8.s-z11.s }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_38
KAI_ASM_LABEL(label_39)  // End block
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_s8qfp32_mopa_2VLx2VL)

    KAI_ASM_END
