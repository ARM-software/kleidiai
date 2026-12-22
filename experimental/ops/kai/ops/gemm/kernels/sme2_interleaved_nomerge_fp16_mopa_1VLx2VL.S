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

    KAI_ASM_CODE(sme2_interleaved_nomerge_fp16_mopa_1VLx2VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sme2_interleaved_nomerge_fp16_mopa_1VLx2VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sme2_interleaved_nomerge_fp16_mopa_1VLx2VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sme2_interleaved_nomerge_fp16_mopa_1VLx2VL)
    stp x19, x20, [sp, -80]!
    stp d8, d9, [sp, 16]
    stp d10, d11, [sp, 32]
    stp d12, d13, [sp, 48]
    stp d14, d15, [sp, 64]
    KAI_ASM_INST(0xd503477f)  // SMSTART ZA
    mov x5, #0xfc00
    ldr x1, [x0, #0x60]
    KAI_ASM_INST(0x25207811)  // ptrue pn9.b
    mov x20, #0
    ldr x2, [x0, #0x50]
    mov x8, #0x7c00
    mov x7, #0x3f800000
    ldrh w4, [x0, #0xa8]
    ptrue p0.b
    cmp x1, XZR
    ldrh w3, [x0, #0xac]
    cset x1, NE
    cmp x2, XZR
    ldr w6, [x0, #0x90]
    cset x2, EQ
    cmp x4, x5
    ldr x5, [x0, #0x40]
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
    cnth x1
KAI_ASM_LABEL(label_1)  // Initial accumulator load from buffer: Loop
    KAI_ASM_INST(0xa040a678)  // ld1h { z24.h-z27.h }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041a664)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x19, #0x4, MUL VL]
    addvl x19, x19, #8
    KAI_ASM_INST(0xc0440700)  // mova za0h.h[x12, 0:3], { z24.h-z27.h }
    KAI_ASM_INST(0xc0440482)  // mova za1h.h[x12, 0:3], { z4.h-z7.h }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_1
KAI_ASM_LABEL(label_2)  // Initial accumulator load from buffer: End
    ldr x15, [x0, #0x10]
    mov x14, #0
    ldr x13, [x0, #0]
    ldr x11, [x0, #0x8]
    ldr x10, [x0, #0x20]
KAI_ASM_LABEL(label_3)  // M loop
    ldr x9, [x0, #0x30]
    mov x8, #0
KAI_ASM_LABEL(label_4)  // N loop
    mov x7, x10
    KAI_ASM_INST(0x256b4510)  // whilelt pn8.h, x8, x11, VLx2
    tbnz x20, #0, label_5
    ldr x2, [x0, #0x40]
    KAI_ASM_INST(0xc00800ff)  // zero { zad0, zad1, zad2, zad3, zad4, zad5, zad6, zad7 }
    cbz x2, label_6
    add x1, x0, #0x94
    KAI_ASM_INST(0xa1082047)  // ld1h { z7.h, z15.h }, p8/Z, [x2, x8, LSL #1]
    KAI_ASM_INST(0x8540c03a)  // ld1rw { z26.s }, p0/Z, [x1]
    fcvt z26.h, p0/m, z26.s
    mov z26.h, z26.h[0]
    KAI_ASM_INST(0x81870348)  // fmopa za0.h, p0/M, p0/M, z26.h, z7.h
    KAI_ASM_INST(0x818f0349)  // fmopa za1.h, p0/M, p0/M, z26.h, z15.h
KAI_ASM_LABEL(label_5)  // Prepare accumulators: Test for last block
    mov x1, x8
    mov x2, x14
    inch x1, ALL, MUL #2
    inch x2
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
    KAI_ASM_INST(0xa140a4e3)  // ld1h { z3.h, z7.h, z11.h, z15.h }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa040a538)  // ld1h { z24.h-z27.h }, pn9.b/Z, [x9]
    KAI_ASM_INST(0xa141a521)  // ld1h { z1.h, z5.h, z9.h, z13.h }, pn9.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    ble label_8
KAI_ASM_LABEL(label_7)  // K loop
    KAI_ASM_INST(0x81980068)  // fmopa za0.h, p0/M, p0/M, z3.h, z24.h
    subs x2, x2, #0x1
    KAI_ASM_INST(0x81990069)  // fmopa za1.h, p0/M, p0/M, z3.h, z25.h
    KAI_ASM_INST(0x819a00e8)  // fmopa za0.h, p0/M, p0/M, z7.h, z26.h
    KAI_ASM_INST(0x819b00e9)  // fmopa za1.h, p0/M, p0/M, z7.h, z27.h
    KAI_ASM_INST(0xa040a538)  // ld1h { z24.h-z27.h }, pn9.b/Z, [x9]
    KAI_ASM_INST(0x81810168)  // fmopa za0.h, p0/M, p0/M, z11.h, z1.h
    KAI_ASM_INST(0x81850169)  // fmopa za1.h, p0/M, p0/M, z11.h, z5.h
    KAI_ASM_INST(0x818901e8)  // fmopa za0.h, p0/M, p0/M, z15.h, z9.h
    KAI_ASM_INST(0x818d01e9)  // fmopa za1.h, p0/M, p0/M, z15.h, z13.h
    KAI_ASM_INST(0xa140a4e3)  // ld1h { z3.h, z7.h, z11.h, z15.h }, pn9.b/Z, [x7]
    addvl x7, x7, #4
    KAI_ASM_INST(0xa141a521)  // ld1h { z1.h, z5.h, z9.h, z13.h }, pn9.b/Z, [x9, #0x4, MUL VL]
    addvl x9, x9, #8
    bgt label_7
KAI_ASM_LABEL(label_8)  // K loop tail
    KAI_ASM_INST(0x81980068)  // fmopa za0.h, p0/M, p0/M, z3.h, z24.h
    KAI_ASM_INST(0x81990069)  // fmopa za1.h, p0/M, p0/M, z3.h, z25.h
    KAI_ASM_INST(0x819a00e8)  // fmopa za0.h, p0/M, p0/M, z7.h, z26.h
    KAI_ASM_INST(0x819b00e9)  // fmopa za1.h, p0/M, p0/M, z7.h, z27.h
    KAI_ASM_INST(0x81810168)  // fmopa za0.h, p0/M, p0/M, z11.h, z1.h
    KAI_ASM_INST(0x81850169)  // fmopa za1.h, p0/M, p0/M, z11.h, z5.h
    KAI_ASM_INST(0x818901e8)  // fmopa za0.h, p0/M, p0/M, z15.h, z9.h
    KAI_ASM_INST(0x818d01e9)  // fmopa za1.h, p0/M, p0/M, z15.h, z13.h
KAI_ASM_LABEL(label_9)  // K oddments
    cbz x1, label_11
KAI_ASM_LABEL(label_10)  // K oddments: Loop
    ld1h { z1.h }, p0/Z, [x7]
    subs x1, x1, #0x1
    addvl x7, x7, #1
    KAI_ASM_INST(0xa0402532)  // ld1h { z18.h-z19.h }, pn9.b/Z, [x9]
    addvl x9, x9, #2
    KAI_ASM_INST(0x81920028)  // fmopa za0.h, p0/M, p0/M, z1.h, z18.h
    KAI_ASM_INST(0x81930029)  // fmopa za1.h, p0/M, p0/M, z1.h, z19.h
    bgt label_10
KAI_ASM_LABEL(label_11)  // K oddments: End
    tbz x20, #1, label_15
    tbz x20, #0, label_13
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_12)  // Store to partial result buffer: Store and refill: Loop
    KAI_ASM_INST(0xa040a664)  // ld1h { z4.h-z7.h }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xc0460418)  // mova { z24.h-z27.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046044c)  // mova { z12.h-z15.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xa041a660)  // ld1h { z0.h-z3.h }, pn9.b/Z, [x19, #0x4, MUL VL]
    addvl x19, x19, #8
    KAI_ASM_INST(0xa060a638)  // st1h { z24.h-z27.h }, pn9.b, [x17]
    KAI_ASM_INST(0xc0440480)  // mova za0h.h[x12, 0:3], { z4.h-z7.h }
    KAI_ASM_INST(0xa061a62c)  // st1h { z12.h-z15.h }, pn9.b, [x17, #0x4, MUL VL]
    addvl x17, x17, #8
    KAI_ASM_INST(0xc0440402)  // mova za1h.h[x12, 0:3], { z0.h-z3.h }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_12
    b label_41
KAI_ASM_LABEL(label_13)  // Store to partial result buffer: Store only
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_14)  // Store to partial result buffer: Store only: Loop
    KAI_ASM_INST(0xc0460414)  // mova { z20.h-z23.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460444)  // mova { z4.h-z7.h }, za1h.h[x12, 0:3]
    add x12, x12, #0x4
    KAI_ASM_INST(0xa060a634)  // st1h { z20.h-z23.h }, pn9.b, [x17]
    cmp x12, x1
    KAI_ASM_INST(0xa061a624)  // st1h { z4.h-z7.h }, pn9.b, [x17, #0x4, MUL VL]
    addvl x17, x17, #8
    blt label_14
    b label_41
KAI_ASM_LABEL(label_15)  // Store to output array
    ldr x6, [x0, #0x50]
    sub x5, x13, x14
    ldr x4, [x0, #0x58]
    add x6, x6, x8, LSL #1  // C += n
    madd x6, x14, x4, x6  // C += m * ldc
    tbnz x20, #2, label_21
    cnth x1
    mov x12, #0
    cmp x5, x1
    csel x1, x5, x1, LT
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_17
KAI_ASM_LABEL(label_16)  // Store to output array: Fast path: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0460410)  // mova { z16.h-z19.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460458)  // mova { z24.h-z27.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xa16020d0)  // st1h { z16.h, z24.h }, p8, [x6]
    add x6, x6, x4
    add x12, x12, #0x4
    KAI_ASM_INST(0xa16020d1)  // st1h { z17.h, z25.h }, p8, [x6]
    add x6, x6, x4
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa16020d2)  // st1h { z18.h, z26.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa16020d3)  // st1h { z19.h, z27.h }, p8, [x6]
    add x6, x6, x4
    blt label_16
KAI_ASM_LABEL(label_17)  // Store to output array: Fast path: Accumulator row 0 Loop: Skip
    cbz x1, label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc0460410)  // mova { z16.h-z19.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460458)  // mova { z24.h-z27.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xa16020d0)  // st1h { z16.h, z24.h }, p8, [x6]
    add x6, x6, x4
    beq label_19
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa16020d1)  // st1h { z17.h, z25.h }, p8, [x6]
    add x6, x6, x4
    beq label_19
    KAI_ASM_INST(0xa16020d2)  // st1h { z18.h, z26.h }, p8, [x6]
KAI_ASM_LABEL(label_19)  // Store to output array: Fast path: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_21)  // Store to output array: Fast path: Skip
    tbnz x20, #3, label_27
    cnth x3
    add x1, x0, #0xa8
    cmp x5, x3
    add x2, x0, #0xac
    KAI_ASM_INST(0x84c0a033)  // ld1rh { z19.h }, p0/Z, [x1]
    csel x1, x5, x3, LT
    KAI_ASM_INST(0x84c0a052)  // ld1rh { z18.h }, p0/Z, [x2]
    mov x12, #0
    lsr x2, x1, #0x2
    and x1, x1, #0x3
    cbz x2, label_23
KAI_ASM_LABEL(label_22)  // Store to output array: Activation only: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0460404)  // mova { z4.h-z7.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046044c)  // mova { z12.h-z15.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xc172ca64)  // fclamp { z4.h-z7.h }, z19.h, z18.h
    KAI_ASM_INST(0xc172ca6c)  // fclamp { z12.h-z15.h }, z19.h, z18.h
    add x12, x12, #0x4
    cmp x12, x2, LSL #2
    KAI_ASM_INST(0xa16020c4)  // st1h { z4.h, z12.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa16020c5)  // st1h { z5.h, z13.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa16020c6)  // st1h { z6.h, z14.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa16020c7)  // st1h { z7.h, z15.h }, p8, [x6]
    add x6, x6, x4
    blt label_22
KAI_ASM_LABEL(label_23)  // Store to output array: Activation only: Accumulator row 0 Loop: Skip
    cbz x1, label_25
    KAI_ASM_INST(0xc0460400)  // mova { z0.h-z3.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460448)  // mova { z8.h-z11.h }, za1h.h[x12, 0:3]
    subs x1, x1, #0x1
    KAI_ASM_INST(0xc172ca60)  // fclamp { z0.h-z3.h }, z19.h, z18.h
    KAI_ASM_INST(0xc172ca68)  // fclamp { z8.h-z11.h }, z19.h, z18.h
    KAI_ASM_INST(0xa16020c0)  // st1h { z0.h, z8.h }, p8, [x6]
    add x6, x6, x4
    beq label_25
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa16020c1)  // st1h { z1.h, z9.h }, p8, [x6]
    add x6, x6, x4
    beq label_25
    KAI_ASM_INST(0xa16020c2)  // st1h { z2.h, z10.h }, p8, [x6]
KAI_ASM_LABEL(label_25)  // Store to output array: Activation only: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_27)  // Store to output array: Activation only: Skip
    tbnz x20, #4, label_33
    add x2, x0, #0x90
    cnth x1
    KAI_ASM_INST(0x8540c050)  // ld1rw { z16.s }, p0/Z, [x2]
    cmp x5, x1
    add x2, x0, #0xa8
    csel x3, x5, x1, LT
    add x1, x0, #0xac
    KAI_ASM_INST(0x84c0a053)  // ld1rh { z19.h }, p0/Z, [x2]
    lsr x2, x3, #0x2
    KAI_ASM_INST(0x84c0a032)  // ld1rh { z18.h }, p0/Z, [x1]
    mov x12, #0
    fcvt z16.h, p0/m, z16.s
    and x1, x3, #0x3
    mov z16.h, z16.h[0]
    cbz x2, label_29
KAI_ASM_LABEL(label_28)  // Store to output array: No beta: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0460404)  // mova { z4.h-z7.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046044c)  // mova { z12.h-z15.h }, za1h.h[x12, 0:3]
    fmul z4.h, z4.h, z16.h
    fmul z5.h, z5.h, z16.h
    add x12, x12, #0x4
    fmul z6.h, z6.h, z16.h
    fmul z7.h, z7.h, z16.h
    cmp x12, x2, LSL #2
    fmul z12.h, z12.h, z16.h
    fmul z13.h, z13.h, z16.h
    fmul z14.h, z14.h, z16.h
    fmul z15.h, z15.h, z16.h
    KAI_ASM_INST(0xc172ca64)  // fclamp { z4.h-z7.h }, z19.h, z18.h
    KAI_ASM_INST(0xc172ca6c)  // fclamp { z12.h-z15.h }, z19.h, z18.h
    KAI_ASM_INST(0xa16020c4)  // st1h { z4.h, z12.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa16020c5)  // st1h { z5.h, z13.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa16020c6)  // st1h { z6.h, z14.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa16020c7)  // st1h { z7.h, z15.h }, p8, [x6]
    add x6, x6, x4
    blt label_28
KAI_ASM_LABEL(label_29)  // Store to output array: No beta: Accumulator row 0 Loop: Skip
    cbz x1, label_31
    KAI_ASM_INST(0xc0460404)  // mova { z4.h-z7.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046044c)  // mova { z12.h-z15.h }, za1h.h[x12, 0:3]
    fmul z4.h, z4.h, z16.h
    fmul z5.h, z5.h, z16.h
    subs x1, x1, #0x1
    fmul z6.h, z6.h, z16.h
    fmul z7.h, z7.h, z16.h
    fmul z12.h, z12.h, z16.h
    fmul z13.h, z13.h, z16.h
    fmul z14.h, z14.h, z16.h
    fmul z15.h, z15.h, z16.h
    KAI_ASM_INST(0xc172ca64)  // fclamp { z4.h-z7.h }, z19.h, z18.h
    KAI_ASM_INST(0xc172ca6c)  // fclamp { z12.h-z15.h }, z19.h, z18.h
    KAI_ASM_INST(0xa16020c4)  // st1h { z4.h, z12.h }, p8, [x6]
    add x6, x6, x4
    beq label_31
    subs x1, x1, #0x1
    KAI_ASM_INST(0xa16020c5)  // st1h { z5.h, z13.h }, p8, [x6]
    add x6, x6, x4
    beq label_31
    KAI_ASM_INST(0xa16020c6)  // st1h { z6.h, z14.h }, p8, [x6]
KAI_ASM_LABEL(label_31)  // Store to output array: No beta: Accumulator row 0 Oddments: Skip
    b label_39
KAI_ASM_LABEL(label_33)  // Store to output array: No beta: Skip
    add x1, x0, #0x90
    add x3, x0, #0x94
    KAI_ASM_INST(0x8540c030)  // ld1rw { z16.s }, p0/Z, [x1]
    cnth x1
    add x2, x0, #0xa8
    KAI_ASM_INST(0x8540c065)  // ld1rw { z5.s }, p0/Z, [x3]
    cmp x5, x1
    add x3, x0, #0xac
    csel x1, x5, x1, LT
    KAI_ASM_INST(0x84c0a053)  // ld1rh { z19.h }, p0/Z, [x2]
    mov x12, #0
    fcvt z16.h, p0/m, z16.s
    lsr x2, x1, #0x2
    KAI_ASM_INST(0x84c0a072)  // ld1rh { z18.h }, p0/Z, [x3]
    and x1, x1, #0x3
    fcvt z5.h, p0/m, z5.s
    mov z16.h, z16.h[0]
    mov z5.h, z5.h[0]
    cbz x2, label_35
KAI_ASM_LABEL(label_34)  // Store to output array: Accumulator row 0 Loop: Repeat
    KAI_ASM_INST(0xc0460400)  // mova { z0.h-z3.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc0460458)  // mova { z24.h-z27.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xa04020ca)  // ld1h { z10.h-z11.h }, p8/Z, [x6]
    fmul z0.h, z0.h, z16.h
    fmul z24.h, z24.h, z16.h
    add x12, x12, #0x4
    fmul z1.h, z1.h, z16.h
    fmul z25.h, z25.h, z16.h
    cmp x12, x2, LSL #2
    fmul z2.h, z2.h, z16.h
    fmul z26.h, z26.h, z16.h
    fmul z3.h, z3.h, z16.h
    fmul z27.h, z27.h, z16.h
    fmad z10.h, p0/M, z5.h, z0.h
    fmad z11.h, p0/M, z5.h, z24.h
    KAI_ASM_INST(0xc172c26a)  // fclamp { z10.h-z11.h }, z19.h, z18.h
    KAI_ASM_INST(0xa06020ca)  // st1h { z10.h-z11.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa04020ce)  // ld1h { z14.h-z15.h }, p8/Z, [x6]
    fmad z14.h, p0/M, z5.h, z1.h
    fmad z15.h, p0/M, z5.h, z25.h
    KAI_ASM_INST(0xc172c26e)  // fclamp { z14.h-z15.h }, z19.h, z18.h
    KAI_ASM_INST(0xa06020ce)  // st1h { z14.h-z15.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa04020ce)  // ld1h { z14.h-z15.h }, p8/Z, [x6]
    fmad z14.h, p0/M, z5.h, z2.h
    fmad z15.h, p0/M, z5.h, z26.h
    KAI_ASM_INST(0xc172c26e)  // fclamp { z14.h-z15.h }, z19.h, z18.h
    KAI_ASM_INST(0xa06020ce)  // st1h { z14.h-z15.h }, p8, [x6]
    add x6, x6, x4
    KAI_ASM_INST(0xa04020d4)  // ld1h { z20.h-z21.h }, p8/Z, [x6]
    fmad z20.h, p0/M, z5.h, z3.h
    fmad z21.h, p0/M, z5.h, z27.h
    KAI_ASM_INST(0xc172c274)  // fclamp { z20.h-z21.h }, z19.h, z18.h
    KAI_ASM_INST(0xa06020d4)  // st1h { z20.h-z21.h }, p8, [x6]
    add x6, x6, x4
    blt label_34
KAI_ASM_LABEL(label_35)  // Store to output array: Accumulator row 0 Loop: Skip
    cbz x1, label_37
    KAI_ASM_INST(0xc0460414)  // mova { z20.h-z23.h }, za0h.h[x12, 0:3]
    KAI_ASM_INST(0xc046044c)  // mova { z12.h-z15.h }, za1h.h[x12, 0:3]
    KAI_ASM_INST(0xa04020dc)  // ld1h { z28.h-z29.h }, p8/Z, [x6]
    fmul z20.h, z20.h, z16.h
    fmul z12.h, z12.h, z16.h
    subs x1, x1, #0x1
    fmul z21.h, z21.h, z16.h
    fmul z22.h, z22.h, z16.h
    fmul z13.h, z13.h, z16.h
    fmul z14.h, z14.h, z16.h
    fmad z28.h, p0/M, z5.h, z20.h
    fmad z29.h, p0/M, z5.h, z12.h
    KAI_ASM_INST(0xc172c27c)  // fclamp { z28.h-z29.h }, z19.h, z18.h
    KAI_ASM_INST(0xa06020dc)  // st1h { z28.h-z29.h }, p8, [x6]
    add x6, x6, x4
    beq label_37
    KAI_ASM_INST(0xa04020c6)  // ld1h { z6.h-z7.h }, p8/Z, [x6]
    subs x1, x1, #0x1
    fmad z6.h, p0/M, z5.h, z21.h
    fmad z7.h, p0/M, z5.h, z13.h
    KAI_ASM_INST(0xc172c266)  // fclamp { z6.h-z7.h }, z19.h, z18.h
    KAI_ASM_INST(0xa06020c6)  // st1h { z6.h-z7.h }, p8, [x6]
    add x6, x6, x4
    beq label_37
    KAI_ASM_INST(0xa04020d0)  // ld1h { z16.h-z17.h }, p8/Z, [x6]
    fmad z16.h, p0/M, z5.h, z22.h
    fmad z17.h, p0/M, z5.h, z14.h
    KAI_ASM_INST(0xc172c270)  // fclamp { z16.h-z17.h }, z19.h, z18.h
    KAI_ASM_INST(0xa06020d0)  // st1h { z16.h-z17.h }, p8, [x6]
KAI_ASM_LABEL(label_37)  // Store to output array: Accumulator row 0 Oddments: Skip
KAI_ASM_LABEL(label_39)  // Store to output array: End
    tbz x20, #0, label_41
    mov x12, #0
    cnth x1
KAI_ASM_LABEL(label_40)  // Store to output array: Refill accumulators: Loop
    KAI_ASM_INST(0xa040a67c)  // ld1h { z28.h-z31.h }, pn9.b/Z, [x19]
    KAI_ASM_INST(0xa041a668)  // ld1h { z8.h-z11.h }, pn9.b/Z, [x19, #0x4, MUL VL]
    addvl x19, x19, #8
    KAI_ASM_INST(0xc0440780)  // mova za0h.h[x12, 0:3], { z28.h-z31.h }
    KAI_ASM_INST(0xc0440502)  // mova za1h.h[x12, 0:3], { z8.h-z11.h }
    add x12, x12, #0x4
    cmp x12, x1
    blt label_40
KAI_ASM_LABEL(label_41)  // End block
    inch x8, ALL, MUL #2
    cmp x8, x11
    blt label_4
    ldr x1, [x0, #0x70]
    inch x14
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
    KAI_ASM_FUNCTION_END(kai_ops_sme2_interleaved_nomerge_fp16_mopa_1VLx2VL)

    KAI_ASM_END
