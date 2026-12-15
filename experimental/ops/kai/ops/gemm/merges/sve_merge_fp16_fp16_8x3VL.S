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

    KAI_ASM_CODE(sve_merge_fp16_fp16_8x3VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_merge_fp16_fp16_8x3VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_merge_fp16_fp16_8x3VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_merge_fp16_fp16_8x3VL)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    ptrue p3.b
    mov x17, #0x8
    ldr x4, [x0, #0x40]
    ldr w3, [x0, #0x94]
    add x2, x0, #0x90
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540cc4f)  // ld1rw { z15.s }, p3/Z, [x2]
    KAI_ASM_INST(0x8540cc2e)  // ld1rw { z14.s }, p3/Z, [x1]
    ldr x16, [x0, #0x58]
    add x2, x0, #0xac
    add x1, x0, #0xa8
    cmp x4, #0
    KAI_ASM_INST(0x84c0ac4d)  // ld1rh { z13.h }, p3/Z, [x2]
    KAI_ASM_INST(0x84c0ac2c)  // ld1rh { z12.h }, p3/Z, [x1]
    csel x3, x3, XZR, EQ
    fcvt z15.h, p3/m, z15.s
    fcvt z14.h, p3/m, z14.s
    mul x17, x16, x17
    tst w3, #0x7fffffff
    mov z15.h, z15.h[0]
    mov z14.h, z14.h[0]
    bne label_34
    ldr x15, [x0, #0]
    ldr x6, [x0, #0x50]
    ldr x5, [x0, #0x20]
KAI_ASM_LABEL(label_1)  // Initial: Row loop
    cmp x15, #0x7
    bgt label_30
    beq label_26
    cmp x15, #0x5
    bgt label_22
    beq label_18
    cmp x15, #0x3
    bgt label_14
    beq label_10
    cmp x15, #0x1
    bgt label_6
    ldr x2, [x0, #0x8]
    mov x14, x6
    ldr x1, [x0, #0x40]
KAI_ASM_LABEL(label_3)  // Initial: Height 1: Block loop
    mov x0, #0
    whilelt p2.h, x0, x2
    inch x0
    whilelt p1.h, x0, x2
    inch x0
    whilelt p0.h, x0, x2
    cbnz x1, label_4
    mov z21.b, #0
    mov z20.b, #0
    mov z19.b, #0
    b label_5
KAI_ASM_LABEL(label_4)  // Initial: Height 1: Width 3: bias
    ld1h { z21.h }, p2/Z, [x1]
    ld1h { z20.h }, p1/Z, [x1, #1, MUL VL]
    ld1h { z19.h }, p0/Z, [x1, #2, MUL VL]
    incb x1, ALL, MUL #3
KAI_ASM_LABEL(label_5)  // Initial: Height 1: Width 3: init done
    ld1h { z18.h }, p2/Z, [x5]
    ld1h { z17.h }, p1/Z, [x5, #1, MUL VL]
    dech x2, ALL, MUL #3
    ld1h { z16.h }, p0/Z, [x5, #2, MUL VL]
    addvl x5, x5, #24
    fmul z18.h, z18.h, z15.h
    fmul z17.h, z17.h, z15.h
    cmp x2, XZR
    fmul z16.h, z16.h, z15.h
    fmla z18.h, p3/M, z21.h, z14.h
    fmla z17.h, p3/M, z20.h, z14.h
    fmla z16.h, p3/M, z19.h, z14.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmax z18.h, p3/M, z18.h, z12.h
    fmax z17.h, p3/M, z17.h, z12.h
    fmin z16.h, p3/M, z16.h, z13.h
    st1h { z18.h }, p2, [x14]
    st1h { z17.h }, p1, [x14, #1, MUL VL]
    fmax z16.h, p3/M, z16.h, z12.h
    st1h { z16.h }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    bgt label_3
    b label_52
KAI_ASM_LABEL(label_6)  // Initial: Height 2
    mov x14, x6
    ldr x2, [x0, #0x8]
    ldr x1, [x0, #0x40]
    add x13, x14, x16
KAI_ASM_LABEL(label_7)  // Initial: Height 2: Block loop
    mov x0, #0
    whilelt p2.h, x0, x2
    inch x0
    whilelt p1.h, x0, x2
    inch x0
    whilelt p0.h, x0, x2
    cbnz x1, label_8
    mov z24.b, #0
    mov z23.b, #0
    mov z22.b, #0
    b label_9
KAI_ASM_LABEL(label_8)  // Initial: Height 2: Width 3: bias
    ld1h { z24.h }, p2/Z, [x1]
    ld1h { z23.h }, p1/Z, [x1, #1, MUL VL]
    ld1h { z22.h }, p0/Z, [x1, #2, MUL VL]
    incb x1, ALL, MUL #3
KAI_ASM_LABEL(label_9)  // Initial: Height 2: Width 3: init done
    ld1h { z21.h }, p2/Z, [x5]
    ld1h { z20.h }, p1/Z, [x5, #1, MUL VL]
    dech x2, ALL, MUL #3
    ld1h { z19.h }, p0/Z, [x5, #2, MUL VL]
    ld1h { z18.h }, p2/Z, [x5, #3, MUL VL]
    ld1h { z17.h }, p1/Z, [x5, #4, MUL VL]
    ld1h { z16.h }, p0/Z, [x5, #5, MUL VL]
    addvl x5, x5, #24
    fmul z21.h, z21.h, z15.h
    fmul z20.h, z20.h, z15.h
    cmp x2, XZR
    fmul z19.h, z19.h, z15.h
    fmul z18.h, z18.h, z15.h
    fmul z17.h, z17.h, z15.h
    fmul z16.h, z16.h, z15.h
    fmla z21.h, p3/M, z24.h, z14.h
    fmla z20.h, p3/M, z23.h, z14.h
    fmla z19.h, p3/M, z22.h, z14.h
    fmla z18.h, p3/M, z24.h, z14.h
    fmla z17.h, p3/M, z23.h, z14.h
    fmla z16.h, p3/M, z22.h, z14.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmin z19.h, p3/M, z19.h, z13.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmax z21.h, p3/M, z21.h, z12.h
    fmax z20.h, p3/M, z20.h, z12.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmin z16.h, p3/M, z16.h, z13.h
    fmax z19.h, p3/M, z19.h, z12.h
    fmax z18.h, p3/M, z18.h, z12.h
    st1h { z21.h }, p2, [x14]
    st1h { z20.h }, p1, [x14, #1, MUL VL]
    fmax z17.h, p3/M, z17.h, z12.h
    fmax z16.h, p3/M, z16.h, z12.h
    st1h { z19.h }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    st1h { z18.h }, p2, [x13]
    st1h { z17.h }, p1, [x13, #1, MUL VL]
    st1h { z16.h }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    bgt label_7
    b label_52
KAI_ASM_LABEL(label_10)  // Initial: Height 3
    mov x14, x6
    ldr x3, [x0, #0x8]
    ldr x2, [x0, #0x40]
    add x13, x14, x16
    add x12, x13, x16
KAI_ASM_LABEL(label_11)  // Initial: Height 3: Block loop
    mov x1, #0
    addvl x0, x5, #16
    whilelt p2.h, x1, x3
    inch x1
    whilelt p1.h, x1, x3
    inch x1
    whilelt p0.h, x1, x3
    cbnz x2, label_12
    mov z27.b, #0
    mov z26.b, #0
    mov z25.b, #0
    b label_13
KAI_ASM_LABEL(label_12)  // Initial: Height 3: Width 3: bias
    ld1h { z27.h }, p2/Z, [x2]
    ld1h { z26.h }, p1/Z, [x2, #1, MUL VL]
    ld1h { z25.h }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_13)  // Initial: Height 3: Width 3: init done
    ld1h { z24.h }, p2/Z, [x5]
    ld1h { z23.h }, p1/Z, [x5, #1, MUL VL]
    dech x3, ALL, MUL #3
    ld1h { z22.h }, p0/Z, [x5, #2, MUL VL]
    ld1h { z21.h }, p2/Z, [x5, #3, MUL VL]
    ld1h { z20.h }, p1/Z, [x5, #4, MUL VL]
    ld1h { z19.h }, p0/Z, [x5, #5, MUL VL]
    ld1h { z18.h }, p2/Z, [x5, #6, MUL VL]
    ld1h { z17.h }, p1/Z, [x5, #7, MUL VL]
    fmul z24.h, z24.h, z15.h
    fmul z23.h, z23.h, z15.h
    ld1h { z16.h }, p0/Z, [x0, #-8, MUL VL]
    fmul z22.h, z22.h, z15.h
    fmul z21.h, z21.h, z15.h
    fmul z20.h, z20.h, z15.h
    fmul z19.h, z19.h, z15.h
    fmul z18.h, z18.h, z15.h
    fmul z17.h, z17.h, z15.h
    fmla z24.h, p3/M, z27.h, z14.h
    fmla z23.h, p3/M, z26.h, z14.h
    fmul z16.h, z16.h, z15.h
    fmla z22.h, p3/M, z25.h, z14.h
    fmla z21.h, p3/M, z27.h, z14.h
    cmp x3, XZR
    fmla z20.h, p3/M, z26.h, z14.h
    fmla z19.h, p3/M, z25.h, z14.h
    addvl x5, x5, #24
    fmla z18.h, p3/M, z27.h, z14.h
    fmla z17.h, p3/M, z26.h, z14.h
    fmla z16.h, p3/M, z25.h, z14.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmin z19.h, p3/M, z19.h, z13.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmin z16.h, p3/M, z16.h, z13.h
    fmax z24.h, p3/M, z24.h, z12.h
    fmax z23.h, p3/M, z23.h, z12.h
    fmax z22.h, p3/M, z22.h, z12.h
    fmax z21.h, p3/M, z21.h, z12.h
    fmax z20.h, p3/M, z20.h, z12.h
    st1h { z24.h }, p2, [x14]
    fmax z19.h, p3/M, z19.h, z12.h
    fmax z18.h, p3/M, z18.h, z12.h
    st1h { z23.h }, p1, [x14, #1, MUL VL]
    st1h { z22.h }, p0, [x14, #2, MUL VL]
    fmax z17.h, p3/M, z17.h, z12.h
    fmax z16.h, p3/M, z16.h, z12.h
    st1h { z21.h }, p2, [x13]
    incb x14, ALL, MUL #3
    st1h { z20.h }, p1, [x13, #1, MUL VL]
    st1h { z19.h }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    st1h { z18.h }, p2, [x12]
    st1h { z17.h }, p1, [x12, #1, MUL VL]
    st1h { z16.h }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    bgt label_11
    b label_52
KAI_ASM_LABEL(label_14)  // Initial: Height 4
    mov x14, x6
    ldr x3, [x0, #0x8]
    ldr x2, [x0, #0x40]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
KAI_ASM_LABEL(label_15)  // Initial: Height 4: Block loop
    mov x1, #0
    addvl x0, x5, #16
    whilelt p2.h, x1, x3
    inch x1
    whilelt p1.h, x1, x3
    inch x1
    whilelt p0.h, x1, x3
    cbnz x2, label_16
    mov z30.b, #0
    mov z29.b, #0
    mov z28.b, #0
    b label_17
KAI_ASM_LABEL(label_16)  // Initial: Height 4: Width 3: bias
    ld1h { z30.h }, p2/Z, [x2]
    ld1h { z29.h }, p1/Z, [x2, #1, MUL VL]
    ld1h { z28.h }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_17)  // Initial: Height 4: Width 3: init done
    ld1h { z27.h }, p2/Z, [x5]
    ld1h { z26.h }, p1/Z, [x5, #1, MUL VL]
    dech x3, ALL, MUL #3
    ld1h { z25.h }, p0/Z, [x5, #2, MUL VL]
    ld1h { z24.h }, p2/Z, [x5, #3, MUL VL]
    ld1h { z23.h }, p1/Z, [x5, #4, MUL VL]
    ld1h { z22.h }, p0/Z, [x5, #5, MUL VL]
    ld1h { z21.h }, p2/Z, [x5, #6, MUL VL]
    ld1h { z20.h }, p1/Z, [x5, #7, MUL VL]
    fmul z27.h, z27.h, z15.h
    fmul z26.h, z26.h, z15.h
    ld1h { z19.h }, p0/Z, [x0, #-8, MUL VL]
    ld1h { z18.h }, p2/Z, [x0, #-7, MUL VL]
    fmul z25.h, z25.h, z15.h
    fmul z24.h, z24.h, z15.h
    ld1h { z17.h }, p1/Z, [x0, #-6, MUL VL]
    ld1h { z16.h }, p0/Z, [x0, #-5, MUL VL]
    fmul z23.h, z23.h, z15.h
    fmul z22.h, z22.h, z15.h
    fmul z21.h, z21.h, z15.h
    fmul z20.h, z20.h, z15.h
    fmla z27.h, p3/M, z30.h, z14.h
    fmla z26.h, p3/M, z29.h, z14.h
    fmul z19.h, z19.h, z15.h
    fmul z18.h, z18.h, z15.h
    fmla z25.h, p3/M, z28.h, z14.h
    fmla z24.h, p3/M, z30.h, z14.h
    fmul z17.h, z17.h, z15.h
    fmul z16.h, z16.h, z15.h
    fmla z23.h, p3/M, z29.h, z14.h
    fmla z22.h, p3/M, z28.h, z14.h
    fmla z21.h, p3/M, z30.h, z14.h
    fmla z20.h, p3/M, z29.h, z14.h
    cmp x3, XZR
    addvl x5, x5, #24
    fmla z19.h, p3/M, z28.h, z14.h
    fmla z18.h, p3/M, z30.h, z14.h
    fmin z27.h, p3/M, z27.h, z13.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmla z17.h, p3/M, z29.h, z14.h
    fmla z16.h, p3/M, z28.h, z14.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmin z19.h, p3/M, z19.h, z13.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmin z16.h, p3/M, z16.h, z13.h
    fmax z27.h, p3/M, z27.h, z12.h
    fmax z26.h, p3/M, z26.h, z12.h
    fmax z25.h, p3/M, z25.h, z12.h
    fmax z24.h, p3/M, z24.h, z12.h
    fmax z23.h, p3/M, z23.h, z12.h
    fmax z22.h, p3/M, z22.h, z12.h
    st1h { z27.h }, p2, [x14]
    st1h { z26.h }, p1, [x14, #1, MUL VL]
    fmax z21.h, p3/M, z21.h, z12.h
    fmax z20.h, p3/M, z20.h, z12.h
    st1h { z25.h }, p0, [x14, #2, MUL VL]
    fmax z19.h, p3/M, z19.h, z12.h
    fmax z18.h, p3/M, z18.h, z12.h
    st1h { z24.h }, p2, [x13]
    fmax z17.h, p3/M, z17.h, z12.h
    fmax z16.h, p3/M, z16.h, z12.h
    st1h { z23.h }, p1, [x13, #1, MUL VL]
    incb x14, ALL, MUL #3
    st1h { z22.h }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    st1h { z21.h }, p2, [x12]
    st1h { z20.h }, p1, [x12, #1, MUL VL]
    st1h { z19.h }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1h { z18.h }, p2, [x11]
    st1h { z17.h }, p1, [x11, #1, MUL VL]
    st1h { z16.h }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    bgt label_15
    b label_52
KAI_ASM_LABEL(label_18)  // Initial: Height 5
    mov x14, x6
    ldr x3, [x0, #0x8]
    ldr x2, [x0, #0x40]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
    add x10, x11, x16
KAI_ASM_LABEL(label_19)  // Initial: Height 5: Block loop
    mov x1, #0
    addvl x0, x5, #16
    whilelt p2.h, x1, x3
    inch x1
    whilelt p1.h, x1, x3
    inch x1
    whilelt p0.h, x1, x3
    cbnz x2, label_20
    mov z1.b, #0
    mov z0.b, #0
    mov z31.b, #0
    b label_21
KAI_ASM_LABEL(label_20)  // Initial: Height 5: Width 3: bias
    ld1h { z1.h }, p2/Z, [x2]
    ld1h { z0.h }, p1/Z, [x2, #1, MUL VL]
    ld1h { z31.h }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_21)  // Initial: Height 5: Width 3: init done
    ld1h { z30.h }, p2/Z, [x5]
    ld1h { z29.h }, p1/Z, [x5, #1, MUL VL]
    dech x3, ALL, MUL #3
    ld1h { z28.h }, p0/Z, [x5, #2, MUL VL]
    ld1h { z27.h }, p2/Z, [x5, #3, MUL VL]
    ld1h { z26.h }, p1/Z, [x5, #4, MUL VL]
    ld1h { z25.h }, p0/Z, [x5, #5, MUL VL]
    ld1h { z24.h }, p2/Z, [x5, #6, MUL VL]
    ld1h { z23.h }, p1/Z, [x5, #7, MUL VL]
    fmul z30.h, z30.h, z15.h
    fmul z29.h, z29.h, z15.h
    ld1h { z22.h }, p0/Z, [x0, #-8, MUL VL]
    ld1h { z21.h }, p2/Z, [x0, #-7, MUL VL]
    fmul z28.h, z28.h, z15.h
    fmul z27.h, z27.h, z15.h
    ld1h { z20.h }, p1/Z, [x0, #-6, MUL VL]
    ld1h { z19.h }, p0/Z, [x0, #-5, MUL VL]
    fmul z26.h, z26.h, z15.h
    fmul z25.h, z25.h, z15.h
    ld1h { z18.h }, p2/Z, [x0, #-4, MUL VL]
    ld1h { z17.h }, p1/Z, [x0, #-3, MUL VL]
    fmul z24.h, z24.h, z15.h
    fmul z23.h, z23.h, z15.h
    ld1h { z16.h }, p0/Z, [x0, #-2, MUL VL]
    fmul z22.h, z22.h, z15.h
    fmul z21.h, z21.h, z15.h
    fmla z30.h, p3/M, z1.h, z14.h
    fmul z20.h, z20.h, z15.h
    fmul z19.h, z19.h, z15.h
    fmla z29.h, p3/M, z0.h, z14.h
    fmla z28.h, p3/M, z31.h, z14.h
    fmul z18.h, z18.h, z15.h
    fmul z17.h, z17.h, z15.h
    fmla z27.h, p3/M, z1.h, z14.h
    fmla z26.h, p3/M, z0.h, z14.h
    fmul z16.h, z16.h, z15.h
    fmla z25.h, p3/M, z31.h, z14.h
    fmla z24.h, p3/M, z1.h, z14.h
    cmp x3, XZR
    fmla z23.h, p3/M, z0.h, z14.h
    fmla z22.h, p3/M, z31.h, z14.h
    fmin z30.h, p3/M, z30.h, z13.h
    addvl x5, x5, #24
    fmla z21.h, p3/M, z1.h, z14.h
    fmla z20.h, p3/M, z0.h, z14.h
    fmin z29.h, p3/M, z29.h, z13.h
    fmin z28.h, p3/M, z28.h, z13.h
    fmla z19.h, p3/M, z31.h, z14.h
    fmla z18.h, p3/M, z1.h, z14.h
    fmin z27.h, p3/M, z27.h, z13.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmla z17.h, p3/M, z0.h, z14.h
    fmla z16.h, p3/M, z31.h, z14.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmin z19.h, p3/M, z19.h, z13.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmin z16.h, p3/M, z16.h, z13.h
    fmax z30.h, p3/M, z30.h, z12.h
    fmax z29.h, p3/M, z29.h, z12.h
    fmax z28.h, p3/M, z28.h, z12.h
    fmax z27.h, p3/M, z27.h, z12.h
    fmax z26.h, p3/M, z26.h, z12.h
    fmax z25.h, p3/M, z25.h, z12.h
    st1h { z30.h }, p2, [x14]
    st1h { z29.h }, p1, [x14, #1, MUL VL]
    fmax z24.h, p3/M, z24.h, z12.h
    fmax z23.h, p3/M, z23.h, z12.h
    st1h { z28.h }, p0, [x14, #2, MUL VL]
    fmax z22.h, p3/M, z22.h, z12.h
    fmax z21.h, p3/M, z21.h, z12.h
    st1h { z27.h }, p2, [x13]
    fmax z20.h, p3/M, z20.h, z12.h
    fmax z19.h, p3/M, z19.h, z12.h
    st1h { z26.h }, p1, [x13, #1, MUL VL]
    fmax z18.h, p3/M, z18.h, z12.h
    fmax z17.h, p3/M, z17.h, z12.h
    st1h { z25.h }, p0, [x13, #2, MUL VL]
    fmax z16.h, p3/M, z16.h, z12.h
    incb x14, ALL, MUL #3
    st1h { z24.h }, p2, [x12]
    incb x13, ALL, MUL #3
    st1h { z23.h }, p1, [x12, #1, MUL VL]
    st1h { z22.h }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1h { z21.h }, p2, [x11]
    st1h { z20.h }, p1, [x11, #1, MUL VL]
    st1h { z19.h }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    st1h { z18.h }, p2, [x10]
    st1h { z17.h }, p1, [x10, #1, MUL VL]
    st1h { z16.h }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    bgt label_19
    b label_52
KAI_ASM_LABEL(label_22)  // Initial: Height 6
    mov x14, x6
    ldr x3, [x0, #0x8]
    ldr x2, [x0, #0x40]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
    add x10, x11, x16
    add x9, x10, x16
KAI_ASM_LABEL(label_23)  // Initial: Height 6: Block loop
    mov x1, #0
    addvl x0, x5, #16
    whilelt p2.h, x1, x3
    inch x1
    whilelt p1.h, x1, x3
    inch x1
    whilelt p0.h, x1, x3
    cbnz x2, label_24
    mov z4.b, #0
    mov z3.b, #0
    mov z2.b, #0
    b label_25
KAI_ASM_LABEL(label_24)  // Initial: Height 6: Width 3: bias
    ld1h { z4.h }, p2/Z, [x2]
    ld1h { z3.h }, p1/Z, [x2, #1, MUL VL]
    ld1h { z2.h }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_25)  // Initial: Height 6: Width 3: init done
    ld1h { z1.h }, p2/Z, [x5]
    ld1h { z0.h }, p1/Z, [x5, #1, MUL VL]
    dech x3, ALL, MUL #3
    ld1h { z31.h }, p0/Z, [x5, #2, MUL VL]
    ld1h { z30.h }, p2/Z, [x5, #3, MUL VL]
    ld1h { z29.h }, p1/Z, [x5, #4, MUL VL]
    ld1h { z28.h }, p0/Z, [x5, #5, MUL VL]
    ld1h { z27.h }, p2/Z, [x5, #6, MUL VL]
    ld1h { z26.h }, p1/Z, [x5, #7, MUL VL]
    fmul z1.h, z1.h, z15.h
    fmul z0.h, z0.h, z15.h
    ld1h { z25.h }, p0/Z, [x0, #-8, MUL VL]
    ld1h { z24.h }, p2/Z, [x0, #-7, MUL VL]
    fmul z31.h, z31.h, z15.h
    fmul z30.h, z30.h, z15.h
    ld1h { z23.h }, p1/Z, [x0, #-6, MUL VL]
    ld1h { z22.h }, p0/Z, [x0, #-5, MUL VL]
    fmul z29.h, z29.h, z15.h
    fmul z28.h, z28.h, z15.h
    ld1h { z21.h }, p2/Z, [x0, #-4, MUL VL]
    ld1h { z20.h }, p1/Z, [x0, #-3, MUL VL]
    fmul z27.h, z27.h, z15.h
    fmul z26.h, z26.h, z15.h
    ld1h { z19.h }, p0/Z, [x0, #-2, MUL VL]
    ld1h { z18.h }, p2/Z, [x0, #-1, MUL VL]
    fmul z25.h, z25.h, z15.h
    fmul z24.h, z24.h, z15.h
    ld1h { z17.h }, p1/Z, [x0]
    ld1h { z16.h }, p0/Z, [x0, #1, MUL VL]
    fmul z23.h, z23.h, z15.h
    fmul z22.h, z22.h, z15.h
    fmul z21.h, z21.h, z15.h
    fmul z20.h, z20.h, z15.h
    fmla z1.h, p3/M, z4.h, z14.h
    fmla z0.h, p3/M, z3.h, z14.h
    fmul z19.h, z19.h, z15.h
    fmul z18.h, z18.h, z15.h
    fmla z31.h, p3/M, z2.h, z14.h
    fmla z30.h, p3/M, z4.h, z14.h
    fmul z17.h, z17.h, z15.h
    fmul z16.h, z16.h, z15.h
    fmla z29.h, p3/M, z3.h, z14.h
    fmla z28.h, p3/M, z2.h, z14.h
    fmla z27.h, p3/M, z4.h, z14.h
    fmla z26.h, p3/M, z3.h, z14.h
    cmp x3, XZR
    addvl x5, x5, #24
    fmla z25.h, p3/M, z2.h, z14.h
    fmla z24.h, p3/M, z4.h, z14.h
    fmin z1.h, p3/M, z1.h, z13.h
    fmin z0.h, p3/M, z0.h, z13.h
    fmla z23.h, p3/M, z3.h, z14.h
    fmla z22.h, p3/M, z2.h, z14.h
    fmin z31.h, p3/M, z31.h, z13.h
    fmin z30.h, p3/M, z30.h, z13.h
    fmla z21.h, p3/M, z4.h, z14.h
    fmla z20.h, p3/M, z3.h, z14.h
    fmin z29.h, p3/M, z29.h, z13.h
    fmin z28.h, p3/M, z28.h, z13.h
    fmla z19.h, p3/M, z2.h, z14.h
    fmla z18.h, p3/M, z4.h, z14.h
    fmin z27.h, p3/M, z27.h, z13.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmla z17.h, p3/M, z3.h, z14.h
    fmla z16.h, p3/M, z2.h, z14.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmin z19.h, p3/M, z19.h, z13.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmin z16.h, p3/M, z16.h, z13.h
    fmax z1.h, p3/M, z1.h, z12.h
    fmax z0.h, p3/M, z0.h, z12.h
    fmax z31.h, p3/M, z31.h, z12.h
    fmax z30.h, p3/M, z30.h, z12.h
    fmax z29.h, p3/M, z29.h, z12.h
    fmax z28.h, p3/M, z28.h, z12.h
    st1h { z1.h }, p2, [x14]
    st1h { z0.h }, p1, [x14, #1, MUL VL]
    fmax z27.h, p3/M, z27.h, z12.h
    fmax z26.h, p3/M, z26.h, z12.h
    st1h { z31.h }, p0, [x14, #2, MUL VL]
    fmax z25.h, p3/M, z25.h, z12.h
    fmax z24.h, p3/M, z24.h, z12.h
    st1h { z30.h }, p2, [x13]
    fmax z23.h, p3/M, z23.h, z12.h
    fmax z22.h, p3/M, z22.h, z12.h
    st1h { z29.h }, p1, [x13, #1, MUL VL]
    fmax z21.h, p3/M, z21.h, z12.h
    fmax z20.h, p3/M, z20.h, z12.h
    st1h { z28.h }, p0, [x13, #2, MUL VL]
    fmax z19.h, p3/M, z19.h, z12.h
    fmax z18.h, p3/M, z18.h, z12.h
    st1h { z27.h }, p2, [x12]
    fmax z17.h, p3/M, z17.h, z12.h
    fmax z16.h, p3/M, z16.h, z12.h
    st1h { z26.h }, p1, [x12, #1, MUL VL]
    incb x14, ALL, MUL #3
    incb x13, ALL, MUL #3
    st1h { z25.h }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1h { z24.h }, p2, [x11]
    st1h { z23.h }, p1, [x11, #1, MUL VL]
    st1h { z22.h }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    st1h { z21.h }, p2, [x10]
    st1h { z20.h }, p1, [x10, #1, MUL VL]
    st1h { z19.h }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    st1h { z18.h }, p2, [x9]
    st1h { z17.h }, p1, [x9, #1, MUL VL]
    st1h { z16.h }, p0, [x9, #2, MUL VL]
    incb x9, ALL, MUL #3
    bgt label_23
    b label_52
KAI_ASM_LABEL(label_26)  // Initial: Height 7
    mov x14, x6
    ldr x3, [x0, #0x8]
    ldr x2, [x0, #0x40]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
    add x10, x11, x16
    add x9, x10, x16
    add x8, x9, x16
KAI_ASM_LABEL(label_27)  // Initial: Height 7: Block loop
    mov x1, #0
    addvl x0, x5, #16
    whilelt p2.h, x1, x3
    inch x1
    whilelt p1.h, x1, x3
    inch x1
    whilelt p0.h, x1, x3
    cbnz x2, label_28
    mov z7.b, #0
    mov z6.b, #0
    mov z5.b, #0
    b label_29
KAI_ASM_LABEL(label_28)  // Initial: Height 7: Width 3: bias
    ld1h { z7.h }, p2/Z, [x2]
    ld1h { z6.h }, p1/Z, [x2, #1, MUL VL]
    ld1h { z5.h }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_29)  // Initial: Height 7: Width 3: init done
    ld1h { z4.h }, p2/Z, [x5]
    ld1h { z3.h }, p1/Z, [x5, #1, MUL VL]
    dech x3, ALL, MUL #3
    ld1h { z2.h }, p0/Z, [x5, #2, MUL VL]
    ld1h { z1.h }, p2/Z, [x5, #3, MUL VL]
    ld1h { z0.h }, p1/Z, [x5, #4, MUL VL]
    ld1h { z31.h }, p0/Z, [x5, #5, MUL VL]
    ld1h { z30.h }, p2/Z, [x5, #6, MUL VL]
    ld1h { z29.h }, p1/Z, [x5, #7, MUL VL]
    fmul z4.h, z4.h, z15.h
    fmul z3.h, z3.h, z15.h
    ld1h { z28.h }, p0/Z, [x0, #-8, MUL VL]
    ld1h { z27.h }, p2/Z, [x0, #-7, MUL VL]
    fmul z2.h, z2.h, z15.h
    fmul z1.h, z1.h, z15.h
    ld1h { z26.h }, p1/Z, [x0, #-6, MUL VL]
    ld1h { z25.h }, p0/Z, [x0, #-5, MUL VL]
    fmul z0.h, z0.h, z15.h
    fmul z31.h, z31.h, z15.h
    ld1h { z24.h }, p2/Z, [x0, #-4, MUL VL]
    ld1h { z23.h }, p1/Z, [x0, #-3, MUL VL]
    fmul z30.h, z30.h, z15.h
    fmul z29.h, z29.h, z15.h
    ld1h { z22.h }, p0/Z, [x0, #-2, MUL VL]
    ld1h { z21.h }, p2/Z, [x0, #-1, MUL VL]
    fmul z28.h, z28.h, z15.h
    fmul z27.h, z27.h, z15.h
    ld1h { z20.h }, p1/Z, [x0]
    ld1h { z19.h }, p0/Z, [x0, #1, MUL VL]
    fmul z26.h, z26.h, z15.h
    fmul z25.h, z25.h, z15.h
    ld1h { z18.h }, p2/Z, [x0, #2, MUL VL]
    ld1h { z17.h }, p1/Z, [x0, #3, MUL VL]
    fmul z24.h, z24.h, z15.h
    fmul z23.h, z23.h, z15.h
    ld1h { z16.h }, p0/Z, [x0, #4, MUL VL]
    fmul z22.h, z22.h, z15.h
    fmul z21.h, z21.h, z15.h
    fmla z4.h, p3/M, z7.h, z14.h
    fmul z20.h, z20.h, z15.h
    fmul z19.h, z19.h, z15.h
    fmla z3.h, p3/M, z6.h, z14.h
    fmla z2.h, p3/M, z5.h, z14.h
    fmul z18.h, z18.h, z15.h
    fmul z17.h, z17.h, z15.h
    fmla z1.h, p3/M, z7.h, z14.h
    fmla z0.h, p3/M, z6.h, z14.h
    fmul z16.h, z16.h, z15.h
    fmla z31.h, p3/M, z5.h, z14.h
    fmla z30.h, p3/M, z7.h, z14.h
    cmp x3, XZR
    fmla z29.h, p3/M, z6.h, z14.h
    fmla z28.h, p3/M, z5.h, z14.h
    fmin z4.h, p3/M, z4.h, z13.h
    addvl x5, x5, #24
    fmla z27.h, p3/M, z7.h, z14.h
    fmla z26.h, p3/M, z6.h, z14.h
    fmin z3.h, p3/M, z3.h, z13.h
    fmin z2.h, p3/M, z2.h, z13.h
    fmla z25.h, p3/M, z5.h, z14.h
    fmla z24.h, p3/M, z7.h, z14.h
    fmin z1.h, p3/M, z1.h, z13.h
    fmin z0.h, p3/M, z0.h, z13.h
    fmla z23.h, p3/M, z6.h, z14.h
    fmla z22.h, p3/M, z5.h, z14.h
    fmin z31.h, p3/M, z31.h, z13.h
    fmin z30.h, p3/M, z30.h, z13.h
    fmla z21.h, p3/M, z7.h, z14.h
    fmla z20.h, p3/M, z6.h, z14.h
    fmin z29.h, p3/M, z29.h, z13.h
    fmin z28.h, p3/M, z28.h, z13.h
    fmla z19.h, p3/M, z5.h, z14.h
    fmla z18.h, p3/M, z7.h, z14.h
    fmin z27.h, p3/M, z27.h, z13.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmla z17.h, p3/M, z6.h, z14.h
    fmla z16.h, p3/M, z5.h, z14.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmin z19.h, p3/M, z19.h, z13.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmin z16.h, p3/M, z16.h, z13.h
    fmax z4.h, p3/M, z4.h, z12.h
    fmax z3.h, p3/M, z3.h, z12.h
    fmax z2.h, p3/M, z2.h, z12.h
    fmax z1.h, p3/M, z1.h, z12.h
    fmax z0.h, p3/M, z0.h, z12.h
    fmax z31.h, p3/M, z31.h, z12.h
    st1h { z4.h }, p2, [x14]
    st1h { z3.h }, p1, [x14, #1, MUL VL]
    fmax z30.h, p3/M, z30.h, z12.h
    fmax z29.h, p3/M, z29.h, z12.h
    st1h { z2.h }, p0, [x14, #2, MUL VL]
    fmax z28.h, p3/M, z28.h, z12.h
    fmax z27.h, p3/M, z27.h, z12.h
    st1h { z1.h }, p2, [x13]
    fmax z26.h, p3/M, z26.h, z12.h
    fmax z25.h, p3/M, z25.h, z12.h
    st1h { z0.h }, p1, [x13, #1, MUL VL]
    fmax z24.h, p3/M, z24.h, z12.h
    fmax z23.h, p3/M, z23.h, z12.h
    st1h { z31.h }, p0, [x13, #2, MUL VL]
    fmax z22.h, p3/M, z22.h, z12.h
    fmax z21.h, p3/M, z21.h, z12.h
    st1h { z30.h }, p2, [x12]
    fmax z20.h, p3/M, z20.h, z12.h
    fmax z19.h, p3/M, z19.h, z12.h
    st1h { z29.h }, p1, [x12, #1, MUL VL]
    fmax z18.h, p3/M, z18.h, z12.h
    fmax z17.h, p3/M, z17.h, z12.h
    st1h { z28.h }, p0, [x12, #2, MUL VL]
    fmax z16.h, p3/M, z16.h, z12.h
    incb x14, ALL, MUL #3
    st1h { z27.h }, p2, [x11]
    incb x13, ALL, MUL #3
    incb x12, ALL, MUL #3
    st1h { z26.h }, p1, [x11, #1, MUL VL]
    st1h { z25.h }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    st1h { z24.h }, p2, [x10]
    st1h { z23.h }, p1, [x10, #1, MUL VL]
    st1h { z22.h }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    st1h { z21.h }, p2, [x9]
    st1h { z20.h }, p1, [x9, #1, MUL VL]
    st1h { z19.h }, p0, [x9, #2, MUL VL]
    incb x9, ALL, MUL #3
    st1h { z18.h }, p2, [x8]
    st1h { z17.h }, p1, [x8, #1, MUL VL]
    st1h { z16.h }, p0, [x8, #2, MUL VL]
    incb x8, ALL, MUL #3
    bgt label_27
    b label_52
KAI_ASM_LABEL(label_30)  // Initial: Height 8
    mov x14, x6
    ldr x4, [x0, #0x8]
    ldr x3, [x0, #0x40]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
    add x10, x11, x16
    add x9, x10, x16
    add x8, x9, x16
    add x7, x8, x16
KAI_ASM_LABEL(label_31)  // Initial: Height 8: Block loop
    mov x2, #0
    addvl x1, x5, #16
    whilelt p2.h, x2, x4
    inch x2
    whilelt p1.h, x2, x4
    inch x2
    whilelt p0.h, x2, x4
    cbnz x3, label_32
    mov z10.b, #0
    mov z9.b, #0
    mov z8.b, #0
    b label_33
KAI_ASM_LABEL(label_32)  // Initial: Height 8: Width 3: bias
    ld1h { z10.h }, p2/Z, [x3]
    ld1h { z9.h }, p1/Z, [x3, #1, MUL VL]
    ld1h { z8.h }, p0/Z, [x3, #2, MUL VL]
    incb x3, ALL, MUL #3
KAI_ASM_LABEL(label_33)  // Initial: Height 8: Width 3: init done
    ld1h { z7.h }, p2/Z, [x5]
    ld1h { z6.h }, p1/Z, [x5, #1, MUL VL]
    dech x4, ALL, MUL #3
    ld1h { z5.h }, p0/Z, [x5, #2, MUL VL]
    ld1h { z4.h }, p2/Z, [x5, #3, MUL VL]
    ld1h { z3.h }, p1/Z, [x5, #4, MUL VL]
    ld1h { z2.h }, p0/Z, [x5, #5, MUL VL]
    ld1h { z1.h }, p2/Z, [x5, #6, MUL VL]
    ld1h { z0.h }, p1/Z, [x5, #7, MUL VL]
    fmul z7.h, z7.h, z15.h
    fmul z6.h, z6.h, z15.h
    ld1h { z31.h }, p0/Z, [x1, #-8, MUL VL]
    ld1h { z30.h }, p2/Z, [x1, #-7, MUL VL]
    fmul z5.h, z5.h, z15.h
    fmul z4.h, z4.h, z15.h
    ld1h { z29.h }, p1/Z, [x1, #-6, MUL VL]
    ld1h { z28.h }, p0/Z, [x1, #-5, MUL VL]
    fmul z3.h, z3.h, z15.h
    fmul z2.h, z2.h, z15.h
    ld1h { z27.h }, p2/Z, [x1, #-4, MUL VL]
    ld1h { z26.h }, p1/Z, [x1, #-3, MUL VL]
    fmul z1.h, z1.h, z15.h
    fmul z0.h, z0.h, z15.h
    ld1h { z25.h }, p0/Z, [x1, #-2, MUL VL]
    ld1h { z24.h }, p2/Z, [x1, #-1, MUL VL]
    fmul z31.h, z31.h, z15.h
    fmul z30.h, z30.h, z15.h
    ld1h { z23.h }, p1/Z, [x1]
    ld1h { z22.h }, p0/Z, [x1, #1, MUL VL]
    fmul z29.h, z29.h, z15.h
    fmul z28.h, z28.h, z15.h
    ld1h { z21.h }, p2/Z, [x1, #2, MUL VL]
    ld1h { z20.h }, p1/Z, [x1, #3, MUL VL]
    fmul z27.h, z27.h, z15.h
    fmul z26.h, z26.h, z15.h
    ld1h { z19.h }, p0/Z, [x1, #4, MUL VL]
    ld1h { z18.h }, p2/Z, [x1, #5, MUL VL]
    fmul z25.h, z25.h, z15.h
    fmul z24.h, z24.h, z15.h
    ld1h { z17.h }, p1/Z, [x1, #6, MUL VL]
    ld1h { z16.h }, p0/Z, [x1, #7, MUL VL]
    fmul z23.h, z23.h, z15.h
    fmul z22.h, z22.h, z15.h
    fmul z21.h, z21.h, z15.h
    fmul z20.h, z20.h, z15.h
    fmla z7.h, p3/M, z10.h, z14.h
    fmla z6.h, p3/M, z9.h, z14.h
    fmul z19.h, z19.h, z15.h
    fmul z18.h, z18.h, z15.h
    fmla z5.h, p3/M, z8.h, z14.h
    fmla z4.h, p3/M, z10.h, z14.h
    fmul z17.h, z17.h, z15.h
    fmul z16.h, z16.h, z15.h
    fmla z3.h, p3/M, z9.h, z14.h
    fmla z2.h, p3/M, z8.h, z14.h
    fmla z1.h, p3/M, z10.h, z14.h
    fmla z0.h, p3/M, z9.h, z14.h
    cmp x4, XZR
    addvl x5, x5, #24
    fmla z31.h, p3/M, z8.h, z14.h
    fmla z30.h, p3/M, z10.h, z14.h
    fmin z7.h, p3/M, z7.h, z13.h
    fmin z6.h, p3/M, z6.h, z13.h
    fmla z29.h, p3/M, z9.h, z14.h
    fmla z28.h, p3/M, z8.h, z14.h
    fmin z5.h, p3/M, z5.h, z13.h
    fmin z4.h, p3/M, z4.h, z13.h
    fmla z27.h, p3/M, z10.h, z14.h
    fmla z26.h, p3/M, z9.h, z14.h
    fmin z3.h, p3/M, z3.h, z13.h
    fmin z2.h, p3/M, z2.h, z13.h
    fmla z25.h, p3/M, z8.h, z14.h
    fmla z24.h, p3/M, z10.h, z14.h
    fmin z1.h, p3/M, z1.h, z13.h
    fmin z0.h, p3/M, z0.h, z13.h
    fmla z23.h, p3/M, z9.h, z14.h
    fmla z22.h, p3/M, z8.h, z14.h
    fmin z31.h, p3/M, z31.h, z13.h
    fmin z30.h, p3/M, z30.h, z13.h
    fmla z21.h, p3/M, z10.h, z14.h
    fmla z20.h, p3/M, z9.h, z14.h
    fmin z29.h, p3/M, z29.h, z13.h
    fmin z28.h, p3/M, z28.h, z13.h
    fmla z19.h, p3/M, z8.h, z14.h
    fmla z18.h, p3/M, z10.h, z14.h
    fmin z27.h, p3/M, z27.h, z13.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmla z17.h, p3/M, z9.h, z14.h
    fmla z16.h, p3/M, z8.h, z14.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmin z19.h, p3/M, z19.h, z13.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmin z16.h, p3/M, z16.h, z13.h
    fmax z7.h, p3/M, z7.h, z12.h
    fmax z6.h, p3/M, z6.h, z12.h
    fmax z5.h, p3/M, z5.h, z12.h
    fmax z4.h, p3/M, z4.h, z12.h
    fmax z3.h, p3/M, z3.h, z12.h
    fmax z2.h, p3/M, z2.h, z12.h
    st1h { z7.h }, p2, [x14]
    st1h { z6.h }, p1, [x14, #1, MUL VL]
    fmax z1.h, p3/M, z1.h, z12.h
    fmax z0.h, p3/M, z0.h, z12.h
    st1h { z5.h }, p0, [x14, #2, MUL VL]
    fmax z31.h, p3/M, z31.h, z12.h
    fmax z30.h, p3/M, z30.h, z12.h
    st1h { z4.h }, p2, [x13]
    fmax z29.h, p3/M, z29.h, z12.h
    fmax z28.h, p3/M, z28.h, z12.h
    st1h { z3.h }, p1, [x13, #1, MUL VL]
    fmax z27.h, p3/M, z27.h, z12.h
    fmax z26.h, p3/M, z26.h, z12.h
    st1h { z2.h }, p0, [x13, #2, MUL VL]
    fmax z25.h, p3/M, z25.h, z12.h
    fmax z24.h, p3/M, z24.h, z12.h
    st1h { z1.h }, p2, [x12]
    fmax z23.h, p3/M, z23.h, z12.h
    fmax z22.h, p3/M, z22.h, z12.h
    st1h { z0.h }, p1, [x12, #1, MUL VL]
    fmax z21.h, p3/M, z21.h, z12.h
    fmax z20.h, p3/M, z20.h, z12.h
    st1h { z31.h }, p0, [x12, #2, MUL VL]
    fmax z19.h, p3/M, z19.h, z12.h
    fmax z18.h, p3/M, z18.h, z12.h
    st1h { z30.h }, p2, [x11]
    fmax z17.h, p3/M, z17.h, z12.h
    fmax z16.h, p3/M, z16.h, z12.h
    st1h { z29.h }, p1, [x11, #1, MUL VL]
    incb x14, ALL, MUL #3
    incb x13, ALL, MUL #3
    st1h { z28.h }, p0, [x11, #2, MUL VL]
    incb x12, ALL, MUL #3
    incb x11, ALL, MUL #3
    st1h { z27.h }, p2, [x10]
    st1h { z26.h }, p1, [x10, #1, MUL VL]
    st1h { z25.h }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    st1h { z24.h }, p2, [x9]
    st1h { z23.h }, p1, [x9, #1, MUL VL]
    st1h { z22.h }, p0, [x9, #2, MUL VL]
    incb x9, ALL, MUL #3
    st1h { z21.h }, p2, [x8]
    st1h { z20.h }, p1, [x8, #1, MUL VL]
    st1h { z19.h }, p0, [x8, #2, MUL VL]
    incb x8, ALL, MUL #3
    st1h { z18.h }, p2, [x7]
    st1h { z17.h }, p1, [x7, #1, MUL VL]
    st1h { z16.h }, p0, [x7, #2, MUL VL]
    incb x7, ALL, MUL #3
    bgt label_31
    subs x15, x15, #0x8
    add x6, x6, x17
    bgt label_1
    b label_52
KAI_ASM_LABEL(label_34)  // Accumulate
    ldr x6, [x0, #0]
    ldr x5, [x0, #0x50]
    ldr x4, [x0, #0x20]
KAI_ASM_LABEL(label_35)  // Accumulate: Row loop
    cmp x6, #0x7
    bgt label_50
    beq label_48
    cmp x6, #0x5
    bgt label_46
    beq label_44
    cmp x6, #0x3
    bgt label_42
    beq label_40
    cmp x6, #0x1
    bgt label_38
    ldr x1, [x0, #0x8]
    mov x14, x5
KAI_ASM_LABEL(label_37)  // Accumulate: Height 1: Block loop
    mov x0, #0
    whilelt p2.h, x0, x1
    ld1h { z19.h }, p2/Z, [x4]
    ld1h { z16.h }, p2/Z, [x14]
    fmul z19.h, z19.h, z15.h
    inch x0
    fmla z19.h, p3/M, z16.h, z14.h
    whilelt p1.h, x0, x1
    inch x0
    fmin z19.h, p3/M, z19.h, z13.h
    ld1h { z18.h }, p1/Z, [x4, #1, MUL VL]
    whilelt p0.h, x0, x1
    dech x1, ALL, MUL #3
    fmax z19.h, p3/M, z19.h, z12.h
    fmul z18.h, z18.h, z15.h
    ld1h { z17.h }, p0/Z, [x4, #2, MUL VL]
    addvl x4, x4, #24
    st1h { z19.h }, p2, [x14]
    cmp x1, XZR
    ld1h { z16.h }, p1/Z, [x14, #1, MUL VL]
    fmul z17.h, z17.h, z15.h
    fmla z18.h, p3/M, z16.h, z14.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmax z18.h, p3/M, z18.h, z12.h
    st1h { z18.h }, p1, [x14, #1, MUL VL]
    ld1h { z16.h }, p0/Z, [x14, #2, MUL VL]
    fmla z17.h, p3/M, z16.h, z14.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmax z17.h, p3/M, z17.h, z12.h
    st1h { z17.h }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    bgt label_37
    b label_52
KAI_ASM_LABEL(label_38)  // Accumulate: Height 2
    mov x14, x5
    ldr x1, [x0, #0x8]
    add x13, x14, x16
KAI_ASM_LABEL(label_39)  // Accumulate: Height 2: Block loop
    mov x0, #0
    whilelt p2.h, x0, x1
    ld1h { z18.h }, p2/Z, [x4]
    ld1h { z21.h }, p2/Z, [x4, #3, MUL VL]
    ld1h { z17.h }, p2/Z, [x14]
    fmul z18.h, z18.h, z15.h
    ld1h { z16.h }, p2/Z, [x13]
    fmul z21.h, z21.h, z15.h
    inch x0
    fmla z18.h, p3/M, z17.h, z14.h
    fmla z21.h, p3/M, z16.h, z14.h
    whilelt p1.h, x0, x1
    ld1h { z17.h }, p1/Z, [x4, #1, MUL VL]
    ld1h { z20.h }, p1/Z, [x4, #4, MUL VL]
    inch x0
    fmin z18.h, p3/M, z18.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmax z18.h, p3/M, z18.h, z12.h
    fmul z17.h, z17.h, z15.h
    fmul z20.h, z20.h, z15.h
    whilelt p0.h, x0, x1
    dech x1, ALL, MUL #3
    st1h { z18.h }, p2, [x14]
    fmax z21.h, p3/M, z21.h, z12.h
    ld1h { z16.h }, p1/Z, [x14, #1, MUL VL]
    ld1h { z19.h }, p0/Z, [x4, #2, MUL VL]
    ld1h { z18.h }, p0/Z, [x4, #5, MUL VL]
    addvl x4, x4, #24
    cmp x1, XZR
    st1h { z21.h }, p2, [x13]
    fmla z17.h, p3/M, z16.h, z14.h
    fmul z19.h, z19.h, z15.h
    ld1h { z16.h }, p1/Z, [x13, #1, MUL VL]
    fmul z18.h, z18.h, z15.h
    fmla z20.h, p3/M, z16.h, z14.h
    fmin z17.h, p3/M, z17.h, z13.h
    fmax z17.h, p3/M, z17.h, z12.h
    st1h { z17.h }, p1, [x14, #1, MUL VL]
    ld1h { z17.h }, p0/Z, [x14, #2, MUL VL]
    fmin z20.h, p3/M, z20.h, z13.h
    fmax z20.h, p3/M, z20.h, z12.h
    st1h { z20.h }, p1, [x13, #1, MUL VL]
    ld1h { z16.h }, p0/Z, [x13, #2, MUL VL]
    fmla z19.h, p3/M, z17.h, z14.h
    fmla z18.h, p3/M, z16.h, z14.h
    fmin z19.h, p3/M, z19.h, z13.h
    fmax z19.h, p3/M, z19.h, z12.h
    fmin z18.h, p3/M, z18.h, z13.h
    st1h { z19.h }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    fmax z18.h, p3/M, z18.h, z12.h
    st1h { z18.h }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    bgt label_39
    b label_52
KAI_ASM_LABEL(label_40)  // Accumulate: Height 3
    mov x14, x5
    ldr x2, [x0, #0x8]
    add x13, x14, x16
    add x12, x13, x16
KAI_ASM_LABEL(label_41)  // Accumulate: Height 3: Block loop
    mov x1, #0
    addvl x0, x4, #16
    whilelt p2.h, x1, x2
    inch x1
    ld1h { z26.h }, p2/Z, [x4]
    ld1h { z25.h }, p2/Z, [x4, #3, MUL VL]
    ld1h { z24.h }, p2/Z, [x4, #6, MUL VL]
    ld1h { z18.h }, p2/Z, [x14]
    fmul z26.h, z26.h, z15.h
    ld1h { z17.h }, p2/Z, [x13]
    fmul z25.h, z25.h, z15.h
    ld1h { z16.h }, p2/Z, [x12]
    whilelt p1.h, x1, x2
    inch x1
    fmul z24.h, z24.h, z15.h
    fmla z26.h, p3/M, z18.h, z14.h
    fmla z25.h, p3/M, z17.h, z14.h
    ld1h { z23.h }, p1/Z, [x4, #1, MUL VL]
    ld1h { z22.h }, p1/Z, [x4, #4, MUL VL]
    ld1h { z21.h }, p1/Z, [x4, #7, MUL VL]
    fmla z24.h, p3/M, z16.h, z14.h
    whilelt p0.h, x1, x2
    dech x2, ALL, MUL #3
    fmin z26.h, p3/M, z26.h, z13.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmul z23.h, z23.h, z15.h
    fmul z22.h, z22.h, z15.h
    fmul z21.h, z21.h, z15.h
    ld1h { z20.h }, p0/Z, [x4, #2, MUL VL]
    ld1h { z19.h }, p0/Z, [x4, #5, MUL VL]
    cmp x2, XZR
    fmin z24.h, p3/M, z24.h, z13.h
    fmax z26.h, p3/M, z26.h, z12.h
    ld1h { z18.h }, p0/Z, [x0, #-8, MUL VL]
    fmax z25.h, p3/M, z25.h, z12.h
    addvl x4, x4, #24
    fmul z20.h, z20.h, z15.h
    fmul z19.h, z19.h, z15.h
    st1h { z26.h }, p2, [x14]
    fmax z24.h, p3/M, z24.h, z12.h
    fmul z18.h, z18.h, z15.h
    st1h { z25.h }, p2, [x13]
    ld1h { z16.h }, p1/Z, [x14, #1, MUL VL]
    st1h { z24.h }, p2, [x12]
    ld1h { z17.h }, p1/Z, [x13, #1, MUL VL]
    fmla z23.h, p3/M, z16.h, z14.h
    ld1h { z16.h }, p1/Z, [x12, #1, MUL VL]
    fmla z22.h, p3/M, z17.h, z14.h
    fmla z21.h, p3/M, z16.h, z14.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmax z23.h, p3/M, z23.h, z12.h
    st1h { z23.h }, p1, [x14, #1, MUL VL]
    fmin z22.h, p3/M, z22.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmax z22.h, p3/M, z22.h, z12.h
    fmax z21.h, p3/M, z21.h, z12.h
    ld1h { z16.h }, p0/Z, [x14, #2, MUL VL]
    st1h { z22.h }, p1, [x13, #1, MUL VL]
    st1h { z21.h }, p1, [x12, #1, MUL VL]
    ld1h { z17.h }, p0/Z, [x13, #2, MUL VL]
    fmla z20.h, p3/M, z16.h, z14.h
    ld1h { z16.h }, p0/Z, [x12, #2, MUL VL]
    fmla z19.h, p3/M, z17.h, z14.h
    fmla z18.h, p3/M, z16.h, z14.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmax z20.h, p3/M, z20.h, z12.h
    st1h { z20.h }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    fmin z19.h, p3/M, z19.h, z13.h
    fmin z18.h, p3/M, z18.h, z13.h
    fmax z19.h, p3/M, z19.h, z12.h
    st1h { z19.h }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    fmax z18.h, p3/M, z18.h, z12.h
    st1h { z18.h }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    bgt label_41
    b label_52
KAI_ASM_LABEL(label_42)  // Accumulate: Height 4
    mov x14, x5
    ldr x2, [x0, #0x8]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
KAI_ASM_LABEL(label_43)  // Accumulate: Height 4: Block loop
    mov x1, #0
    addvl x0, x4, #16
    whilelt p2.h, x1, x2
    inch x1
    ld1h { z29.h }, p2/Z, [x4]
    ld1h { z28.h }, p2/Z, [x4, #3, MUL VL]
    ld1h { z27.h }, p2/Z, [x4, #6, MUL VL]
    ld1h { z26.h }, p2/Z, [x0, #-7, MUL VL]
    ld1h { z19.h }, p2/Z, [x14]
    fmul z29.h, z29.h, z15.h
    ld1h { z18.h }, p2/Z, [x13]
    fmul z28.h, z28.h, z15.h
    ld1h { z17.h }, p2/Z, [x12]
    ld1h { z16.h }, p2/Z, [x11]
    whilelt p1.h, x1, x2
    inch x1
    fmul z27.h, z27.h, z15.h
    fmul z26.h, z26.h, z15.h
    fmla z29.h, p3/M, z19.h, z14.h
    fmla z28.h, p3/M, z18.h, z14.h
    ld1h { z25.h }, p1/Z, [x4, #1, MUL VL]
    ld1h { z24.h }, p1/Z, [x4, #4, MUL VL]
    ld1h { z23.h }, p1/Z, [x4, #7, MUL VL]
    ld1h { z18.h }, p1/Z, [x0, #-6, MUL VL]
    whilelt p0.h, x1, x2
    dech x2, ALL, MUL #3
    fmla z27.h, p3/M, z17.h, z14.h
    fmla z26.h, p3/M, z16.h, z14.h
    fmin z29.h, p3/M, z29.h, z13.h
    fmin z28.h, p3/M, z28.h, z13.h
    fmul z25.h, z25.h, z15.h
    fmul z24.h, z24.h, z15.h
    fmul z23.h, z23.h, z15.h
    fmul z18.h, z18.h, z15.h
    ld1h { z22.h }, p0/Z, [x4, #2, MUL VL]
    ld1h { z21.h }, p0/Z, [x4, #5, MUL VL]
    fmax z29.h, p3/M, z29.h, z12.h
    fmax z28.h, p3/M, z28.h, z12.h
    ld1h { z20.h }, p0/Z, [x0, #-8, MUL VL]
    ld1h { z19.h }, p0/Z, [x0, #-5, MUL VL]
    fmin z27.h, p3/M, z27.h, z13.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmul z22.h, z22.h, z15.h
    fmul z21.h, z21.h, z15.h
    st1h { z29.h }, p2, [x14]
    st1h { z28.h }, p2, [x13]
    fmul z20.h, z20.h, z15.h
    fmul z19.h, z19.h, z15.h
    fmax z27.h, p3/M, z27.h, z12.h
    fmax z26.h, p3/M, z26.h, z12.h
    ld1h { z17.h }, p1/Z, [x14, #1, MUL VL]
    cmp x2, XZR
    addvl x4, x4, #24
    ld1h { z16.h }, p1/Z, [x13, #1, MUL VL]
    st1h { z27.h }, p2, [x12]
    st1h { z26.h }, p2, [x11]
    fmla z25.h, p3/M, z17.h, z14.h
    ld1h { z17.h }, p1/Z, [x12, #1, MUL VL]
    fmla z24.h, p3/M, z16.h, z14.h
    ld1h { z16.h }, p1/Z, [x11, #1, MUL VL]
    fmla z23.h, p3/M, z17.h, z14.h
    fmla z18.h, p3/M, z16.h, z14.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmax z25.h, p3/M, z25.h, z12.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z18.h, p3/M, z18.h, z13.h
    st1h { z25.h }, p1, [x14, #1, MUL VL]
    fmax z24.h, p3/M, z24.h, z12.h
    fmax z23.h, p3/M, z23.h, z12.h
    fmax z18.h, p3/M, z18.h, z12.h
    ld1h { z16.h }, p0/Z, [x14, #2, MUL VL]
    st1h { z24.h }, p1, [x13, #1, MUL VL]
    st1h { z23.h }, p1, [x12, #1, MUL VL]
    st1h { z18.h }, p1, [x11, #1, MUL VL]
    ld1h { z18.h }, p0/Z, [x13, #2, MUL VL]
    fmla z22.h, p3/M, z16.h, z14.h
    ld1h { z17.h }, p0/Z, [x12, #2, MUL VL]
    ld1h { z16.h }, p0/Z, [x11, #2, MUL VL]
    fmla z21.h, p3/M, z18.h, z14.h
    fmla z20.h, p3/M, z17.h, z14.h
    fmla z19.h, p3/M, z16.h, z14.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmax z22.h, p3/M, z22.h, z12.h
    fmax z21.h, p3/M, z21.h, z12.h
    fmin z19.h, p3/M, z19.h, z13.h
    st1h { z22.h }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    fmax z20.h, p3/M, z20.h, z12.h
    st1h { z21.h }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    fmax z19.h, p3/M, z19.h, z12.h
    st1h { z20.h }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1h { z19.h }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    bgt label_43
    b label_52
KAI_ASM_LABEL(label_44)  // Accumulate: Height 5
    mov x14, x5
    ldr x2, [x0, #0x8]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
    add x10, x11, x16
KAI_ASM_LABEL(label_45)  // Accumulate: Height 5: Block loop
    mov x1, #0
    addvl x0, x4, #16
    whilelt p2.h, x1, x2
    inch x1
    ld1h { z2.h }, p2/Z, [x4]
    ld1h { z1.h }, p2/Z, [x4, #3, MUL VL]
    ld1h { z0.h }, p2/Z, [x4, #6, MUL VL]
    ld1h { z31.h }, p2/Z, [x0, #-7, MUL VL]
    ld1h { z30.h }, p2/Z, [x0, #-4, MUL VL]
    ld1h { z20.h }, p2/Z, [x14]
    fmul z2.h, z2.h, z15.h
    ld1h { z19.h }, p2/Z, [x13]
    fmul z1.h, z1.h, z15.h
    ld1h { z18.h }, p2/Z, [x12]
    whilelt p1.h, x1, x2
    fmul z0.h, z0.h, z15.h
    ld1h { z17.h }, p2/Z, [x11]
    fmul z31.h, z31.h, z15.h
    ld1h { z16.h }, p2/Z, [x10]
    fmul z30.h, z30.h, z15.h
    fmla z2.h, p3/M, z20.h, z14.h
    inch x1
    fmla z1.h, p3/M, z19.h, z14.h
    ld1h { z29.h }, p1/Z, [x4, #1, MUL VL]
    ld1h { z28.h }, p1/Z, [x4, #4, MUL VL]
    fmla z0.h, p3/M, z18.h, z14.h
    fmla z31.h, p3/M, z17.h, z14.h
    ld1h { z27.h }, p1/Z, [x4, #7, MUL VL]
    ld1h { z26.h }, p1/Z, [x0, #-6, MUL VL]
    fmla z30.h, p3/M, z16.h, z14.h
    ld1h { z25.h }, p1/Z, [x0, #-3, MUL VL]
    whilelt p0.h, x1, x2
    dech x2, ALL, MUL #3
    fmin z2.h, p3/M, z2.h, z13.h
    fmin z1.h, p3/M, z1.h, z13.h
    fmin z0.h, p3/M, z0.h, z13.h
    fmin z31.h, p3/M, z31.h, z13.h
    fmin z30.h, p3/M, z30.h, z13.h
    fmul z29.h, z29.h, z15.h
    ld1h { z24.h }, p0/Z, [x4, #2, MUL VL]
    ld1h { z23.h }, p0/Z, [x4, #5, MUL VL]
    fmax z2.h, p3/M, z2.h, z12.h
    fmax z1.h, p3/M, z1.h, z12.h
    ld1h { z22.h }, p0/Z, [x0, #-8, MUL VL]
    ld1h { z21.h }, p0/Z, [x0, #-5, MUL VL]
    fmax z0.h, p3/M, z0.h, z12.h
    fmax z31.h, p3/M, z31.h, z12.h
    ld1h { z20.h }, p0/Z, [x0, #-2, MUL VL]
    fmax z30.h, p3/M, z30.h, z12.h
    fmul z28.h, z28.h, z15.h
    st1h { z2.h }, p2, [x14]
    st1h { z1.h }, p2, [x13]
    fmul z27.h, z27.h, z15.h
    fmul z26.h, z26.h, z15.h
    st1h { z0.h }, p2, [x12]
    fmul z25.h, z25.h, z15.h
    fmul z24.h, z24.h, z15.h
    st1h { z31.h }, p2, [x11]
    ld1h { z16.h }, p1/Z, [x14, #1, MUL VL]
    fmul z23.h, z23.h, z15.h
    fmul z22.h, z22.h, z15.h
    st1h { z30.h }, p2, [x10]
    ld1h { z19.h }, p1/Z, [x13, #1, MUL VL]
    fmul z21.h, z21.h, z15.h
    fmul z20.h, z20.h, z15.h
    ld1h { z18.h }, p1/Z, [x12, #1, MUL VL]
    cmp x2, XZR
    addvl x4, x4, #24
    ld1h { z17.h }, p1/Z, [x11, #1, MUL VL]
    fmla z29.h, p3/M, z16.h, z14.h
    ld1h { z16.h }, p1/Z, [x10, #1, MUL VL]
    fmla z28.h, p3/M, z19.h, z14.h
    fmla z27.h, p3/M, z18.h, z14.h
    fmla z26.h, p3/M, z17.h, z14.h
    fmla z25.h, p3/M, z16.h, z14.h
    fmin z29.h, p3/M, z29.h, z13.h
    fmin z28.h, p3/M, z28.h, z13.h
    fmin z27.h, p3/M, z27.h, z13.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmax z29.h, p3/M, z29.h, z12.h
    fmax z28.h, p3/M, z28.h, z12.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmax z27.h, p3/M, z27.h, z12.h
    fmax z26.h, p3/M, z26.h, z12.h
    st1h { z29.h }, p1, [x14, #1, MUL VL]
    st1h { z28.h }, p1, [x13, #1, MUL VL]
    st1h { z27.h }, p1, [x12, #1, MUL VL]
    fmax z25.h, p3/M, z25.h, z12.h
    st1h { z26.h }, p1, [x11, #1, MUL VL]
    ld1h { z19.h }, p0/Z, [x14, #2, MUL VL]
    ld1h { z16.h }, p0/Z, [x13, #2, MUL VL]
    st1h { z25.h }, p1, [x10, #1, MUL VL]
    ld1h { z18.h }, p0/Z, [x12, #2, MUL VL]
    ld1h { z17.h }, p0/Z, [x11, #2, MUL VL]
    fmla z24.h, p3/M, z19.h, z14.h
    fmla z23.h, p3/M, z16.h, z14.h
    ld1h { z16.h }, p0/Z, [x10, #2, MUL VL]
    fmla z22.h, p3/M, z18.h, z14.h
    fmla z21.h, p3/M, z17.h, z14.h
    fmla z20.h, p3/M, z16.h, z14.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmax z24.h, p3/M, z24.h, z12.h
    fmax z23.h, p3/M, z23.h, z12.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    st1h { z24.h }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    fmax z22.h, p3/M, z22.h, z12.h
    st1h { z23.h }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    fmax z21.h, p3/M, z21.h, z12.h
    fmax z20.h, p3/M, z20.h, z12.h
    st1h { z22.h }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1h { z21.h }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    st1h { z20.h }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    bgt label_45
    b label_52
KAI_ASM_LABEL(label_46)  // Accumulate: Height 6
    mov x14, x5
    ldr x2, [x0, #0x8]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
    add x10, x11, x16
    add x9, x10, x16
KAI_ASM_LABEL(label_47)  // Accumulate: Height 6: Block loop
    mov x1, #0
    addvl x0, x4, #16
    whilelt p2.h, x1, x2
    inch x1
    ld1h { z5.h }, p2/Z, [x4]
    ld1h { z4.h }, p2/Z, [x4, #3, MUL VL]
    ld1h { z3.h }, p2/Z, [x4, #6, MUL VL]
    ld1h { z2.h }, p2/Z, [x0, #-7, MUL VL]
    ld1h { z1.h }, p2/Z, [x0, #-4, MUL VL]
    ld1h { z0.h }, p2/Z, [x0, #-1, MUL VL]
    ld1h { z21.h }, p2/Z, [x14]
    fmul z5.h, z5.h, z15.h
    ld1h { z20.h }, p2/Z, [x13]
    fmul z4.h, z4.h, z15.h
    ld1h { z19.h }, p2/Z, [x12]
    fmul z3.h, z3.h, z15.h
    ld1h { z18.h }, p2/Z, [x11]
    fmul z2.h, z2.h, z15.h
    ld1h { z17.h }, p2/Z, [x10]
    fmul z1.h, z1.h, z15.h
    ld1h { z16.h }, p2/Z, [x9]
    fmul z0.h, z0.h, z15.h
    fmla z5.h, p3/M, z21.h, z14.h
    fmla z4.h, p3/M, z20.h, z14.h
    whilelt p1.h, x1, x2
    inch x1
    fmla z3.h, p3/M, z19.h, z14.h
    fmla z2.h, p3/M, z18.h, z14.h
    fmla z1.h, p3/M, z17.h, z14.h
    fmla z0.h, p3/M, z16.h, z14.h
    ld1h { z31.h }, p1/Z, [x4, #1, MUL VL]
    ld1h { z30.h }, p1/Z, [x4, #4, MUL VL]
    ld1h { z29.h }, p1/Z, [x4, #7, MUL VL]
    ld1h { z28.h }, p1/Z, [x0, #-6, MUL VL]
    whilelt p0.h, x1, x2
    dech x2, ALL, MUL #3
    fmin z5.h, p3/M, z5.h, z13.h
    fmin z4.h, p3/M, z4.h, z13.h
    ld1h { z27.h }, p1/Z, [x0, #-3, MUL VL]
    ld1h { z26.h }, p1/Z, [x0]
    fmin z3.h, p3/M, z3.h, z13.h
    fmin z2.h, p3/M, z2.h, z13.h
    fmin z1.h, p3/M, z1.h, z13.h
    fmin z0.h, p3/M, z0.h, z13.h
    ld1h { z25.h }, p0/Z, [x4, #2, MUL VL]
    ld1h { z24.h }, p0/Z, [x4, #5, MUL VL]
    fmax z5.h, p3/M, z5.h, z12.h
    fmax z4.h, p3/M, z4.h, z12.h
    ld1h { z23.h }, p0/Z, [x0, #-8, MUL VL]
    ld1h { z22.h }, p0/Z, [x0, #-5, MUL VL]
    fmax z3.h, p3/M, z3.h, z12.h
    fmax z2.h, p3/M, z2.h, z12.h
    ld1h { z21.h }, p0/Z, [x0, #-2, MUL VL]
    ld1h { z20.h }, p0/Z, [x0, #1, MUL VL]
    fmax z1.h, p3/M, z1.h, z12.h
    fmax z0.h, p3/M, z0.h, z12.h
    st1h { z5.h }, p2, [x14]
    st1h { z4.h }, p2, [x13]
    fmul z31.h, z31.h, z15.h
    fmul z30.h, z30.h, z15.h
    st1h { z3.h }, p2, [x12]
    fmul z29.h, z29.h, z15.h
    fmul z28.h, z28.h, z15.h
    st1h { z2.h }, p2, [x11]
    ld1h { z17.h }, p1/Z, [x14, #1, MUL VL]
    fmul z27.h, z27.h, z15.h
    fmul z26.h, z26.h, z15.h
    st1h { z1.h }, p2, [x10]
    ld1h { z16.h }, p1/Z, [x13, #1, MUL VL]
    fmul z25.h, z25.h, z15.h
    fmul z24.h, z24.h, z15.h
    st1h { z0.h }, p2, [x9]
    ld1h { z19.h }, p1/Z, [x12, #1, MUL VL]
    fmul z23.h, z23.h, z15.h
    fmul z22.h, z22.h, z15.h
    ld1h { z18.h }, p1/Z, [x11, #1, MUL VL]
    fmla z31.h, p3/M, z17.h, z14.h
    fmul z21.h, z21.h, z15.h
    fmul z20.h, z20.h, z15.h
    ld1h { z17.h }, p1/Z, [x10, #1, MUL VL]
    fmla z30.h, p3/M, z16.h, z14.h
    cmp x2, XZR
    addvl x4, x4, #24
    ld1h { z16.h }, p1/Z, [x9, #1, MUL VL]
    fmla z29.h, p3/M, z19.h, z14.h
    fmla z28.h, p3/M, z18.h, z14.h
    fmla z27.h, p3/M, z17.h, z14.h
    fmin z31.h, p3/M, z31.h, z13.h
    fmla z26.h, p3/M, z16.h, z14.h
    fmin z30.h, p3/M, z30.h, z13.h
    fmin z29.h, p3/M, z29.h, z13.h
    fmin z28.h, p3/M, z28.h, z13.h
    fmax z31.h, p3/M, z31.h, z12.h
    fmax z30.h, p3/M, z30.h, z12.h
    fmin z27.h, p3/M, z27.h, z13.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmax z29.h, p3/M, z29.h, z12.h
    fmax z28.h, p3/M, z28.h, z12.h
    st1h { z31.h }, p1, [x14, #1, MUL VL]
    st1h { z30.h }, p1, [x13, #1, MUL VL]
    fmax z27.h, p3/M, z27.h, z12.h
    fmax z26.h, p3/M, z26.h, z12.h
    st1h { z29.h }, p1, [x12, #1, MUL VL]
    st1h { z28.h }, p1, [x11, #1, MUL VL]
    ld1h { z17.h }, p0/Z, [x14, #2, MUL VL]
    st1h { z27.h }, p1, [x10, #1, MUL VL]
    ld1h { z16.h }, p0/Z, [x13, #2, MUL VL]
    st1h { z26.h }, p1, [x9, #1, MUL VL]
    ld1h { z19.h }, p0/Z, [x12, #2, MUL VL]
    ld1h { z18.h }, p0/Z, [x11, #2, MUL VL]
    fmla z25.h, p3/M, z17.h, z14.h
    ld1h { z17.h }, p0/Z, [x10, #2, MUL VL]
    fmla z24.h, p3/M, z16.h, z14.h
    ld1h { z16.h }, p0/Z, [x9, #2, MUL VL]
    fmla z23.h, p3/M, z19.h, z14.h
    fmla z22.h, p3/M, z18.h, z14.h
    fmla z21.h, p3/M, z17.h, z14.h
    fmla z20.h, p3/M, z16.h, z14.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmax z25.h, p3/M, z25.h, z12.h
    fmax z24.h, p3/M, z24.h, z12.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmax z23.h, p3/M, z23.h, z12.h
    fmax z22.h, p3/M, z22.h, z12.h
    st1h { z25.h }, p0, [x14, #2, MUL VL]
    fmax z21.h, p3/M, z21.h, z12.h
    incb x14, ALL, MUL #3
    st1h { z24.h }, p0, [x13, #2, MUL VL]
    fmax z20.h, p3/M, z20.h, z12.h
    incb x13, ALL, MUL #3
    st1h { z23.h }, p0, [x12, #2, MUL VL]
    st1h { z22.h }, p0, [x11, #2, MUL VL]
    incb x12, ALL, MUL #3
    incb x11, ALL, MUL #3
    st1h { z21.h }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    st1h { z20.h }, p0, [x9, #2, MUL VL]
    incb x9, ALL, MUL #3
    bgt label_47
    b label_52
KAI_ASM_LABEL(label_48)  // Accumulate: Height 7
    mov x14, x5
    ldr x2, [x0, #0x8]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
    add x10, x11, x16
    add x9, x10, x16
    add x8, x9, x16
KAI_ASM_LABEL(label_49)  // Accumulate: Height 7: Block loop
    mov x1, #0
    addvl x0, x4, #16
    whilelt p2.h, x1, x2
    inch x1
    ld1h { z8.h }, p2/Z, [x4]
    ld1h { z7.h }, p2/Z, [x4, #3, MUL VL]
    ld1h { z6.h }, p2/Z, [x4, #6, MUL VL]
    ld1h { z5.h }, p2/Z, [x0, #-7, MUL VL]
    ld1h { z4.h }, p2/Z, [x0, #-4, MUL VL]
    ld1h { z3.h }, p2/Z, [x0, #-1, MUL VL]
    ld1h { z2.h }, p2/Z, [x0, #2, MUL VL]
    ld1h { z22.h }, p2/Z, [x14]
    fmul z8.h, z8.h, z15.h
    fmul z7.h, z7.h, z15.h
    ld1h { z21.h }, p2/Z, [x13]
    ld1h { z20.h }, p2/Z, [x12]
    fmul z6.h, z6.h, z15.h
    fmul z5.h, z5.h, z15.h
    ld1h { z19.h }, p2/Z, [x11]
    ld1h { z18.h }, p2/Z, [x10]
    fmul z4.h, z4.h, z15.h
    fmul z3.h, z3.h, z15.h
    ld1h { z17.h }, p2/Z, [x9]
    ld1h { z16.h }, p2/Z, [x8]
    fmul z2.h, z2.h, z15.h
    fmla z8.h, p3/M, z22.h, z14.h
    fmla z7.h, p3/M, z21.h, z14.h
    fmla z6.h, p3/M, z20.h, z14.h
    whilelt p1.h, x1, x2
    inch x1
    fmla z5.h, p3/M, z19.h, z14.h
    fmla z4.h, p3/M, z18.h, z14.h
    fmla z3.h, p3/M, z17.h, z14.h
    fmla z2.h, p3/M, z16.h, z14.h
    fmin z8.h, p3/M, z8.h, z13.h
    ld1h { z1.h }, p1/Z, [x4, #1, MUL VL]
    ld1h { z0.h }, p1/Z, [x4, #4, MUL VL]
    ld1h { z31.h }, p1/Z, [x4, #7, MUL VL]
    whilelt p0.h, x1, x2
    dech x2, ALL, MUL #3
    fmin z7.h, p3/M, z7.h, z13.h
    fmin z6.h, p3/M, z6.h, z13.h
    ld1h { z30.h }, p1/Z, [x0, #-6, MUL VL]
    ld1h { z29.h }, p1/Z, [x0, #-3, MUL VL]
    fmin z5.h, p3/M, z5.h, z13.h
    fmin z4.h, p3/M, z4.h, z13.h
    ld1h { z28.h }, p1/Z, [x0]
    ld1h { z27.h }, p1/Z, [x0, #3, MUL VL]
    fmin z3.h, p3/M, z3.h, z13.h
    fmin z2.h, p3/M, z2.h, z13.h
    ld1h { z26.h }, p0/Z, [x4, #2, MUL VL]
    ld1h { z25.h }, p0/Z, [x4, #5, MUL VL]
    fmax z8.h, p3/M, z8.h, z12.h
    fmax z7.h, p3/M, z7.h, z12.h
    ld1h { z24.h }, p0/Z, [x0, #-8, MUL VL]
    ld1h { z23.h }, p0/Z, [x0, #-5, MUL VL]
    fmax z6.h, p3/M, z6.h, z12.h
    fmax z5.h, p3/M, z5.h, z12.h
    ld1h { z22.h }, p0/Z, [x0, #-2, MUL VL]
    ld1h { z21.h }, p0/Z, [x0, #1, MUL VL]
    fmax z4.h, p3/M, z4.h, z12.h
    fmax z3.h, p3/M, z3.h, z12.h
    ld1h { z20.h }, p0/Z, [x0, #4, MUL VL]
    st1h { z8.h }, p2, [x14]
    st1h { z7.h }, p2, [x13]
    fmax z2.h, p3/M, z2.h, z12.h
    fmul z1.h, z1.h, z15.h
    st1h { z6.h }, p2, [x12]
    fmul z0.h, z0.h, z15.h
    fmul z31.h, z31.h, z15.h
    st1h { z5.h }, p2, [x11]
    ld1h { z18.h }, p1/Z, [x14, #1, MUL VL]
    fmul z30.h, z30.h, z15.h
    fmul z29.h, z29.h, z15.h
    st1h { z4.h }, p2, [x10]
    ld1h { z17.h }, p1/Z, [x13, #1, MUL VL]
    fmul z28.h, z28.h, z15.h
    fmul z27.h, z27.h, z15.h
    st1h { z3.h }, p2, [x9]
    ld1h { z16.h }, p1/Z, [x12, #1, MUL VL]
    fmul z26.h, z26.h, z15.h
    fmul z25.h, z25.h, z15.h
    st1h { z2.h }, p2, [x8]
    ld1h { z19.h }, p1/Z, [x11, #1, MUL VL]
    fmla z1.h, p3/M, z18.h, z14.h
    fmul z24.h, z24.h, z15.h
    ld1h { z18.h }, p1/Z, [x10, #1, MUL VL]
    fmla z0.h, p3/M, z17.h, z14.h
    fmul z23.h, z23.h, z15.h
    fmul z22.h, z22.h, z15.h
    ld1h { z17.h }, p1/Z, [x9, #1, MUL VL]
    fmla z31.h, p3/M, z16.h, z14.h
    fmul z21.h, z21.h, z15.h
    fmul z20.h, z20.h, z15.h
    ld1h { z16.h }, p1/Z, [x8, #1, MUL VL]
    fmla z30.h, p3/M, z19.h, z14.h
    cmp x2, XZR
    addvl x4, x4, #24
    fmla z29.h, p3/M, z18.h, z14.h
    fmin z1.h, p3/M, z1.h, z13.h
    fmla z28.h, p3/M, z17.h, z14.h
    fmin z0.h, p3/M, z0.h, z13.h
    fmla z27.h, p3/M, z16.h, z14.h
    fmin z31.h, p3/M, z31.h, z13.h
    fmin z30.h, p3/M, z30.h, z13.h
    fmax z1.h, p3/M, z1.h, z12.h
    fmax z0.h, p3/M, z0.h, z12.h
    fmin z29.h, p3/M, z29.h, z13.h
    fmin z28.h, p3/M, z28.h, z13.h
    fmax z31.h, p3/M, z31.h, z12.h
    fmax z30.h, p3/M, z30.h, z12.h
    fmin z27.h, p3/M, z27.h, z13.h
    st1h { z1.h }, p1, [x14, #1, MUL VL]
    st1h { z0.h }, p1, [x13, #1, MUL VL]
    fmax z29.h, p3/M, z29.h, z12.h
    fmax z28.h, p3/M, z28.h, z12.h
    st1h { z31.h }, p1, [x12, #1, MUL VL]
    st1h { z30.h }, p1, [x11, #1, MUL VL]
    fmax z27.h, p3/M, z27.h, z12.h
    ld1h { z18.h }, p0/Z, [x14, #2, MUL VL]
    st1h { z29.h }, p1, [x10, #1, MUL VL]
    ld1h { z17.h }, p0/Z, [x13, #2, MUL VL]
    st1h { z28.h }, p1, [x9, #1, MUL VL]
    ld1h { z16.h }, p0/Z, [x12, #2, MUL VL]
    st1h { z27.h }, p1, [x8, #1, MUL VL]
    ld1h { z19.h }, p0/Z, [x11, #2, MUL VL]
    fmla z26.h, p3/M, z18.h, z14.h
    ld1h { z18.h }, p0/Z, [x10, #2, MUL VL]
    fmla z25.h, p3/M, z17.h, z14.h
    ld1h { z17.h }, p0/Z, [x9, #2, MUL VL]
    fmla z24.h, p3/M, z16.h, z14.h
    ld1h { z16.h }, p0/Z, [x8, #2, MUL VL]
    fmla z23.h, p3/M, z19.h, z14.h
    fmla z22.h, p3/M, z18.h, z14.h
    fmla z21.h, p3/M, z17.h, z14.h
    fmla z20.h, p3/M, z16.h, z14.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmax z26.h, p3/M, z26.h, z12.h
    fmax z25.h, p3/M, z25.h, z12.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    fmax z24.h, p3/M, z24.h, z12.h
    st1h { z26.h }, p0, [x14, #2, MUL VL]
    fmax z23.h, p3/M, z23.h, z12.h
    fmax z22.h, p3/M, z22.h, z12.h
    st1h { z25.h }, p0, [x13, #2, MUL VL]
    fmax z21.h, p3/M, z21.h, z12.h
    incb x14, ALL, MUL #3
    st1h { z24.h }, p0, [x12, #2, MUL VL]
    fmax z20.h, p3/M, z20.h, z12.h
    incb x13, ALL, MUL #3
    st1h { z23.h }, p0, [x11, #2, MUL VL]
    st1h { z22.h }, p0, [x10, #2, MUL VL]
    incb x12, ALL, MUL #3
    incb x11, ALL, MUL #3
    st1h { z21.h }, p0, [x9, #2, MUL VL]
    incb x10, ALL, MUL #3
    incb x9, ALL, MUL #3
    st1h { z20.h }, p0, [x8, #2, MUL VL]
    incb x8, ALL, MUL #3
    bgt label_49
    b label_52
KAI_ASM_LABEL(label_50)  // Accumulate: Height 8
    mov x14, x5
    ldr x3, [x0, #0x8]
    add x13, x14, x16
    add x12, x13, x16
    add x11, x12, x16
    add x10, x11, x16
    add x9, x10, x16
    add x8, x9, x16
    add x7, x8, x16
KAI_ASM_LABEL(label_51)  // Accumulate: Height 8: Block loop
    mov x2, #0
    addvl x1, x4, #16
    whilelt p2.h, x2, x3
    inch x2
    ld1h { z11.h }, p2/Z, [x4]
    ld1h { z10.h }, p2/Z, [x4, #3, MUL VL]
    ld1h { z9.h }, p2/Z, [x4, #6, MUL VL]
    ld1h { z8.h }, p2/Z, [x1, #-7, MUL VL]
    ld1h { z7.h }, p2/Z, [x1, #-4, MUL VL]
    ld1h { z6.h }, p2/Z, [x1, #-1, MUL VL]
    ld1h { z5.h }, p2/Z, [x1, #2, MUL VL]
    ld1h { z4.h }, p2/Z, [x1, #5, MUL VL]
    fmul z11.h, z11.h, z15.h
    fmul z10.h, z10.h, z15.h
    ld1h { z23.h }, p2/Z, [x14]
    ld1h { z22.h }, p2/Z, [x13]
    fmul z9.h, z9.h, z15.h
    fmul z8.h, z8.h, z15.h
    ld1h { z21.h }, p2/Z, [x12]
    ld1h { z20.h }, p2/Z, [x11]
    fmul z7.h, z7.h, z15.h
    fmul z6.h, z6.h, z15.h
    ld1h { z19.h }, p2/Z, [x10]
    ld1h { z18.h }, p2/Z, [x9]
    fmul z5.h, z5.h, z15.h
    fmul z4.h, z4.h, z15.h
    ld1h { z17.h }, p2/Z, [x8]
    ld1h { z16.h }, p2/Z, [x7]
    fmla z11.h, p3/M, z23.h, z14.h
    fmla z10.h, p3/M, z22.h, z14.h
    fmla z9.h, p3/M, z21.h, z14.h
    fmla z8.h, p3/M, z20.h, z14.h
    whilelt p1.h, x2, x3
    inch x2
    fmla z7.h, p3/M, z19.h, z14.h
    fmla z6.h, p3/M, z18.h, z14.h
    fmla z5.h, p3/M, z17.h, z14.h
    fmla z4.h, p3/M, z16.h, z14.h
    fmin z11.h, p3/M, z11.h, z13.h
    fmin z10.h, p3/M, z10.h, z13.h
    ld1h { z3.h }, p1/Z, [x4, #1, MUL VL]
    ld1h { z2.h }, p1/Z, [x4, #4, MUL VL]
    whilelt p0.h, x2, x3
    dech x3, ALL, MUL #3
    fmin z9.h, p3/M, z9.h, z13.h
    fmin z8.h, p3/M, z8.h, z13.h
    ld1h { z1.h }, p1/Z, [x4, #7, MUL VL]
    ld1h { z0.h }, p1/Z, [x1, #-6, MUL VL]
    fmin z7.h, p3/M, z7.h, z13.h
    fmin z6.h, p3/M, z6.h, z13.h
    ld1h { z31.h }, p1/Z, [x1, #-3, MUL VL]
    ld1h { z30.h }, p1/Z, [x1]
    fmin z5.h, p3/M, z5.h, z13.h
    fmin z4.h, p3/M, z4.h, z13.h
    ld1h { z29.h }, p1/Z, [x1, #3, MUL VL]
    ld1h { z28.h }, p1/Z, [x1, #6, MUL VL]
    fmax z11.h, p3/M, z11.h, z12.h
    fmax z10.h, p3/M, z10.h, z12.h
    ld1h { z27.h }, p0/Z, [x4, #2, MUL VL]
    ld1h { z26.h }, p0/Z, [x4, #5, MUL VL]
    fmax z9.h, p3/M, z9.h, z12.h
    fmax z8.h, p3/M, z8.h, z12.h
    ld1h { z25.h }, p0/Z, [x1, #-8, MUL VL]
    ld1h { z24.h }, p0/Z, [x1, #-5, MUL VL]
    fmax z7.h, p3/M, z7.h, z12.h
    fmax z6.h, p3/M, z6.h, z12.h
    ld1h { z23.h }, p0/Z, [x1, #-2, MUL VL]
    ld1h { z22.h }, p0/Z, [x1, #1, MUL VL]
    st1h { z11.h }, p2, [x14]
    fmax z5.h, p3/M, z5.h, z12.h
    fmax z4.h, p3/M, z4.h, z12.h
    ld1h { z21.h }, p0/Z, [x1, #4, MUL VL]
    st1h { z10.h }, p2, [x13]
    fmul z3.h, z3.h, z15.h
    fmul z2.h, z2.h, z15.h
    ld1h { z20.h }, p0/Z, [x1, #7, MUL VL]
    st1h { z9.h }, p2, [x12]
    fmul z1.h, z1.h, z15.h
    fmul z0.h, z0.h, z15.h
    st1h { z8.h }, p2, [x11]
    ld1h { z19.h }, p1/Z, [x14, #1, MUL VL]
    fmul z31.h, z31.h, z15.h
    fmul z30.h, z30.h, z15.h
    st1h { z7.h }, p2, [x10]
    ld1h { z18.h }, p1/Z, [x13, #1, MUL VL]
    fmul z29.h, z29.h, z15.h
    fmul z28.h, z28.h, z15.h
    st1h { z6.h }, p2, [x9]
    ld1h { z17.h }, p1/Z, [x12, #1, MUL VL]
    fmul z27.h, z27.h, z15.h
    fmul z26.h, z26.h, z15.h
    st1h { z5.h }, p2, [x8]
    ld1h { z16.h }, p1/Z, [x11, #1, MUL VL]
    fmla z3.h, p3/M, z19.h, z14.h
    fmul z25.h, z25.h, z15.h
    st1h { z4.h }, p2, [x7]
    ld1h { z19.h }, p1/Z, [x10, #1, MUL VL]
    fmla z2.h, p3/M, z18.h, z14.h
    fmul z24.h, z24.h, z15.h
    ld1h { z18.h }, p1/Z, [x9, #1, MUL VL]
    fmla z1.h, p3/M, z17.h, z14.h
    fmul z23.h, z23.h, z15.h
    fmul z22.h, z22.h, z15.h
    ld1h { z17.h }, p1/Z, [x8, #1, MUL VL]
    fmla z0.h, p3/M, z16.h, z14.h
    fmul z21.h, z21.h, z15.h
    fmul z20.h, z20.h, z15.h
    ld1h { z16.h }, p1/Z, [x7, #1, MUL VL]
    fmla z31.h, p3/M, z19.h, z14.h
    fmin z3.h, p3/M, z3.h, z13.h
    cmp x3, XZR
    fmla z30.h, p3/M, z18.h, z14.h
    fmin z2.h, p3/M, z2.h, z13.h
    addvl x4, x4, #24
    fmla z29.h, p3/M, z17.h, z14.h
    fmin z1.h, p3/M, z1.h, z13.h
    fmla z28.h, p3/M, z16.h, z14.h
    fmin z0.h, p3/M, z0.h, z13.h
    fmax z3.h, p3/M, z3.h, z12.h
    fmin z31.h, p3/M, z31.h, z13.h
    fmax z2.h, p3/M, z2.h, z12.h
    fmin z30.h, p3/M, z30.h, z13.h
    fmin z29.h, p3/M, z29.h, z13.h
    fmax z1.h, p3/M, z1.h, z12.h
    fmin z28.h, p3/M, z28.h, z13.h
    st1h { z3.h }, p1, [x14, #1, MUL VL]
    fmax z0.h, p3/M, z0.h, z12.h
    st1h { z2.h }, p1, [x13, #1, MUL VL]
    fmax z31.h, p3/M, z31.h, z12.h
    fmax z30.h, p3/M, z30.h, z12.h
    st1h { z1.h }, p1, [x12, #1, MUL VL]
    fmax z29.h, p3/M, z29.h, z12.h
    st1h { z0.h }, p1, [x11, #1, MUL VL]
    fmax z28.h, p3/M, z28.h, z12.h
    ld1h { z19.h }, p0/Z, [x14, #2, MUL VL]
    st1h { z31.h }, p1, [x10, #1, MUL VL]
    ld1h { z18.h }, p0/Z, [x13, #2, MUL VL]
    st1h { z30.h }, p1, [x9, #1, MUL VL]
    ld1h { z17.h }, p0/Z, [x12, #2, MUL VL]
    st1h { z29.h }, p1, [x8, #1, MUL VL]
    ld1h { z16.h }, p0/Z, [x11, #2, MUL VL]
    fmla z27.h, p3/M, z19.h, z14.h
    st1h { z28.h }, p1, [x7, #1, MUL VL]
    ld1h { z19.h }, p0/Z, [x10, #2, MUL VL]
    fmla z26.h, p3/M, z18.h, z14.h
    ld1h { z18.h }, p0/Z, [x9, #2, MUL VL]
    fmla z25.h, p3/M, z17.h, z14.h
    ld1h { z17.h }, p0/Z, [x8, #2, MUL VL]
    fmla z24.h, p3/M, z16.h, z14.h
    ld1h { z16.h }, p0/Z, [x7, #2, MUL VL]
    fmla z23.h, p3/M, z19.h, z14.h
    fmla z22.h, p3/M, z18.h, z14.h
    fmin z27.h, p3/M, z27.h, z13.h
    fmla z21.h, p3/M, z17.h, z14.h
    fmla z20.h, p3/M, z16.h, z14.h
    fmin z26.h, p3/M, z26.h, z13.h
    fmin z25.h, p3/M, z25.h, z13.h
    fmin z24.h, p3/M, z24.h, z13.h
    fmax z27.h, p3/M, z27.h, z12.h
    fmin z23.h, p3/M, z23.h, z13.h
    fmin z22.h, p3/M, z22.h, z13.h
    fmax z26.h, p3/M, z26.h, z12.h
    fmax z25.h, p3/M, z25.h, z12.h
    fmin z21.h, p3/M, z21.h, z13.h
    fmin z20.h, p3/M, z20.h, z13.h
    st1h { z27.h }, p0, [x14, #2, MUL VL]
    fmax z24.h, p3/M, z24.h, z12.h
    fmax z23.h, p3/M, z23.h, z12.h
    st1h { z26.h }, p0, [x13, #2, MUL VL]
    st1h { z25.h }, p0, [x12, #2, MUL VL]
    fmax z22.h, p3/M, z22.h, z12.h
    incb x14, ALL, MUL #3
    fmax z21.h, p3/M, z21.h, z12.h
    fmax z20.h, p3/M, z20.h, z12.h
    st1h { z24.h }, p0, [x11, #2, MUL VL]
    st1h { z23.h }, p0, [x10, #2, MUL VL]
    incb x13, ALL, MUL #3
    incb x12, ALL, MUL #3
    st1h { z22.h }, p0, [x9, #2, MUL VL]
    incb x11, ALL, MUL #3
    incb x10, ALL, MUL #3
    st1h { z21.h }, p0, [x8, #2, MUL VL]
    incb x9, ALL, MUL #3
    incb x8, ALL, MUL #3
    st1h { z20.h }, p0, [x7, #2, MUL VL]
    incb x7, ALL, MUL #3
    bgt label_51
    subs x6, x6, #0x8
    add x5, x5, x17
    bgt label_35
KAI_ASM_LABEL(label_52)  // Exit
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_merge_fp16_fp16_8x3VL)

    KAI_ASM_END
