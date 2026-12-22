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

    KAI_ASM_CODE(sve_merge_fp32_fp32_8x3VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_merge_fp32_fp32_8x3VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_merge_fp32_fp32_8x3VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_merge_fp32_fp32_8x3VL)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    ptrue p3.b
    mov x17, #0x8
    ldr x6, [x0, #0x40]
    ldr w5, [x0, #0x94]
    ldr x16, [x0, #0x58]
    add x4, x0, #0xac
    add x3, x0, #0xa8
    add x2, x0, #0x90
    add x1, x0, #0x94
    KAI_ASM_INST(0x8540cc8f)  // ld1rw { z15.s }, p3/Z, [x4]
    KAI_ASM_INST(0x8540cc6e)  // ld1rw { z14.s }, p3/Z, [x3]
    cmp x6, #0
    KAI_ASM_INST(0x8540cc4d)  // ld1rw { z13.s }, p3/Z, [x2]
    KAI_ASM_INST(0x8540cc2c)  // ld1rw { z12.s }, p3/Z, [x1]
    csel x5, x5, XZR, EQ
    mul x17, x16, x17
    tst w5, #0x7fffffff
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
    whilelt p2.s, x0, x2
    incw x0
    whilelt p1.s, x0, x2
    incw x0
    whilelt p0.s, x0, x2
    cbnz x1, label_4
    mov z21.b, #0
    mov z20.b, #0
    mov z19.b, #0
    b label_5
KAI_ASM_LABEL(label_4)  // Initial: Height 1: Width 3: bias
    ld1w { z21.s }, p2/Z, [x1]
    ld1w { z20.s }, p1/Z, [x1, #1, MUL VL]
    ld1w { z19.s }, p0/Z, [x1, #2, MUL VL]
    incb x1, ALL, MUL #3
KAI_ASM_LABEL(label_5)  // Initial: Height 1: Width 3: init done
    ld1w { z18.s }, p2/Z, [x5]
    ld1w { z17.s }, p1/Z, [x5, #1, MUL VL]
    decw x2, ALL, MUL #3
    ld1w { z16.s }, p0/Z, [x5, #2, MUL VL]
    addvl x5, x5, #24
    fmul z18.s, z18.s, z13.s
    fmul z17.s, z17.s, z13.s
    cmp x2, XZR
    fmul z16.s, z16.s, z13.s
    fmla z18.s, p3/M, z21.s, z12.s
    fmla z17.s, p3/M, z20.s, z12.s
    fmla z16.s, p3/M, z19.s, z12.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmax z18.s, p3/M, z18.s, z14.s
    fmax z17.s, p3/M, z17.s, z14.s
    fmin z16.s, p3/M, z16.s, z15.s
    st1w { z18.s }, p2, [x14]
    st1w { z17.s }, p1, [x14, #1, MUL VL]
    fmax z16.s, p3/M, z16.s, z14.s
    st1w { z16.s }, p0, [x14, #2, MUL VL]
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
    whilelt p2.s, x0, x2
    incw x0
    whilelt p1.s, x0, x2
    incw x0
    whilelt p0.s, x0, x2
    cbnz x1, label_8
    mov z24.b, #0
    mov z23.b, #0
    mov z22.b, #0
    b label_9
KAI_ASM_LABEL(label_8)  // Initial: Height 2: Width 3: bias
    ld1w { z24.s }, p2/Z, [x1]
    ld1w { z23.s }, p1/Z, [x1, #1, MUL VL]
    ld1w { z22.s }, p0/Z, [x1, #2, MUL VL]
    incb x1, ALL, MUL #3
KAI_ASM_LABEL(label_9)  // Initial: Height 2: Width 3: init done
    ld1w { z21.s }, p2/Z, [x5]
    ld1w { z20.s }, p1/Z, [x5, #1, MUL VL]
    decw x2, ALL, MUL #3
    ld1w { z19.s }, p0/Z, [x5, #2, MUL VL]
    ld1w { z18.s }, p2/Z, [x5, #3, MUL VL]
    ld1w { z17.s }, p1/Z, [x5, #4, MUL VL]
    ld1w { z16.s }, p0/Z, [x5, #5, MUL VL]
    addvl x5, x5, #24
    fmul z21.s, z21.s, z13.s
    fmul z20.s, z20.s, z13.s
    cmp x2, XZR
    fmul z19.s, z19.s, z13.s
    fmul z18.s, z18.s, z13.s
    fmul z17.s, z17.s, z13.s
    fmul z16.s, z16.s, z13.s
    fmla z21.s, p3/M, z24.s, z12.s
    fmla z20.s, p3/M, z23.s, z12.s
    fmla z19.s, p3/M, z22.s, z12.s
    fmla z18.s, p3/M, z24.s, z12.s
    fmla z17.s, p3/M, z23.s, z12.s
    fmla z16.s, p3/M, z22.s, z12.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmin z19.s, p3/M, z19.s, z15.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmax z21.s, p3/M, z21.s, z14.s
    fmax z20.s, p3/M, z20.s, z14.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmin z16.s, p3/M, z16.s, z15.s
    fmax z19.s, p3/M, z19.s, z14.s
    fmax z18.s, p3/M, z18.s, z14.s
    st1w { z21.s }, p2, [x14]
    st1w { z20.s }, p1, [x14, #1, MUL VL]
    fmax z17.s, p3/M, z17.s, z14.s
    fmax z16.s, p3/M, z16.s, z14.s
    st1w { z19.s }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    st1w { z18.s }, p2, [x13]
    st1w { z17.s }, p1, [x13, #1, MUL VL]
    st1w { z16.s }, p0, [x13, #2, MUL VL]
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
    whilelt p2.s, x1, x3
    incw x1
    whilelt p1.s, x1, x3
    incw x1
    whilelt p0.s, x1, x3
    cbnz x2, label_12
    mov z27.b, #0
    mov z26.b, #0
    mov z25.b, #0
    b label_13
KAI_ASM_LABEL(label_12)  // Initial: Height 3: Width 3: bias
    ld1w { z27.s }, p2/Z, [x2]
    ld1w { z26.s }, p1/Z, [x2, #1, MUL VL]
    ld1w { z25.s }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_13)  // Initial: Height 3: Width 3: init done
    ld1w { z24.s }, p2/Z, [x5]
    ld1w { z23.s }, p1/Z, [x5, #1, MUL VL]
    decw x3, ALL, MUL #3
    ld1w { z22.s }, p0/Z, [x5, #2, MUL VL]
    ld1w { z21.s }, p2/Z, [x5, #3, MUL VL]
    ld1w { z20.s }, p1/Z, [x5, #4, MUL VL]
    ld1w { z19.s }, p0/Z, [x5, #5, MUL VL]
    ld1w { z18.s }, p2/Z, [x5, #6, MUL VL]
    ld1w { z17.s }, p1/Z, [x5, #7, MUL VL]
    fmul z24.s, z24.s, z13.s
    fmul z23.s, z23.s, z13.s
    ld1w { z16.s }, p0/Z, [x0, #-8, MUL VL]
    fmul z22.s, z22.s, z13.s
    fmul z21.s, z21.s, z13.s
    fmul z20.s, z20.s, z13.s
    fmul z19.s, z19.s, z13.s
    fmul z18.s, z18.s, z13.s
    fmul z17.s, z17.s, z13.s
    fmla z24.s, p3/M, z27.s, z12.s
    fmla z23.s, p3/M, z26.s, z12.s
    fmul z16.s, z16.s, z13.s
    fmla z22.s, p3/M, z25.s, z12.s
    fmla z21.s, p3/M, z27.s, z12.s
    cmp x3, XZR
    fmla z20.s, p3/M, z26.s, z12.s
    fmla z19.s, p3/M, z25.s, z12.s
    addvl x5, x5, #24
    fmla z18.s, p3/M, z27.s, z12.s
    fmla z17.s, p3/M, z26.s, z12.s
    fmla z16.s, p3/M, z25.s, z12.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmin z19.s, p3/M, z19.s, z15.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmin z16.s, p3/M, z16.s, z15.s
    fmax z24.s, p3/M, z24.s, z14.s
    fmax z23.s, p3/M, z23.s, z14.s
    fmax z22.s, p3/M, z22.s, z14.s
    fmax z21.s, p3/M, z21.s, z14.s
    fmax z20.s, p3/M, z20.s, z14.s
    st1w { z24.s }, p2, [x14]
    fmax z19.s, p3/M, z19.s, z14.s
    fmax z18.s, p3/M, z18.s, z14.s
    st1w { z23.s }, p1, [x14, #1, MUL VL]
    st1w { z22.s }, p0, [x14, #2, MUL VL]
    fmax z17.s, p3/M, z17.s, z14.s
    fmax z16.s, p3/M, z16.s, z14.s
    st1w { z21.s }, p2, [x13]
    incb x14, ALL, MUL #3
    st1w { z20.s }, p1, [x13, #1, MUL VL]
    st1w { z19.s }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    st1w { z18.s }, p2, [x12]
    st1w { z17.s }, p1, [x12, #1, MUL VL]
    st1w { z16.s }, p0, [x12, #2, MUL VL]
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
    whilelt p2.s, x1, x3
    incw x1
    whilelt p1.s, x1, x3
    incw x1
    whilelt p0.s, x1, x3
    cbnz x2, label_16
    mov z30.b, #0
    mov z29.b, #0
    mov z28.b, #0
    b label_17
KAI_ASM_LABEL(label_16)  // Initial: Height 4: Width 3: bias
    ld1w { z30.s }, p2/Z, [x2]
    ld1w { z29.s }, p1/Z, [x2, #1, MUL VL]
    ld1w { z28.s }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_17)  // Initial: Height 4: Width 3: init done
    ld1w { z27.s }, p2/Z, [x5]
    ld1w { z26.s }, p1/Z, [x5, #1, MUL VL]
    decw x3, ALL, MUL #3
    ld1w { z25.s }, p0/Z, [x5, #2, MUL VL]
    ld1w { z24.s }, p2/Z, [x5, #3, MUL VL]
    ld1w { z23.s }, p1/Z, [x5, #4, MUL VL]
    ld1w { z22.s }, p0/Z, [x5, #5, MUL VL]
    ld1w { z21.s }, p2/Z, [x5, #6, MUL VL]
    ld1w { z20.s }, p1/Z, [x5, #7, MUL VL]
    fmul z27.s, z27.s, z13.s
    fmul z26.s, z26.s, z13.s
    ld1w { z19.s }, p0/Z, [x0, #-8, MUL VL]
    ld1w { z18.s }, p2/Z, [x0, #-7, MUL VL]
    fmul z25.s, z25.s, z13.s
    fmul z24.s, z24.s, z13.s
    ld1w { z17.s }, p1/Z, [x0, #-6, MUL VL]
    ld1w { z16.s }, p0/Z, [x0, #-5, MUL VL]
    fmul z23.s, z23.s, z13.s
    fmul z22.s, z22.s, z13.s
    fmul z21.s, z21.s, z13.s
    fmul z20.s, z20.s, z13.s
    fmla z27.s, p3/M, z30.s, z12.s
    fmla z26.s, p3/M, z29.s, z12.s
    fmul z19.s, z19.s, z13.s
    fmul z18.s, z18.s, z13.s
    fmla z25.s, p3/M, z28.s, z12.s
    fmla z24.s, p3/M, z30.s, z12.s
    fmul z17.s, z17.s, z13.s
    fmul z16.s, z16.s, z13.s
    fmla z23.s, p3/M, z29.s, z12.s
    fmla z22.s, p3/M, z28.s, z12.s
    fmla z21.s, p3/M, z30.s, z12.s
    fmla z20.s, p3/M, z29.s, z12.s
    cmp x3, XZR
    addvl x5, x5, #24
    fmla z19.s, p3/M, z28.s, z12.s
    fmla z18.s, p3/M, z30.s, z12.s
    fmin z27.s, p3/M, z27.s, z15.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmla z17.s, p3/M, z29.s, z12.s
    fmla z16.s, p3/M, z28.s, z12.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmin z19.s, p3/M, z19.s, z15.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmin z16.s, p3/M, z16.s, z15.s
    fmax z27.s, p3/M, z27.s, z14.s
    fmax z26.s, p3/M, z26.s, z14.s
    fmax z25.s, p3/M, z25.s, z14.s
    fmax z24.s, p3/M, z24.s, z14.s
    fmax z23.s, p3/M, z23.s, z14.s
    fmax z22.s, p3/M, z22.s, z14.s
    st1w { z27.s }, p2, [x14]
    st1w { z26.s }, p1, [x14, #1, MUL VL]
    fmax z21.s, p3/M, z21.s, z14.s
    fmax z20.s, p3/M, z20.s, z14.s
    st1w { z25.s }, p0, [x14, #2, MUL VL]
    fmax z19.s, p3/M, z19.s, z14.s
    fmax z18.s, p3/M, z18.s, z14.s
    st1w { z24.s }, p2, [x13]
    fmax z17.s, p3/M, z17.s, z14.s
    fmax z16.s, p3/M, z16.s, z14.s
    st1w { z23.s }, p1, [x13, #1, MUL VL]
    incb x14, ALL, MUL #3
    st1w { z22.s }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    st1w { z21.s }, p2, [x12]
    st1w { z20.s }, p1, [x12, #1, MUL VL]
    st1w { z19.s }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1w { z18.s }, p2, [x11]
    st1w { z17.s }, p1, [x11, #1, MUL VL]
    st1w { z16.s }, p0, [x11, #2, MUL VL]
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
    whilelt p2.s, x1, x3
    incw x1
    whilelt p1.s, x1, x3
    incw x1
    whilelt p0.s, x1, x3
    cbnz x2, label_20
    mov z1.b, #0
    mov z0.b, #0
    mov z31.b, #0
    b label_21
KAI_ASM_LABEL(label_20)  // Initial: Height 5: Width 3: bias
    ld1w { z1.s }, p2/Z, [x2]
    ld1w { z0.s }, p1/Z, [x2, #1, MUL VL]
    ld1w { z31.s }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_21)  // Initial: Height 5: Width 3: init done
    ld1w { z30.s }, p2/Z, [x5]
    ld1w { z29.s }, p1/Z, [x5, #1, MUL VL]
    decw x3, ALL, MUL #3
    ld1w { z28.s }, p0/Z, [x5, #2, MUL VL]
    ld1w { z27.s }, p2/Z, [x5, #3, MUL VL]
    ld1w { z26.s }, p1/Z, [x5, #4, MUL VL]
    ld1w { z25.s }, p0/Z, [x5, #5, MUL VL]
    ld1w { z24.s }, p2/Z, [x5, #6, MUL VL]
    ld1w { z23.s }, p1/Z, [x5, #7, MUL VL]
    fmul z30.s, z30.s, z13.s
    fmul z29.s, z29.s, z13.s
    ld1w { z22.s }, p0/Z, [x0, #-8, MUL VL]
    ld1w { z21.s }, p2/Z, [x0, #-7, MUL VL]
    fmul z28.s, z28.s, z13.s
    fmul z27.s, z27.s, z13.s
    ld1w { z20.s }, p1/Z, [x0, #-6, MUL VL]
    ld1w { z19.s }, p0/Z, [x0, #-5, MUL VL]
    fmul z26.s, z26.s, z13.s
    fmul z25.s, z25.s, z13.s
    ld1w { z18.s }, p2/Z, [x0, #-4, MUL VL]
    ld1w { z17.s }, p1/Z, [x0, #-3, MUL VL]
    fmul z24.s, z24.s, z13.s
    fmul z23.s, z23.s, z13.s
    ld1w { z16.s }, p0/Z, [x0, #-2, MUL VL]
    fmul z22.s, z22.s, z13.s
    fmul z21.s, z21.s, z13.s
    fmla z30.s, p3/M, z1.s, z12.s
    fmul z20.s, z20.s, z13.s
    fmul z19.s, z19.s, z13.s
    fmla z29.s, p3/M, z0.s, z12.s
    fmla z28.s, p3/M, z31.s, z12.s
    fmul z18.s, z18.s, z13.s
    fmul z17.s, z17.s, z13.s
    fmla z27.s, p3/M, z1.s, z12.s
    fmla z26.s, p3/M, z0.s, z12.s
    fmul z16.s, z16.s, z13.s
    fmla z25.s, p3/M, z31.s, z12.s
    fmla z24.s, p3/M, z1.s, z12.s
    cmp x3, XZR
    fmla z23.s, p3/M, z0.s, z12.s
    fmla z22.s, p3/M, z31.s, z12.s
    fmin z30.s, p3/M, z30.s, z15.s
    addvl x5, x5, #24
    fmla z21.s, p3/M, z1.s, z12.s
    fmla z20.s, p3/M, z0.s, z12.s
    fmin z29.s, p3/M, z29.s, z15.s
    fmin z28.s, p3/M, z28.s, z15.s
    fmla z19.s, p3/M, z31.s, z12.s
    fmla z18.s, p3/M, z1.s, z12.s
    fmin z27.s, p3/M, z27.s, z15.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmla z17.s, p3/M, z0.s, z12.s
    fmla z16.s, p3/M, z31.s, z12.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmin z19.s, p3/M, z19.s, z15.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmin z16.s, p3/M, z16.s, z15.s
    fmax z30.s, p3/M, z30.s, z14.s
    fmax z29.s, p3/M, z29.s, z14.s
    fmax z28.s, p3/M, z28.s, z14.s
    fmax z27.s, p3/M, z27.s, z14.s
    fmax z26.s, p3/M, z26.s, z14.s
    fmax z25.s, p3/M, z25.s, z14.s
    st1w { z30.s }, p2, [x14]
    st1w { z29.s }, p1, [x14, #1, MUL VL]
    fmax z24.s, p3/M, z24.s, z14.s
    fmax z23.s, p3/M, z23.s, z14.s
    st1w { z28.s }, p0, [x14, #2, MUL VL]
    fmax z22.s, p3/M, z22.s, z14.s
    fmax z21.s, p3/M, z21.s, z14.s
    st1w { z27.s }, p2, [x13]
    fmax z20.s, p3/M, z20.s, z14.s
    fmax z19.s, p3/M, z19.s, z14.s
    st1w { z26.s }, p1, [x13, #1, MUL VL]
    fmax z18.s, p3/M, z18.s, z14.s
    fmax z17.s, p3/M, z17.s, z14.s
    st1w { z25.s }, p0, [x13, #2, MUL VL]
    fmax z16.s, p3/M, z16.s, z14.s
    incb x14, ALL, MUL #3
    st1w { z24.s }, p2, [x12]
    incb x13, ALL, MUL #3
    st1w { z23.s }, p1, [x12, #1, MUL VL]
    st1w { z22.s }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1w { z21.s }, p2, [x11]
    st1w { z20.s }, p1, [x11, #1, MUL VL]
    st1w { z19.s }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    st1w { z18.s }, p2, [x10]
    st1w { z17.s }, p1, [x10, #1, MUL VL]
    st1w { z16.s }, p0, [x10, #2, MUL VL]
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
    whilelt p2.s, x1, x3
    incw x1
    whilelt p1.s, x1, x3
    incw x1
    whilelt p0.s, x1, x3
    cbnz x2, label_24
    mov z4.b, #0
    mov z3.b, #0
    mov z2.b, #0
    b label_25
KAI_ASM_LABEL(label_24)  // Initial: Height 6: Width 3: bias
    ld1w { z4.s }, p2/Z, [x2]
    ld1w { z3.s }, p1/Z, [x2, #1, MUL VL]
    ld1w { z2.s }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_25)  // Initial: Height 6: Width 3: init done
    ld1w { z1.s }, p2/Z, [x5]
    ld1w { z0.s }, p1/Z, [x5, #1, MUL VL]
    decw x3, ALL, MUL #3
    ld1w { z31.s }, p0/Z, [x5, #2, MUL VL]
    ld1w { z30.s }, p2/Z, [x5, #3, MUL VL]
    ld1w { z29.s }, p1/Z, [x5, #4, MUL VL]
    ld1w { z28.s }, p0/Z, [x5, #5, MUL VL]
    ld1w { z27.s }, p2/Z, [x5, #6, MUL VL]
    ld1w { z26.s }, p1/Z, [x5, #7, MUL VL]
    fmul z1.s, z1.s, z13.s
    fmul z0.s, z0.s, z13.s
    ld1w { z25.s }, p0/Z, [x0, #-8, MUL VL]
    ld1w { z24.s }, p2/Z, [x0, #-7, MUL VL]
    fmul z31.s, z31.s, z13.s
    fmul z30.s, z30.s, z13.s
    ld1w { z23.s }, p1/Z, [x0, #-6, MUL VL]
    ld1w { z22.s }, p0/Z, [x0, #-5, MUL VL]
    fmul z29.s, z29.s, z13.s
    fmul z28.s, z28.s, z13.s
    ld1w { z21.s }, p2/Z, [x0, #-4, MUL VL]
    ld1w { z20.s }, p1/Z, [x0, #-3, MUL VL]
    fmul z27.s, z27.s, z13.s
    fmul z26.s, z26.s, z13.s
    ld1w { z19.s }, p0/Z, [x0, #-2, MUL VL]
    ld1w { z18.s }, p2/Z, [x0, #-1, MUL VL]
    fmul z25.s, z25.s, z13.s
    fmul z24.s, z24.s, z13.s
    ld1w { z17.s }, p1/Z, [x0]
    ld1w { z16.s }, p0/Z, [x0, #1, MUL VL]
    fmul z23.s, z23.s, z13.s
    fmul z22.s, z22.s, z13.s
    fmul z21.s, z21.s, z13.s
    fmul z20.s, z20.s, z13.s
    fmla z1.s, p3/M, z4.s, z12.s
    fmla z0.s, p3/M, z3.s, z12.s
    fmul z19.s, z19.s, z13.s
    fmul z18.s, z18.s, z13.s
    fmla z31.s, p3/M, z2.s, z12.s
    fmla z30.s, p3/M, z4.s, z12.s
    fmul z17.s, z17.s, z13.s
    fmul z16.s, z16.s, z13.s
    fmla z29.s, p3/M, z3.s, z12.s
    fmla z28.s, p3/M, z2.s, z12.s
    fmla z27.s, p3/M, z4.s, z12.s
    fmla z26.s, p3/M, z3.s, z12.s
    cmp x3, XZR
    addvl x5, x5, #24
    fmla z25.s, p3/M, z2.s, z12.s
    fmla z24.s, p3/M, z4.s, z12.s
    fmin z1.s, p3/M, z1.s, z15.s
    fmin z0.s, p3/M, z0.s, z15.s
    fmla z23.s, p3/M, z3.s, z12.s
    fmla z22.s, p3/M, z2.s, z12.s
    fmin z31.s, p3/M, z31.s, z15.s
    fmin z30.s, p3/M, z30.s, z15.s
    fmla z21.s, p3/M, z4.s, z12.s
    fmla z20.s, p3/M, z3.s, z12.s
    fmin z29.s, p3/M, z29.s, z15.s
    fmin z28.s, p3/M, z28.s, z15.s
    fmla z19.s, p3/M, z2.s, z12.s
    fmla z18.s, p3/M, z4.s, z12.s
    fmin z27.s, p3/M, z27.s, z15.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmla z17.s, p3/M, z3.s, z12.s
    fmla z16.s, p3/M, z2.s, z12.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmin z19.s, p3/M, z19.s, z15.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmin z16.s, p3/M, z16.s, z15.s
    fmax z1.s, p3/M, z1.s, z14.s
    fmax z0.s, p3/M, z0.s, z14.s
    fmax z31.s, p3/M, z31.s, z14.s
    fmax z30.s, p3/M, z30.s, z14.s
    fmax z29.s, p3/M, z29.s, z14.s
    fmax z28.s, p3/M, z28.s, z14.s
    st1w { z1.s }, p2, [x14]
    st1w { z0.s }, p1, [x14, #1, MUL VL]
    fmax z27.s, p3/M, z27.s, z14.s
    fmax z26.s, p3/M, z26.s, z14.s
    st1w { z31.s }, p0, [x14, #2, MUL VL]
    fmax z25.s, p3/M, z25.s, z14.s
    fmax z24.s, p3/M, z24.s, z14.s
    st1w { z30.s }, p2, [x13]
    fmax z23.s, p3/M, z23.s, z14.s
    fmax z22.s, p3/M, z22.s, z14.s
    st1w { z29.s }, p1, [x13, #1, MUL VL]
    fmax z21.s, p3/M, z21.s, z14.s
    fmax z20.s, p3/M, z20.s, z14.s
    st1w { z28.s }, p0, [x13, #2, MUL VL]
    fmax z19.s, p3/M, z19.s, z14.s
    fmax z18.s, p3/M, z18.s, z14.s
    st1w { z27.s }, p2, [x12]
    fmax z17.s, p3/M, z17.s, z14.s
    fmax z16.s, p3/M, z16.s, z14.s
    st1w { z26.s }, p1, [x12, #1, MUL VL]
    incb x14, ALL, MUL #3
    incb x13, ALL, MUL #3
    st1w { z25.s }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1w { z24.s }, p2, [x11]
    st1w { z23.s }, p1, [x11, #1, MUL VL]
    st1w { z22.s }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    st1w { z21.s }, p2, [x10]
    st1w { z20.s }, p1, [x10, #1, MUL VL]
    st1w { z19.s }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    st1w { z18.s }, p2, [x9]
    st1w { z17.s }, p1, [x9, #1, MUL VL]
    st1w { z16.s }, p0, [x9, #2, MUL VL]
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
    whilelt p2.s, x1, x3
    incw x1
    whilelt p1.s, x1, x3
    incw x1
    whilelt p0.s, x1, x3
    cbnz x2, label_28
    mov z7.b, #0
    mov z6.b, #0
    mov z5.b, #0
    b label_29
KAI_ASM_LABEL(label_28)  // Initial: Height 7: Width 3: bias
    ld1w { z7.s }, p2/Z, [x2]
    ld1w { z6.s }, p1/Z, [x2, #1, MUL VL]
    ld1w { z5.s }, p0/Z, [x2, #2, MUL VL]
    incb x2, ALL, MUL #3
KAI_ASM_LABEL(label_29)  // Initial: Height 7: Width 3: init done
    ld1w { z4.s }, p2/Z, [x5]
    ld1w { z3.s }, p1/Z, [x5, #1, MUL VL]
    decw x3, ALL, MUL #3
    ld1w { z2.s }, p0/Z, [x5, #2, MUL VL]
    ld1w { z1.s }, p2/Z, [x5, #3, MUL VL]
    ld1w { z0.s }, p1/Z, [x5, #4, MUL VL]
    ld1w { z31.s }, p0/Z, [x5, #5, MUL VL]
    ld1w { z30.s }, p2/Z, [x5, #6, MUL VL]
    ld1w { z29.s }, p1/Z, [x5, #7, MUL VL]
    fmul z4.s, z4.s, z13.s
    fmul z3.s, z3.s, z13.s
    ld1w { z28.s }, p0/Z, [x0, #-8, MUL VL]
    ld1w { z27.s }, p2/Z, [x0, #-7, MUL VL]
    fmul z2.s, z2.s, z13.s
    fmul z1.s, z1.s, z13.s
    ld1w { z26.s }, p1/Z, [x0, #-6, MUL VL]
    ld1w { z25.s }, p0/Z, [x0, #-5, MUL VL]
    fmul z0.s, z0.s, z13.s
    fmul z31.s, z31.s, z13.s
    ld1w { z24.s }, p2/Z, [x0, #-4, MUL VL]
    ld1w { z23.s }, p1/Z, [x0, #-3, MUL VL]
    fmul z30.s, z30.s, z13.s
    fmul z29.s, z29.s, z13.s
    ld1w { z22.s }, p0/Z, [x0, #-2, MUL VL]
    ld1w { z21.s }, p2/Z, [x0, #-1, MUL VL]
    fmul z28.s, z28.s, z13.s
    fmul z27.s, z27.s, z13.s
    ld1w { z20.s }, p1/Z, [x0]
    ld1w { z19.s }, p0/Z, [x0, #1, MUL VL]
    fmul z26.s, z26.s, z13.s
    fmul z25.s, z25.s, z13.s
    ld1w { z18.s }, p2/Z, [x0, #2, MUL VL]
    ld1w { z17.s }, p1/Z, [x0, #3, MUL VL]
    fmul z24.s, z24.s, z13.s
    fmul z23.s, z23.s, z13.s
    ld1w { z16.s }, p0/Z, [x0, #4, MUL VL]
    fmul z22.s, z22.s, z13.s
    fmul z21.s, z21.s, z13.s
    fmla z4.s, p3/M, z7.s, z12.s
    fmul z20.s, z20.s, z13.s
    fmul z19.s, z19.s, z13.s
    fmla z3.s, p3/M, z6.s, z12.s
    fmla z2.s, p3/M, z5.s, z12.s
    fmul z18.s, z18.s, z13.s
    fmul z17.s, z17.s, z13.s
    fmla z1.s, p3/M, z7.s, z12.s
    fmla z0.s, p3/M, z6.s, z12.s
    fmul z16.s, z16.s, z13.s
    fmla z31.s, p3/M, z5.s, z12.s
    fmla z30.s, p3/M, z7.s, z12.s
    cmp x3, XZR
    fmla z29.s, p3/M, z6.s, z12.s
    fmla z28.s, p3/M, z5.s, z12.s
    fmin z4.s, p3/M, z4.s, z15.s
    addvl x5, x5, #24
    fmla z27.s, p3/M, z7.s, z12.s
    fmla z26.s, p3/M, z6.s, z12.s
    fmin z3.s, p3/M, z3.s, z15.s
    fmin z2.s, p3/M, z2.s, z15.s
    fmla z25.s, p3/M, z5.s, z12.s
    fmla z24.s, p3/M, z7.s, z12.s
    fmin z1.s, p3/M, z1.s, z15.s
    fmin z0.s, p3/M, z0.s, z15.s
    fmla z23.s, p3/M, z6.s, z12.s
    fmla z22.s, p3/M, z5.s, z12.s
    fmin z31.s, p3/M, z31.s, z15.s
    fmin z30.s, p3/M, z30.s, z15.s
    fmla z21.s, p3/M, z7.s, z12.s
    fmla z20.s, p3/M, z6.s, z12.s
    fmin z29.s, p3/M, z29.s, z15.s
    fmin z28.s, p3/M, z28.s, z15.s
    fmla z19.s, p3/M, z5.s, z12.s
    fmla z18.s, p3/M, z7.s, z12.s
    fmin z27.s, p3/M, z27.s, z15.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmla z17.s, p3/M, z6.s, z12.s
    fmla z16.s, p3/M, z5.s, z12.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmin z19.s, p3/M, z19.s, z15.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmin z16.s, p3/M, z16.s, z15.s
    fmax z4.s, p3/M, z4.s, z14.s
    fmax z3.s, p3/M, z3.s, z14.s
    fmax z2.s, p3/M, z2.s, z14.s
    fmax z1.s, p3/M, z1.s, z14.s
    fmax z0.s, p3/M, z0.s, z14.s
    fmax z31.s, p3/M, z31.s, z14.s
    st1w { z4.s }, p2, [x14]
    st1w { z3.s }, p1, [x14, #1, MUL VL]
    fmax z30.s, p3/M, z30.s, z14.s
    fmax z29.s, p3/M, z29.s, z14.s
    st1w { z2.s }, p0, [x14, #2, MUL VL]
    fmax z28.s, p3/M, z28.s, z14.s
    fmax z27.s, p3/M, z27.s, z14.s
    st1w { z1.s }, p2, [x13]
    fmax z26.s, p3/M, z26.s, z14.s
    fmax z25.s, p3/M, z25.s, z14.s
    st1w { z0.s }, p1, [x13, #1, MUL VL]
    fmax z24.s, p3/M, z24.s, z14.s
    fmax z23.s, p3/M, z23.s, z14.s
    st1w { z31.s }, p0, [x13, #2, MUL VL]
    fmax z22.s, p3/M, z22.s, z14.s
    fmax z21.s, p3/M, z21.s, z14.s
    st1w { z30.s }, p2, [x12]
    fmax z20.s, p3/M, z20.s, z14.s
    fmax z19.s, p3/M, z19.s, z14.s
    st1w { z29.s }, p1, [x12, #1, MUL VL]
    fmax z18.s, p3/M, z18.s, z14.s
    fmax z17.s, p3/M, z17.s, z14.s
    st1w { z28.s }, p0, [x12, #2, MUL VL]
    fmax z16.s, p3/M, z16.s, z14.s
    incb x14, ALL, MUL #3
    st1w { z27.s }, p2, [x11]
    incb x13, ALL, MUL #3
    incb x12, ALL, MUL #3
    st1w { z26.s }, p1, [x11, #1, MUL VL]
    st1w { z25.s }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    st1w { z24.s }, p2, [x10]
    st1w { z23.s }, p1, [x10, #1, MUL VL]
    st1w { z22.s }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    st1w { z21.s }, p2, [x9]
    st1w { z20.s }, p1, [x9, #1, MUL VL]
    st1w { z19.s }, p0, [x9, #2, MUL VL]
    incb x9, ALL, MUL #3
    st1w { z18.s }, p2, [x8]
    st1w { z17.s }, p1, [x8, #1, MUL VL]
    st1w { z16.s }, p0, [x8, #2, MUL VL]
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
    whilelt p2.s, x2, x4
    incw x2
    whilelt p1.s, x2, x4
    incw x2
    whilelt p0.s, x2, x4
    cbnz x3, label_32
    mov z10.b, #0
    mov z9.b, #0
    mov z8.b, #0
    b label_33
KAI_ASM_LABEL(label_32)  // Initial: Height 8: Width 3: bias
    ld1w { z10.s }, p2/Z, [x3]
    ld1w { z9.s }, p1/Z, [x3, #1, MUL VL]
    ld1w { z8.s }, p0/Z, [x3, #2, MUL VL]
    incb x3, ALL, MUL #3
KAI_ASM_LABEL(label_33)  // Initial: Height 8: Width 3: init done
    ld1w { z7.s }, p2/Z, [x5]
    ld1w { z6.s }, p1/Z, [x5, #1, MUL VL]
    decw x4, ALL, MUL #3
    ld1w { z5.s }, p0/Z, [x5, #2, MUL VL]
    ld1w { z4.s }, p2/Z, [x5, #3, MUL VL]
    ld1w { z3.s }, p1/Z, [x5, #4, MUL VL]
    ld1w { z2.s }, p0/Z, [x5, #5, MUL VL]
    ld1w { z1.s }, p2/Z, [x5, #6, MUL VL]
    ld1w { z0.s }, p1/Z, [x5, #7, MUL VL]
    fmul z7.s, z7.s, z13.s
    fmul z6.s, z6.s, z13.s
    ld1w { z31.s }, p0/Z, [x1, #-8, MUL VL]
    ld1w { z30.s }, p2/Z, [x1, #-7, MUL VL]
    fmul z5.s, z5.s, z13.s
    fmul z4.s, z4.s, z13.s
    ld1w { z29.s }, p1/Z, [x1, #-6, MUL VL]
    ld1w { z28.s }, p0/Z, [x1, #-5, MUL VL]
    fmul z3.s, z3.s, z13.s
    fmul z2.s, z2.s, z13.s
    ld1w { z27.s }, p2/Z, [x1, #-4, MUL VL]
    ld1w { z26.s }, p1/Z, [x1, #-3, MUL VL]
    fmul z1.s, z1.s, z13.s
    fmul z0.s, z0.s, z13.s
    ld1w { z25.s }, p0/Z, [x1, #-2, MUL VL]
    ld1w { z24.s }, p2/Z, [x1, #-1, MUL VL]
    fmul z31.s, z31.s, z13.s
    fmul z30.s, z30.s, z13.s
    ld1w { z23.s }, p1/Z, [x1]
    ld1w { z22.s }, p0/Z, [x1, #1, MUL VL]
    fmul z29.s, z29.s, z13.s
    fmul z28.s, z28.s, z13.s
    ld1w { z21.s }, p2/Z, [x1, #2, MUL VL]
    ld1w { z20.s }, p1/Z, [x1, #3, MUL VL]
    fmul z27.s, z27.s, z13.s
    fmul z26.s, z26.s, z13.s
    ld1w { z19.s }, p0/Z, [x1, #4, MUL VL]
    ld1w { z18.s }, p2/Z, [x1, #5, MUL VL]
    fmul z25.s, z25.s, z13.s
    fmul z24.s, z24.s, z13.s
    ld1w { z17.s }, p1/Z, [x1, #6, MUL VL]
    ld1w { z16.s }, p0/Z, [x1, #7, MUL VL]
    fmul z23.s, z23.s, z13.s
    fmul z22.s, z22.s, z13.s
    fmul z21.s, z21.s, z13.s
    fmul z20.s, z20.s, z13.s
    fmla z7.s, p3/M, z10.s, z12.s
    fmla z6.s, p3/M, z9.s, z12.s
    fmul z19.s, z19.s, z13.s
    fmul z18.s, z18.s, z13.s
    fmla z5.s, p3/M, z8.s, z12.s
    fmla z4.s, p3/M, z10.s, z12.s
    fmul z17.s, z17.s, z13.s
    fmul z16.s, z16.s, z13.s
    fmla z3.s, p3/M, z9.s, z12.s
    fmla z2.s, p3/M, z8.s, z12.s
    fmla z1.s, p3/M, z10.s, z12.s
    fmla z0.s, p3/M, z9.s, z12.s
    cmp x4, XZR
    addvl x5, x5, #24
    fmla z31.s, p3/M, z8.s, z12.s
    fmla z30.s, p3/M, z10.s, z12.s
    fmin z7.s, p3/M, z7.s, z15.s
    fmin z6.s, p3/M, z6.s, z15.s
    fmla z29.s, p3/M, z9.s, z12.s
    fmla z28.s, p3/M, z8.s, z12.s
    fmin z5.s, p3/M, z5.s, z15.s
    fmin z4.s, p3/M, z4.s, z15.s
    fmla z27.s, p3/M, z10.s, z12.s
    fmla z26.s, p3/M, z9.s, z12.s
    fmin z3.s, p3/M, z3.s, z15.s
    fmin z2.s, p3/M, z2.s, z15.s
    fmla z25.s, p3/M, z8.s, z12.s
    fmla z24.s, p3/M, z10.s, z12.s
    fmin z1.s, p3/M, z1.s, z15.s
    fmin z0.s, p3/M, z0.s, z15.s
    fmla z23.s, p3/M, z9.s, z12.s
    fmla z22.s, p3/M, z8.s, z12.s
    fmin z31.s, p3/M, z31.s, z15.s
    fmin z30.s, p3/M, z30.s, z15.s
    fmla z21.s, p3/M, z10.s, z12.s
    fmla z20.s, p3/M, z9.s, z12.s
    fmin z29.s, p3/M, z29.s, z15.s
    fmin z28.s, p3/M, z28.s, z15.s
    fmla z19.s, p3/M, z8.s, z12.s
    fmla z18.s, p3/M, z10.s, z12.s
    fmin z27.s, p3/M, z27.s, z15.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmla z17.s, p3/M, z9.s, z12.s
    fmla z16.s, p3/M, z8.s, z12.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmin z19.s, p3/M, z19.s, z15.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmin z16.s, p3/M, z16.s, z15.s
    fmax z7.s, p3/M, z7.s, z14.s
    fmax z6.s, p3/M, z6.s, z14.s
    fmax z5.s, p3/M, z5.s, z14.s
    fmax z4.s, p3/M, z4.s, z14.s
    fmax z3.s, p3/M, z3.s, z14.s
    fmax z2.s, p3/M, z2.s, z14.s
    st1w { z7.s }, p2, [x14]
    st1w { z6.s }, p1, [x14, #1, MUL VL]
    fmax z1.s, p3/M, z1.s, z14.s
    fmax z0.s, p3/M, z0.s, z14.s
    st1w { z5.s }, p0, [x14, #2, MUL VL]
    fmax z31.s, p3/M, z31.s, z14.s
    fmax z30.s, p3/M, z30.s, z14.s
    st1w { z4.s }, p2, [x13]
    fmax z29.s, p3/M, z29.s, z14.s
    fmax z28.s, p3/M, z28.s, z14.s
    st1w { z3.s }, p1, [x13, #1, MUL VL]
    fmax z27.s, p3/M, z27.s, z14.s
    fmax z26.s, p3/M, z26.s, z14.s
    st1w { z2.s }, p0, [x13, #2, MUL VL]
    fmax z25.s, p3/M, z25.s, z14.s
    fmax z24.s, p3/M, z24.s, z14.s
    st1w { z1.s }, p2, [x12]
    fmax z23.s, p3/M, z23.s, z14.s
    fmax z22.s, p3/M, z22.s, z14.s
    st1w { z0.s }, p1, [x12, #1, MUL VL]
    fmax z21.s, p3/M, z21.s, z14.s
    fmax z20.s, p3/M, z20.s, z14.s
    st1w { z31.s }, p0, [x12, #2, MUL VL]
    fmax z19.s, p3/M, z19.s, z14.s
    fmax z18.s, p3/M, z18.s, z14.s
    st1w { z30.s }, p2, [x11]
    fmax z17.s, p3/M, z17.s, z14.s
    fmax z16.s, p3/M, z16.s, z14.s
    st1w { z29.s }, p1, [x11, #1, MUL VL]
    incb x14, ALL, MUL #3
    incb x13, ALL, MUL #3
    st1w { z28.s }, p0, [x11, #2, MUL VL]
    incb x12, ALL, MUL #3
    incb x11, ALL, MUL #3
    st1w { z27.s }, p2, [x10]
    st1w { z26.s }, p1, [x10, #1, MUL VL]
    st1w { z25.s }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    st1w { z24.s }, p2, [x9]
    st1w { z23.s }, p1, [x9, #1, MUL VL]
    st1w { z22.s }, p0, [x9, #2, MUL VL]
    incb x9, ALL, MUL #3
    st1w { z21.s }, p2, [x8]
    st1w { z20.s }, p1, [x8, #1, MUL VL]
    st1w { z19.s }, p0, [x8, #2, MUL VL]
    incb x8, ALL, MUL #3
    st1w { z18.s }, p2, [x7]
    st1w { z17.s }, p1, [x7, #1, MUL VL]
    st1w { z16.s }, p0, [x7, #2, MUL VL]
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
    whilelt p2.s, x0, x1
    ld1w { z19.s }, p2/Z, [x4]
    ld1w { z16.s }, p2/Z, [x14]
    fmul z19.s, z19.s, z13.s
    incw x0
    fmla z19.s, p3/M, z16.s, z12.s
    whilelt p1.s, x0, x1
    incw x0
    fmin z19.s, p3/M, z19.s, z15.s
    ld1w { z18.s }, p1/Z, [x4, #1, MUL VL]
    whilelt p0.s, x0, x1
    decw x1, ALL, MUL #3
    fmax z19.s, p3/M, z19.s, z14.s
    fmul z18.s, z18.s, z13.s
    ld1w { z17.s }, p0/Z, [x4, #2, MUL VL]
    addvl x4, x4, #24
    st1w { z19.s }, p2, [x14]
    cmp x1, XZR
    ld1w { z16.s }, p1/Z, [x14, #1, MUL VL]
    fmul z17.s, z17.s, z13.s
    fmla z18.s, p3/M, z16.s, z12.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmax z18.s, p3/M, z18.s, z14.s
    st1w { z18.s }, p1, [x14, #1, MUL VL]
    ld1w { z16.s }, p0/Z, [x14, #2, MUL VL]
    fmla z17.s, p3/M, z16.s, z12.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmax z17.s, p3/M, z17.s, z14.s
    st1w { z17.s }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    bgt label_37
    b label_52
KAI_ASM_LABEL(label_38)  // Accumulate: Height 2
    mov x14, x5
    ldr x1, [x0, #0x8]
    add x13, x14, x16
KAI_ASM_LABEL(label_39)  // Accumulate: Height 2: Block loop
    mov x0, #0
    whilelt p2.s, x0, x1
    ld1w { z18.s }, p2/Z, [x4]
    ld1w { z21.s }, p2/Z, [x4, #3, MUL VL]
    ld1w { z17.s }, p2/Z, [x14]
    fmul z18.s, z18.s, z13.s
    ld1w { z16.s }, p2/Z, [x13]
    fmul z21.s, z21.s, z13.s
    incw x0
    fmla z18.s, p3/M, z17.s, z12.s
    fmla z21.s, p3/M, z16.s, z12.s
    whilelt p1.s, x0, x1
    ld1w { z17.s }, p1/Z, [x4, #1, MUL VL]
    ld1w { z20.s }, p1/Z, [x4, #4, MUL VL]
    incw x0
    fmin z18.s, p3/M, z18.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmax z18.s, p3/M, z18.s, z14.s
    fmul z17.s, z17.s, z13.s
    fmul z20.s, z20.s, z13.s
    whilelt p0.s, x0, x1
    decw x1, ALL, MUL #3
    st1w { z18.s }, p2, [x14]
    fmax z21.s, p3/M, z21.s, z14.s
    ld1w { z16.s }, p1/Z, [x14, #1, MUL VL]
    ld1w { z19.s }, p0/Z, [x4, #2, MUL VL]
    ld1w { z18.s }, p0/Z, [x4, #5, MUL VL]
    addvl x4, x4, #24
    cmp x1, XZR
    st1w { z21.s }, p2, [x13]
    fmla z17.s, p3/M, z16.s, z12.s
    fmul z19.s, z19.s, z13.s
    ld1w { z16.s }, p1/Z, [x13, #1, MUL VL]
    fmul z18.s, z18.s, z13.s
    fmla z20.s, p3/M, z16.s, z12.s
    fmin z17.s, p3/M, z17.s, z15.s
    fmax z17.s, p3/M, z17.s, z14.s
    st1w { z17.s }, p1, [x14, #1, MUL VL]
    ld1w { z17.s }, p0/Z, [x14, #2, MUL VL]
    fmin z20.s, p3/M, z20.s, z15.s
    fmax z20.s, p3/M, z20.s, z14.s
    st1w { z20.s }, p1, [x13, #1, MUL VL]
    ld1w { z16.s }, p0/Z, [x13, #2, MUL VL]
    fmla z19.s, p3/M, z17.s, z12.s
    fmla z18.s, p3/M, z16.s, z12.s
    fmin z19.s, p3/M, z19.s, z15.s
    fmax z19.s, p3/M, z19.s, z14.s
    fmin z18.s, p3/M, z18.s, z15.s
    st1w { z19.s }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    fmax z18.s, p3/M, z18.s, z14.s
    st1w { z18.s }, p0, [x13, #2, MUL VL]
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
    whilelt p2.s, x1, x2
    incw x1
    ld1w { z26.s }, p2/Z, [x4]
    ld1w { z25.s }, p2/Z, [x4, #3, MUL VL]
    ld1w { z24.s }, p2/Z, [x4, #6, MUL VL]
    ld1w { z18.s }, p2/Z, [x14]
    fmul z26.s, z26.s, z13.s
    ld1w { z17.s }, p2/Z, [x13]
    fmul z25.s, z25.s, z13.s
    ld1w { z16.s }, p2/Z, [x12]
    whilelt p1.s, x1, x2
    incw x1
    fmul z24.s, z24.s, z13.s
    fmla z26.s, p3/M, z18.s, z12.s
    fmla z25.s, p3/M, z17.s, z12.s
    ld1w { z23.s }, p1/Z, [x4, #1, MUL VL]
    ld1w { z22.s }, p1/Z, [x4, #4, MUL VL]
    ld1w { z21.s }, p1/Z, [x4, #7, MUL VL]
    fmla z24.s, p3/M, z16.s, z12.s
    whilelt p0.s, x1, x2
    decw x2, ALL, MUL #3
    fmin z26.s, p3/M, z26.s, z15.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmul z23.s, z23.s, z13.s
    fmul z22.s, z22.s, z13.s
    fmul z21.s, z21.s, z13.s
    ld1w { z20.s }, p0/Z, [x4, #2, MUL VL]
    ld1w { z19.s }, p0/Z, [x4, #5, MUL VL]
    cmp x2, XZR
    fmin z24.s, p3/M, z24.s, z15.s
    fmax z26.s, p3/M, z26.s, z14.s
    ld1w { z18.s }, p0/Z, [x0, #-8, MUL VL]
    fmax z25.s, p3/M, z25.s, z14.s
    addvl x4, x4, #24
    fmul z20.s, z20.s, z13.s
    fmul z19.s, z19.s, z13.s
    st1w { z26.s }, p2, [x14]
    fmax z24.s, p3/M, z24.s, z14.s
    fmul z18.s, z18.s, z13.s
    st1w { z25.s }, p2, [x13]
    ld1w { z16.s }, p1/Z, [x14, #1, MUL VL]
    st1w { z24.s }, p2, [x12]
    ld1w { z17.s }, p1/Z, [x13, #1, MUL VL]
    fmla z23.s, p3/M, z16.s, z12.s
    ld1w { z16.s }, p1/Z, [x12, #1, MUL VL]
    fmla z22.s, p3/M, z17.s, z12.s
    fmla z21.s, p3/M, z16.s, z12.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmax z23.s, p3/M, z23.s, z14.s
    st1w { z23.s }, p1, [x14, #1, MUL VL]
    fmin z22.s, p3/M, z22.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmax z22.s, p3/M, z22.s, z14.s
    fmax z21.s, p3/M, z21.s, z14.s
    ld1w { z16.s }, p0/Z, [x14, #2, MUL VL]
    st1w { z22.s }, p1, [x13, #1, MUL VL]
    st1w { z21.s }, p1, [x12, #1, MUL VL]
    ld1w { z17.s }, p0/Z, [x13, #2, MUL VL]
    fmla z20.s, p3/M, z16.s, z12.s
    ld1w { z16.s }, p0/Z, [x12, #2, MUL VL]
    fmla z19.s, p3/M, z17.s, z12.s
    fmla z18.s, p3/M, z16.s, z12.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmax z20.s, p3/M, z20.s, z14.s
    st1w { z20.s }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    fmin z19.s, p3/M, z19.s, z15.s
    fmin z18.s, p3/M, z18.s, z15.s
    fmax z19.s, p3/M, z19.s, z14.s
    st1w { z19.s }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    fmax z18.s, p3/M, z18.s, z14.s
    st1w { z18.s }, p0, [x12, #2, MUL VL]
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
    whilelt p2.s, x1, x2
    incw x1
    ld1w { z29.s }, p2/Z, [x4]
    ld1w { z28.s }, p2/Z, [x4, #3, MUL VL]
    ld1w { z27.s }, p2/Z, [x4, #6, MUL VL]
    ld1w { z26.s }, p2/Z, [x0, #-7, MUL VL]
    ld1w { z19.s }, p2/Z, [x14]
    fmul z29.s, z29.s, z13.s
    ld1w { z18.s }, p2/Z, [x13]
    fmul z28.s, z28.s, z13.s
    ld1w { z17.s }, p2/Z, [x12]
    ld1w { z16.s }, p2/Z, [x11]
    whilelt p1.s, x1, x2
    incw x1
    fmul z27.s, z27.s, z13.s
    fmul z26.s, z26.s, z13.s
    fmla z29.s, p3/M, z19.s, z12.s
    fmla z28.s, p3/M, z18.s, z12.s
    ld1w { z25.s }, p1/Z, [x4, #1, MUL VL]
    ld1w { z24.s }, p1/Z, [x4, #4, MUL VL]
    ld1w { z23.s }, p1/Z, [x4, #7, MUL VL]
    ld1w { z18.s }, p1/Z, [x0, #-6, MUL VL]
    whilelt p0.s, x1, x2
    decw x2, ALL, MUL #3
    fmla z27.s, p3/M, z17.s, z12.s
    fmla z26.s, p3/M, z16.s, z12.s
    fmin z29.s, p3/M, z29.s, z15.s
    fmin z28.s, p3/M, z28.s, z15.s
    fmul z25.s, z25.s, z13.s
    fmul z24.s, z24.s, z13.s
    fmul z23.s, z23.s, z13.s
    fmul z18.s, z18.s, z13.s
    ld1w { z22.s }, p0/Z, [x4, #2, MUL VL]
    ld1w { z21.s }, p0/Z, [x4, #5, MUL VL]
    fmax z29.s, p3/M, z29.s, z14.s
    fmax z28.s, p3/M, z28.s, z14.s
    ld1w { z20.s }, p0/Z, [x0, #-8, MUL VL]
    ld1w { z19.s }, p0/Z, [x0, #-5, MUL VL]
    fmin z27.s, p3/M, z27.s, z15.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmul z22.s, z22.s, z13.s
    fmul z21.s, z21.s, z13.s
    st1w { z29.s }, p2, [x14]
    st1w { z28.s }, p2, [x13]
    fmul z20.s, z20.s, z13.s
    fmul z19.s, z19.s, z13.s
    fmax z27.s, p3/M, z27.s, z14.s
    fmax z26.s, p3/M, z26.s, z14.s
    ld1w { z17.s }, p1/Z, [x14, #1, MUL VL]
    cmp x2, XZR
    addvl x4, x4, #24
    ld1w { z16.s }, p1/Z, [x13, #1, MUL VL]
    st1w { z27.s }, p2, [x12]
    st1w { z26.s }, p2, [x11]
    fmla z25.s, p3/M, z17.s, z12.s
    ld1w { z17.s }, p1/Z, [x12, #1, MUL VL]
    fmla z24.s, p3/M, z16.s, z12.s
    ld1w { z16.s }, p1/Z, [x11, #1, MUL VL]
    fmla z23.s, p3/M, z17.s, z12.s
    fmla z18.s, p3/M, z16.s, z12.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmax z25.s, p3/M, z25.s, z14.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z18.s, p3/M, z18.s, z15.s
    st1w { z25.s }, p1, [x14, #1, MUL VL]
    fmax z24.s, p3/M, z24.s, z14.s
    fmax z23.s, p3/M, z23.s, z14.s
    fmax z18.s, p3/M, z18.s, z14.s
    ld1w { z16.s }, p0/Z, [x14, #2, MUL VL]
    st1w { z24.s }, p1, [x13, #1, MUL VL]
    st1w { z23.s }, p1, [x12, #1, MUL VL]
    st1w { z18.s }, p1, [x11, #1, MUL VL]
    ld1w { z18.s }, p0/Z, [x13, #2, MUL VL]
    fmla z22.s, p3/M, z16.s, z12.s
    ld1w { z17.s }, p0/Z, [x12, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x11, #2, MUL VL]
    fmla z21.s, p3/M, z18.s, z12.s
    fmla z20.s, p3/M, z17.s, z12.s
    fmla z19.s, p3/M, z16.s, z12.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmax z22.s, p3/M, z22.s, z14.s
    fmax z21.s, p3/M, z21.s, z14.s
    fmin z19.s, p3/M, z19.s, z15.s
    st1w { z22.s }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    fmax z20.s, p3/M, z20.s, z14.s
    st1w { z21.s }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    fmax z19.s, p3/M, z19.s, z14.s
    st1w { z20.s }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1w { z19.s }, p0, [x11, #2, MUL VL]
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
    whilelt p2.s, x1, x2
    incw x1
    ld1w { z2.s }, p2/Z, [x4]
    ld1w { z1.s }, p2/Z, [x4, #3, MUL VL]
    ld1w { z0.s }, p2/Z, [x4, #6, MUL VL]
    ld1w { z31.s }, p2/Z, [x0, #-7, MUL VL]
    ld1w { z30.s }, p2/Z, [x0, #-4, MUL VL]
    ld1w { z20.s }, p2/Z, [x14]
    fmul z2.s, z2.s, z13.s
    ld1w { z19.s }, p2/Z, [x13]
    fmul z1.s, z1.s, z13.s
    ld1w { z18.s }, p2/Z, [x12]
    whilelt p1.s, x1, x2
    fmul z0.s, z0.s, z13.s
    ld1w { z17.s }, p2/Z, [x11]
    fmul z31.s, z31.s, z13.s
    ld1w { z16.s }, p2/Z, [x10]
    fmul z30.s, z30.s, z13.s
    fmla z2.s, p3/M, z20.s, z12.s
    incw x1
    fmla z1.s, p3/M, z19.s, z12.s
    ld1w { z29.s }, p1/Z, [x4, #1, MUL VL]
    ld1w { z28.s }, p1/Z, [x4, #4, MUL VL]
    fmla z0.s, p3/M, z18.s, z12.s
    fmla z31.s, p3/M, z17.s, z12.s
    ld1w { z27.s }, p1/Z, [x4, #7, MUL VL]
    ld1w { z26.s }, p1/Z, [x0, #-6, MUL VL]
    fmla z30.s, p3/M, z16.s, z12.s
    ld1w { z25.s }, p1/Z, [x0, #-3, MUL VL]
    whilelt p0.s, x1, x2
    decw x2, ALL, MUL #3
    fmin z2.s, p3/M, z2.s, z15.s
    fmin z1.s, p3/M, z1.s, z15.s
    fmin z0.s, p3/M, z0.s, z15.s
    fmin z31.s, p3/M, z31.s, z15.s
    fmin z30.s, p3/M, z30.s, z15.s
    fmul z29.s, z29.s, z13.s
    ld1w { z24.s }, p0/Z, [x4, #2, MUL VL]
    ld1w { z23.s }, p0/Z, [x4, #5, MUL VL]
    fmax z2.s, p3/M, z2.s, z14.s
    fmax z1.s, p3/M, z1.s, z14.s
    ld1w { z22.s }, p0/Z, [x0, #-8, MUL VL]
    ld1w { z21.s }, p0/Z, [x0, #-5, MUL VL]
    fmax z0.s, p3/M, z0.s, z14.s
    fmax z31.s, p3/M, z31.s, z14.s
    ld1w { z20.s }, p0/Z, [x0, #-2, MUL VL]
    fmax z30.s, p3/M, z30.s, z14.s
    fmul z28.s, z28.s, z13.s
    st1w { z2.s }, p2, [x14]
    st1w { z1.s }, p2, [x13]
    fmul z27.s, z27.s, z13.s
    fmul z26.s, z26.s, z13.s
    st1w { z0.s }, p2, [x12]
    fmul z25.s, z25.s, z13.s
    fmul z24.s, z24.s, z13.s
    st1w { z31.s }, p2, [x11]
    ld1w { z16.s }, p1/Z, [x14, #1, MUL VL]
    fmul z23.s, z23.s, z13.s
    fmul z22.s, z22.s, z13.s
    st1w { z30.s }, p2, [x10]
    ld1w { z19.s }, p1/Z, [x13, #1, MUL VL]
    fmul z21.s, z21.s, z13.s
    fmul z20.s, z20.s, z13.s
    ld1w { z18.s }, p1/Z, [x12, #1, MUL VL]
    cmp x2, XZR
    addvl x4, x4, #24
    ld1w { z17.s }, p1/Z, [x11, #1, MUL VL]
    fmla z29.s, p3/M, z16.s, z12.s
    ld1w { z16.s }, p1/Z, [x10, #1, MUL VL]
    fmla z28.s, p3/M, z19.s, z12.s
    fmla z27.s, p3/M, z18.s, z12.s
    fmla z26.s, p3/M, z17.s, z12.s
    fmla z25.s, p3/M, z16.s, z12.s
    fmin z29.s, p3/M, z29.s, z15.s
    fmin z28.s, p3/M, z28.s, z15.s
    fmin z27.s, p3/M, z27.s, z15.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmax z29.s, p3/M, z29.s, z14.s
    fmax z28.s, p3/M, z28.s, z14.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmax z27.s, p3/M, z27.s, z14.s
    fmax z26.s, p3/M, z26.s, z14.s
    st1w { z29.s }, p1, [x14, #1, MUL VL]
    st1w { z28.s }, p1, [x13, #1, MUL VL]
    st1w { z27.s }, p1, [x12, #1, MUL VL]
    fmax z25.s, p3/M, z25.s, z14.s
    st1w { z26.s }, p1, [x11, #1, MUL VL]
    ld1w { z19.s }, p0/Z, [x14, #2, MUL VL]
    ld1w { z16.s }, p0/Z, [x13, #2, MUL VL]
    st1w { z25.s }, p1, [x10, #1, MUL VL]
    ld1w { z18.s }, p0/Z, [x12, #2, MUL VL]
    ld1w { z17.s }, p0/Z, [x11, #2, MUL VL]
    fmla z24.s, p3/M, z19.s, z12.s
    fmla z23.s, p3/M, z16.s, z12.s
    ld1w { z16.s }, p0/Z, [x10, #2, MUL VL]
    fmla z22.s, p3/M, z18.s, z12.s
    fmla z21.s, p3/M, z17.s, z12.s
    fmla z20.s, p3/M, z16.s, z12.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmax z24.s, p3/M, z24.s, z14.s
    fmax z23.s, p3/M, z23.s, z14.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    st1w { z24.s }, p0, [x14, #2, MUL VL]
    incb x14, ALL, MUL #3
    fmax z22.s, p3/M, z22.s, z14.s
    st1w { z23.s }, p0, [x13, #2, MUL VL]
    incb x13, ALL, MUL #3
    fmax z21.s, p3/M, z21.s, z14.s
    fmax z20.s, p3/M, z20.s, z14.s
    st1w { z22.s }, p0, [x12, #2, MUL VL]
    incb x12, ALL, MUL #3
    st1w { z21.s }, p0, [x11, #2, MUL VL]
    incb x11, ALL, MUL #3
    st1w { z20.s }, p0, [x10, #2, MUL VL]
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
    whilelt p2.s, x1, x2
    incw x1
    ld1w { z5.s }, p2/Z, [x4]
    ld1w { z4.s }, p2/Z, [x4, #3, MUL VL]
    ld1w { z3.s }, p2/Z, [x4, #6, MUL VL]
    ld1w { z2.s }, p2/Z, [x0, #-7, MUL VL]
    ld1w { z1.s }, p2/Z, [x0, #-4, MUL VL]
    ld1w { z0.s }, p2/Z, [x0, #-1, MUL VL]
    ld1w { z21.s }, p2/Z, [x14]
    fmul z5.s, z5.s, z13.s
    ld1w { z20.s }, p2/Z, [x13]
    fmul z4.s, z4.s, z13.s
    ld1w { z19.s }, p2/Z, [x12]
    fmul z3.s, z3.s, z13.s
    ld1w { z18.s }, p2/Z, [x11]
    fmul z2.s, z2.s, z13.s
    ld1w { z17.s }, p2/Z, [x10]
    fmul z1.s, z1.s, z13.s
    ld1w { z16.s }, p2/Z, [x9]
    fmul z0.s, z0.s, z13.s
    fmla z5.s, p3/M, z21.s, z12.s
    fmla z4.s, p3/M, z20.s, z12.s
    whilelt p1.s, x1, x2
    incw x1
    fmla z3.s, p3/M, z19.s, z12.s
    fmla z2.s, p3/M, z18.s, z12.s
    fmla z1.s, p3/M, z17.s, z12.s
    fmla z0.s, p3/M, z16.s, z12.s
    ld1w { z31.s }, p1/Z, [x4, #1, MUL VL]
    ld1w { z30.s }, p1/Z, [x4, #4, MUL VL]
    ld1w { z29.s }, p1/Z, [x4, #7, MUL VL]
    ld1w { z28.s }, p1/Z, [x0, #-6, MUL VL]
    whilelt p0.s, x1, x2
    decw x2, ALL, MUL #3
    fmin z5.s, p3/M, z5.s, z15.s
    fmin z4.s, p3/M, z4.s, z15.s
    ld1w { z27.s }, p1/Z, [x0, #-3, MUL VL]
    ld1w { z26.s }, p1/Z, [x0]
    fmin z3.s, p3/M, z3.s, z15.s
    fmin z2.s, p3/M, z2.s, z15.s
    fmin z1.s, p3/M, z1.s, z15.s
    fmin z0.s, p3/M, z0.s, z15.s
    ld1w { z25.s }, p0/Z, [x4, #2, MUL VL]
    ld1w { z24.s }, p0/Z, [x4, #5, MUL VL]
    fmax z5.s, p3/M, z5.s, z14.s
    fmax z4.s, p3/M, z4.s, z14.s
    ld1w { z23.s }, p0/Z, [x0, #-8, MUL VL]
    ld1w { z22.s }, p0/Z, [x0, #-5, MUL VL]
    fmax z3.s, p3/M, z3.s, z14.s
    fmax z2.s, p3/M, z2.s, z14.s
    ld1w { z21.s }, p0/Z, [x0, #-2, MUL VL]
    ld1w { z20.s }, p0/Z, [x0, #1, MUL VL]
    fmax z1.s, p3/M, z1.s, z14.s
    fmax z0.s, p3/M, z0.s, z14.s
    st1w { z5.s }, p2, [x14]
    st1w { z4.s }, p2, [x13]
    fmul z31.s, z31.s, z13.s
    fmul z30.s, z30.s, z13.s
    st1w { z3.s }, p2, [x12]
    fmul z29.s, z29.s, z13.s
    fmul z28.s, z28.s, z13.s
    st1w { z2.s }, p2, [x11]
    ld1w { z17.s }, p1/Z, [x14, #1, MUL VL]
    fmul z27.s, z27.s, z13.s
    fmul z26.s, z26.s, z13.s
    st1w { z1.s }, p2, [x10]
    ld1w { z16.s }, p1/Z, [x13, #1, MUL VL]
    fmul z25.s, z25.s, z13.s
    fmul z24.s, z24.s, z13.s
    st1w { z0.s }, p2, [x9]
    ld1w { z19.s }, p1/Z, [x12, #1, MUL VL]
    fmul z23.s, z23.s, z13.s
    fmul z22.s, z22.s, z13.s
    ld1w { z18.s }, p1/Z, [x11, #1, MUL VL]
    fmla z31.s, p3/M, z17.s, z12.s
    fmul z21.s, z21.s, z13.s
    fmul z20.s, z20.s, z13.s
    ld1w { z17.s }, p1/Z, [x10, #1, MUL VL]
    fmla z30.s, p3/M, z16.s, z12.s
    cmp x2, XZR
    addvl x4, x4, #24
    ld1w { z16.s }, p1/Z, [x9, #1, MUL VL]
    fmla z29.s, p3/M, z19.s, z12.s
    fmla z28.s, p3/M, z18.s, z12.s
    fmla z27.s, p3/M, z17.s, z12.s
    fmin z31.s, p3/M, z31.s, z15.s
    fmla z26.s, p3/M, z16.s, z12.s
    fmin z30.s, p3/M, z30.s, z15.s
    fmin z29.s, p3/M, z29.s, z15.s
    fmin z28.s, p3/M, z28.s, z15.s
    fmax z31.s, p3/M, z31.s, z14.s
    fmax z30.s, p3/M, z30.s, z14.s
    fmin z27.s, p3/M, z27.s, z15.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmax z29.s, p3/M, z29.s, z14.s
    fmax z28.s, p3/M, z28.s, z14.s
    st1w { z31.s }, p1, [x14, #1, MUL VL]
    st1w { z30.s }, p1, [x13, #1, MUL VL]
    fmax z27.s, p3/M, z27.s, z14.s
    fmax z26.s, p3/M, z26.s, z14.s
    st1w { z29.s }, p1, [x12, #1, MUL VL]
    st1w { z28.s }, p1, [x11, #1, MUL VL]
    ld1w { z17.s }, p0/Z, [x14, #2, MUL VL]
    st1w { z27.s }, p1, [x10, #1, MUL VL]
    ld1w { z16.s }, p0/Z, [x13, #2, MUL VL]
    st1w { z26.s }, p1, [x9, #1, MUL VL]
    ld1w { z19.s }, p0/Z, [x12, #2, MUL VL]
    ld1w { z18.s }, p0/Z, [x11, #2, MUL VL]
    fmla z25.s, p3/M, z17.s, z12.s
    ld1w { z17.s }, p0/Z, [x10, #2, MUL VL]
    fmla z24.s, p3/M, z16.s, z12.s
    ld1w { z16.s }, p0/Z, [x9, #2, MUL VL]
    fmla z23.s, p3/M, z19.s, z12.s
    fmla z22.s, p3/M, z18.s, z12.s
    fmla z21.s, p3/M, z17.s, z12.s
    fmla z20.s, p3/M, z16.s, z12.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmax z25.s, p3/M, z25.s, z14.s
    fmax z24.s, p3/M, z24.s, z14.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmax z23.s, p3/M, z23.s, z14.s
    fmax z22.s, p3/M, z22.s, z14.s
    st1w { z25.s }, p0, [x14, #2, MUL VL]
    fmax z21.s, p3/M, z21.s, z14.s
    incb x14, ALL, MUL #3
    st1w { z24.s }, p0, [x13, #2, MUL VL]
    fmax z20.s, p3/M, z20.s, z14.s
    incb x13, ALL, MUL #3
    st1w { z23.s }, p0, [x12, #2, MUL VL]
    st1w { z22.s }, p0, [x11, #2, MUL VL]
    incb x12, ALL, MUL #3
    incb x11, ALL, MUL #3
    st1w { z21.s }, p0, [x10, #2, MUL VL]
    incb x10, ALL, MUL #3
    st1w { z20.s }, p0, [x9, #2, MUL VL]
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
    whilelt p2.s, x1, x2
    incw x1
    ld1w { z8.s }, p2/Z, [x4]
    ld1w { z7.s }, p2/Z, [x4, #3, MUL VL]
    ld1w { z6.s }, p2/Z, [x4, #6, MUL VL]
    ld1w { z5.s }, p2/Z, [x0, #-7, MUL VL]
    ld1w { z4.s }, p2/Z, [x0, #-4, MUL VL]
    ld1w { z3.s }, p2/Z, [x0, #-1, MUL VL]
    ld1w { z2.s }, p2/Z, [x0, #2, MUL VL]
    ld1w { z22.s }, p2/Z, [x14]
    fmul z8.s, z8.s, z13.s
    fmul z7.s, z7.s, z13.s
    ld1w { z21.s }, p2/Z, [x13]
    ld1w { z20.s }, p2/Z, [x12]
    fmul z6.s, z6.s, z13.s
    fmul z5.s, z5.s, z13.s
    ld1w { z19.s }, p2/Z, [x11]
    ld1w { z18.s }, p2/Z, [x10]
    fmul z4.s, z4.s, z13.s
    fmul z3.s, z3.s, z13.s
    ld1w { z17.s }, p2/Z, [x9]
    ld1w { z16.s }, p2/Z, [x8]
    fmul z2.s, z2.s, z13.s
    fmla z8.s, p3/M, z22.s, z12.s
    fmla z7.s, p3/M, z21.s, z12.s
    fmla z6.s, p3/M, z20.s, z12.s
    whilelt p1.s, x1, x2
    incw x1
    fmla z5.s, p3/M, z19.s, z12.s
    fmla z4.s, p3/M, z18.s, z12.s
    fmla z3.s, p3/M, z17.s, z12.s
    fmla z2.s, p3/M, z16.s, z12.s
    fmin z8.s, p3/M, z8.s, z15.s
    ld1w { z1.s }, p1/Z, [x4, #1, MUL VL]
    ld1w { z0.s }, p1/Z, [x4, #4, MUL VL]
    ld1w { z31.s }, p1/Z, [x4, #7, MUL VL]
    whilelt p0.s, x1, x2
    decw x2, ALL, MUL #3
    fmin z7.s, p3/M, z7.s, z15.s
    fmin z6.s, p3/M, z6.s, z15.s
    ld1w { z30.s }, p1/Z, [x0, #-6, MUL VL]
    ld1w { z29.s }, p1/Z, [x0, #-3, MUL VL]
    fmin z5.s, p3/M, z5.s, z15.s
    fmin z4.s, p3/M, z4.s, z15.s
    ld1w { z28.s }, p1/Z, [x0]
    ld1w { z27.s }, p1/Z, [x0, #3, MUL VL]
    fmin z3.s, p3/M, z3.s, z15.s
    fmin z2.s, p3/M, z2.s, z15.s
    ld1w { z26.s }, p0/Z, [x4, #2, MUL VL]
    ld1w { z25.s }, p0/Z, [x4, #5, MUL VL]
    fmax z8.s, p3/M, z8.s, z14.s
    fmax z7.s, p3/M, z7.s, z14.s
    ld1w { z24.s }, p0/Z, [x0, #-8, MUL VL]
    ld1w { z23.s }, p0/Z, [x0, #-5, MUL VL]
    fmax z6.s, p3/M, z6.s, z14.s
    fmax z5.s, p3/M, z5.s, z14.s
    ld1w { z22.s }, p0/Z, [x0, #-2, MUL VL]
    ld1w { z21.s }, p0/Z, [x0, #1, MUL VL]
    fmax z4.s, p3/M, z4.s, z14.s
    fmax z3.s, p3/M, z3.s, z14.s
    ld1w { z20.s }, p0/Z, [x0, #4, MUL VL]
    st1w { z8.s }, p2, [x14]
    st1w { z7.s }, p2, [x13]
    fmax z2.s, p3/M, z2.s, z14.s
    fmul z1.s, z1.s, z13.s
    st1w { z6.s }, p2, [x12]
    fmul z0.s, z0.s, z13.s
    fmul z31.s, z31.s, z13.s
    st1w { z5.s }, p2, [x11]
    ld1w { z18.s }, p1/Z, [x14, #1, MUL VL]
    fmul z30.s, z30.s, z13.s
    fmul z29.s, z29.s, z13.s
    st1w { z4.s }, p2, [x10]
    ld1w { z17.s }, p1/Z, [x13, #1, MUL VL]
    fmul z28.s, z28.s, z13.s
    fmul z27.s, z27.s, z13.s
    st1w { z3.s }, p2, [x9]
    ld1w { z16.s }, p1/Z, [x12, #1, MUL VL]
    fmul z26.s, z26.s, z13.s
    fmul z25.s, z25.s, z13.s
    st1w { z2.s }, p2, [x8]
    ld1w { z19.s }, p1/Z, [x11, #1, MUL VL]
    fmla z1.s, p3/M, z18.s, z12.s
    fmul z24.s, z24.s, z13.s
    ld1w { z18.s }, p1/Z, [x10, #1, MUL VL]
    fmla z0.s, p3/M, z17.s, z12.s
    fmul z23.s, z23.s, z13.s
    fmul z22.s, z22.s, z13.s
    ld1w { z17.s }, p1/Z, [x9, #1, MUL VL]
    fmla z31.s, p3/M, z16.s, z12.s
    fmul z21.s, z21.s, z13.s
    fmul z20.s, z20.s, z13.s
    ld1w { z16.s }, p1/Z, [x8, #1, MUL VL]
    fmla z30.s, p3/M, z19.s, z12.s
    cmp x2, XZR
    addvl x4, x4, #24
    fmla z29.s, p3/M, z18.s, z12.s
    fmin z1.s, p3/M, z1.s, z15.s
    fmla z28.s, p3/M, z17.s, z12.s
    fmin z0.s, p3/M, z0.s, z15.s
    fmla z27.s, p3/M, z16.s, z12.s
    fmin z31.s, p3/M, z31.s, z15.s
    fmin z30.s, p3/M, z30.s, z15.s
    fmax z1.s, p3/M, z1.s, z14.s
    fmax z0.s, p3/M, z0.s, z14.s
    fmin z29.s, p3/M, z29.s, z15.s
    fmin z28.s, p3/M, z28.s, z15.s
    fmax z31.s, p3/M, z31.s, z14.s
    fmax z30.s, p3/M, z30.s, z14.s
    fmin z27.s, p3/M, z27.s, z15.s
    st1w { z1.s }, p1, [x14, #1, MUL VL]
    st1w { z0.s }, p1, [x13, #1, MUL VL]
    fmax z29.s, p3/M, z29.s, z14.s
    fmax z28.s, p3/M, z28.s, z14.s
    st1w { z31.s }, p1, [x12, #1, MUL VL]
    st1w { z30.s }, p1, [x11, #1, MUL VL]
    fmax z27.s, p3/M, z27.s, z14.s
    ld1w { z18.s }, p0/Z, [x14, #2, MUL VL]
    st1w { z29.s }, p1, [x10, #1, MUL VL]
    ld1w { z17.s }, p0/Z, [x13, #2, MUL VL]
    st1w { z28.s }, p1, [x9, #1, MUL VL]
    ld1w { z16.s }, p0/Z, [x12, #2, MUL VL]
    st1w { z27.s }, p1, [x8, #1, MUL VL]
    ld1w { z19.s }, p0/Z, [x11, #2, MUL VL]
    fmla z26.s, p3/M, z18.s, z12.s
    ld1w { z18.s }, p0/Z, [x10, #2, MUL VL]
    fmla z25.s, p3/M, z17.s, z12.s
    ld1w { z17.s }, p0/Z, [x9, #2, MUL VL]
    fmla z24.s, p3/M, z16.s, z12.s
    ld1w { z16.s }, p0/Z, [x8, #2, MUL VL]
    fmla z23.s, p3/M, z19.s, z12.s
    fmla z22.s, p3/M, z18.s, z12.s
    fmla z21.s, p3/M, z17.s, z12.s
    fmla z20.s, p3/M, z16.s, z12.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmax z26.s, p3/M, z26.s, z14.s
    fmax z25.s, p3/M, z25.s, z14.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    fmax z24.s, p3/M, z24.s, z14.s
    st1w { z26.s }, p0, [x14, #2, MUL VL]
    fmax z23.s, p3/M, z23.s, z14.s
    fmax z22.s, p3/M, z22.s, z14.s
    st1w { z25.s }, p0, [x13, #2, MUL VL]
    fmax z21.s, p3/M, z21.s, z14.s
    incb x14, ALL, MUL #3
    st1w { z24.s }, p0, [x12, #2, MUL VL]
    fmax z20.s, p3/M, z20.s, z14.s
    incb x13, ALL, MUL #3
    st1w { z23.s }, p0, [x11, #2, MUL VL]
    st1w { z22.s }, p0, [x10, #2, MUL VL]
    incb x12, ALL, MUL #3
    incb x11, ALL, MUL #3
    st1w { z21.s }, p0, [x9, #2, MUL VL]
    incb x10, ALL, MUL #3
    incb x9, ALL, MUL #3
    st1w { z20.s }, p0, [x8, #2, MUL VL]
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
    whilelt p2.s, x2, x3
    incw x2
    ld1w { z11.s }, p2/Z, [x4]
    ld1w { z10.s }, p2/Z, [x4, #3, MUL VL]
    ld1w { z9.s }, p2/Z, [x4, #6, MUL VL]
    ld1w { z8.s }, p2/Z, [x1, #-7, MUL VL]
    ld1w { z7.s }, p2/Z, [x1, #-4, MUL VL]
    ld1w { z6.s }, p2/Z, [x1, #-1, MUL VL]
    ld1w { z5.s }, p2/Z, [x1, #2, MUL VL]
    ld1w { z4.s }, p2/Z, [x1, #5, MUL VL]
    fmul z11.s, z11.s, z13.s
    fmul z10.s, z10.s, z13.s
    ld1w { z23.s }, p2/Z, [x14]
    ld1w { z22.s }, p2/Z, [x13]
    fmul z9.s, z9.s, z13.s
    fmul z8.s, z8.s, z13.s
    ld1w { z21.s }, p2/Z, [x12]
    ld1w { z20.s }, p2/Z, [x11]
    fmul z7.s, z7.s, z13.s
    fmul z6.s, z6.s, z13.s
    ld1w { z19.s }, p2/Z, [x10]
    ld1w { z18.s }, p2/Z, [x9]
    fmul z5.s, z5.s, z13.s
    fmul z4.s, z4.s, z13.s
    ld1w { z17.s }, p2/Z, [x8]
    ld1w { z16.s }, p2/Z, [x7]
    fmla z11.s, p3/M, z23.s, z12.s
    fmla z10.s, p3/M, z22.s, z12.s
    fmla z9.s, p3/M, z21.s, z12.s
    fmla z8.s, p3/M, z20.s, z12.s
    whilelt p1.s, x2, x3
    incw x2
    fmla z7.s, p3/M, z19.s, z12.s
    fmla z6.s, p3/M, z18.s, z12.s
    fmla z5.s, p3/M, z17.s, z12.s
    fmla z4.s, p3/M, z16.s, z12.s
    fmin z11.s, p3/M, z11.s, z15.s
    fmin z10.s, p3/M, z10.s, z15.s
    ld1w { z3.s }, p1/Z, [x4, #1, MUL VL]
    ld1w { z2.s }, p1/Z, [x4, #4, MUL VL]
    whilelt p0.s, x2, x3
    decw x3, ALL, MUL #3
    fmin z9.s, p3/M, z9.s, z15.s
    fmin z8.s, p3/M, z8.s, z15.s
    ld1w { z1.s }, p1/Z, [x4, #7, MUL VL]
    ld1w { z0.s }, p1/Z, [x1, #-6, MUL VL]
    fmin z7.s, p3/M, z7.s, z15.s
    fmin z6.s, p3/M, z6.s, z15.s
    ld1w { z31.s }, p1/Z, [x1, #-3, MUL VL]
    ld1w { z30.s }, p1/Z, [x1]
    fmin z5.s, p3/M, z5.s, z15.s
    fmin z4.s, p3/M, z4.s, z15.s
    ld1w { z29.s }, p1/Z, [x1, #3, MUL VL]
    ld1w { z28.s }, p1/Z, [x1, #6, MUL VL]
    fmax z11.s, p3/M, z11.s, z14.s
    fmax z10.s, p3/M, z10.s, z14.s
    ld1w { z27.s }, p0/Z, [x4, #2, MUL VL]
    ld1w { z26.s }, p0/Z, [x4, #5, MUL VL]
    fmax z9.s, p3/M, z9.s, z14.s
    fmax z8.s, p3/M, z8.s, z14.s
    ld1w { z25.s }, p0/Z, [x1, #-8, MUL VL]
    ld1w { z24.s }, p0/Z, [x1, #-5, MUL VL]
    fmax z7.s, p3/M, z7.s, z14.s
    fmax z6.s, p3/M, z6.s, z14.s
    ld1w { z23.s }, p0/Z, [x1, #-2, MUL VL]
    ld1w { z22.s }, p0/Z, [x1, #1, MUL VL]
    st1w { z11.s }, p2, [x14]
    fmax z5.s, p3/M, z5.s, z14.s
    fmax z4.s, p3/M, z4.s, z14.s
    ld1w { z21.s }, p0/Z, [x1, #4, MUL VL]
    st1w { z10.s }, p2, [x13]
    fmul z3.s, z3.s, z13.s
    fmul z2.s, z2.s, z13.s
    ld1w { z20.s }, p0/Z, [x1, #7, MUL VL]
    st1w { z9.s }, p2, [x12]
    fmul z1.s, z1.s, z13.s
    fmul z0.s, z0.s, z13.s
    st1w { z8.s }, p2, [x11]
    ld1w { z19.s }, p1/Z, [x14, #1, MUL VL]
    fmul z31.s, z31.s, z13.s
    fmul z30.s, z30.s, z13.s
    st1w { z7.s }, p2, [x10]
    ld1w { z18.s }, p1/Z, [x13, #1, MUL VL]
    fmul z29.s, z29.s, z13.s
    fmul z28.s, z28.s, z13.s
    st1w { z6.s }, p2, [x9]
    ld1w { z17.s }, p1/Z, [x12, #1, MUL VL]
    fmul z27.s, z27.s, z13.s
    fmul z26.s, z26.s, z13.s
    st1w { z5.s }, p2, [x8]
    ld1w { z16.s }, p1/Z, [x11, #1, MUL VL]
    fmla z3.s, p3/M, z19.s, z12.s
    fmul z25.s, z25.s, z13.s
    st1w { z4.s }, p2, [x7]
    ld1w { z19.s }, p1/Z, [x10, #1, MUL VL]
    fmla z2.s, p3/M, z18.s, z12.s
    fmul z24.s, z24.s, z13.s
    ld1w { z18.s }, p1/Z, [x9, #1, MUL VL]
    fmla z1.s, p3/M, z17.s, z12.s
    fmul z23.s, z23.s, z13.s
    fmul z22.s, z22.s, z13.s
    ld1w { z17.s }, p1/Z, [x8, #1, MUL VL]
    fmla z0.s, p3/M, z16.s, z12.s
    fmul z21.s, z21.s, z13.s
    fmul z20.s, z20.s, z13.s
    ld1w { z16.s }, p1/Z, [x7, #1, MUL VL]
    fmla z31.s, p3/M, z19.s, z12.s
    fmin z3.s, p3/M, z3.s, z15.s
    cmp x3, XZR
    fmla z30.s, p3/M, z18.s, z12.s
    fmin z2.s, p3/M, z2.s, z15.s
    addvl x4, x4, #24
    fmla z29.s, p3/M, z17.s, z12.s
    fmin z1.s, p3/M, z1.s, z15.s
    fmla z28.s, p3/M, z16.s, z12.s
    fmin z0.s, p3/M, z0.s, z15.s
    fmax z3.s, p3/M, z3.s, z14.s
    fmin z31.s, p3/M, z31.s, z15.s
    fmax z2.s, p3/M, z2.s, z14.s
    fmin z30.s, p3/M, z30.s, z15.s
    fmin z29.s, p3/M, z29.s, z15.s
    fmax z1.s, p3/M, z1.s, z14.s
    fmin z28.s, p3/M, z28.s, z15.s
    st1w { z3.s }, p1, [x14, #1, MUL VL]
    fmax z0.s, p3/M, z0.s, z14.s
    st1w { z2.s }, p1, [x13, #1, MUL VL]
    fmax z31.s, p3/M, z31.s, z14.s
    fmax z30.s, p3/M, z30.s, z14.s
    st1w { z1.s }, p1, [x12, #1, MUL VL]
    fmax z29.s, p3/M, z29.s, z14.s
    st1w { z0.s }, p1, [x11, #1, MUL VL]
    fmax z28.s, p3/M, z28.s, z14.s
    ld1w { z19.s }, p0/Z, [x14, #2, MUL VL]
    st1w { z31.s }, p1, [x10, #1, MUL VL]
    ld1w { z18.s }, p0/Z, [x13, #2, MUL VL]
    st1w { z30.s }, p1, [x9, #1, MUL VL]
    ld1w { z17.s }, p0/Z, [x12, #2, MUL VL]
    st1w { z29.s }, p1, [x8, #1, MUL VL]
    ld1w { z16.s }, p0/Z, [x11, #2, MUL VL]
    fmla z27.s, p3/M, z19.s, z12.s
    st1w { z28.s }, p1, [x7, #1, MUL VL]
    ld1w { z19.s }, p0/Z, [x10, #2, MUL VL]
    fmla z26.s, p3/M, z18.s, z12.s
    ld1w { z18.s }, p0/Z, [x9, #2, MUL VL]
    fmla z25.s, p3/M, z17.s, z12.s
    ld1w { z17.s }, p0/Z, [x8, #2, MUL VL]
    fmla z24.s, p3/M, z16.s, z12.s
    ld1w { z16.s }, p0/Z, [x7, #2, MUL VL]
    fmla z23.s, p3/M, z19.s, z12.s
    fmla z22.s, p3/M, z18.s, z12.s
    fmin z27.s, p3/M, z27.s, z15.s
    fmla z21.s, p3/M, z17.s, z12.s
    fmla z20.s, p3/M, z16.s, z12.s
    fmin z26.s, p3/M, z26.s, z15.s
    fmin z25.s, p3/M, z25.s, z15.s
    fmin z24.s, p3/M, z24.s, z15.s
    fmax z27.s, p3/M, z27.s, z14.s
    fmin z23.s, p3/M, z23.s, z15.s
    fmin z22.s, p3/M, z22.s, z15.s
    fmax z26.s, p3/M, z26.s, z14.s
    fmax z25.s, p3/M, z25.s, z14.s
    fmin z21.s, p3/M, z21.s, z15.s
    fmin z20.s, p3/M, z20.s, z15.s
    st1w { z27.s }, p0, [x14, #2, MUL VL]
    fmax z24.s, p3/M, z24.s, z14.s
    fmax z23.s, p3/M, z23.s, z14.s
    st1w { z26.s }, p0, [x13, #2, MUL VL]
    st1w { z25.s }, p0, [x12, #2, MUL VL]
    fmax z22.s, p3/M, z22.s, z14.s
    incb x14, ALL, MUL #3
    fmax z21.s, p3/M, z21.s, z14.s
    fmax z20.s, p3/M, z20.s, z14.s
    st1w { z24.s }, p0, [x11, #2, MUL VL]
    st1w { z23.s }, p0, [x10, #2, MUL VL]
    incb x13, ALL, MUL #3
    incb x12, ALL, MUL #3
    st1w { z22.s }, p0, [x9, #2, MUL VL]
    incb x11, ALL, MUL #3
    incb x10, ALL, MUL #3
    st1w { z21.s }, p0, [x8, #2, MUL VL]
    incb x9, ALL, MUL #3
    incb x8, ALL, MUL #3
    st1w { z20.s }, p0, [x7, #2, MUL VL]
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
    KAI_ASM_FUNCTION_END(kai_ops_sve_merge_fp32_fp32_8x3VL)

    KAI_ASM_END
