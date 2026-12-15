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

    KAI_ASM_CODE(sve_transpose_interleave_4VL)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_sve_transpose_interleave_4VL)

KAI_ASM_FUNCTION_TYPE(kai_ops_sve_transpose_interleave_4VL)
KAI_ASM_FUNCTION_LABEL(kai_ops_sve_transpose_interleave_4VL)

    cnth x6, ALL, MUL #4
    ptrue p2.b
    mov x5, x4
    mov x13, x4
    lsr x6, x6, #0
    lsl x5, x5, #0x1
    cmp x13, #0x4
    mul x12, x5, x6
    blt label_4
KAI_ASM_LABEL(label_1)  // Main row loop: Head
    mov x11, x1
    mov x10, x0
    mov x9, x2
    add x8, x11, x3
    add x7, x8, x3
    add x6, x7, x3
    add x1, x6, x3
KAI_ASM_LABEL(label_2)  // Main row loop: Column loop
    mov x5, x9
    mov x4, x10
    dech x9, ALL, MUL #4
    add x10, x10, x12
    whilelt p1.h, XZR, x5
    dech x5
    whilelt p0.h, XZR, x5
    dech x5
    ld1h { z31.h }, p1/Z, [x11]
    ld1h { z30.h }, p1/Z, [x8]
    ld1h { z29.h }, p1/Z, [x7]
    ld1h { z28.h }, p1/Z, [x6]
    whilelt p1.h, XZR, x5
    dech x5
    ld1h { z27.h }, p0/Z, [x11, #1, MUL VL]
    ld1h { z26.h }, p0/Z, [x8, #1, MUL VL]
    ld1h { z25.h }, p0/Z, [x7, #1, MUL VL]
    ld1h { z24.h }, p0/Z, [x6, #1, MUL VL]
    whilelt p0.h, XZR, x5
    cmp x9, #0
    ld1h { z23.h }, p1/Z, [x11, #2, MUL VL]
    ld1h { z22.h }, p1/Z, [x8, #2, MUL VL]
    ld1h { z21.h }, p1/Z, [x7, #2, MUL VL]
    ld1h { z20.h }, p1/Z, [x6, #2, MUL VL]
    ld1h { z19.h }, p0/Z, [x11, #3, MUL VL]
    ld1h { z18.h }, p0/Z, [x8, #3, MUL VL]
    addvl x11, x11, #4
    addvl x8, x8, #4
    ld1h { z17.h }, p0/Z, [x7, #3, MUL VL]
    ld1h { z16.h }, p0/Z, [x6, #3, MUL VL]
    st1h { z31.h }, p2, [x4]
    addvl x7, x7, #4
    st1h { z27.h }, p2, [x4, #1, MUL VL]
    addvl x6, x6, #4
    st1h { z23.h }, p2, [x4, #2, MUL VL]
    st1h { z19.h }, p2, [x4, #3, MUL VL]
    st1h { z30.h }, p2, [x4, #4, MUL VL]
    st1h { z26.h }, p2, [x4, #5, MUL VL]
    st1h { z22.h }, p2, [x4, #6, MUL VL]
    st1h { z18.h }, p2, [x4, #7, MUL VL]
    addvl x4, x4, #16
    st1h { z29.h }, p2, [x4, #-8, MUL VL]
    st1h { z25.h }, p2, [x4, #-7, MUL VL]
    st1h { z21.h }, p2, [x4, #-6, MUL VL]
    st1h { z17.h }, p2, [x4, #-5, MUL VL]
    st1h { z28.h }, p2, [x4, #-4, MUL VL]
    st1h { z24.h }, p2, [x4, #-3, MUL VL]
    st1h { z20.h }, p2, [x4, #-2, MUL VL]
    st1h { z16.h }, p2, [x4, #-1, MUL VL]
    bgt label_2
    sub x13, x13, #0x4
    addvl x0, x0, #16
    cmp x13, #0x4
    bge label_1
    cbz x13, label_8
KAI_ASM_LABEL(label_4)  // Main loop skip
KAI_ASM_LABEL(label_5)  // Tail row loop: Head
    mov x11, x1
    mov x10, x0
    mov x5, x2
    add x1, x11, x3
KAI_ASM_LABEL(label_6)  // Tail row loop: Column loop
    mov x4, x5
    dech x5, ALL, MUL #4
    whilelt p1.h, XZR, x4
    dech x4
    whilelt p0.h, XZR, x4
    dech x4
    ld1h { z19.h }, p1/Z, [x11]
    whilelt p1.h, XZR, x4
    dech x4
    ld1h { z18.h }, p0/Z, [x11, #1, MUL VL]
    whilelt p0.h, XZR, x4
    cmp x5, #0
    ld1h { z17.h }, p1/Z, [x11, #2, MUL VL]
    ld1h { z16.h }, p0/Z, [x11, #3, MUL VL]
    addvl x11, x11, #4
    st1h { z19.h }, p2, [x10]
    st1h { z18.h }, p2, [x10, #1, MUL VL]
    st1h { z17.h }, p2, [x10, #2, MUL VL]
    st1h { z16.h }, p2, [x10, #3, MUL VL]
    add x10, x10, x12
    bgt label_6
    sub x13, x13, #0x1
    addvl x0, x0, #4
    cmp x13, #0x1
    bge label_5
KAI_ASM_LABEL(label_8)  // Done

    ret
    KAI_ASM_FUNCTION_END(kai_ops_sve_transpose_interleave_4VL)

    KAI_ASM_END
