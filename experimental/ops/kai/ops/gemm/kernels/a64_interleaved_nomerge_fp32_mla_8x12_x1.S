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

    KAI_ASM_CODE(a64_interleaved_nomerge_fp32_mla_8x12_x1)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_interleaved_nomerge_fp32_mla_8x12_x1)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_interleaved_nomerge_fp32_mla_8x12_x1)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_interleaved_nomerge_fp32_mla_8x12_x1)
    stp x19, x20, [sp, -80]!
    stp d8, d9, [sp, 16]
    stp d10, d11, [sp, 32]
    stp d12, d13, [sp, 48]
    stp d14, d15, [sp, 64]
    ldr x20, [x0, #0]
    ldr x19, [x0, #0x20]
    ldr x17, [x0, #0x50]
    ldr x16, [x0, #0x58]
    cbz x20, label_34
    ldr x8, [x0, #0x40]
    ldr w7, [x0, #0x94]
    mov x6, #0xff800000
    ldr w3, [x0, #0xa8]
    ldr w5, [x0, #0xac]
    mov x2, #0x7f800000
    ldr w4, [x0, #0x90]
    mov x1, #0x3f800000
    sub SP, SP, #0x30
    cmp x8, #0
    csel x7, x7, XZR, EQ
    tst w7, #0x7fffffff
    cset x15, NE
    cmp x3, x6
    cset x3, NE
    cmp x5, x2
    cset x2, NE
    cmp x4, x1
    cset x1, NE
    orr x15, x15, x3, LSL #1
    orr x15, x15, x2, LSL #1
    orr x15, x15, x1, LSL #1
KAI_ASM_LABEL(label_1)  // Height loop
    add x14, x17, x16, LSL #2
    add x13, x17, x16, LSL #1
    ldr x12, [x0, #0x40]
    add x11, x14, x16, LSL #1
    cmp x20, #0x8
    add x10, x17, x16, LSL #3
    add x9, x17, x16
    add x8, x13, x16
    add x7, x14, x16
    add x6, x11, x16
    bge label_2
    cmp x20, #0x2
    mov x6, x17
    csel x9, x9, x17, GE
    csel x13, x13, x17, GT
    cmp x20, #0x4
    csel x8, x8, x17, GE
    csel x14, x14, x17, GT
    cmp x20, #0x6
    csel x7, x7, x17, GE
    csel x11, x11, x17, GT
KAI_ASM_LABEL(label_2)  // all rows valid
    ldr x5, [x0, #0x8]
    ldr x4, [x0, #0x30]
    mov x3, x19
KAI_ASM_LABEL(label_3)  // Width loop
    mov x19, x3
    tbz x15, #0, label_11
    add x1, x0, #0x94
    cmp x5, #0xc
    ld1r { v0.4s }, [x1]
    blt label_4
    ldr q8, [x17, #0]
    ldr q9, [x17, #0x10]
    ldr q10, [x17, #0x20]
    ldr q11, [x9, #0]
    ldr q12, [x9, #0x10]
    ldr q13, [x9, #0x20]
    ldr q14, [x13, #0]
    ldr q15, [x13, #0x10]
    fmul v8.4s, v8.4s, v0.4s
    ldr q16, [x13, #0x20]
    ldr q17, [x8, #0]
    fmul v9.4s, v9.4s, v0.4s
    ldr q18, [x8, #0x10]
    ldr q19, [x8, #0x20]
    fmul v10.4s, v10.4s, v0.4s
    ldr q20, [x14, #0]
    ldr q21, [x14, #0x10]
    fmul v11.4s, v11.4s, v0.4s
    ldr q22, [x14, #0x20]
    ldr q23, [x7, #0]
    fmul v12.4s, v12.4s, v0.4s
    ldr q24, [x7, #0x10]
    ldr q25, [x7, #0x20]
    fmul v13.4s, v13.4s, v0.4s
    ldr q26, [x11, #0]
    ldr q27, [x11, #0x10]
    fmul v14.4s, v14.4s, v0.4s
    ldr q28, [x11, #0x20]
    ldr q29, [x6, #0]
    fmul v15.4s, v15.4s, v0.4s
    ldr q30, [x6, #0x10]
    ldr q31, [x6, #0x20]
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    b label_20
KAI_ASM_LABEL(label_4)  // partial input
    tbz x5, #3, label_6
    ld1 { v29.4s }, [x6], #0x10
    ld1 { v26.4s }, [x11], #0x10
    ld1 { v23.4s }, [x7], #0x10
    ld1 { v20.4s }, [x14], #0x10
    ld1 { v17.4s }, [x8], #0x10
    ld1 { v14.4s }, [x13], #0x10
    ld1 { v11.4s }, [x9], #0x10
    ld1 { v8.4s }, [x17], #0x10
    ld1 { v30.4s }, [x6], #0x10
    ld1 { v27.4s }, [x11], #0x10
    ld1 { v24.4s }, [x7], #0x10
    ld1 { v21.4s }, [x14], #0x10
    ld1 { v18.4s }, [x8], #0x10
    ld1 { v15.4s }, [x13], #0x10
    ld1 { v12.4s }, [x9], #0x10
    ld1 { v9.4s }, [x17], #0x10
    tbz x5, #1, label_5
    ldr d31, [x6], #0x8
    ldr d28, [x11], #0x8
    mov x1, #0x28
    ldr d25, [x7], #0x8
    ldr d22, [x14], #0x8
    ldr d19, [x8], #0x8
    ldr d16, [x13], #0x8
    ldr d13, [x9], #0x8
    ldr d10, [x17], #0x8
    tbz x5, #0, label_10
    ld1 { v31.s }[2], [x6]
    ld1 { v28.s }[2], [x11]
    ld1 { v25.s }[2], [x7]
    ld1 { v22.s }[2], [x14]
    ld1 { v19.s }[2], [x8]
    ld1 { v16.s }[2], [x13]
    ld1 { v13.s }[2], [x9]
    ld1 { v10.s }[2], [x17]
    b label_10
KAI_ASM_LABEL(label_5)  // partial result load: partial_1_8
    mov x1, #0x20
    tbz x5, #0, label_10
    ldr s31, [x6, #0]
    ldr s28, [x11, #0]
    ldr s25, [x7, #0]
    ldr s22, [x14, #0]
    ldr s19, [x8, #0]
    ldr s16, [x13, #0]
    ldr s13, [x9, #0]
    ldr s10, [x17, #0]
    b label_10
KAI_ASM_LABEL(label_6)  // partial result load: partial_4_0
    tbz x5, #2, label_8
    ld1 { v29.4s }, [x6], #0x10
    ld1 { v26.4s }, [x11], #0x10
    ld1 { v23.4s }, [x7], #0x10
    ld1 { v20.4s }, [x14], #0x10
    ld1 { v17.4s }, [x8], #0x10
    ld1 { v14.4s }, [x13], #0x10
    ld1 { v11.4s }, [x9], #0x10
    ld1 { v8.4s }, [x17], #0x10
    tbz x5, #1, label_7
    ldr d30, [x6], #0x8
    ldr d27, [x11], #0x8
    mov x1, #0x18
    ldr d24, [x7], #0x8
    ldr d21, [x14], #0x8
    ldr d18, [x8], #0x8
    ldr d15, [x13], #0x8
    ldr d12, [x9], #0x8
    ldr d9, [x17], #0x8
    tbz x5, #0, label_10
    ld1 { v30.s }[2], [x6]
    ld1 { v27.s }[2], [x11]
    ld1 { v24.s }[2], [x7]
    ld1 { v21.s }[2], [x14]
    ld1 { v18.s }[2], [x8]
    ld1 { v15.s }[2], [x13]
    ld1 { v12.s }[2], [x9]
    ld1 { v9.s }[2], [x17]
    b label_10
KAI_ASM_LABEL(label_7)  // partial result load: partial_1_4
    mov x1, #0x10
    tbz x5, #0, label_10
    ldr s30, [x6, #0]
    ldr s27, [x11, #0]
    ldr s24, [x7, #0]
    ldr s21, [x14, #0]
    ldr s18, [x8, #0]
    ldr s15, [x13, #0]
    ldr s12, [x9, #0]
    ldr s9, [x17, #0]
    b label_10
KAI_ASM_LABEL(label_8)  // partial result load: partial_2_0
    tbz x5, #1, label_9
    ldr d29, [x6], #0x8
    ldr d26, [x11], #0x8
    mov x1, #0x8
    ldr d23, [x7], #0x8
    ldr d20, [x14], #0x8
    ldr d17, [x8], #0x8
    ldr d14, [x13], #0x8
    ldr d11, [x9], #0x8
    ldr d8, [x17], #0x8
    tbz x5, #0, label_10
    ld1 { v29.s }[2], [x6]
    ld1 { v26.s }[2], [x11]
    ld1 { v23.s }[2], [x7]
    ld1 { v20.s }[2], [x14]
    ld1 { v17.s }[2], [x8]
    ld1 { v14.s }[2], [x13]
    ld1 { v11.s }[2], [x9]
    ld1 { v8.s }[2], [x17]
    b label_10
KAI_ASM_LABEL(label_9)  // partial result load: partial_1_0
    ldr s29, [x6, #0]
    ldr s26, [x11, #0]
    mov x1, #0
    ldr s23, [x7, #0]
    ldr s20, [x14, #0]
    ldr s17, [x8, #0]
    ldr s14, [x13, #0]
    ldr s11, [x9, #0]
    ldr s8, [x17, #0]
KAI_ASM_LABEL(label_10)  // partial result load: Done
    sub x17, x17, x1
    sub x9, x9, x1
    fmul v10.4s, v10.4s, v0.4s
    sub x13, x13, x1
    sub x8, x8, x1
    fmul v9.4s, v9.4s, v0.4s
    sub x14, x14, x1
    sub x7, x7, x1
    fmul v8.4s, v8.4s, v0.4s
    sub x11, x11, x1
    sub x6, x6, x1
    fmul v13.4s, v13.4s, v0.4s
    fmul v12.4s, v12.4s, v0.4s
    fmul v11.4s, v11.4s, v0.4s
    fmul v16.4s, v16.4s, v0.4s
    fmul v15.4s, v15.4s, v0.4s
    fmul v14.4s, v14.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v22.4s, v22.4s, v0.4s
    fmul v21.4s, v21.4s, v0.4s
    fmul v20.4s, v20.4s, v0.4s
    fmul v25.4s, v25.4s, v0.4s
    fmul v24.4s, v24.4s, v0.4s
    fmul v23.4s, v23.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v27.4s, v27.4s, v0.4s
    fmul v26.4s, v26.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    b label_20
KAI_ASM_LABEL(label_11)  // no accumulate
    cbz x12, label_18
    add x1, x0, #0x94
    cmp x5, #0xc
    ld1r { v0.4s }, [x1]
    bge label_16
    tbnz x15, #31, label_15
    mov x2, x5
    orr x15, x15, #0x80000000
    mov x1, SP
    cmp x2, #0x4
    blt label_13
KAI_ASM_LABEL(label_12)  // Partial bias load: vector loop
    ld1 { v8.4s }, [x12], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    st1 { v8.4s }, [x1], #0x10
    bge label_12
KAI_ASM_LABEL(label_13)  // Partial bias load: vector loop skip
    cbz x2, label_15
KAI_ASM_LABEL(label_14)  // Partial bias load: element loop
    ldr s8, [x12], #0x4
    subs x2, x2, #0x1
    str s8, [x1], #0x4
    bgt label_14
KAI_ASM_LABEL(label_15)  // Partial bias load: read skip
    mov x1, SP
    ldr q8, [x1, #0]
    ldr q9, [x1, #0x10]
    ldr q10, [x1, #0x20]
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
    b label_17
KAI_ASM_LABEL(label_16)  // full width bias
    ldr q8, [x12, #0]
    ldr q9, [x12, #0x10]
    ldr q10, [x12, #0x20]
    add x12, x12, #0x30
    fmul v8.4s, v8.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v10.4s, v10.4s, v0.4s
KAI_ASM_LABEL(label_17)  // bias load done
    mov v11.16b, v8.16b
    mov v12.16b, v9.16b
    mov v13.16b, v10.16b
    b label_19
KAI_ASM_LABEL(label_18)  // no bias
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0
    movi v12.16b, #0
    movi v13.16b, #0
KAI_ASM_LABEL(label_19)  // init copy rows
    mov v14.16b, v8.16b
    mov v15.16b, v9.16b
    mov v16.16b, v10.16b
    mov v17.16b, v11.16b
    mov v18.16b, v12.16b
    mov v19.16b, v13.16b
    mov v20.16b, v8.16b
    mov v21.16b, v9.16b
    mov v22.16b, v10.16b
    mov v23.16b, v11.16b
    mov v24.16b, v12.16b
    mov v25.16b, v13.16b
    mov v26.16b, v8.16b
    mov v27.16b, v9.16b
    mov v28.16b, v10.16b
    mov v29.16b, v11.16b
    mov v30.16b, v12.16b
    mov v31.16b, v13.16b
KAI_ASM_LABEL(label_20)  // acc init done
    ldr q0, [x19, #0]
    ldr q1, [x19, #0x10]
    ldr q2, [x4, #0]
    ldr q3, [x4, #0x10]
    ldr q4, [x4, #0x20]
    ldr x1, [x0, #0x10]
    prfm pldl1keep, [x19, #0]
    prfm pldl1keep, [x4, #0]
    prfm pldl1keep, [x4, #0x40]
    prfm pldl1keep, [x19, #0x40]
    sub x1, x1, #0x1
    prfm pldl1keep, [x4, #0x80]
    prfm pldl1keep, [x19, #0x80]
    cmp x1, #0x4
    prfm pldl1keep, [x4, #0xc0]
    prfm pldl1keep, [x4, #0x100]
    prfm pldl1keep, [x19, #0xc0]
    prfm pldl1keep, [x4, #0x140]
    blt label_22
KAI_ASM_LABEL(label_21)  // main loop head
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    sub x1, x1, #0x4
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    cmp x1, #0x4
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    prfm pldl1keep, [x19, #0x100]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    ldr q2, [x4, #0x30]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    prfm pldl1keep, [x4, #0x180]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    prfm pldl1keep, [x4, #0x1c0]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    prfm pldl1keep, [x19, #0x140]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    ldr q3, [x4, #0x40]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    prfm pldl1keep, [x4, #0x200]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr q0, [x19, #0x20]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    ldr q1, [x19, #0x30]
    ldr q4, [x4, #0x50]
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    ldr q2, [x4, #0x60]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    ldr q3, [x4, #0x70]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr q0, [x19, #0x40]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    ldr q1, [x19, #0x50]
    ldr q4, [x4, #0x80]
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    ldr q2, [x4, #0x90]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    ldr q3, [x4, #0xa0]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr q0, [x19, #0x60]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    ldr q1, [x19, #0x70]
    ldr q4, [x4, #0xb0]
    add x19, x19, #0x80
    add x4, x4, #0xc0
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    ldr q2, [x4, #0]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    ldr q3, [x4, #0x10]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr q0, [x19, #0]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    ldr q1, [x19, #0x10]
    ldr q4, [x4, #0x20]
    bge label_21
KAI_ASM_LABEL(label_22)  // main loop skip
    add x19, x19, #0x20
    add x4, x4, #0x30
    fmla v8.4s, v2.4s, v0.s[0]
    fmla v11.4s, v2.4s, v0.s[1]
    fmla v14.4s, v2.4s, v0.s[2]
    fmla v17.4s, v2.4s, v0.s[3]
    fmla v20.4s, v2.4s, v1.s[0]
    fmla v23.4s, v2.4s, v1.s[1]
    fmla v26.4s, v2.4s, v1.s[2]
    fmla v29.4s, v2.4s, v1.s[3]
    fmla v9.4s, v3.4s, v0.s[0]
    fmla v12.4s, v3.4s, v0.s[1]
    fmla v15.4s, v3.4s, v0.s[2]
    fmla v18.4s, v3.4s, v0.s[3]
    fmla v21.4s, v3.4s, v1.s[0]
    fmla v24.4s, v3.4s, v1.s[1]
    fmla v27.4s, v3.4s, v1.s[2]
    fmla v30.4s, v3.4s, v1.s[3]
    fmla v10.4s, v4.4s, v0.s[0]
    fmla v13.4s, v4.4s, v0.s[1]
    fmla v16.4s, v4.4s, v0.s[2]
    fmla v19.4s, v4.4s, v0.s[3]
    fmla v22.4s, v4.4s, v1.s[0]
    fmla v25.4s, v4.4s, v1.s[1]
    fmla v28.4s, v4.4s, v1.s[2]
    fmla v31.4s, v4.4s, v1.s[3]
    cbz x1, label_24
KAI_ASM_LABEL(label_23)  // odd loop
    ldr q0, [x19, #0]
    ldr q1, [x19, #0x10]
    subs x1, x1, #0x1
    ldr q5, [x4, #0]
    ldr q6, [x4, #0x10]
    add x19, x19, #0x20
    ldr q7, [x4, #0x20]
    add x4, x4, #0x30
    fmla v8.4s, v5.4s, v0.s[0]
    fmla v11.4s, v5.4s, v0.s[1]
    fmla v14.4s, v5.4s, v0.s[2]
    fmla v17.4s, v5.4s, v0.s[3]
    fmla v20.4s, v5.4s, v1.s[0]
    fmla v23.4s, v5.4s, v1.s[1]
    fmla v26.4s, v5.4s, v1.s[2]
    fmla v29.4s, v5.4s, v1.s[3]
    fmla v9.4s, v6.4s, v0.s[0]
    fmla v12.4s, v6.4s, v0.s[1]
    fmla v15.4s, v6.4s, v0.s[2]
    fmla v18.4s, v6.4s, v0.s[3]
    fmla v21.4s, v6.4s, v1.s[0]
    fmla v24.4s, v6.4s, v1.s[1]
    fmla v27.4s, v6.4s, v1.s[2]
    fmla v30.4s, v6.4s, v1.s[3]
    fmla v10.4s, v7.4s, v0.s[0]
    fmla v13.4s, v7.4s, v0.s[1]
    fmla v16.4s, v7.4s, v0.s[2]
    fmla v19.4s, v7.4s, v0.s[3]
    fmla v22.4s, v7.4s, v1.s[0]
    fmla v25.4s, v7.4s, v1.s[1]
    fmla v28.4s, v7.4s, v1.s[2]
    fmla v31.4s, v7.4s, v1.s[3]
    bne label_23
KAI_ASM_LABEL(label_24)  // multiply loop done
    tbz x15, #1, label_25
    add x2, x0, #0x90
    add x1, x0, #0xac
    ld1r { v2.4s }, [x2]
    ld1r { v1.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v0.4s }, [x1]
    fmul v8.4s, v8.4s, v2.4s
    fmul v9.4s, v9.4s, v2.4s
    fmul v10.4s, v10.4s, v2.4s
    fmul v11.4s, v11.4s, v2.4s
    fmul v12.4s, v12.4s, v2.4s
    fmul v13.4s, v13.4s, v2.4s
    fmul v14.4s, v14.4s, v2.4s
    fmul v15.4s, v15.4s, v2.4s
    fmul v16.4s, v16.4s, v2.4s
    fmul v17.4s, v17.4s, v2.4s
    fmul v18.4s, v18.4s, v2.4s
    fmul v19.4s, v19.4s, v2.4s
    fmul v20.4s, v20.4s, v2.4s
    fmul v21.4s, v21.4s, v2.4s
    fmul v22.4s, v22.4s, v2.4s
    fmul v23.4s, v23.4s, v2.4s
    fmul v24.4s, v24.4s, v2.4s
    fmul v25.4s, v25.4s, v2.4s
    fmul v26.4s, v26.4s, v2.4s
    fmul v27.4s, v27.4s, v2.4s
    fmul v28.4s, v28.4s, v2.4s
    fmul v29.4s, v29.4s, v2.4s
    fmul v30.4s, v30.4s, v2.4s
    fmul v31.4s, v31.4s, v2.4s
    fmin v8.4s, v8.4s, v1.4s
    fmin v9.4s, v9.4s, v1.4s
    fmin v10.4s, v10.4s, v1.4s
    fmin v11.4s, v11.4s, v1.4s
    fmin v12.4s, v12.4s, v1.4s
    fmin v13.4s, v13.4s, v1.4s
    fmin v14.4s, v14.4s, v1.4s
    fmin v15.4s, v15.4s, v1.4s
    fmin v16.4s, v16.4s, v1.4s
    fmin v17.4s, v17.4s, v1.4s
    fmin v18.4s, v18.4s, v1.4s
    fmin v19.4s, v19.4s, v1.4s
    fmin v20.4s, v20.4s, v1.4s
    fmin v21.4s, v21.4s, v1.4s
    fmin v22.4s, v22.4s, v1.4s
    fmin v23.4s, v23.4s, v1.4s
    fmin v24.4s, v24.4s, v1.4s
    fmin v25.4s, v25.4s, v1.4s
    fmin v26.4s, v26.4s, v1.4s
    fmin v27.4s, v27.4s, v1.4s
    fmin v28.4s, v28.4s, v1.4s
    fmin v29.4s, v29.4s, v1.4s
    fmin v30.4s, v30.4s, v1.4s
    fmin v31.4s, v31.4s, v1.4s
    fmax v8.4s, v8.4s, v0.4s
    fmax v9.4s, v9.4s, v0.4s
    fmax v10.4s, v10.4s, v0.4s
    fmax v11.4s, v11.4s, v0.4s
    fmax v12.4s, v12.4s, v0.4s
    fmax v13.4s, v13.4s, v0.4s
    fmax v14.4s, v14.4s, v0.4s
    fmax v15.4s, v15.4s, v0.4s
    fmax v16.4s, v16.4s, v0.4s
    fmax v17.4s, v17.4s, v0.4s
    fmax v18.4s, v18.4s, v0.4s
    fmax v19.4s, v19.4s, v0.4s
    fmax v20.4s, v20.4s, v0.4s
    fmax v21.4s, v21.4s, v0.4s
    fmax v22.4s, v22.4s, v0.4s
    fmax v23.4s, v23.4s, v0.4s
    fmax v24.4s, v24.4s, v0.4s
    fmax v25.4s, v25.4s, v0.4s
    fmax v26.4s, v26.4s, v0.4s
    fmax v27.4s, v27.4s, v0.4s
    fmax v28.4s, v28.4s, v0.4s
    fmax v29.4s, v29.4s, v0.4s
    fmax v30.4s, v30.4s, v0.4s
    fmax v31.4s, v31.4s, v0.4s
KAI_ASM_LABEL(label_25)  // No activation
    cmp x5, #0xc
    blt label_26
    str q29, [x6, #0]
    str q30, [x6, #0x10]
    str q31, [x6, #0x20]
    add x6, x6, #0x30
    str q26, [x11, #0]
    str q27, [x11, #0x10]
    str q28, [x11, #0x20]
    add x11, x11, #0x30
    str q23, [x7, #0]
    str q24, [x7, #0x10]
    str q25, [x7, #0x20]
    add x7, x7, #0x30
    str q20, [x14, #0]
    str q21, [x14, #0x10]
    str q22, [x14, #0x20]
    add x14, x14, #0x30
    str q17, [x8, #0]
    str q18, [x8, #0x10]
    str q19, [x8, #0x20]
    add x8, x8, #0x30
    str q14, [x13, #0]
    str q15, [x13, #0x10]
    str q16, [x13, #0x20]
    add x13, x13, #0x30
    str q11, [x9, #0]
    str q12, [x9, #0x10]
    str q13, [x9, #0x20]
    add x9, x9, #0x30
    str q8, [x17, #0]
    str q9, [x17, #0x10]
    str q10, [x17, #0x20]
    add x17, x17, #0x30
    b label_33
KAI_ASM_LABEL(label_26)  // partial output
    tbz x5, #3, label_28
    st1 { v29.4s }, [x6], #0x10
    st1 { v26.4s }, [x11], #0x10
    st1 { v23.4s }, [x7], #0x10
    st1 { v20.4s }, [x14], #0x10
    st1 { v17.4s }, [x8], #0x10
    st1 { v14.4s }, [x13], #0x10
    st1 { v11.4s }, [x9], #0x10
    st1 { v8.4s }, [x17], #0x10
    st1 { v30.4s }, [x6], #0x10
    st1 { v27.4s }, [x11], #0x10
    st1 { v24.4s }, [x7], #0x10
    st1 { v21.4s }, [x14], #0x10
    st1 { v18.4s }, [x8], #0x10
    st1 { v15.4s }, [x13], #0x10
    st1 { v12.4s }, [x9], #0x10
    st1 { v9.4s }, [x17], #0x10
    tbz x5, #1, label_27
    str d31, [x6], #0x8
    str d28, [x11], #0x8
    str d25, [x7], #0x8
    str d22, [x14], #0x8
    str d19, [x8], #0x8
    str d16, [x13], #0x8
    str d13, [x9], #0x8
    str d10, [x17], #0x8
    tbz x5, #0, label_32
    st1 { v31.s }[2], [x6]
    st1 { v28.s }[2], [x11]
    st1 { v25.s }[2], [x7]
    st1 { v22.s }[2], [x14]
    st1 { v19.s }[2], [x8]
    st1 { v16.s }[2], [x13]
    st1 { v13.s }[2], [x9]
    st1 { v10.s }[2], [x17]
    b label_32
KAI_ASM_LABEL(label_27)  // partial result store: partial_1_8
    tbz x5, #0, label_32
    str s31, [x6, #0]
    str s28, [x11, #0]
    str s25, [x7, #0]
    str s22, [x14, #0]
    str s19, [x8, #0]
    str s16, [x13, #0]
    str s13, [x9, #0]
    str s10, [x17, #0]
    b label_32
KAI_ASM_LABEL(label_28)  // partial result store: partial_4_0
    tbz x5, #2, label_30
    st1 { v29.4s }, [x6], #0x10
    st1 { v26.4s }, [x11], #0x10
    st1 { v23.4s }, [x7], #0x10
    st1 { v20.4s }, [x14], #0x10
    st1 { v17.4s }, [x8], #0x10
    st1 { v14.4s }, [x13], #0x10
    st1 { v11.4s }, [x9], #0x10
    st1 { v8.4s }, [x17], #0x10
    tbz x5, #1, label_29
    str d30, [x6], #0x8
    str d27, [x11], #0x8
    str d24, [x7], #0x8
    str d21, [x14], #0x8
    str d18, [x8], #0x8
    str d15, [x13], #0x8
    str d12, [x9], #0x8
    str d9, [x17], #0x8
    tbz x5, #0, label_32
    st1 { v30.s }[2], [x6]
    st1 { v27.s }[2], [x11]
    st1 { v24.s }[2], [x7]
    st1 { v21.s }[2], [x14]
    st1 { v18.s }[2], [x8]
    st1 { v15.s }[2], [x13]
    st1 { v12.s }[2], [x9]
    st1 { v9.s }[2], [x17]
    b label_32
KAI_ASM_LABEL(label_29)  // partial result store: partial_1_4
    tbz x5, #0, label_32
    str s30, [x6, #0]
    str s27, [x11, #0]
    str s24, [x7, #0]
    str s21, [x14, #0]
    str s18, [x8, #0]
    str s15, [x13, #0]
    str s12, [x9, #0]
    str s9, [x17, #0]
    b label_32
KAI_ASM_LABEL(label_30)  // partial result store: partial_2_0
    tbz x5, #1, label_31
    str d29, [x6], #0x8
    str d26, [x11], #0x8
    str d23, [x7], #0x8
    str d20, [x14], #0x8
    str d17, [x8], #0x8
    str d14, [x13], #0x8
    str d11, [x9], #0x8
    str d8, [x17], #0x8
    tbz x5, #0, label_32
    st1 { v29.s }[2], [x6]
    st1 { v26.s }[2], [x11]
    st1 { v23.s }[2], [x7]
    st1 { v20.s }[2], [x14]
    st1 { v17.s }[2], [x8]
    st1 { v14.s }[2], [x13]
    st1 { v11.s }[2], [x9]
    st1 { v8.s }[2], [x17]
    b label_32
KAI_ASM_LABEL(label_31)  // partial result store: partial_1_0
    str s29, [x6, #0]
    str s26, [x11, #0]
    str s23, [x7, #0]
    str s20, [x14, #0]
    str s17, [x8, #0]
    str s14, [x13, #0]
    str s11, [x9, #0]
    str s8, [x17, #0]
KAI_ASM_LABEL(label_32)  // partial result store: Done
KAI_ASM_LABEL(label_33)  // store done
    subs x5, x5, #0xc
    bgt label_3
    subs x20, x20, #0x8
    mov x17, x10
    bgt label_1
    add SP, SP, #0x30
KAI_ASM_LABEL(label_34)  // Exit
    ldp d8, d9, [sp, 16]
    ldp d10, d11, [sp, 32]
    ldp d12, d13, [sp, 48]
    ldp d14, d15, [sp, 64]
    ldp x19, x20, [sp], 80
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_interleaved_nomerge_fp32_mla_8x12_x1)

    KAI_ASM_END
