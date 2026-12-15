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

    KAI_ASM_CODE(a64_interleaved_nomerge_fp32_mla_8x12_a55)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_interleaved_nomerge_fp32_mla_8x12_a55)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_interleaved_nomerge_fp32_mla_8x12_a55)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_interleaved_nomerge_fp32_mla_8x12_a55)
    stp x19, x20, [sp, -128]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    str x25, [sp, 48]
    stp d8, d9, [sp, 56]
    stp d10, d11, [sp, 72]
    stp d12, d13, [sp, 88]
    stp d14, d15, [sp, 104]
    ldr x25, [x0, #0]
    ldr x24, [x0, #0x20]
    ldr x23, [x0, #0x50]
    ldr x22, [x0, #0x58]
    cbz x25, label_34
    ldr x1, [x0, #0x40]
    mov x7, #0xff800000
    ldr w6, [x0, #0x94]
    mov x5, #0x7f800000
    ldr w3, [x0, #0xa8]
    mov x4, #0x3f800000
    cmp x1, #0
    ldr w2, [x0, #0xac]
    csel x6, x6, XZR, EQ
    ldr w1, [x0, #0x90]
    sub SP, SP, #0x30
    tst w6, #0x7fffffff
    cset x21, NE
    cmp x3, x7
    cset x3, NE
    cmp x2, x5
    cset x2, NE
    cmp x1, x4
    cset x1, NE
    orr x21, x21, x3, LSL #1
    orr x21, x21, x2, LSL #1
    orr x21, x21, x1, LSL #1
KAI_ASM_LABEL(label_1)  // Height loop
    add x20, x23, x22, LSL #2
    add x19, x23, x22, LSL #1
    add x17, x20, x22, LSL #1
    cmp x25, #0x8
    ldr x16, [x0, #0x40]
    add x15, x23, x22, LSL #3
    add x14, x23, x22
    add x13, x19, x22
    add x12, x20, x22
    add x11, x17, x22
    bge label_2
    cmp x25, #0x2
    mov x11, x23
    csel x14, x14, x23, GE
    csel x19, x19, x23, GT
    cmp x25, #0x4
    csel x13, x13, x23, GE
    csel x20, x20, x23, GT
    cmp x25, #0x6
    csel x12, x12, x23, GE
    csel x17, x17, x23, GT
KAI_ASM_LABEL(label_2)  // all rows valid
    ldr x10, [x0, #0x8]
    mov x9, x24
    ldr x8, [x0, #0x30]
KAI_ASM_LABEL(label_3)  // Width loop
    mov x24, x9
    tbz x21, #0, label_11
    add x1, x0, #0x94
    cmp x10, #0xc
    ld1r { v0.4s }, [x1]
    blt label_4
    ldr q8, [x23, #0]
    ldr q9, [x23, #0x10]
    ldr q10, [x23, #0x20]
    ldr q11, [x14, #0]
    fmul v8.4s, v8.4s, v0.4s
    ldr q12, [x14, #0x10]
    fmul v9.4s, v9.4s, v0.4s
    ldr q13, [x14, #0x20]
    fmul v10.4s, v10.4s, v0.4s
    ldr q14, [x19, #0]
    fmul v11.4s, v11.4s, v0.4s
    ldr q15, [x19, #0x10]
    fmul v12.4s, v12.4s, v0.4s
    ldr q16, [x19, #0x20]
    fmul v13.4s, v13.4s, v0.4s
    ldr q17, [x13, #0]
    fmul v14.4s, v14.4s, v0.4s
    ldr q18, [x13, #0x10]
    fmul v15.4s, v15.4s, v0.4s
    ldr q19, [x13, #0x20]
    fmul v16.4s, v16.4s, v0.4s
    ldr q20, [x20, #0]
    fmul v17.4s, v17.4s, v0.4s
    ldr q21, [x20, #0x10]
    fmul v18.4s, v18.4s, v0.4s
    ldr q22, [x20, #0x20]
    fmul v19.4s, v19.4s, v0.4s
    ldr q23, [x12, #0]
    fmul v20.4s, v20.4s, v0.4s
    ldr q24, [x12, #0x10]
    fmul v21.4s, v21.4s, v0.4s
    ldr q25, [x12, #0x20]
    fmul v22.4s, v22.4s, v0.4s
    ldr q26, [x17, #0]
    fmul v23.4s, v23.4s, v0.4s
    ldr q27, [x17, #0x10]
    fmul v24.4s, v24.4s, v0.4s
    ldr q28, [x17, #0x20]
    fmul v25.4s, v25.4s, v0.4s
    ldr q29, [x11, #0]
    fmul v26.4s, v26.4s, v0.4s
    ldr q30, [x11, #0x10]
    fmul v27.4s, v27.4s, v0.4s
    ldr q31, [x11, #0x20]
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v0.4s
    fmul v30.4s, v30.4s, v0.4s
    fmul v31.4s, v31.4s, v0.4s
    b label_20
KAI_ASM_LABEL(label_4)  // partial input
    tbz x10, #3, label_6
    ld1 { v29.4s }, [x11], #0x10
    ld1 { v26.4s }, [x17], #0x10
    ld1 { v23.4s }, [x12], #0x10
    ld1 { v20.4s }, [x20], #0x10
    ld1 { v17.4s }, [x13], #0x10
    ld1 { v14.4s }, [x19], #0x10
    ld1 { v11.4s }, [x14], #0x10
    ld1 { v8.4s }, [x23], #0x10
    ld1 { v30.4s }, [x11], #0x10
    ld1 { v27.4s }, [x17], #0x10
    ld1 { v24.4s }, [x12], #0x10
    ld1 { v21.4s }, [x20], #0x10
    ld1 { v18.4s }, [x13], #0x10
    ld1 { v15.4s }, [x19], #0x10
    ld1 { v12.4s }, [x14], #0x10
    ld1 { v9.4s }, [x23], #0x10
    tbz x10, #1, label_5
    ldr d31, [x11], #0x8
    mov x1, #0x28
    ldr d28, [x17], #0x8
    ldr d25, [x12], #0x8
    ldr d22, [x20], #0x8
    ldr d19, [x13], #0x8
    ldr d16, [x19], #0x8
    ldr d13, [x14], #0x8
    ldr d10, [x23], #0x8
    tbz x10, #0, label_10
    ld1 { v31.s }[2], [x11]
    ld1 { v28.s }[2], [x17]
    ld1 { v25.s }[2], [x12]
    ld1 { v22.s }[2], [x20]
    ld1 { v19.s }[2], [x13]
    ld1 { v16.s }[2], [x19]
    ld1 { v13.s }[2], [x14]
    ld1 { v10.s }[2], [x23]
    b label_10
KAI_ASM_LABEL(label_5)  // partial result load: partial_1_8
    mov x1, #0x20
    tbz x10, #0, label_10
    ldr s31, [x11, #0]
    ldr s28, [x17, #0]
    ldr s25, [x12, #0]
    ldr s22, [x20, #0]
    ldr s19, [x13, #0]
    ldr s16, [x19, #0]
    ldr s13, [x14, #0]
    ldr s10, [x23, #0]
    b label_10
KAI_ASM_LABEL(label_6)  // partial result load: partial_4_0
    tbz x10, #2, label_8
    ld1 { v29.4s }, [x11], #0x10
    ld1 { v26.4s }, [x17], #0x10
    ld1 { v23.4s }, [x12], #0x10
    ld1 { v20.4s }, [x20], #0x10
    ld1 { v17.4s }, [x13], #0x10
    ld1 { v14.4s }, [x19], #0x10
    ld1 { v11.4s }, [x14], #0x10
    ld1 { v8.4s }, [x23], #0x10
    tbz x10, #1, label_7
    ldr d30, [x11], #0x8
    mov x1, #0x18
    ldr d27, [x17], #0x8
    ldr d24, [x12], #0x8
    ldr d21, [x20], #0x8
    ldr d18, [x13], #0x8
    ldr d15, [x19], #0x8
    ldr d12, [x14], #0x8
    ldr d9, [x23], #0x8
    tbz x10, #0, label_10
    ld1 { v30.s }[2], [x11]
    ld1 { v27.s }[2], [x17]
    ld1 { v24.s }[2], [x12]
    ld1 { v21.s }[2], [x20]
    ld1 { v18.s }[2], [x13]
    ld1 { v15.s }[2], [x19]
    ld1 { v12.s }[2], [x14]
    ld1 { v9.s }[2], [x23]
    b label_10
KAI_ASM_LABEL(label_7)  // partial result load: partial_1_4
    mov x1, #0x10
    tbz x10, #0, label_10
    ldr s30, [x11, #0]
    ldr s27, [x17, #0]
    ldr s24, [x12, #0]
    ldr s21, [x20, #0]
    ldr s18, [x13, #0]
    ldr s15, [x19, #0]
    ldr s12, [x14, #0]
    ldr s9, [x23, #0]
    b label_10
KAI_ASM_LABEL(label_8)  // partial result load: partial_2_0
    tbz x10, #1, label_9
    ldr d29, [x11], #0x8
    mov x1, #0x8
    ldr d26, [x17], #0x8
    ldr d23, [x12], #0x8
    ldr d20, [x20], #0x8
    ldr d17, [x13], #0x8
    ldr d14, [x19], #0x8
    ldr d11, [x14], #0x8
    ldr d8, [x23], #0x8
    tbz x10, #0, label_10
    ld1 { v29.s }[2], [x11]
    ld1 { v26.s }[2], [x17]
    ld1 { v23.s }[2], [x12]
    ld1 { v20.s }[2], [x20]
    ld1 { v17.s }[2], [x13]
    ld1 { v14.s }[2], [x19]
    ld1 { v11.s }[2], [x14]
    ld1 { v8.s }[2], [x23]
    b label_10
KAI_ASM_LABEL(label_9)  // partial result load: partial_1_0
    ldr s29, [x11, #0]
    mov x1, #0
    ldr s26, [x17, #0]
    ldr s23, [x12, #0]
    ldr s20, [x20, #0]
    ldr s17, [x13, #0]
    ldr s14, [x19, #0]
    ldr s11, [x14, #0]
    ldr s8, [x23, #0]
KAI_ASM_LABEL(label_10)  // partial result load: Done
    sub x23, x23, x1
    sub x14, x14, x1
    sub x19, x19, x1
    sub x13, x13, x1
    sub x20, x20, x1
    sub x12, x12, x1
    sub x17, x17, x1
    sub x11, x11, x1
    fmul v10.4s, v10.4s, v0.4s
    fmul v9.4s, v9.4s, v0.4s
    fmul v8.4s, v8.4s, v0.4s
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
    cbz x16, label_18
    add x1, x0, #0x94
    cmp x10, #0xc
    ld1r { v0.4s }, [x1]
    bge label_16
    tbnz x21, #31, label_15
    mov x2, x10
    orr x21, x21, #0x80000000
    mov x1, SP
    cmp x2, #0x4
    blt label_13
KAI_ASM_LABEL(label_12)  // Partial bias load: vector loop
    ld1 { v8.4s }, [x16], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    st1 { v8.4s }, [x1], #0x10
    bge label_12
KAI_ASM_LABEL(label_13)  // Partial bias load: vector loop skip
    cbz x2, label_15
KAI_ASM_LABEL(label_14)  // Partial bias load: element loop
    ldr s8, [x16], #0x4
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
    ldr q8, [x16, #0]
    ldr q9, [x16, #0x10]
    ldr q10, [x16, #0x20]
    add x16, x16, #0x30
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
    ldr q0, [x24, #0]
    ldr q1, [x24, #0x10]
    ldr q4, [x8, #0]
    ldr q5, [x8, #0x10]
    ldr q6, [x8, #0x20]
    ldr x7, [x0, #0x10]
    prfm pldl1keep, [x24, #0]
    prfm pldl1keep, [x8, #0]
    sub x7, x7, #0x1
    prfm pldl1keep, [x8, #0x40]
    cmp x7, #0x4
    prfm pldl1keep, [x24, #0x40]
    prfm pldl1keep, [x8, #0x80]
    prfm pldl1keep, [x24, #0x80]
    prfm pldl1keep, [x8, #0xc0]
    prfm pldl1keep, [x8, #0x100]
    prfm pldl1keep, [x24, #0xc0]
    prfm pldl1keep, [x8, #0x140]
    blt label_22
KAI_ASM_LABEL(label_21)  // main loop head
    ldr d2, [x24, #0x20]
    fmla v8.4s, v4.4s, v0.s[0]
    ldr d3, [x24, #0x30]
    fmla v11.4s, v4.4s, v0.s[1]
    ldr d7, [x8, #0x30]
    fmla v14.4s, v4.4s, v0.s[2]
    ldr x4, [x24, #0x28]
    fmla v17.4s, v4.4s, v0.s[3]
    ldr x3, [x24, #0x38]
    fmla v20.4s, v4.4s, v1.s[0]
    ldr x2, [x8, #0x38]
    fmla v23.4s, v4.4s, v1.s[1]
    fmla v26.4s, v4.4s, v1.s[2]
    ldr x1, [x8, #0x48]
    fmla v29.4s, v4.4s, v1.s[3]
    ldr d4, [x8, #0x40]
    fmla v9.4s, v5.4s, v0.s[0]
    mov v2.d[1], x4
    fmla v12.4s, v5.4s, v0.s[1]
    mov v3.d[1], x3
    fmla v15.4s, v5.4s, v0.s[2]
    mov v7.d[1], x2
    fmla v18.4s, v5.4s, v0.s[3]
    mov v4.d[1], x1
    fmla v21.4s, v5.4s, v1.s[0]
    ldr x4, [x8, #0x58]
    fmla v24.4s, v5.4s, v1.s[1]
    ldr x3, [x24, #0x48]
    fmla v27.4s, v5.4s, v1.s[2]
    ldr x2, [x24, #0x58]
    fmla v30.4s, v5.4s, v1.s[3]
    ldr d5, [x8, #0x50]
    fmla v10.4s, v6.4s, v0.s[0]
    ldr x1, [x8, #0x68]
    fmla v13.4s, v6.4s, v0.s[1]
    ldr x6, [x8, #0x78]
    fmla v16.4s, v6.4s, v0.s[2]
    mov v5.d[1], x4
    fmla v19.4s, v6.4s, v0.s[3]
    ldr d0, [x24, #0x40]
    fmla v22.4s, v6.4s, v1.s[0]
    ldr x5, [x8, #0x88]
    fmla v25.4s, v6.4s, v1.s[1]
    ldr x4, [x24, #0x68]
    fmla v28.4s, v6.4s, v1.s[2]
    mov v0.d[1], x3
    fmla v31.4s, v6.4s, v1.s[3]
    ldr d1, [x24, #0x50]
    ldr d6, [x8, #0x60]
    fmla v8.4s, v7.4s, v2.s[0]
    fmla v11.4s, v7.4s, v2.s[1]
    ldr x3, [x24, #0x78]
    fmla v14.4s, v7.4s, v2.s[2]
    mov v1.d[1], x2
    fmla v17.4s, v7.4s, v2.s[3]
    mov v6.d[1], x1
    fmla v20.4s, v7.4s, v3.s[0]
    ldr x2, [x8, #0x98]
    fmla v23.4s, v7.4s, v3.s[1]
    ldr x1, [x8, #0xa8]
    fmla v26.4s, v7.4s, v3.s[2]
    prfm pldl1keep, [x24, #0x100]
    fmla v29.4s, v7.4s, v3.s[3]
    ldr d7, [x8, #0x70]
    fmla v9.4s, v4.4s, v2.s[0]
    prfm pldl1keep, [x8, #0x180]
    fmla v12.4s, v4.4s, v2.s[1]
    prfm pldl1keep, [x8, #0x1c0]
    fmla v15.4s, v4.4s, v2.s[2]
    mov v7.d[1], x6
    fmla v18.4s, v4.4s, v2.s[3]
    ldr x6, [x8, #0xb8]
    fmla v21.4s, v4.4s, v3.s[0]
    prfm pldl1keep, [x24, #0x140]
    fmla v24.4s, v4.4s, v3.s[1]
    prfm pldl1keep, [x8, #0x200]
    fmla v27.4s, v4.4s, v3.s[2]
    sub x7, x7, #0x4
    fmla v30.4s, v4.4s, v3.s[3]
    ldr d4, [x8, #0x80]
    fmla v10.4s, v5.4s, v2.s[0]
    cmp x7, #0x4
    fmla v13.4s, v5.4s, v2.s[1]
    fmla v16.4s, v5.4s, v2.s[2]
    mov v4.d[1], x5
    fmla v19.4s, v5.4s, v2.s[3]
    ldr d2, [x24, #0x60]
    fmla v22.4s, v5.4s, v3.s[0]
    fmla v25.4s, v5.4s, v3.s[1]
    fmla v28.4s, v5.4s, v3.s[2]
    mov v2.d[1], x4
    fmla v31.4s, v5.4s, v3.s[3]
    ldr d3, [x24, #0x70]
    ldr d5, [x8, #0x90]
    fmla v8.4s, v6.4s, v0.s[0]
    fmla v11.4s, v6.4s, v0.s[1]
    add x24, x24, #0x80
    fmla v14.4s, v6.4s, v0.s[2]
    mov v3.d[1], x3
    fmla v17.4s, v6.4s, v0.s[3]
    mov v5.d[1], x2
    fmla v20.4s, v6.4s, v1.s[0]
    ldr x5, [x24, #0x8]
    fmla v23.4s, v6.4s, v1.s[1]
    ldr x4, [x24, #0x18]
    fmla v26.4s, v6.4s, v1.s[2]
    fmla v29.4s, v6.4s, v1.s[3]
    ldr d6, [x8, #0xa0]
    fmla v9.4s, v7.4s, v0.s[0]
    fmla v12.4s, v7.4s, v0.s[1]
    fmla v15.4s, v7.4s, v0.s[2]
    mov v6.d[1], x1
    fmla v18.4s, v7.4s, v0.s[3]
    fmla v21.4s, v7.4s, v1.s[0]
    fmla v24.4s, v7.4s, v1.s[1]
    fmla v27.4s, v7.4s, v1.s[2]
    fmla v30.4s, v7.4s, v1.s[3]
    ldr d7, [x8, #0xb0]
    fmla v10.4s, v4.4s, v0.s[0]
    add x8, x8, #0xc0
    fmla v13.4s, v4.4s, v0.s[1]
    ldr x3, [x8, #0x8]
    fmla v16.4s, v4.4s, v0.s[2]
    ldr x2, [x8, #0x18]
    fmla v19.4s, v4.4s, v0.s[3]
    ldr d0, [x24, #0]
    fmla v22.4s, v4.4s, v1.s[0]
    ldr x1, [x8, #0x28]
    fmla v25.4s, v4.4s, v1.s[1]
    mov v7.d[1], x6
    fmla v28.4s, v4.4s, v1.s[2]
    mov v0.d[1], x5
    fmla v31.4s, v4.4s, v1.s[3]
    ldr d1, [x24, #0x10]
    ldr d4, [x8, #0]
    fmla v8.4s, v5.4s, v2.s[0]
    fmla v11.4s, v5.4s, v2.s[1]
    fmla v14.4s, v5.4s, v2.s[2]
    mov v1.d[1], x4
    fmla v17.4s, v5.4s, v2.s[3]
    mov v4.d[1], x3
    fmla v20.4s, v5.4s, v3.s[0]
    fmla v23.4s, v5.4s, v3.s[1]
    fmla v26.4s, v5.4s, v3.s[2]
    fmla v29.4s, v5.4s, v3.s[3]
    ldr d5, [x8, #0x10]
    fmla v9.4s, v6.4s, v2.s[0]
    fmla v12.4s, v6.4s, v2.s[1]
    fmla v15.4s, v6.4s, v2.s[2]
    mov v5.d[1], x2
    fmla v18.4s, v6.4s, v2.s[3]
    fmla v21.4s, v6.4s, v3.s[0]
    fmla v24.4s, v6.4s, v3.s[1]
    fmla v27.4s, v6.4s, v3.s[2]
    fmla v30.4s, v6.4s, v3.s[3]
    ldr d6, [x8, #0x20]
    fmla v10.4s, v7.4s, v2.s[0]
    fmla v13.4s, v7.4s, v2.s[1]
    mov v6.d[1], x1
    fmla v16.4s, v7.4s, v2.s[2]
    fmla v19.4s, v7.4s, v2.s[3]
    fmla v22.4s, v7.4s, v3.s[0]
    fmla v25.4s, v7.4s, v3.s[1]
    fmla v28.4s, v7.4s, v3.s[2]
    fmla v31.4s, v7.4s, v3.s[3]
    bge label_21
KAI_ASM_LABEL(label_22)  // main loop skip
    add x24, x24, #0x20
    add x8, x8, #0x30
    fmla v8.4s, v4.4s, v0.s[0]
    fmla v11.4s, v4.4s, v0.s[1]
    fmla v14.4s, v4.4s, v0.s[2]
    fmla v17.4s, v4.4s, v0.s[3]
    fmla v20.4s, v4.4s, v1.s[0]
    fmla v23.4s, v4.4s, v1.s[1]
    fmla v26.4s, v4.4s, v1.s[2]
    fmla v29.4s, v4.4s, v1.s[3]
    fmla v9.4s, v5.4s, v0.s[0]
    fmla v12.4s, v5.4s, v0.s[1]
    fmla v15.4s, v5.4s, v0.s[2]
    fmla v18.4s, v5.4s, v0.s[3]
    fmla v21.4s, v5.4s, v1.s[0]
    fmla v24.4s, v5.4s, v1.s[1]
    fmla v27.4s, v5.4s, v1.s[2]
    fmla v30.4s, v5.4s, v1.s[3]
    fmla v10.4s, v6.4s, v0.s[0]
    fmla v13.4s, v6.4s, v0.s[1]
    fmla v16.4s, v6.4s, v0.s[2]
    fmla v19.4s, v6.4s, v0.s[3]
    fmla v22.4s, v6.4s, v1.s[0]
    fmla v25.4s, v6.4s, v1.s[1]
    fmla v28.4s, v6.4s, v1.s[2]
    fmla v31.4s, v6.4s, v1.s[3]
    cbz x7, label_24
KAI_ASM_LABEL(label_23)  // odd loop
    ldr q0, [x24, #0]
    subs x7, x7, #0x1
    ldr q1, [x24, #0x10]
    add x24, x24, #0x20
    ldr q7, [x8, #0]
    ldr q4, [x8, #0x10]
    ldr q5, [x8, #0x20]
    add x8, x8, #0x30
    fmla v8.4s, v7.4s, v0.s[0]
    fmla v11.4s, v7.4s, v0.s[1]
    fmla v14.4s, v7.4s, v0.s[2]
    fmla v17.4s, v7.4s, v0.s[3]
    fmla v20.4s, v7.4s, v1.s[0]
    fmla v23.4s, v7.4s, v1.s[1]
    fmla v26.4s, v7.4s, v1.s[2]
    fmla v29.4s, v7.4s, v1.s[3]
    fmla v9.4s, v4.4s, v0.s[0]
    fmla v12.4s, v4.4s, v0.s[1]
    fmla v15.4s, v4.4s, v0.s[2]
    fmla v18.4s, v4.4s, v0.s[3]
    fmla v21.4s, v4.4s, v1.s[0]
    fmla v24.4s, v4.4s, v1.s[1]
    fmla v27.4s, v4.4s, v1.s[2]
    fmla v30.4s, v4.4s, v1.s[3]
    fmla v10.4s, v5.4s, v0.s[0]
    fmla v13.4s, v5.4s, v0.s[1]
    fmla v16.4s, v5.4s, v0.s[2]
    fmla v19.4s, v5.4s, v0.s[3]
    fmla v22.4s, v5.4s, v1.s[0]
    fmla v25.4s, v5.4s, v1.s[1]
    fmla v28.4s, v5.4s, v1.s[2]
    fmla v31.4s, v5.4s, v1.s[3]
    bne label_23
KAI_ASM_LABEL(label_24)  // multiply loop done
    tbz x21, #1, label_25
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v2.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v1.4s }, [x2]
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
    cmp x10, #0xc
    blt label_26
    str q29, [x11, #0]
    str q30, [x11, #0x10]
    str q31, [x11, #0x20]
    add x11, x11, #0x30
    str q26, [x17, #0]
    str q27, [x17, #0x10]
    str q28, [x17, #0x20]
    add x17, x17, #0x30
    str q23, [x12, #0]
    str q24, [x12, #0x10]
    str q25, [x12, #0x20]
    add x12, x12, #0x30
    str q20, [x20, #0]
    str q21, [x20, #0x10]
    str q22, [x20, #0x20]
    add x20, x20, #0x30
    str q17, [x13, #0]
    str q18, [x13, #0x10]
    str q19, [x13, #0x20]
    add x13, x13, #0x30
    str q14, [x19, #0]
    str q15, [x19, #0x10]
    str q16, [x19, #0x20]
    add x19, x19, #0x30
    str q11, [x14, #0]
    str q12, [x14, #0x10]
    str q13, [x14, #0x20]
    add x14, x14, #0x30
    str q8, [x23, #0]
    str q9, [x23, #0x10]
    str q10, [x23, #0x20]
    add x23, x23, #0x30
    b label_33
KAI_ASM_LABEL(label_26)  // partial output
    tbz x10, #3, label_28
    st1 { v29.4s }, [x11], #0x10
    st1 { v26.4s }, [x17], #0x10
    st1 { v23.4s }, [x12], #0x10
    st1 { v20.4s }, [x20], #0x10
    st1 { v17.4s }, [x13], #0x10
    st1 { v14.4s }, [x19], #0x10
    st1 { v11.4s }, [x14], #0x10
    st1 { v8.4s }, [x23], #0x10
    st1 { v30.4s }, [x11], #0x10
    st1 { v27.4s }, [x17], #0x10
    st1 { v24.4s }, [x12], #0x10
    st1 { v21.4s }, [x20], #0x10
    st1 { v18.4s }, [x13], #0x10
    st1 { v15.4s }, [x19], #0x10
    st1 { v12.4s }, [x14], #0x10
    st1 { v9.4s }, [x23], #0x10
    tbz x10, #1, label_27
    str d31, [x11], #0x8
    str d28, [x17], #0x8
    str d25, [x12], #0x8
    str d22, [x20], #0x8
    str d19, [x13], #0x8
    str d16, [x19], #0x8
    str d13, [x14], #0x8
    str d10, [x23], #0x8
    tbz x10, #0, label_32
    st1 { v31.s }[2], [x11]
    st1 { v28.s }[2], [x17]
    st1 { v25.s }[2], [x12]
    st1 { v22.s }[2], [x20]
    st1 { v19.s }[2], [x13]
    st1 { v16.s }[2], [x19]
    st1 { v13.s }[2], [x14]
    st1 { v10.s }[2], [x23]
    b label_32
KAI_ASM_LABEL(label_27)  // partial result store: partial_1_8
    tbz x10, #0, label_32
    str s31, [x11, #0]
    str s28, [x17, #0]
    str s25, [x12, #0]
    str s22, [x20, #0]
    str s19, [x13, #0]
    str s16, [x19, #0]
    str s13, [x14, #0]
    str s10, [x23, #0]
    b label_32
KAI_ASM_LABEL(label_28)  // partial result store: partial_4_0
    tbz x10, #2, label_30
    st1 { v29.4s }, [x11], #0x10
    st1 { v26.4s }, [x17], #0x10
    st1 { v23.4s }, [x12], #0x10
    st1 { v20.4s }, [x20], #0x10
    st1 { v17.4s }, [x13], #0x10
    st1 { v14.4s }, [x19], #0x10
    st1 { v11.4s }, [x14], #0x10
    st1 { v8.4s }, [x23], #0x10
    tbz x10, #1, label_29
    str d30, [x11], #0x8
    str d27, [x17], #0x8
    str d24, [x12], #0x8
    str d21, [x20], #0x8
    str d18, [x13], #0x8
    str d15, [x19], #0x8
    str d12, [x14], #0x8
    str d9, [x23], #0x8
    tbz x10, #0, label_32
    st1 { v30.s }[2], [x11]
    st1 { v27.s }[2], [x17]
    st1 { v24.s }[2], [x12]
    st1 { v21.s }[2], [x20]
    st1 { v18.s }[2], [x13]
    st1 { v15.s }[2], [x19]
    st1 { v12.s }[2], [x14]
    st1 { v9.s }[2], [x23]
    b label_32
KAI_ASM_LABEL(label_29)  // partial result store: partial_1_4
    tbz x10, #0, label_32
    str s30, [x11, #0]
    str s27, [x17, #0]
    str s24, [x12, #0]
    str s21, [x20, #0]
    str s18, [x13, #0]
    str s15, [x19, #0]
    str s12, [x14, #0]
    str s9, [x23, #0]
    b label_32
KAI_ASM_LABEL(label_30)  // partial result store: partial_2_0
    tbz x10, #1, label_31
    str d29, [x11], #0x8
    str d26, [x17], #0x8
    str d23, [x12], #0x8
    str d20, [x20], #0x8
    str d17, [x13], #0x8
    str d14, [x19], #0x8
    str d11, [x14], #0x8
    str d8, [x23], #0x8
    tbz x10, #0, label_32
    st1 { v29.s }[2], [x11]
    st1 { v26.s }[2], [x17]
    st1 { v23.s }[2], [x12]
    st1 { v20.s }[2], [x20]
    st1 { v17.s }[2], [x13]
    st1 { v14.s }[2], [x19]
    st1 { v11.s }[2], [x14]
    st1 { v8.s }[2], [x23]
    b label_32
KAI_ASM_LABEL(label_31)  // partial result store: partial_1_0
    str s29, [x11, #0]
    str s26, [x17, #0]
    str s23, [x12, #0]
    str s20, [x20, #0]
    str s17, [x13, #0]
    str s14, [x19, #0]
    str s11, [x14, #0]
    str s8, [x23, #0]
KAI_ASM_LABEL(label_32)  // partial result store: Done
KAI_ASM_LABEL(label_33)  // store done
    subs x10, x10, #0xc
    bgt label_3
    subs x25, x25, #0x8
    mov x23, x15
    bgt label_1
    add SP, SP, #0x30
KAI_ASM_LABEL(label_34)  // Exit
    ldp x21, x22, [sp, 16]
    ldp x23, x24, [sp, 32]
    ldr x25, [sp, 48]
    ldp d8, d9, [sp, 56]
    ldp d10, d11, [sp, 72]
    ldp d12, d13, [sp, 88]
    ldp d14, d15, [sp, 104]
    ldp x19, x20, [sp], 128
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_interleaved_nomerge_fp32_mla_8x12_a55)

    KAI_ASM_END
