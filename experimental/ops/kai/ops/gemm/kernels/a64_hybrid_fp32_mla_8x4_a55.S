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

    KAI_ASM_CODE(a64_hybrid_fp32_mla_8x4_a55)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_hybrid_fp32_mla_8x4_a55)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_hybrid_fp32_mla_8x4_a55)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_hybrid_fp32_mla_8x4_a55)
    stp x19, x20, [sp, -144]!
    stp x21, x22, [sp, 16]
    stp x23, x24, [sp, 32]
    stp x25, x26, [sp, 48]
    stp x27, x28, [sp, 64]
    stp x29, x30, [sp, 80]
    stp d8, d9, [sp, 96]
    stp d10, d11, [sp, 112]
    str d12, [sp, 128]
    mov x8, #0xff800000
    mov x7, #0x7f800000
    mov x6, #0x3f800000
    sub SP, SP, #0x10
    mov x30, #0
    ldr x2, [x0, #0x40]
    ldr w5, [x0, #0x94]
    ldr w1, [x0, #0xa8]
    cmp x2, #0
    ldr w3, [x0, #0xac]
    csel x5, x5, XZR, EQ
    ldr w2, [x0, #0x90]
    ldr x4, [x0, #0x18]
    ldr x29, [x0, #0]
    tst w5, #0x7fffffff
    cset x28, NE
    cmp x1, x8
    cset x1, NE
    cmp x3, x7
    cset x3, NE
    cmp x2, x6
    cset x2, NE
    cmp x4, #0
    orr x28, x28, x1, LSL #1
    cset x1, NE
    orr x28, x28, x3, LSL #1
    orr x28, x28, x2, LSL #1
    orr x28, x28, x1, LSL #3
KAI_ASM_LABEL(label_1)  // Row loop
    sub x1, x29, x30
    cmp x1, #0x8
    bge label_211
    cmp x1, #0x6
    bgt label_181
    beq label_151
    cmp x1, #0x4
    bgt label_121
    beq label_91
    cmp x1, #0x2
    bgt label_61
    beq label_31
    ldr x1, [x0, #0x58]
    ldr x26, [x0, #0x50]
    ldr x25, [x0, #0x8]
    ldr x24, [x0, #0x30]
    ldr x23, [x0, #0x40]
    madd x26, x30, x1, x26
KAI_ASM_LABEL(label_2)  // Height 1: Column loop
    cbz x23, label_10
    cmp x25, #0x4
    bge label_8
    cbnz x30, label_7
    mov x2, x25
    mov x1, SP
    cmp x2, #0x4
    blt label_4
KAI_ASM_LABEL(label_3)  // Height 1: Partial bias load: vector loop
    ld1 { v16.4s }, [x23], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_3
KAI_ASM_LABEL(label_4)  // Height 1: Partial bias load: vector loop skip
    cbz x2, label_6
KAI_ASM_LABEL(label_5)  // Height 1: Partial bias load: element loop
    ldr s16, [x23], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_5
KAI_ASM_LABEL(label_6)  // Height 1: Partial bias load: element loop skip
KAI_ASM_LABEL(label_7)  // Height 1: Partial bias load: read skip
    mov x1, SP
    ldr q24, [x1, #0]
    b label_9
KAI_ASM_LABEL(label_8)  // Height 1: full width bias
    ldr q24, [x23, #0]
    add x23, x23, #0x10
KAI_ASM_LABEL(label_9)  // Height 1: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    b label_16
KAI_ASM_LABEL(label_10)  // Height 1: no bias
    tbz x28, #0, label_15
    cmp x25, #0x4
    bge label_13
    tbz x25, #1, label_11
    ldr d24, [x26], #0x8
    mov x1, #0x8
    tbz x25, #0, label_12
    ld1 { v24.s }[2], [x26]
    b label_12
KAI_ASM_LABEL(label_11)  // Height 1: Partial accumulate: partial_0_0
    ldr s24, [x26, #0]
    mov x1, #0
KAI_ASM_LABEL(label_12)  // Height 1: Partial accumulate: Done
    sub x26, x26, x1
    b label_14
KAI_ASM_LABEL(label_13)  // Height 1: full accumulate
    ldr q24, [x26, #0]
KAI_ASM_LABEL(label_14)  // Height 1: Apply scale
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    fmul v25.4s, v25.4s, v16.4s
    fmul v26.4s, v26.4s, v16.4s
    fmul v27.4s, v27.4s, v16.4s
    fmul v28.4s, v28.4s, v16.4s
    fmul v29.4s, v29.4s, v16.4s
    fmul v30.4s, v30.4s, v16.4s
    fmul v31.4s, v31.4s, v16.4s
    b label_16
KAI_ASM_LABEL(label_15)  // Height 1: no accumulate
    movi v24.16b, #0
KAI_ASM_LABEL(label_16)  // Height 1: setup done
    ldr x5, [x0, #0x28]
    tbnz x28, #3, label_17
    ldr x22, [x0, #0x20]
    ldr x21, [x0, #0x10]
    madd x22, x30, x5, x22
    b label_19
KAI_ASM_LABEL(label_17)  // Height 1: setup indirect input
    mov x27, #0
KAI_ASM_LABEL(label_18)  // Height 1: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x27, LSL #0x3]
    ldr x21, [x2, x27, LSL #0x3]
    add x1, x1, x30, LSL #3
    ldr x22, [x1, #0]
    cbnz x27, label_19
    add x22, x22, x5, LSL #2
KAI_ASM_LABEL(label_19)  // Height 1: input setup done
    cmp x21, #0x4
    blt label_22
    ldr q0, [x22, #0]
    cmp x21, #0x8
    ldr q8, [x24, #0]
    ldr q9, [x24, #0x10]
    ldr q10, [x24, #0x20]
    ldr q11, [x24, #0x30]
    blt label_21
KAI_ASM_LABEL(label_20)  // Height 1: Multiply loop: Main loop head
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    add x24, x24, #0x40
    ldr x4, [x22, #0x8]
    ldr d8, [x24, #0]
    sub x21, x21, #0x4
    ldr x1, [x24, #0x8]
    cmp x21, #0x8
    fmla v24.4s, v9.4s, v0.s[1]
    ldr d9, [x24, #0x10]
    ldr x3, [x24, #0x18]
    ldr x2, [x24, #0x28]
    mov v8.d[1], x1
    ldr x1, [x24, #0x38]
    fmla v24.4s, v10.4s, v0.s[2]
    ldr d10, [x24, #0x20]
    prfm pldl1keep, [x22, #0x80]
    mov v9.d[1], x3
    mov v10.d[1], x2
    fmla v24.4s, v11.4s, v0.s[3]
    ldr d0, [x22, #0]
    ldr d11, [x24, #0x30]
    mov v0.d[1], x4
    mov v11.d[1], x1
    bge label_20
KAI_ASM_LABEL(label_21)  // Height 1: Multiply loop: Single iteration only
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    sub x21, x21, #0x4
    prfm pldl1keep, [x22, #0x80]
    add x24, x24, #0x40
    fmla v24.4s, v9.4s, v0.s[1]
    fmla v24.4s, v10.4s, v0.s[2]
    fmla v24.4s, v11.4s, v0.s[3]
KAI_ASM_LABEL(label_22)  // Height 1: Multiply loop: Main loop skip
    cbz x21, label_24
KAI_ASM_LABEL(label_23)  // Height 1: Multiply loop: Odd block loop
    ldr s0, [x22], #0x4
    sub x21, x21, #0x1
    ldr q12, [x24, #0]
    add x24, x24, #0x10
    fmla v24.4s, v12.4s, v0.s[0]
    cbnz x21, label_23
KAI_ASM_LABEL(label_24)  // Height 1: Multiply loop: No odd multiplies
    tbz x28, #3, label_25
    ldr x1, [x0, #0x10]
    add x27, x27, #0x1
    cmp x27, x1
    bne label_18
KAI_ASM_LABEL(label_25)  // Height 1: no string loop
    prfm pstl1keep, [x26, #0]
    tbz x28, #1, label_26
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v18.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v17.4s }, [x2]
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v18.4s
    fmin v24.4s, v24.4s, v17.4s
    fmax v24.4s, v24.4s, v16.4s
KAI_ASM_LABEL(label_26)  // Height 1: No activation
    cmp x25, #0x4
    bge label_29
    tbz x25, #1, label_27
    str d24, [x26], #0x8
    tbz x25, #0, label_28
    st1 { v24.s }[2], [x26]
    b label_28
KAI_ASM_LABEL(label_27)  // Height 1: Partial direct writeback: partial_0_0
    str s24, [x26, #0]
KAI_ASM_LABEL(label_28)  // Height 1: Partial direct writeback: Done
    b label_30
KAI_ASM_LABEL(label_29)  // Height 1: Full writeback
    str q24, [x26, #0]
    add x26, x26, #0x10
KAI_ASM_LABEL(label_30)  // Height 1: Writeback done
    subs x25, x25, #0x4
    bgt label_2
    b label_241
KAI_ASM_LABEL(label_31)  // Height 2
    ldr x1, [x0, #0x58]
    ldr x26, [x0, #0x50]
    ldr x25, [x0, #0x8]
    ldr x24, [x0, #0x30]
    ldr x23, [x0, #0x40]
    madd x26, x30, x1, x26
KAI_ASM_LABEL(label_32)  // Height 2: Column loop
    cbz x23, label_40
    cmp x25, #0x4
    bge label_38
    cbnz x30, label_37
    mov x2, x25
    mov x1, SP
    cmp x2, #0x4
    blt label_34
KAI_ASM_LABEL(label_33)  // Height 2: Partial bias load: vector loop
    ld1 { v16.4s }, [x23], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_33
KAI_ASM_LABEL(label_34)  // Height 2: Partial bias load: vector loop skip
    cbz x2, label_36
KAI_ASM_LABEL(label_35)  // Height 2: Partial bias load: element loop
    ldr s16, [x23], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_35
KAI_ASM_LABEL(label_36)  // Height 2: Partial bias load: element loop skip
KAI_ASM_LABEL(label_37)  // Height 2: Partial bias load: read skip
    mov x1, SP
    ldr q24, [x1, #0]
    b label_39
KAI_ASM_LABEL(label_38)  // Height 2: full width bias
    ldr q24, [x23, #0]
    add x23, x23, #0x10
KAI_ASM_LABEL(label_39)  // Height 2: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    mov v25.16b, v24.16b
    b label_46
KAI_ASM_LABEL(label_40)  // Height 2: no bias
    tbz x28, #0, label_45
    ldr x1, [x0, #0x58]
    cmp x25, #0x4
    add x9, x26, x1
    bge label_43
    tbz x25, #1, label_41
    ldr d24, [x26], #0x8
    mov x1, #0x8
    ldr d25, [x9], #0x8
    tbz x25, #0, label_42
    ld1 { v24.s }[2], [x26]
    ld1 { v25.s }[2], [x9]
    b label_42
KAI_ASM_LABEL(label_41)  // Height 2: Partial accumulate: partial_0_0
    ldr s24, [x26, #0]
    mov x1, #0
    ldr s25, [x9, #0]
KAI_ASM_LABEL(label_42)  // Height 2: Partial accumulate: Done
    sub x26, x26, x1
    b label_44
KAI_ASM_LABEL(label_43)  // Height 2: full accumulate
    ldr q24, [x26, #0]
    ldr q25, [x9, #0]
KAI_ASM_LABEL(label_44)  // Height 2: Apply scale
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    fmul v25.4s, v25.4s, v16.4s
    fmul v26.4s, v26.4s, v16.4s
    fmul v27.4s, v27.4s, v16.4s
    fmul v28.4s, v28.4s, v16.4s
    fmul v29.4s, v29.4s, v16.4s
    fmul v30.4s, v30.4s, v16.4s
    fmul v31.4s, v31.4s, v16.4s
    b label_46
KAI_ASM_LABEL(label_45)  // Height 2: no accumulate
    movi v24.16b, #0
    movi v25.16b, #0
KAI_ASM_LABEL(label_46)  // Height 2: setup done
    ldr x6, [x0, #0x28]
    tbnz x28, #3, label_47
    ldr x22, [x0, #0x20]
    ldr x21, [x0, #0x10]
    madd x22, x30, x6, x22
    add x20, x22, x6
    b label_49
KAI_ASM_LABEL(label_47)  // Height 2: setup indirect input
    mov x27, #0
KAI_ASM_LABEL(label_48)  // Height 2: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x27, LSL #0x3]
    ldr x21, [x2, x27, LSL #0x3]
    add x1, x1, x30, LSL #3
    ldr x22, [x1, #0]
    ldr x20, [x1, #0x8]
    cbnz x27, label_49
    add x22, x22, x6, LSL #2
    add x20, x20, x6, LSL #2
KAI_ASM_LABEL(label_49)  // Height 2: input setup done
    cmp x21, #0x4
    blt label_52
    ldr q0, [x22, #0]
    cmp x21, #0x8
    ldr q1, [x20, #0]
    ldr q8, [x24, #0]
    ldr q9, [x24, #0x10]
    ldr q10, [x24, #0x20]
    ldr q11, [x24, #0x30]
    blt label_51
KAI_ASM_LABEL(label_50)  // Height 2: Multiply loop: Main loop head
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    add x24, x24, #0x40
    ldr x5, [x22, #0x8]
    ldr d8, [x24, #0]
    sub x21, x21, #0x4
    fmla v24.4s, v9.4s, v0.s[1]
    ldr x1, [x24, #0x8]
    fmla v25.4s, v9.4s, v1.s[1]
    ldr d9, [x24, #0x10]
    ldr x4, [x24, #0x18]
    cmp x21, #0x8
    ldr x3, [x24, #0x28]
    mov v8.d[1], x1
    fmla v24.4s, v10.4s, v0.s[2]
    ldr x2, [x20, #0x8]
    fmla v25.4s, v10.4s, v1.s[2]
    ldr d10, [x24, #0x20]
    ldr x1, [x24, #0x38]
    mov v9.d[1], x4
    prfm pldl1keep, [x22, #0x80]
    fmla v24.4s, v11.4s, v0.s[3]
    ldr d0, [x22, #0]
    fmla v25.4s, v11.4s, v1.s[3]
    ldr d1, [x20, #0]
    ldr d11, [x24, #0x30]
    mov v10.d[1], x3
    prfm pldl1keep, [x20, #0x80]
    mov v0.d[1], x5
    mov v1.d[1], x2
    mov v11.d[1], x1
    bge label_50
KAI_ASM_LABEL(label_51)  // Height 2: Multiply loop: Single iteration only
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    sub x21, x21, #0x4
    prfm pldl1keep, [x22, #0x80]
    add x24, x24, #0x40
    prfm pldl1keep, [x20, #0x80]
    fmla v24.4s, v9.4s, v0.s[1]
    fmla v25.4s, v9.4s, v1.s[1]
    fmla v24.4s, v10.4s, v0.s[2]
    fmla v25.4s, v10.4s, v1.s[2]
    fmla v24.4s, v11.4s, v0.s[3]
    fmla v25.4s, v11.4s, v1.s[3]
KAI_ASM_LABEL(label_52)  // Height 2: Multiply loop: Main loop skip
    cbz x21, label_54
KAI_ASM_LABEL(label_53)  // Height 2: Multiply loop: Odd block loop
    ldr s0, [x22], #0x4
    sub x21, x21, #0x1
    ldr s1, [x20], #0x4
    ldr q12, [x24, #0]
    add x24, x24, #0x10
    fmla v24.4s, v12.4s, v0.s[0]
    fmla v25.4s, v12.4s, v1.s[0]
    cbnz x21, label_53
KAI_ASM_LABEL(label_54)  // Height 2: Multiply loop: No odd multiplies
    tbz x28, #3, label_55
    ldr x1, [x0, #0x10]
    add x27, x27, #0x1
    cmp x27, x1
    bne label_48
KAI_ASM_LABEL(label_55)  // Height 2: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x26, #0]
    add x9, x26, x1
    prfm pstl1keep, [x9, #0]
    tbz x28, #1, label_56
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v18.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v17.4s }, [x2]
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v18.4s
    fmul v25.4s, v25.4s, v18.4s
    fmin v24.4s, v24.4s, v17.4s
    fmin v25.4s, v25.4s, v17.4s
    fmax v24.4s, v24.4s, v16.4s
    fmax v25.4s, v25.4s, v16.4s
KAI_ASM_LABEL(label_56)  // Height 2: No activation
    cmp x25, #0x4
    bge label_59
    tbz x25, #1, label_57
    str d24, [x26], #0x8
    str d25, [x9], #0x8
    tbz x25, #0, label_58
    st1 { v24.s }[2], [x26]
    st1 { v25.s }[2], [x9]
    b label_58
KAI_ASM_LABEL(label_57)  // Height 2: Partial direct writeback: partial_0_0
    str s24, [x26, #0]
    str s25, [x9, #0]
KAI_ASM_LABEL(label_58)  // Height 2: Partial direct writeback: Done
    b label_60
KAI_ASM_LABEL(label_59)  // Height 2: Full writeback
    str q24, [x26, #0]
    add x26, x26, #0x10
    str q25, [x9, #0]
KAI_ASM_LABEL(label_60)  // Height 2: Writeback done
    subs x25, x25, #0x4
    bgt label_32
    b label_241
KAI_ASM_LABEL(label_61)  // Height 3
    ldr x1, [x0, #0x58]
    ldr x26, [x0, #0x50]
    ldr x25, [x0, #0x8]
    ldr x24, [x0, #0x30]
    ldr x23, [x0, #0x40]
    madd x26, x30, x1, x26
KAI_ASM_LABEL(label_62)  // Height 3: Column loop
    cbz x23, label_70
    cmp x25, #0x4
    bge label_68
    cbnz x30, label_67
    mov x2, x25
    mov x1, SP
    cmp x2, #0x4
    blt label_64
KAI_ASM_LABEL(label_63)  // Height 3: Partial bias load: vector loop
    ld1 { v16.4s }, [x23], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_63
KAI_ASM_LABEL(label_64)  // Height 3: Partial bias load: vector loop skip
    cbz x2, label_66
KAI_ASM_LABEL(label_65)  // Height 3: Partial bias load: element loop
    ldr s16, [x23], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_65
KAI_ASM_LABEL(label_66)  // Height 3: Partial bias load: element loop skip
KAI_ASM_LABEL(label_67)  // Height 3: Partial bias load: read skip
    mov x1, SP
    ldr q24, [x1, #0]
    b label_69
KAI_ASM_LABEL(label_68)  // Height 3: full width bias
    ldr q24, [x23, #0]
    add x23, x23, #0x10
KAI_ASM_LABEL(label_69)  // Height 3: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    mov v25.16b, v24.16b
    mov v26.16b, v24.16b
    b label_76
KAI_ASM_LABEL(label_70)  // Height 3: no bias
    tbz x28, #0, label_75
    ldr x1, [x0, #0x58]
    cmp x25, #0x4
    add x9, x26, x1
    add x8, x9, x1
    bge label_73
    tbz x25, #1, label_71
    ldr d24, [x26], #0x8
    mov x1, #0x8
    ldr d25, [x9], #0x8
    ldr d26, [x8], #0x8
    tbz x25, #0, label_72
    ld1 { v24.s }[2], [x26]
    ld1 { v25.s }[2], [x9]
    ld1 { v26.s }[2], [x8]
    b label_72
KAI_ASM_LABEL(label_71)  // Height 3: Partial accumulate: partial_0_0
    ldr s24, [x26, #0]
    mov x1, #0
    ldr s25, [x9, #0]
    ldr s26, [x8, #0]
KAI_ASM_LABEL(label_72)  // Height 3: Partial accumulate: Done
    sub x26, x26, x1
    b label_74
KAI_ASM_LABEL(label_73)  // Height 3: full accumulate
    ldr q24, [x26, #0]
    ldr q25, [x9, #0]
    ldr q26, [x8, #0]
KAI_ASM_LABEL(label_74)  // Height 3: Apply scale
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    fmul v25.4s, v25.4s, v16.4s
    fmul v26.4s, v26.4s, v16.4s
    fmul v27.4s, v27.4s, v16.4s
    fmul v28.4s, v28.4s, v16.4s
    fmul v29.4s, v29.4s, v16.4s
    fmul v30.4s, v30.4s, v16.4s
    fmul v31.4s, v31.4s, v16.4s
    b label_76
KAI_ASM_LABEL(label_75)  // Height 3: no accumulate
    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
KAI_ASM_LABEL(label_76)  // Height 3: setup done
    ldr x7, [x0, #0x28]
    tbnz x28, #3, label_77
    ldr x22, [x0, #0x20]
    ldr x21, [x0, #0x10]
    madd x22, x30, x7, x22
    add x20, x22, x7
    add x19, x20, x7
    b label_79
KAI_ASM_LABEL(label_77)  // Height 3: setup indirect input
    mov x27, #0
KAI_ASM_LABEL(label_78)  // Height 3: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x27, LSL #0x3]
    ldr x21, [x2, x27, LSL #0x3]
    add x1, x1, x30, LSL #3
    ldr x22, [x1, #0]
    ldr x20, [x1, #0x8]
    ldr x19, [x1, #0x10]
    cbnz x27, label_79
    add x22, x22, x7, LSL #2
    add x20, x20, x7, LSL #2
    add x19, x19, x7, LSL #2
KAI_ASM_LABEL(label_79)  // Height 3: input setup done
    cmp x21, #0x4
    blt label_82
    ldr q0, [x22, #0]
    cmp x21, #0x8
    ldr q1, [x20, #0]
    ldr q2, [x19, #0]
    ldr q8, [x24, #0]
    ldr q9, [x24, #0x10]
    ldr q10, [x24, #0x20]
    ldr q11, [x24, #0x30]
    blt label_81
KAI_ASM_LABEL(label_80)  // Height 3: Multiply loop: Main loop head
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    add x24, x24, #0x40
    ldr x6, [x22, #0x8]
    ldr d8, [x24, #0]
    fmla v24.4s, v9.4s, v0.s[1]
    fmla v25.4s, v9.4s, v1.s[1]
    ldr x1, [x24, #0x8]
    fmla v26.4s, v9.4s, v2.s[1]
    ldr d9, [x24, #0x10]
    ldr x5, [x24, #0x18]
    sub x21, x21, #0x4
    fmla v24.4s, v10.4s, v0.s[2]
    ldr x4, [x24, #0x28]
    fmla v25.4s, v10.4s, v1.s[2]
    ldr x3, [x20, #0x8]
    fmla v26.4s, v10.4s, v2.s[2]
    ldr d10, [x24, #0x20]
    ldr x2, [x19, #0x8]
    cmp x21, #0x8
    fmla v24.4s, v11.4s, v0.s[3]
    ldr d0, [x22, #0]
    fmla v25.4s, v11.4s, v1.s[3]
    ldr d1, [x20, #0]
    fmla v26.4s, v11.4s, v2.s[3]
    ldr d2, [x19, #0]
    ldr d11, [x24, #0x30]
    mov v8.d[1], x1
    ldr x1, [x24, #0x38]
    mov v9.d[1], x5
    prfm pldl1keep, [x22, #0x80]
    mov v10.d[1], x4
    prfm pldl1keep, [x20, #0x80]
    mov v0.d[1], x6
    prfm pldl1keep, [x19, #0x80]
    mov v1.d[1], x3
    mov v2.d[1], x2
    mov v11.d[1], x1
    bge label_80
KAI_ASM_LABEL(label_81)  // Height 3: Multiply loop: Single iteration only
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    sub x21, x21, #0x4
    prfm pldl1keep, [x22, #0x80]
    fmla v24.4s, v9.4s, v0.s[1]
    prfm pldl1keep, [x20, #0x80]
    fmla v25.4s, v9.4s, v1.s[1]
    add x24, x24, #0x40
    fmla v26.4s, v9.4s, v2.s[1]
    prfm pldl1keep, [x19, #0x80]
    fmla v24.4s, v10.4s, v0.s[2]
    fmla v25.4s, v10.4s, v1.s[2]
    fmla v26.4s, v10.4s, v2.s[2]
    fmla v24.4s, v11.4s, v0.s[3]
    fmla v25.4s, v11.4s, v1.s[3]
    fmla v26.4s, v11.4s, v2.s[3]
KAI_ASM_LABEL(label_82)  // Height 3: Multiply loop: Main loop skip
    cbz x21, label_84
KAI_ASM_LABEL(label_83)  // Height 3: Multiply loop: Odd block loop
    ldr s0, [x22], #0x4
    sub x21, x21, #0x1
    ldr s1, [x20], #0x4
    ldr s2, [x19], #0x4
    ldr q12, [x24, #0]
    add x24, x24, #0x10
    fmla v24.4s, v12.4s, v0.s[0]
    fmla v25.4s, v12.4s, v1.s[0]
    fmla v26.4s, v12.4s, v2.s[0]
    cbnz x21, label_83
KAI_ASM_LABEL(label_84)  // Height 3: Multiply loop: No odd multiplies
    tbz x28, #3, label_85
    ldr x1, [x0, #0x10]
    add x27, x27, #0x1
    cmp x27, x1
    bne label_78
KAI_ASM_LABEL(label_85)  // Height 3: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x26, #0]
    add x9, x26, x1
    add x8, x9, x1
    prfm pstl1keep, [x9, #0]
    prfm pstl1keep, [x8, #0]
    tbz x28, #1, label_86
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v18.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v17.4s }, [x2]
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v18.4s
    fmul v25.4s, v25.4s, v18.4s
    fmul v26.4s, v26.4s, v18.4s
    fmin v24.4s, v24.4s, v17.4s
    fmin v25.4s, v25.4s, v17.4s
    fmin v26.4s, v26.4s, v17.4s
    fmax v24.4s, v24.4s, v16.4s
    fmax v25.4s, v25.4s, v16.4s
    fmax v26.4s, v26.4s, v16.4s
KAI_ASM_LABEL(label_86)  // Height 3: No activation
    cmp x25, #0x4
    bge label_89
    tbz x25, #1, label_87
    str d24, [x26], #0x8
    str d25, [x9], #0x8
    str d26, [x8], #0x8
    tbz x25, #0, label_88
    st1 { v24.s }[2], [x26]
    st1 { v25.s }[2], [x9]
    st1 { v26.s }[2], [x8]
    b label_88
KAI_ASM_LABEL(label_87)  // Height 3: Partial direct writeback: partial_0_0
    str s24, [x26, #0]
    str s25, [x9, #0]
    str s26, [x8, #0]
KAI_ASM_LABEL(label_88)  // Height 3: Partial direct writeback: Done
    b label_90
KAI_ASM_LABEL(label_89)  // Height 3: Full writeback
    str q24, [x26, #0]
    add x26, x26, #0x10
    str q25, [x9, #0]
    str q26, [x8, #0]
KAI_ASM_LABEL(label_90)  // Height 3: Writeback done
    subs x25, x25, #0x4
    bgt label_62
    b label_241
KAI_ASM_LABEL(label_91)  // Height 4
    ldr x1, [x0, #0x58]
    ldr x26, [x0, #0x50]
    ldr x25, [x0, #0x8]
    ldr x24, [x0, #0x30]
    ldr x23, [x0, #0x40]
    madd x26, x30, x1, x26
KAI_ASM_LABEL(label_92)  // Height 4: Column loop
    cbz x23, label_100
    cmp x25, #0x4
    bge label_98
    cbnz x30, label_97
    mov x2, x25
    mov x1, SP
    cmp x2, #0x4
    blt label_94
KAI_ASM_LABEL(label_93)  // Height 4: Partial bias load: vector loop
    ld1 { v16.4s }, [x23], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_93
KAI_ASM_LABEL(label_94)  // Height 4: Partial bias load: vector loop skip
    cbz x2, label_96
KAI_ASM_LABEL(label_95)  // Height 4: Partial bias load: element loop
    ldr s16, [x23], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_95
KAI_ASM_LABEL(label_96)  // Height 4: Partial bias load: element loop skip
KAI_ASM_LABEL(label_97)  // Height 4: Partial bias load: read skip
    mov x1, SP
    ldr q24, [x1, #0]
    b label_99
KAI_ASM_LABEL(label_98)  // Height 4: full width bias
    ldr q24, [x23, #0]
    add x23, x23, #0x10
KAI_ASM_LABEL(label_99)  // Height 4: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    mov v25.16b, v24.16b
    mov v26.16b, v24.16b
    mov v27.16b, v24.16b
    b label_106
KAI_ASM_LABEL(label_100)  // Height 4: no bias
    tbz x28, #0, label_105
    ldr x1, [x0, #0x58]
    cmp x25, #0x4
    add x9, x26, x1
    add x8, x9, x1
    add x7, x8, x1
    bge label_103
    tbz x25, #1, label_101
    ldr d24, [x26], #0x8
    mov x1, #0x8
    ldr d25, [x9], #0x8
    ldr d26, [x8], #0x8
    ldr d27, [x7], #0x8
    tbz x25, #0, label_102
    ld1 { v24.s }[2], [x26]
    ld1 { v25.s }[2], [x9]
    ld1 { v26.s }[2], [x8]
    ld1 { v27.s }[2], [x7]
    b label_102
KAI_ASM_LABEL(label_101)  // Height 4: Partial accumulate: partial_0_0
    ldr s24, [x26, #0]
    mov x1, #0
    ldr s25, [x9, #0]
    ldr s26, [x8, #0]
    ldr s27, [x7, #0]
KAI_ASM_LABEL(label_102)  // Height 4: Partial accumulate: Done
    sub x26, x26, x1
    b label_104
KAI_ASM_LABEL(label_103)  // Height 4: full accumulate
    ldr q24, [x26, #0]
    ldr q25, [x9, #0]
    ldr q26, [x8, #0]
    ldr q27, [x7, #0]
KAI_ASM_LABEL(label_104)  // Height 4: Apply scale
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    fmul v25.4s, v25.4s, v16.4s
    fmul v26.4s, v26.4s, v16.4s
    fmul v27.4s, v27.4s, v16.4s
    fmul v28.4s, v28.4s, v16.4s
    fmul v29.4s, v29.4s, v16.4s
    fmul v30.4s, v30.4s, v16.4s
    fmul v31.4s, v31.4s, v16.4s
    b label_106
KAI_ASM_LABEL(label_105)  // Height 4: no accumulate
    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
KAI_ASM_LABEL(label_106)  // Height 4: setup done
    ldr x7, [x0, #0x28]
    tbnz x28, #3, label_107
    ldr x22, [x0, #0x20]
    ldr x21, [x0, #0x10]
    madd x22, x30, x7, x22
    add x20, x22, x7
    add x19, x20, x7
    add x17, x19, x7
    b label_109
KAI_ASM_LABEL(label_107)  // Height 4: setup indirect input
    mov x27, #0
KAI_ASM_LABEL(label_108)  // Height 4: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x27, LSL #0x3]
    ldr x21, [x2, x27, LSL #0x3]
    add x1, x1, x30, LSL #3
    ldr x22, [x1, #0]
    ldr x20, [x1, #0x8]
    ldr x19, [x1, #0x10]
    ldr x17, [x1, #0x18]
    cbnz x27, label_109
    add x22, x22, x7, LSL #2
    add x20, x20, x7, LSL #2
    add x19, x19, x7, LSL #2
    add x17, x17, x7, LSL #2
KAI_ASM_LABEL(label_109)  // Height 4: input setup done
    cmp x21, #0x4
    blt label_112
    ldr q0, [x22, #0]
    cmp x21, #0x8
    ldr q1, [x20, #0]
    ldr q2, [x19, #0]
    ldr q3, [x17, #0]
    ldr q8, [x24, #0]
    ldr q9, [x24, #0x10]
    ldr q10, [x24, #0x20]
    ldr q11, [x24, #0x30]
    blt label_111
KAI_ASM_LABEL(label_110)  // Height 4: Multiply loop: Main loop head
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    add x24, x24, #0x40
    ldr d8, [x24, #0]
    fmla v25.4s, v9.4s, v1.s[1]
    fmla v26.4s, v9.4s, v2.s[1]
    ldr x2, [x24, #0x8]
    fmla v27.4s, v9.4s, v3.s[1]
    ldr d9, [x24, #0x10]
    fmla v24.4s, v10.4s, v0.s[2]
    ldr x1, [x24, #0x18]
    fmla v25.4s, v10.4s, v1.s[2]
    ldr x6, [x24, #0x28]
    fmla v26.4s, v10.4s, v2.s[2]
    ldr x5, [x22, #0x8]
    fmla v27.4s, v10.4s, v3.s[2]
    ldr d10, [x24, #0x20]
    fmla v24.4s, v11.4s, v0.s[3]
    ldr d0, [x22, #0]
    fmla v25.4s, v11.4s, v1.s[3]
    ldr d1, [x20, #0]
    ldr x4, [x20, #0x8]
    fmla v26.4s, v11.4s, v2.s[3]
    ldr d2, [x19, #0]
    fmla v27.4s, v11.4s, v3.s[3]
    ldr d3, [x17, #0]
    sub x21, x21, #0x4
    ldr d11, [x24, #0x30]
    cmp x21, #0x8
    ldr x3, [x19, #0x8]
    mov v8.d[1], x2
    ldr x2, [x17, #0x8]
    mov v9.d[1], x1
    ldr x1, [x24, #0x38]
    mov v10.d[1], x6
    prfm pldl1keep, [x22, #0x80]
    mov v0.d[1], x5
    prfm pldl1keep, [x20, #0x80]
    mov v1.d[1], x4
    mov v2.d[1], x3
    prfm pldl1keep, [x19, #0x80]
    mov v3.d[1], x2
    prfm pldl1keep, [x17, #0x80]
    mov v11.d[1], x1
    bge label_110
KAI_ASM_LABEL(label_111)  // Height 4: Multiply loop: Single iteration only
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    sub x21, x21, #0x4
    fmla v25.4s, v9.4s, v1.s[1]
    prfm pldl1keep, [x22, #0x80]
    fmla v26.4s, v9.4s, v2.s[1]
    prfm pldl1keep, [x20, #0x80]
    fmla v27.4s, v9.4s, v3.s[1]
    prfm pldl1keep, [x19, #0x80]
    fmla v24.4s, v10.4s, v0.s[2]
    prfm pldl1keep, [x17, #0x80]
    fmla v25.4s, v10.4s, v1.s[2]
    add x24, x24, #0x40
    fmla v26.4s, v10.4s, v2.s[2]
    fmla v27.4s, v10.4s, v3.s[2]
    fmla v24.4s, v11.4s, v0.s[3]
    fmla v25.4s, v11.4s, v1.s[3]
    fmla v26.4s, v11.4s, v2.s[3]
    fmla v27.4s, v11.4s, v3.s[3]
KAI_ASM_LABEL(label_112)  // Height 4: Multiply loop: Main loop skip
    cbz x21, label_114
KAI_ASM_LABEL(label_113)  // Height 4: Multiply loop: Odd block loop
    ldr s0, [x22], #0x4
    sub x21, x21, #0x1
    ldr s1, [x20], #0x4
    ldr s2, [x19], #0x4
    ldr s3, [x17], #0x4
    ldr q12, [x24, #0]
    add x24, x24, #0x10
    fmla v24.4s, v12.4s, v0.s[0]
    fmla v25.4s, v12.4s, v1.s[0]
    fmla v26.4s, v12.4s, v2.s[0]
    fmla v27.4s, v12.4s, v3.s[0]
    cbnz x21, label_113
KAI_ASM_LABEL(label_114)  // Height 4: Multiply loop: No odd multiplies
    tbz x28, #3, label_115
    ldr x1, [x0, #0x10]
    add x27, x27, #0x1
    cmp x27, x1
    bne label_108
KAI_ASM_LABEL(label_115)  // Height 4: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x26, #0]
    add x9, x26, x1
    add x8, x9, x1
    prfm pstl1keep, [x9, #0]
    add x7, x8, x1
    prfm pstl1keep, [x8, #0]
    prfm pstl1keep, [x7, #0]
    tbz x28, #1, label_116
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v18.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v17.4s }, [x2]
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v18.4s
    fmul v25.4s, v25.4s, v18.4s
    fmul v26.4s, v26.4s, v18.4s
    fmul v27.4s, v27.4s, v18.4s
    fmin v24.4s, v24.4s, v17.4s
    fmin v25.4s, v25.4s, v17.4s
    fmin v26.4s, v26.4s, v17.4s
    fmin v27.4s, v27.4s, v17.4s
    fmax v24.4s, v24.4s, v16.4s
    fmax v25.4s, v25.4s, v16.4s
    fmax v26.4s, v26.4s, v16.4s
    fmax v27.4s, v27.4s, v16.4s
KAI_ASM_LABEL(label_116)  // Height 4: No activation
    cmp x25, #0x4
    bge label_119
    tbz x25, #1, label_117
    str d24, [x26], #0x8
    str d25, [x9], #0x8
    str d26, [x8], #0x8
    str d27, [x7], #0x8
    tbz x25, #0, label_118
    st1 { v24.s }[2], [x26]
    st1 { v25.s }[2], [x9]
    st1 { v26.s }[2], [x8]
    st1 { v27.s }[2], [x7]
    b label_118
KAI_ASM_LABEL(label_117)  // Height 4: Partial direct writeback: partial_0_0
    str s24, [x26, #0]
    str s25, [x9, #0]
    str s26, [x8, #0]
    str s27, [x7, #0]
KAI_ASM_LABEL(label_118)  // Height 4: Partial direct writeback: Done
    b label_120
KAI_ASM_LABEL(label_119)  // Height 4: Full writeback
    str q24, [x26, #0]
    add x26, x26, #0x10
    str q25, [x9, #0]
    str q26, [x8, #0]
    str q27, [x7, #0]
KAI_ASM_LABEL(label_120)  // Height 4: Writeback done
    subs x25, x25, #0x4
    bgt label_92
    b label_241
KAI_ASM_LABEL(label_121)  // Height 5
    ldr x1, [x0, #0x58]
    ldr x26, [x0, #0x50]
    ldr x25, [x0, #0x8]
    ldr x24, [x0, #0x30]
    ldr x23, [x0, #0x40]
    madd x26, x30, x1, x26
KAI_ASM_LABEL(label_122)  // Height 5: Column loop
    cbz x23, label_130
    cmp x25, #0x4
    bge label_128
    cbnz x30, label_127
    mov x2, x25
    mov x1, SP
    cmp x2, #0x4
    blt label_124
KAI_ASM_LABEL(label_123)  // Height 5: Partial bias load: vector loop
    ld1 { v16.4s }, [x23], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_123
KAI_ASM_LABEL(label_124)  // Height 5: Partial bias load: vector loop skip
    cbz x2, label_126
KAI_ASM_LABEL(label_125)  // Height 5: Partial bias load: element loop
    ldr s16, [x23], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_125
KAI_ASM_LABEL(label_126)  // Height 5: Partial bias load: element loop skip
KAI_ASM_LABEL(label_127)  // Height 5: Partial bias load: read skip
    mov x1, SP
    ldr q24, [x1, #0]
    b label_129
KAI_ASM_LABEL(label_128)  // Height 5: full width bias
    ldr q24, [x23, #0]
    add x23, x23, #0x10
KAI_ASM_LABEL(label_129)  // Height 5: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    mov v25.16b, v24.16b
    mov v26.16b, v24.16b
    mov v27.16b, v24.16b
    mov v28.16b, v24.16b
    b label_136
KAI_ASM_LABEL(label_130)  // Height 5: no bias
    tbz x28, #0, label_135
    ldr x1, [x0, #0x58]
    cmp x25, #0x4
    add x9, x26, x1
    add x8, x9, x1
    add x7, x8, x1
    add x6, x7, x1
    bge label_133
    tbz x25, #1, label_131
    ldr d24, [x26], #0x8
    mov x1, #0x8
    ldr d25, [x9], #0x8
    ldr d26, [x8], #0x8
    ldr d27, [x7], #0x8
    ldr d28, [x6], #0x8
    tbz x25, #0, label_132
    ld1 { v24.s }[2], [x26]
    ld1 { v25.s }[2], [x9]
    ld1 { v26.s }[2], [x8]
    ld1 { v27.s }[2], [x7]
    ld1 { v28.s }[2], [x6]
    b label_132
KAI_ASM_LABEL(label_131)  // Height 5: Partial accumulate: partial_0_0
    ldr s24, [x26, #0]
    mov x1, #0
    ldr s25, [x9, #0]
    ldr s26, [x8, #0]
    ldr s27, [x7, #0]
    ldr s28, [x6, #0]
KAI_ASM_LABEL(label_132)  // Height 5: Partial accumulate: Done
    sub x26, x26, x1
    b label_134
KAI_ASM_LABEL(label_133)  // Height 5: full accumulate
    ldr q24, [x26, #0]
    ldr q25, [x9, #0]
    ldr q26, [x8, #0]
    ldr q27, [x7, #0]
    ldr q28, [x6, #0]
KAI_ASM_LABEL(label_134)  // Height 5: Apply scale
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    fmul v25.4s, v25.4s, v16.4s
    fmul v26.4s, v26.4s, v16.4s
    fmul v27.4s, v27.4s, v16.4s
    fmul v28.4s, v28.4s, v16.4s
    fmul v29.4s, v29.4s, v16.4s
    fmul v30.4s, v30.4s, v16.4s
    fmul v31.4s, v31.4s, v16.4s
    b label_136
KAI_ASM_LABEL(label_135)  // Height 5: no accumulate
    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    movi v28.16b, #0
KAI_ASM_LABEL(label_136)  // Height 5: setup done
    ldr x9, [x0, #0x28]
    tbnz x28, #3, label_137
    ldr x22, [x0, #0x20]
    ldr x21, [x0, #0x10]
    madd x22, x30, x9, x22
    add x20, x22, x9
    add x19, x20, x9
    add x17, x19, x9
    add x16, x17, x9
    b label_139
KAI_ASM_LABEL(label_137)  // Height 5: setup indirect input
    mov x27, #0
KAI_ASM_LABEL(label_138)  // Height 5: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x27, LSL #0x3]
    ldr x21, [x2, x27, LSL #0x3]
    add x1, x1, x30, LSL #3
    ldr x22, [x1, #0]
    ldr x20, [x1, #0x8]
    ldr x19, [x1, #0x10]
    ldr x17, [x1, #0x18]
    ldr x16, [x1, #0x20]
    cbnz x27, label_139
    add x22, x22, x9, LSL #2
    add x20, x20, x9, LSL #2
    add x19, x19, x9, LSL #2
    add x17, x17, x9, LSL #2
    add x16, x16, x9, LSL #2
KAI_ASM_LABEL(label_139)  // Height 5: input setup done
    cmp x21, #0x4
    blt label_142
    ldr q0, [x22, #0]
    cmp x21, #0x8
    ldr q1, [x20, #0]
    ldr q2, [x19, #0]
    ldr q3, [x17, #0]
    ldr q4, [x16, #0]
    ldr q8, [x24, #0]
    ldr q9, [x24, #0x10]
    ldr q10, [x24, #0x20]
    ldr q11, [x24, #0x30]
    blt label_141
KAI_ASM_LABEL(label_140)  // Height 5: Multiply loop: Main loop head
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v28.4s, v8.4s, v4.s[0]
    add x16, x16, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    add x24, x24, #0x40
    ldr d8, [x24, #0]
    fmla v25.4s, v9.4s, v1.s[1]
    fmla v26.4s, v9.4s, v2.s[1]
    ldr x1, [x24, #0x8]
    fmla v27.4s, v9.4s, v3.s[1]
    ldr x8, [x24, #0x18]
    fmla v28.4s, v9.4s, v4.s[1]
    ldr d9, [x24, #0x10]
    fmla v24.4s, v10.4s, v0.s[2]
    ldr x7, [x24, #0x28]
    fmla v25.4s, v10.4s, v1.s[2]
    ldr x6, [x22, #0x8]
    fmla v26.4s, v10.4s, v2.s[2]
    ldr x5, [x20, #0x8]
    fmla v27.4s, v10.4s, v3.s[2]
    ldr x4, [x19, #0x8]
    fmla v28.4s, v10.4s, v4.s[2]
    ldr d10, [x24, #0x20]
    fmla v24.4s, v11.4s, v0.s[3]
    ldr d0, [x22, #0]
    fmla v25.4s, v11.4s, v1.s[3]
    ldr d1, [x20, #0]
    fmla v26.4s, v11.4s, v2.s[3]
    ldr d2, [x19, #0]
    fmla v27.4s, v11.4s, v3.s[3]
    ldr d3, [x17, #0]
    ldr x3, [x17, #0x8]
    fmla v28.4s, v11.4s, v4.s[3]
    ldr d4, [x16, #0]
    sub x21, x21, #0x4
    ldr d11, [x24, #0x30]
    cmp x21, #0x8
    ldr x2, [x16, #0x8]
    mov v8.d[1], x1
    ldr x1, [x24, #0x38]
    mov v9.d[1], x8
    prfm pldl1keep, [x22, #0x80]
    mov v10.d[1], x7
    prfm pldl1keep, [x20, #0x80]
    mov v0.d[1], x6
    prfm pldl1keep, [x19, #0x80]
    mov v1.d[1], x5
    prfm pldl1keep, [x17, #0x80]
    mov v2.d[1], x4
    mov v3.d[1], x3
    prfm pldl1keep, [x16, #0x80]
    mov v4.d[1], x2
    mov v11.d[1], x1
    bge label_140
KAI_ASM_LABEL(label_141)  // Height 5: Multiply loop: Single iteration only
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v28.4s, v8.4s, v4.s[0]
    add x16, x16, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    sub x21, x21, #0x4
    fmla v25.4s, v9.4s, v1.s[1]
    prfm pldl1keep, [x22, #0x80]
    fmla v26.4s, v9.4s, v2.s[1]
    prfm pldl1keep, [x20, #0x80]
    fmla v27.4s, v9.4s, v3.s[1]
    prfm pldl1keep, [x19, #0x80]
    fmla v28.4s, v9.4s, v4.s[1]
    prfm pldl1keep, [x17, #0x80]
    fmla v24.4s, v10.4s, v0.s[2]
    prfm pldl1keep, [x16, #0x80]
    fmla v25.4s, v10.4s, v1.s[2]
    add x24, x24, #0x40
    fmla v26.4s, v10.4s, v2.s[2]
    fmla v27.4s, v10.4s, v3.s[2]
    fmla v28.4s, v10.4s, v4.s[2]
    fmla v24.4s, v11.4s, v0.s[3]
    fmla v25.4s, v11.4s, v1.s[3]
    fmla v26.4s, v11.4s, v2.s[3]
    fmla v27.4s, v11.4s, v3.s[3]
    fmla v28.4s, v11.4s, v4.s[3]
KAI_ASM_LABEL(label_142)  // Height 5: Multiply loop: Main loop skip
    cbz x21, label_144
KAI_ASM_LABEL(label_143)  // Height 5: Multiply loop: Odd block loop
    ldr s0, [x22], #0x4
    sub x21, x21, #0x1
    ldr s1, [x20], #0x4
    ldr s2, [x19], #0x4
    ldr s3, [x17], #0x4
    ldr s4, [x16], #0x4
    ldr q12, [x24, #0]
    add x24, x24, #0x10
    fmla v24.4s, v12.4s, v0.s[0]
    fmla v25.4s, v12.4s, v1.s[0]
    fmla v26.4s, v12.4s, v2.s[0]
    fmla v27.4s, v12.4s, v3.s[0]
    fmla v28.4s, v12.4s, v4.s[0]
    cbnz x21, label_143
KAI_ASM_LABEL(label_144)  // Height 5: Multiply loop: No odd multiplies
    tbz x28, #3, label_145
    ldr x1, [x0, #0x10]
    add x27, x27, #0x1
    cmp x27, x1
    bne label_138
KAI_ASM_LABEL(label_145)  // Height 5: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x26, #0]
    add x9, x26, x1
    add x8, x9, x1
    prfm pstl1keep, [x9, #0]
    add x7, x8, x1
    prfm pstl1keep, [x8, #0]
    add x6, x7, x1
    prfm pstl1keep, [x7, #0]
    prfm pstl1keep, [x6, #0]
    tbz x28, #1, label_146
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v18.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v17.4s }, [x2]
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v18.4s
    fmul v25.4s, v25.4s, v18.4s
    fmul v26.4s, v26.4s, v18.4s
    fmul v27.4s, v27.4s, v18.4s
    fmul v28.4s, v28.4s, v18.4s
    fmin v24.4s, v24.4s, v17.4s
    fmin v25.4s, v25.4s, v17.4s
    fmin v26.4s, v26.4s, v17.4s
    fmin v27.4s, v27.4s, v17.4s
    fmin v28.4s, v28.4s, v17.4s
    fmax v24.4s, v24.4s, v16.4s
    fmax v25.4s, v25.4s, v16.4s
    fmax v26.4s, v26.4s, v16.4s
    fmax v27.4s, v27.4s, v16.4s
    fmax v28.4s, v28.4s, v16.4s
KAI_ASM_LABEL(label_146)  // Height 5: No activation
    cmp x25, #0x4
    bge label_149
    tbz x25, #1, label_147
    str d24, [x26], #0x8
    str d25, [x9], #0x8
    str d26, [x8], #0x8
    str d27, [x7], #0x8
    str d28, [x6], #0x8
    tbz x25, #0, label_148
    st1 { v24.s }[2], [x26]
    st1 { v25.s }[2], [x9]
    st1 { v26.s }[2], [x8]
    st1 { v27.s }[2], [x7]
    st1 { v28.s }[2], [x6]
    b label_148
KAI_ASM_LABEL(label_147)  // Height 5: Partial direct writeback: partial_0_0
    str s24, [x26, #0]
    str s25, [x9, #0]
    str s26, [x8, #0]
    str s27, [x7, #0]
    str s28, [x6, #0]
KAI_ASM_LABEL(label_148)  // Height 5: Partial direct writeback: Done
    b label_150
KAI_ASM_LABEL(label_149)  // Height 5: Full writeback
    str q24, [x26, #0]
    add x26, x26, #0x10
    str q25, [x9, #0]
    str q26, [x8, #0]
    str q27, [x7, #0]
    str q28, [x6, #0]
KAI_ASM_LABEL(label_150)  // Height 5: Writeback done
    subs x25, x25, #0x4
    bgt label_122
    b label_241
KAI_ASM_LABEL(label_151)  // Height 6
    ldr x1, [x0, #0x58]
    ldr x26, [x0, #0x50]
    ldr x25, [x0, #0x8]
    ldr x24, [x0, #0x30]
    ldr x23, [x0, #0x40]
    madd x26, x30, x1, x26
KAI_ASM_LABEL(label_152)  // Height 6: Column loop
    cbz x23, label_160
    cmp x25, #0x4
    bge label_158
    cbnz x30, label_157
    mov x2, x25
    mov x1, SP
    cmp x2, #0x4
    blt label_154
KAI_ASM_LABEL(label_153)  // Height 6: Partial bias load: vector loop
    ld1 { v16.4s }, [x23], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_153
KAI_ASM_LABEL(label_154)  // Height 6: Partial bias load: vector loop skip
    cbz x2, label_156
KAI_ASM_LABEL(label_155)  // Height 6: Partial bias load: element loop
    ldr s16, [x23], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_155
KAI_ASM_LABEL(label_156)  // Height 6: Partial bias load: element loop skip
KAI_ASM_LABEL(label_157)  // Height 6: Partial bias load: read skip
    mov x1, SP
    ldr q24, [x1, #0]
    b label_159
KAI_ASM_LABEL(label_158)  // Height 6: full width bias
    ldr q24, [x23, #0]
    add x23, x23, #0x10
KAI_ASM_LABEL(label_159)  // Height 6: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    mov v25.16b, v24.16b
    mov v26.16b, v24.16b
    mov v27.16b, v24.16b
    mov v28.16b, v24.16b
    mov v29.16b, v24.16b
    b label_166
KAI_ASM_LABEL(label_160)  // Height 6: no bias
    tbz x28, #0, label_165
    ldr x1, [x0, #0x58]
    cmp x25, #0x4
    add x9, x26, x1
    add x8, x9, x1
    add x7, x8, x1
    add x6, x7, x1
    add x5, x6, x1
    bge label_163
    tbz x25, #1, label_161
    ldr d24, [x26], #0x8
    mov x1, #0x8
    ldr d25, [x9], #0x8
    ldr d26, [x8], #0x8
    ldr d27, [x7], #0x8
    ldr d28, [x6], #0x8
    ldr d29, [x5], #0x8
    tbz x25, #0, label_162
    ld1 { v24.s }[2], [x26]
    ld1 { v25.s }[2], [x9]
    ld1 { v26.s }[2], [x8]
    ld1 { v27.s }[2], [x7]
    ld1 { v28.s }[2], [x6]
    ld1 { v29.s }[2], [x5]
    b label_162
KAI_ASM_LABEL(label_161)  // Height 6: Partial accumulate: partial_0_0
    ldr s24, [x26, #0]
    mov x1, #0
    ldr s25, [x9, #0]
    ldr s26, [x8, #0]
    ldr s27, [x7, #0]
    ldr s28, [x6, #0]
    ldr s29, [x5, #0]
KAI_ASM_LABEL(label_162)  // Height 6: Partial accumulate: Done
    sub x26, x26, x1
    b label_164
KAI_ASM_LABEL(label_163)  // Height 6: full accumulate
    ldr q24, [x26, #0]
    ldr q25, [x9, #0]
    ldr q26, [x8, #0]
    ldr q27, [x7, #0]
    ldr q28, [x6, #0]
    ldr q29, [x5, #0]
KAI_ASM_LABEL(label_164)  // Height 6: Apply scale
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    fmul v25.4s, v25.4s, v16.4s
    fmul v26.4s, v26.4s, v16.4s
    fmul v27.4s, v27.4s, v16.4s
    fmul v28.4s, v28.4s, v16.4s
    fmul v29.4s, v29.4s, v16.4s
    fmul v30.4s, v30.4s, v16.4s
    fmul v31.4s, v31.4s, v16.4s
    b label_166
KAI_ASM_LABEL(label_165)  // Height 6: no accumulate
    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    movi v28.16b, #0
    movi v29.16b, #0
KAI_ASM_LABEL(label_166)  // Height 6: setup done
    ldr x11, [x0, #0x28]
    tbnz x28, #3, label_167
    ldr x22, [x0, #0x20]
    ldr x21, [x0, #0x10]
    madd x22, x30, x11, x22
    add x20, x22, x11
    add x19, x20, x11
    add x17, x19, x11
    add x16, x17, x11
    add x15, x16, x11
    b label_169
KAI_ASM_LABEL(label_167)  // Height 6: setup indirect input
    mov x27, #0
KAI_ASM_LABEL(label_168)  // Height 6: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x27, LSL #0x3]
    ldr x21, [x2, x27, LSL #0x3]
    add x1, x1, x30, LSL #3
    ldr x22, [x1, #0]
    ldr x20, [x1, #0x8]
    ldr x19, [x1, #0x10]
    ldr x17, [x1, #0x18]
    ldr x16, [x1, #0x20]
    ldr x15, [x1, #0x28]
    cbnz x27, label_169
    add x22, x22, x11, LSL #2
    add x20, x20, x11, LSL #2
    add x19, x19, x11, LSL #2
    add x17, x17, x11, LSL #2
    add x16, x16, x11, LSL #2
    add x15, x15, x11, LSL #2
KAI_ASM_LABEL(label_169)  // Height 6: input setup done
    cmp x21, #0x4
    blt label_172
    ldr q0, [x22, #0]
    cmp x21, #0x8
    ldr q1, [x20, #0]
    ldr q2, [x19, #0]
    ldr q3, [x17, #0]
    ldr q4, [x16, #0]
    ldr q5, [x15, #0]
    ldr q8, [x24, #0]
    ldr q9, [x24, #0x10]
    ldr q10, [x24, #0x20]
    ldr q11, [x24, #0x30]
    blt label_171
KAI_ASM_LABEL(label_170)  // Height 6: Multiply loop: Main loop head
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v28.4s, v8.4s, v4.s[0]
    add x16, x16, #0x10
    fmla v29.4s, v8.4s, v5.s[0]
    add x15, x15, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    add x24, x24, #0x40
    ldr d8, [x24, #0]
    fmla v25.4s, v9.4s, v1.s[1]
    fmla v26.4s, v9.4s, v2.s[1]
    ldr x10, [x24, #0x8]
    fmla v27.4s, v9.4s, v3.s[1]
    ldr x9, [x24, #0x18]
    fmla v28.4s, v9.4s, v4.s[1]
    ldr x8, [x24, #0x28]
    fmla v29.4s, v9.4s, v5.s[1]
    ldr d9, [x24, #0x10]
    fmla v24.4s, v10.4s, v0.s[2]
    ldr x7, [x22, #0x8]
    fmla v25.4s, v10.4s, v1.s[2]
    ldr x6, [x20, #0x8]
    fmla v26.4s, v10.4s, v2.s[2]
    ldr x5, [x19, #0x8]
    fmla v27.4s, v10.4s, v3.s[2]
    ldr x4, [x17, #0x8]
    fmla v28.4s, v10.4s, v4.s[2]
    ldr x3, [x16, #0x8]
    fmla v29.4s, v10.4s, v5.s[2]
    ldr d10, [x24, #0x20]
    fmla v24.4s, v11.4s, v0.s[3]
    ldr d0, [x22, #0]
    fmla v25.4s, v11.4s, v1.s[3]
    ldr d1, [x20, #0]
    fmla v26.4s, v11.4s, v2.s[3]
    ldr d2, [x19, #0]
    fmla v27.4s, v11.4s, v3.s[3]
    ldr d3, [x17, #0]
    fmla v28.4s, v11.4s, v4.s[3]
    ldr d4, [x16, #0]
    fmla v29.4s, v11.4s, v5.s[3]
    ldr d5, [x15, #0]
    ldr d11, [x24, #0x30]
    sub x21, x21, #0x4
    ldr x2, [x15, #0x8]
    cmp x21, #0x8
    ldr x1, [x24, #0x38]
    mov v8.d[1], x10
    prfm pldl1keep, [x22, #0x80]
    mov v9.d[1], x9
    prfm pldl1keep, [x20, #0x80]
    mov v10.d[1], x8
    prfm pldl1keep, [x19, #0x80]
    mov v0.d[1], x7
    prfm pldl1keep, [x17, #0x80]
    mov v1.d[1], x6
    prfm pldl1keep, [x16, #0x80]
    mov v2.d[1], x5
    prfm pldl1keep, [x15, #0x80]
    mov v3.d[1], x4
    mov v4.d[1], x3
    mov v5.d[1], x2
    mov v11.d[1], x1
    bge label_170
KAI_ASM_LABEL(label_171)  // Height 6: Multiply loop: Single iteration only
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v28.4s, v8.4s, v4.s[0]
    add x16, x16, #0x10
    fmla v29.4s, v8.4s, v5.s[0]
    add x15, x15, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    sub x21, x21, #0x4
    fmla v25.4s, v9.4s, v1.s[1]
    prfm pldl1keep, [x22, #0x80]
    fmla v26.4s, v9.4s, v2.s[1]
    prfm pldl1keep, [x20, #0x80]
    fmla v27.4s, v9.4s, v3.s[1]
    prfm pldl1keep, [x19, #0x80]
    fmla v28.4s, v9.4s, v4.s[1]
    prfm pldl1keep, [x17, #0x80]
    fmla v29.4s, v9.4s, v5.s[1]
    prfm pldl1keep, [x16, #0x80]
    fmla v24.4s, v10.4s, v0.s[2]
    prfm pldl1keep, [x15, #0x80]
    fmla v25.4s, v10.4s, v1.s[2]
    add x24, x24, #0x40
    fmla v26.4s, v10.4s, v2.s[2]
    fmla v27.4s, v10.4s, v3.s[2]
    fmla v28.4s, v10.4s, v4.s[2]
    fmla v29.4s, v10.4s, v5.s[2]
    fmla v24.4s, v11.4s, v0.s[3]
    fmla v25.4s, v11.4s, v1.s[3]
    fmla v26.4s, v11.4s, v2.s[3]
    fmla v27.4s, v11.4s, v3.s[3]
    fmla v28.4s, v11.4s, v4.s[3]
    fmla v29.4s, v11.4s, v5.s[3]
KAI_ASM_LABEL(label_172)  // Height 6: Multiply loop: Main loop skip
    cbz x21, label_174
KAI_ASM_LABEL(label_173)  // Height 6: Multiply loop: Odd block loop
    ldr s0, [x22], #0x4
    sub x21, x21, #0x1
    ldr s1, [x20], #0x4
    ldr s2, [x19], #0x4
    ldr s3, [x17], #0x4
    ldr s4, [x16], #0x4
    ldr s5, [x15], #0x4
    ldr q12, [x24, #0]
    add x24, x24, #0x10
    fmla v24.4s, v12.4s, v0.s[0]
    fmla v25.4s, v12.4s, v1.s[0]
    fmla v26.4s, v12.4s, v2.s[0]
    fmla v27.4s, v12.4s, v3.s[0]
    fmla v28.4s, v12.4s, v4.s[0]
    fmla v29.4s, v12.4s, v5.s[0]
    cbnz x21, label_173
KAI_ASM_LABEL(label_174)  // Height 6: Multiply loop: No odd multiplies
    tbz x28, #3, label_175
    ldr x1, [x0, #0x10]
    add x27, x27, #0x1
    cmp x27, x1
    bne label_168
KAI_ASM_LABEL(label_175)  // Height 6: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x26, #0]
    add x9, x26, x1
    add x8, x9, x1
    prfm pstl1keep, [x9, #0]
    add x7, x8, x1
    prfm pstl1keep, [x8, #0]
    add x6, x7, x1
    prfm pstl1keep, [x7, #0]
    add x5, x6, x1
    prfm pstl1keep, [x6, #0]
    prfm pstl1keep, [x5, #0]
    tbz x28, #1, label_176
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v18.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v17.4s }, [x2]
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v18.4s
    fmul v25.4s, v25.4s, v18.4s
    fmul v26.4s, v26.4s, v18.4s
    fmul v27.4s, v27.4s, v18.4s
    fmul v28.4s, v28.4s, v18.4s
    fmul v29.4s, v29.4s, v18.4s
    fmin v24.4s, v24.4s, v17.4s
    fmin v25.4s, v25.4s, v17.4s
    fmin v26.4s, v26.4s, v17.4s
    fmin v27.4s, v27.4s, v17.4s
    fmin v28.4s, v28.4s, v17.4s
    fmin v29.4s, v29.4s, v17.4s
    fmax v24.4s, v24.4s, v16.4s
    fmax v25.4s, v25.4s, v16.4s
    fmax v26.4s, v26.4s, v16.4s
    fmax v27.4s, v27.4s, v16.4s
    fmax v28.4s, v28.4s, v16.4s
    fmax v29.4s, v29.4s, v16.4s
KAI_ASM_LABEL(label_176)  // Height 6: No activation
    cmp x25, #0x4
    bge label_179
    tbz x25, #1, label_177
    str d24, [x26], #0x8
    str d25, [x9], #0x8
    str d26, [x8], #0x8
    str d27, [x7], #0x8
    str d28, [x6], #0x8
    str d29, [x5], #0x8
    tbz x25, #0, label_178
    st1 { v24.s }[2], [x26]
    st1 { v25.s }[2], [x9]
    st1 { v26.s }[2], [x8]
    st1 { v27.s }[2], [x7]
    st1 { v28.s }[2], [x6]
    st1 { v29.s }[2], [x5]
    b label_178
KAI_ASM_LABEL(label_177)  // Height 6: Partial direct writeback: partial_0_0
    str s24, [x26, #0]
    str s25, [x9, #0]
    str s26, [x8, #0]
    str s27, [x7, #0]
    str s28, [x6, #0]
    str s29, [x5, #0]
KAI_ASM_LABEL(label_178)  // Height 6: Partial direct writeback: Done
    b label_180
KAI_ASM_LABEL(label_179)  // Height 6: Full writeback
    str q24, [x26, #0]
    add x26, x26, #0x10
    str q25, [x9, #0]
    str q26, [x8, #0]
    str q27, [x7, #0]
    str q28, [x6, #0]
    str q29, [x5, #0]
KAI_ASM_LABEL(label_180)  // Height 6: Writeback done
    subs x25, x25, #0x4
    bgt label_152
    b label_241
KAI_ASM_LABEL(label_181)  // Height 7
    ldr x1, [x0, #0x58]
    ldr x26, [x0, #0x50]
    ldr x25, [x0, #0x8]
    ldr x24, [x0, #0x30]
    ldr x23, [x0, #0x40]
    madd x26, x30, x1, x26
KAI_ASM_LABEL(label_182)  // Height 7: Column loop
    cbz x23, label_190
    cmp x25, #0x4
    bge label_188
    cbnz x30, label_187
    mov x2, x25
    mov x1, SP
    cmp x2, #0x4
    blt label_184
KAI_ASM_LABEL(label_183)  // Height 7: Partial bias load: vector loop
    ld1 { v16.4s }, [x23], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_183
KAI_ASM_LABEL(label_184)  // Height 7: Partial bias load: vector loop skip
    cbz x2, label_186
KAI_ASM_LABEL(label_185)  // Height 7: Partial bias load: element loop
    ldr s16, [x23], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_185
KAI_ASM_LABEL(label_186)  // Height 7: Partial bias load: element loop skip
KAI_ASM_LABEL(label_187)  // Height 7: Partial bias load: read skip
    mov x1, SP
    ldr q24, [x1, #0]
    b label_189
KAI_ASM_LABEL(label_188)  // Height 7: full width bias
    ldr q24, [x23, #0]
    add x23, x23, #0x10
KAI_ASM_LABEL(label_189)  // Height 7: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    mov v25.16b, v24.16b
    mov v26.16b, v24.16b
    mov v27.16b, v24.16b
    mov v28.16b, v24.16b
    mov v29.16b, v24.16b
    mov v30.16b, v24.16b
    b label_196
KAI_ASM_LABEL(label_190)  // Height 7: no bias
    tbz x28, #0, label_195
    ldr x1, [x0, #0x58]
    cmp x25, #0x4
    add x9, x26, x1
    add x8, x9, x1
    add x7, x8, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    bge label_193
    tbz x25, #1, label_191
    ldr d24, [x26], #0x8
    mov x1, #0x8
    ldr d25, [x9], #0x8
    ldr d26, [x8], #0x8
    ldr d27, [x7], #0x8
    ldr d28, [x6], #0x8
    ldr d29, [x5], #0x8
    ldr d30, [x4], #0x8
    tbz x25, #0, label_192
    ld1 { v24.s }[2], [x26]
    ld1 { v25.s }[2], [x9]
    ld1 { v26.s }[2], [x8]
    ld1 { v27.s }[2], [x7]
    ld1 { v28.s }[2], [x6]
    ld1 { v29.s }[2], [x5]
    ld1 { v30.s }[2], [x4]
    b label_192
KAI_ASM_LABEL(label_191)  // Height 7: Partial accumulate: partial_0_0
    ldr s24, [x26, #0]
    mov x1, #0
    ldr s25, [x9, #0]
    ldr s26, [x8, #0]
    ldr s27, [x7, #0]
    ldr s28, [x6, #0]
    ldr s29, [x5, #0]
    ldr s30, [x4, #0]
KAI_ASM_LABEL(label_192)  // Height 7: Partial accumulate: Done
    sub x26, x26, x1
    b label_194
KAI_ASM_LABEL(label_193)  // Height 7: full accumulate
    ldr q24, [x26, #0]
    ldr q25, [x9, #0]
    ldr q26, [x8, #0]
    ldr q27, [x7, #0]
    ldr q28, [x6, #0]
    ldr q29, [x5, #0]
    ldr q30, [x4, #0]
KAI_ASM_LABEL(label_194)  // Height 7: Apply scale
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    fmul v25.4s, v25.4s, v16.4s
    fmul v26.4s, v26.4s, v16.4s
    fmul v27.4s, v27.4s, v16.4s
    fmul v28.4s, v28.4s, v16.4s
    fmul v29.4s, v29.4s, v16.4s
    fmul v30.4s, v30.4s, v16.4s
    fmul v31.4s, v31.4s, v16.4s
    b label_196
KAI_ASM_LABEL(label_195)  // Height 7: no accumulate
    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    movi v28.16b, #0
    movi v29.16b, #0
    movi v30.16b, #0
KAI_ASM_LABEL(label_196)  // Height 7: setup done
    ldr x12, [x0, #0x28]
    tbnz x28, #3, label_197
    ldr x22, [x0, #0x20]
    ldr x21, [x0, #0x10]
    madd x22, x30, x12, x22
    add x20, x22, x12
    add x19, x20, x12
    add x17, x19, x12
    add x16, x17, x12
    add x15, x16, x12
    add x14, x15, x12
    b label_199
KAI_ASM_LABEL(label_197)  // Height 7: setup indirect input
    mov x27, #0
KAI_ASM_LABEL(label_198)  // Height 7: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x27, LSL #0x3]
    ldr x21, [x2, x27, LSL #0x3]
    add x1, x1, x30, LSL #3
    ldr x22, [x1, #0]
    ldr x20, [x1, #0x8]
    ldr x19, [x1, #0x10]
    ldr x17, [x1, #0x18]
    ldr x16, [x1, #0x20]
    ldr x15, [x1, #0x28]
    ldr x14, [x1, #0x30]
    cbnz x27, label_199
    add x22, x22, x12, LSL #2
    add x20, x20, x12, LSL #2
    add x19, x19, x12, LSL #2
    add x17, x17, x12, LSL #2
    add x16, x16, x12, LSL #2
    add x15, x15, x12, LSL #2
    add x14, x14, x12, LSL #2
KAI_ASM_LABEL(label_199)  // Height 7: input setup done
    cmp x21, #0x4
    blt label_202
    ldr q0, [x22, #0]
    cmp x21, #0x8
    ldr q1, [x20, #0]
    ldr q2, [x19, #0]
    ldr q3, [x17, #0]
    ldr q4, [x16, #0]
    ldr q5, [x15, #0]
    ldr q6, [x14, #0]
    ldr q8, [x24, #0]
    ldr q9, [x24, #0x10]
    ldr q10, [x24, #0x20]
    ldr q11, [x24, #0x30]
    blt label_201
KAI_ASM_LABEL(label_200)  // Height 7: Multiply loop: Main loop head
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v28.4s, v8.4s, v4.s[0]
    add x16, x16, #0x10
    fmla v29.4s, v8.4s, v5.s[0]
    add x15, x15, #0x10
    fmla v30.4s, v8.4s, v6.s[0]
    add x14, x14, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    add x24, x24, #0x40
    ldr d8, [x24, #0]
    fmla v25.4s, v9.4s, v1.s[1]
    fmla v26.4s, v9.4s, v2.s[1]
    ldr x11, [x24, #0x8]
    fmla v27.4s, v9.4s, v3.s[1]
    ldr x10, [x24, #0x18]
    fmla v28.4s, v9.4s, v4.s[1]
    ldr x9, [x24, #0x28]
    fmla v29.4s, v9.4s, v5.s[1]
    ldr x8, [x22, #0x8]
    fmla v30.4s, v9.4s, v6.s[1]
    ldr d9, [x24, #0x10]
    fmla v24.4s, v10.4s, v0.s[2]
    ldr x7, [x20, #0x8]
    fmla v25.4s, v10.4s, v1.s[2]
    ldr x6, [x19, #0x8]
    fmla v26.4s, v10.4s, v2.s[2]
    ldr x5, [x17, #0x8]
    fmla v27.4s, v10.4s, v3.s[2]
    ldr x4, [x16, #0x8]
    fmla v28.4s, v10.4s, v4.s[2]
    ldr x3, [x15, #0x8]
    fmla v29.4s, v10.4s, v5.s[2]
    ldr x2, [x14, #0x8]
    fmla v30.4s, v10.4s, v6.s[2]
    ldr d10, [x24, #0x20]
    fmla v24.4s, v11.4s, v0.s[3]
    ldr d0, [x22, #0]
    fmla v25.4s, v11.4s, v1.s[3]
    ldr d1, [x20, #0]
    fmla v26.4s, v11.4s, v2.s[3]
    ldr d2, [x19, #0]
    fmla v27.4s, v11.4s, v3.s[3]
    ldr d3, [x17, #0]
    fmla v28.4s, v11.4s, v4.s[3]
    ldr d4, [x16, #0]
    fmla v29.4s, v11.4s, v5.s[3]
    ldr d5, [x15, #0]
    fmla v30.4s, v11.4s, v6.s[3]
    ldr d6, [x14, #0]
    ldr d11, [x24, #0x30]
    sub x21, x21, #0x4
    ldr x1, [x24, #0x38]
    cmp x21, #0x8
    mov v8.d[1], x11
    prfm pldl1keep, [x22, #0x80]
    prfm pldl1keep, [x20, #0x80]
    mov v9.d[1], x10
    prfm pldl1keep, [x19, #0x80]
    mov v10.d[1], x9
    prfm pldl1keep, [x17, #0x80]
    mov v0.d[1], x8
    prfm pldl1keep, [x16, #0x80]
    mov v1.d[1], x7
    prfm pldl1keep, [x15, #0x80]
    mov v2.d[1], x6
    prfm pldl1keep, [x14, #0x80]
    mov v3.d[1], x5
    mov v4.d[1], x4
    mov v5.d[1], x3
    mov v6.d[1], x2
    mov v11.d[1], x1
    bge label_200
KAI_ASM_LABEL(label_201)  // Height 7: Multiply loop: Single iteration only
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v28.4s, v8.4s, v4.s[0]
    add x16, x16, #0x10
    fmla v29.4s, v8.4s, v5.s[0]
    add x15, x15, #0x10
    fmla v30.4s, v8.4s, v6.s[0]
    add x14, x14, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    sub x21, x21, #0x4
    fmla v25.4s, v9.4s, v1.s[1]
    prfm pldl1keep, [x22, #0x80]
    fmla v26.4s, v9.4s, v2.s[1]
    prfm pldl1keep, [x20, #0x80]
    fmla v27.4s, v9.4s, v3.s[1]
    prfm pldl1keep, [x19, #0x80]
    fmla v28.4s, v9.4s, v4.s[1]
    prfm pldl1keep, [x17, #0x80]
    fmla v29.4s, v9.4s, v5.s[1]
    prfm pldl1keep, [x16, #0x80]
    fmla v30.4s, v9.4s, v6.s[1]
    prfm pldl1keep, [x15, #0x80]
    fmla v24.4s, v10.4s, v0.s[2]
    prfm pldl1keep, [x14, #0x80]
    fmla v25.4s, v10.4s, v1.s[2]
    add x24, x24, #0x40
    fmla v26.4s, v10.4s, v2.s[2]
    fmla v27.4s, v10.4s, v3.s[2]
    fmla v28.4s, v10.4s, v4.s[2]
    fmla v29.4s, v10.4s, v5.s[2]
    fmla v30.4s, v10.4s, v6.s[2]
    fmla v24.4s, v11.4s, v0.s[3]
    fmla v25.4s, v11.4s, v1.s[3]
    fmla v26.4s, v11.4s, v2.s[3]
    fmla v27.4s, v11.4s, v3.s[3]
    fmla v28.4s, v11.4s, v4.s[3]
    fmla v29.4s, v11.4s, v5.s[3]
    fmla v30.4s, v11.4s, v6.s[3]
KAI_ASM_LABEL(label_202)  // Height 7: Multiply loop: Main loop skip
    cbz x21, label_204
KAI_ASM_LABEL(label_203)  // Height 7: Multiply loop: Odd block loop
    ldr s0, [x22], #0x4
    sub x21, x21, #0x1
    ldr s1, [x20], #0x4
    ldr s2, [x19], #0x4
    ldr s3, [x17], #0x4
    ldr s4, [x16], #0x4
    ldr s5, [x15], #0x4
    ldr s6, [x14], #0x4
    ldr q12, [x24, #0]
    add x24, x24, #0x10
    fmla v24.4s, v12.4s, v0.s[0]
    fmla v25.4s, v12.4s, v1.s[0]
    fmla v26.4s, v12.4s, v2.s[0]
    fmla v27.4s, v12.4s, v3.s[0]
    fmla v28.4s, v12.4s, v4.s[0]
    fmla v29.4s, v12.4s, v5.s[0]
    fmla v30.4s, v12.4s, v6.s[0]
    cbnz x21, label_203
KAI_ASM_LABEL(label_204)  // Height 7: Multiply loop: No odd multiplies
    tbz x28, #3, label_205
    ldr x1, [x0, #0x10]
    add x27, x27, #0x1
    cmp x27, x1
    bne label_198
KAI_ASM_LABEL(label_205)  // Height 7: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x26, #0]
    add x9, x26, x1
    add x8, x9, x1
    prfm pstl1keep, [x9, #0]
    add x7, x8, x1
    prfm pstl1keep, [x8, #0]
    add x6, x7, x1
    prfm pstl1keep, [x7, #0]
    add x5, x6, x1
    prfm pstl1keep, [x6, #0]
    add x4, x5, x1
    prfm pstl1keep, [x5, #0]
    prfm pstl1keep, [x4, #0]
    tbz x28, #1, label_206
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v18.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v17.4s }, [x2]
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v18.4s
    fmul v25.4s, v25.4s, v18.4s
    fmul v26.4s, v26.4s, v18.4s
    fmul v27.4s, v27.4s, v18.4s
    fmul v28.4s, v28.4s, v18.4s
    fmul v29.4s, v29.4s, v18.4s
    fmul v30.4s, v30.4s, v18.4s
    fmin v24.4s, v24.4s, v17.4s
    fmin v25.4s, v25.4s, v17.4s
    fmin v26.4s, v26.4s, v17.4s
    fmin v27.4s, v27.4s, v17.4s
    fmin v28.4s, v28.4s, v17.4s
    fmin v29.4s, v29.4s, v17.4s
    fmin v30.4s, v30.4s, v17.4s
    fmax v24.4s, v24.4s, v16.4s
    fmax v25.4s, v25.4s, v16.4s
    fmax v26.4s, v26.4s, v16.4s
    fmax v27.4s, v27.4s, v16.4s
    fmax v28.4s, v28.4s, v16.4s
    fmax v29.4s, v29.4s, v16.4s
    fmax v30.4s, v30.4s, v16.4s
KAI_ASM_LABEL(label_206)  // Height 7: No activation
    cmp x25, #0x4
    bge label_209
    tbz x25, #1, label_207
    str d24, [x26], #0x8
    str d25, [x9], #0x8
    str d26, [x8], #0x8
    str d27, [x7], #0x8
    str d28, [x6], #0x8
    str d29, [x5], #0x8
    str d30, [x4], #0x8
    tbz x25, #0, label_208
    st1 { v24.s }[2], [x26]
    st1 { v25.s }[2], [x9]
    st1 { v26.s }[2], [x8]
    st1 { v27.s }[2], [x7]
    st1 { v28.s }[2], [x6]
    st1 { v29.s }[2], [x5]
    st1 { v30.s }[2], [x4]
    b label_208
KAI_ASM_LABEL(label_207)  // Height 7: Partial direct writeback: partial_0_0
    str s24, [x26, #0]
    str s25, [x9, #0]
    str s26, [x8, #0]
    str s27, [x7, #0]
    str s28, [x6, #0]
    str s29, [x5, #0]
    str s30, [x4, #0]
KAI_ASM_LABEL(label_208)  // Height 7: Partial direct writeback: Done
    b label_210
KAI_ASM_LABEL(label_209)  // Height 7: Full writeback
    str q24, [x26, #0]
    add x26, x26, #0x10
    str q25, [x9, #0]
    str q26, [x8, #0]
    str q27, [x7, #0]
    str q28, [x6, #0]
    str q29, [x5, #0]
    str q30, [x4, #0]
KAI_ASM_LABEL(label_210)  // Height 7: Writeback done
    subs x25, x25, #0x4
    bgt label_182
    b label_241
KAI_ASM_LABEL(label_211)  // Height 8
    ldr x1, [x0, #0x58]
    ldr x26, [x0, #0x50]
    ldr x25, [x0, #0x8]
    ldr x24, [x0, #0x30]
    ldr x23, [x0, #0x40]
    madd x26, x30, x1, x26
KAI_ASM_LABEL(label_212)  // Height 8: Column loop
    cbz x23, label_220
    cmp x25, #0x4
    bge label_218
    cbnz x30, label_217
    mov x2, x25
    mov x1, SP
    cmp x2, #0x4
    blt label_214
KAI_ASM_LABEL(label_213)  // Height 8: Partial bias load: vector loop
    ld1 { v16.4s }, [x23], #0x10
    sub x2, x2, #0x4
    cmp x2, #0x4
    str q16, [x1, #0]
    add x1, x1, #0x10
    bge label_213
KAI_ASM_LABEL(label_214)  // Height 8: Partial bias load: vector loop skip
    cbz x2, label_216
KAI_ASM_LABEL(label_215)  // Height 8: Partial bias load: element loop
    ldr s16, [x23], #0x4
    subs x2, x2, #0x1
    str s16, [x1, #0]
    add x1, x1, #0x4
    bgt label_215
KAI_ASM_LABEL(label_216)  // Height 8: Partial bias load: element loop skip
KAI_ASM_LABEL(label_217)  // Height 8: Partial bias load: read skip
    mov x1, SP
    ldr q24, [x1, #0]
    b label_219
KAI_ASM_LABEL(label_218)  // Height 8: full width bias
    ldr q24, [x23, #0]
    add x23, x23, #0x10
KAI_ASM_LABEL(label_219)  // Height 8: bias load done
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    mov v25.16b, v24.16b
    mov v26.16b, v24.16b
    mov v27.16b, v24.16b
    mov v28.16b, v24.16b
    mov v29.16b, v24.16b
    mov v30.16b, v24.16b
    mov v31.16b, v24.16b
    b label_226
KAI_ASM_LABEL(label_220)  // Height 8: no bias
    tbz x28, #0, label_225
    ldr x1, [x0, #0x58]
    cmp x25, #0x4
    add x9, x26, x1
    add x8, x9, x1
    add x7, x8, x1
    add x6, x7, x1
    add x5, x6, x1
    add x4, x5, x1
    add x3, x4, x1
    bge label_223
    tbz x25, #1, label_221
    ldr d24, [x26], #0x8
    mov x1, #0x8
    ldr d25, [x9], #0x8
    ldr d26, [x8], #0x8
    ldr d27, [x7], #0x8
    ldr d28, [x6], #0x8
    ldr d29, [x5], #0x8
    ldr d30, [x4], #0x8
    ldr d31, [x3], #0x8
    tbz x25, #0, label_222
    ld1 { v24.s }[2], [x26]
    ld1 { v25.s }[2], [x9]
    ld1 { v26.s }[2], [x8]
    ld1 { v27.s }[2], [x7]
    ld1 { v28.s }[2], [x6]
    ld1 { v29.s }[2], [x5]
    ld1 { v30.s }[2], [x4]
    ld1 { v31.s }[2], [x3]
    b label_222
KAI_ASM_LABEL(label_221)  // Height 8: Partial accumulate: partial_0_0
    ldr s24, [x26, #0]
    mov x1, #0
    ldr s25, [x9, #0]
    ldr s26, [x8, #0]
    ldr s27, [x7, #0]
    ldr s28, [x6, #0]
    ldr s29, [x5, #0]
    ldr s30, [x4, #0]
    ldr s31, [x3, #0]
KAI_ASM_LABEL(label_222)  // Height 8: Partial accumulate: Done
    sub x26, x26, x1
    b label_224
KAI_ASM_LABEL(label_223)  // Height 8: full accumulate
    ldr q24, [x26, #0]
    ldr q25, [x9, #0]
    ldr q26, [x8, #0]
    ldr q27, [x7, #0]
    ldr q28, [x6, #0]
    ldr q29, [x5, #0]
    ldr q30, [x4, #0]
    ldr q31, [x3, #0]
KAI_ASM_LABEL(label_224)  // Height 8: Apply scale
    add x1, x0, #0x94
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v16.4s
    fmul v25.4s, v25.4s, v16.4s
    fmul v26.4s, v26.4s, v16.4s
    fmul v27.4s, v27.4s, v16.4s
    fmul v28.4s, v28.4s, v16.4s
    fmul v29.4s, v29.4s, v16.4s
    fmul v30.4s, v30.4s, v16.4s
    fmul v31.4s, v31.4s, v16.4s
    b label_226
KAI_ASM_LABEL(label_225)  // Height 8: no accumulate
    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    movi v28.16b, #0
    movi v29.16b, #0
    movi v30.16b, #0
    movi v31.16b, #0
KAI_ASM_LABEL(label_226)  // Height 8: setup done
    ldr x13, [x0, #0x28]
    tbnz x28, #3, label_227
    ldr x22, [x0, #0x20]
    ldr x21, [x0, #0x10]
    madd x22, x30, x13, x22
    add x20, x22, x13
    add x19, x20, x13
    add x17, x19, x13
    add x16, x17, x13
    add x15, x16, x13
    add x14, x15, x13
    add x12, x14, x13
    b label_229
KAI_ASM_LABEL(label_227)  // Height 8: setup indirect input
    mov x27, #0
KAI_ASM_LABEL(label_228)  // Height 8: String loop
    ldr x1, [x0, #0x20]
    ldr x2, [x0, #0x18]
    ldr x1, [x1, x27, LSL #0x3]
    ldr x21, [x2, x27, LSL #0x3]
    add x1, x1, x30, LSL #3
    ldr x22, [x1, #0]
    ldr x20, [x1, #0x8]
    ldr x19, [x1, #0x10]
    ldr x17, [x1, #0x18]
    ldr x16, [x1, #0x20]
    ldr x15, [x1, #0x28]
    ldr x14, [x1, #0x30]
    ldr x12, [x1, #0x38]
    cbnz x27, label_229
    add x22, x22, x13, LSL #2
    add x20, x20, x13, LSL #2
    add x19, x19, x13, LSL #2
    add x17, x17, x13, LSL #2
    add x16, x16, x13, LSL #2
    add x15, x15, x13, LSL #2
    add x14, x14, x13, LSL #2
    add x12, x12, x13, LSL #2
KAI_ASM_LABEL(label_229)  // Height 8: input setup done
    cmp x21, #0x4
    blt label_232
    ldr q0, [x22, #0]
    cmp x21, #0x8
    ldr q1, [x20, #0]
    ldr q2, [x19, #0]
    ldr q3, [x17, #0]
    ldr q4, [x16, #0]
    ldr q5, [x15, #0]
    ldr q6, [x14, #0]
    ldr q7, [x12, #0]
    ldr q8, [x24, #0]
    ldr q9, [x24, #0x10]
    ldr q10, [x24, #0x20]
    ldr q11, [x24, #0x30]
    blt label_231
KAI_ASM_LABEL(label_230)  // Height 8: Multiply loop: Main loop head
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v28.4s, v8.4s, v4.s[0]
    add x16, x16, #0x10
    fmla v29.4s, v8.4s, v5.s[0]
    add x15, x15, #0x10
    fmla v30.4s, v8.4s, v6.s[0]
    add x14, x14, #0x10
    fmla v31.4s, v8.4s, v7.s[0]
    add x12, x12, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    add x24, x24, #0x40
    ldr d8, [x24, #0]
    fmla v25.4s, v9.4s, v1.s[1]
    fmla v26.4s, v9.4s, v2.s[1]
    ldr x1, [x24, #0x8]
    fmla v27.4s, v9.4s, v3.s[1]
    ldr x11, [x24, #0x18]
    fmla v28.4s, v9.4s, v4.s[1]
    ldr x10, [x24, #0x28]
    fmla v29.4s, v9.4s, v5.s[1]
    ldr x9, [x22, #0x8]
    fmla v30.4s, v9.4s, v6.s[1]
    ldr x8, [x20, #0x8]
    fmla v31.4s, v9.4s, v7.s[1]
    ldr d9, [x24, #0x10]
    fmla v24.4s, v10.4s, v0.s[2]
    ldr x7, [x19, #0x8]
    fmla v25.4s, v10.4s, v1.s[2]
    ldr x6, [x17, #0x8]
    fmla v26.4s, v10.4s, v2.s[2]
    ldr x5, [x16, #0x8]
    fmla v27.4s, v10.4s, v3.s[2]
    ldr x4, [x15, #0x8]
    fmla v28.4s, v10.4s, v4.s[2]
    ldr x3, [x14, #0x8]
    fmla v29.4s, v10.4s, v5.s[2]
    ldr x2, [x12, #0x8]
    fmla v30.4s, v10.4s, v6.s[2]
    sub x21, x21, #0x4
    fmla v31.4s, v10.4s, v7.s[2]
    ldr d10, [x24, #0x20]
    fmla v24.4s, v11.4s, v0.s[3]
    ldr d0, [x22, #0]
    fmla v25.4s, v11.4s, v1.s[3]
    ldr d1, [x20, #0]
    fmla v26.4s, v11.4s, v2.s[3]
    ldr d2, [x19, #0]
    fmla v27.4s, v11.4s, v3.s[3]
    ldr d3, [x17, #0]
    fmla v28.4s, v11.4s, v4.s[3]
    ldr d4, [x16, #0]
    fmla v29.4s, v11.4s, v5.s[3]
    ldr d5, [x15, #0]
    fmla v30.4s, v11.4s, v6.s[3]
    ldr d6, [x14, #0]
    fmla v31.4s, v11.4s, v7.s[3]
    ldr d7, [x12, #0]
    ldr d11, [x24, #0x30]
    cmp x21, #0x8
    mov v8.d[1], x1
    ldr x1, [x24, #0x38]
    prfm pldl1keep, [x22, #0x80]
    mov v9.d[1], x11
    prfm pldl1keep, [x20, #0x80]
    mov v10.d[1], x10
    prfm pldl1keep, [x19, #0x80]
    mov v0.d[1], x9
    prfm pldl1keep, [x17, #0x80]
    mov v1.d[1], x8
    prfm pldl1keep, [x16, #0x80]
    mov v2.d[1], x7
    prfm pldl1keep, [x15, #0x80]
    mov v3.d[1], x6
    prfm pldl1keep, [x14, #0x80]
    mov v4.d[1], x5
    prfm pldl1keep, [x12, #0x80]
    mov v5.d[1], x4
    mov v6.d[1], x3
    mov v7.d[1], x2
    mov v11.d[1], x1
    bge label_230
KAI_ASM_LABEL(label_231)  // Height 8: Multiply loop: Single iteration only
    fmla v24.4s, v8.4s, v0.s[0]
    add x22, x22, #0x10
    fmla v25.4s, v8.4s, v1.s[0]
    add x20, x20, #0x10
    fmla v26.4s, v8.4s, v2.s[0]
    add x19, x19, #0x10
    fmla v27.4s, v8.4s, v3.s[0]
    add x17, x17, #0x10
    fmla v28.4s, v8.4s, v4.s[0]
    add x16, x16, #0x10
    fmla v29.4s, v8.4s, v5.s[0]
    add x15, x15, #0x10
    fmla v30.4s, v8.4s, v6.s[0]
    add x14, x14, #0x10
    fmla v31.4s, v8.4s, v7.s[0]
    add x12, x12, #0x10
    fmla v24.4s, v9.4s, v0.s[1]
    sub x21, x21, #0x4
    fmla v25.4s, v9.4s, v1.s[1]
    prfm pldl1keep, [x22, #0x80]
    fmla v26.4s, v9.4s, v2.s[1]
    prfm pldl1keep, [x20, #0x80]
    fmla v27.4s, v9.4s, v3.s[1]
    prfm pldl1keep, [x19, #0x80]
    fmla v28.4s, v9.4s, v4.s[1]
    prfm pldl1keep, [x17, #0x80]
    fmla v29.4s, v9.4s, v5.s[1]
    prfm pldl1keep, [x16, #0x80]
    fmla v30.4s, v9.4s, v6.s[1]
    prfm pldl1keep, [x15, #0x80]
    fmla v31.4s, v9.4s, v7.s[1]
    prfm pldl1keep, [x14, #0x80]
    fmla v24.4s, v10.4s, v0.s[2]
    prfm pldl1keep, [x12, #0x80]
    fmla v25.4s, v10.4s, v1.s[2]
    add x24, x24, #0x40
    fmla v26.4s, v10.4s, v2.s[2]
    fmla v27.4s, v10.4s, v3.s[2]
    fmla v28.4s, v10.4s, v4.s[2]
    fmla v29.4s, v10.4s, v5.s[2]
    fmla v30.4s, v10.4s, v6.s[2]
    fmla v31.4s, v10.4s, v7.s[2]
    fmla v24.4s, v11.4s, v0.s[3]
    fmla v25.4s, v11.4s, v1.s[3]
    fmla v26.4s, v11.4s, v2.s[3]
    fmla v27.4s, v11.4s, v3.s[3]
    fmla v28.4s, v11.4s, v4.s[3]
    fmla v29.4s, v11.4s, v5.s[3]
    fmla v30.4s, v11.4s, v6.s[3]
    fmla v31.4s, v11.4s, v7.s[3]
KAI_ASM_LABEL(label_232)  // Height 8: Multiply loop: Main loop skip
    cbz x21, label_234
KAI_ASM_LABEL(label_233)  // Height 8: Multiply loop: Odd block loop
    ldr s0, [x22], #0x4
    sub x21, x21, #0x1
    ldr s1, [x20], #0x4
    ldr s2, [x19], #0x4
    ldr s3, [x17], #0x4
    ldr s4, [x16], #0x4
    ldr s5, [x15], #0x4
    ldr s6, [x14], #0x4
    ldr s7, [x12], #0x4
    ldr q12, [x24, #0]
    add x24, x24, #0x10
    fmla v24.4s, v12.4s, v0.s[0]
    fmla v25.4s, v12.4s, v1.s[0]
    fmla v26.4s, v12.4s, v2.s[0]
    fmla v27.4s, v12.4s, v3.s[0]
    fmla v28.4s, v12.4s, v4.s[0]
    fmla v29.4s, v12.4s, v5.s[0]
    fmla v30.4s, v12.4s, v6.s[0]
    fmla v31.4s, v12.4s, v7.s[0]
    cbnz x21, label_233
KAI_ASM_LABEL(label_234)  // Height 8: Multiply loop: No odd multiplies
    tbz x28, #3, label_235
    ldr x1, [x0, #0x10]
    add x27, x27, #0x1
    cmp x27, x1
    bne label_228
KAI_ASM_LABEL(label_235)  // Height 8: no string loop
    ldr x1, [x0, #0x58]
    prfm pstl1keep, [x26, #0]
    add x9, x26, x1
    add x8, x9, x1
    prfm pstl1keep, [x9, #0]
    add x7, x8, x1
    prfm pstl1keep, [x8, #0]
    add x6, x7, x1
    prfm pstl1keep, [x7, #0]
    add x5, x6, x1
    prfm pstl1keep, [x6, #0]
    add x4, x5, x1
    prfm pstl1keep, [x5, #0]
    add x3, x4, x1
    prfm pstl1keep, [x4, #0]
    prfm pstl1keep, [x3, #0]
    tbz x28, #1, label_236
    add x1, x0, #0x90
    add x2, x0, #0xac
    ld1r { v18.4s }, [x1]
    add x1, x0, #0xa8
    ld1r { v17.4s }, [x2]
    ld1r { v16.4s }, [x1]
    fmul v24.4s, v24.4s, v18.4s
    fmul v25.4s, v25.4s, v18.4s
    fmul v26.4s, v26.4s, v18.4s
    fmul v27.4s, v27.4s, v18.4s
    fmul v28.4s, v28.4s, v18.4s
    fmul v29.4s, v29.4s, v18.4s
    fmul v30.4s, v30.4s, v18.4s
    fmul v31.4s, v31.4s, v18.4s
    fmin v24.4s, v24.4s, v17.4s
    fmin v25.4s, v25.4s, v17.4s
    fmin v26.4s, v26.4s, v17.4s
    fmin v27.4s, v27.4s, v17.4s
    fmin v28.4s, v28.4s, v17.4s
    fmin v29.4s, v29.4s, v17.4s
    fmin v30.4s, v30.4s, v17.4s
    fmin v31.4s, v31.4s, v17.4s
    fmax v24.4s, v24.4s, v16.4s
    fmax v25.4s, v25.4s, v16.4s
    fmax v26.4s, v26.4s, v16.4s
    fmax v27.4s, v27.4s, v16.4s
    fmax v28.4s, v28.4s, v16.4s
    fmax v29.4s, v29.4s, v16.4s
    fmax v30.4s, v30.4s, v16.4s
    fmax v31.4s, v31.4s, v16.4s
KAI_ASM_LABEL(label_236)  // Height 8: No activation
    cmp x25, #0x4
    bge label_239
    tbz x25, #1, label_237
    str d24, [x26], #0x8
    str d25, [x9], #0x8
    str d26, [x8], #0x8
    str d27, [x7], #0x8
    str d28, [x6], #0x8
    str d29, [x5], #0x8
    str d30, [x4], #0x8
    str d31, [x3], #0x8
    tbz x25, #0, label_238
    st1 { v24.s }[2], [x26]
    st1 { v25.s }[2], [x9]
    st1 { v26.s }[2], [x8]
    st1 { v27.s }[2], [x7]
    st1 { v28.s }[2], [x6]
    st1 { v29.s }[2], [x5]
    st1 { v30.s }[2], [x4]
    st1 { v31.s }[2], [x3]
    b label_238
KAI_ASM_LABEL(label_237)  // Height 8: Partial direct writeback: partial_0_0
    str s24, [x26, #0]
    str s25, [x9, #0]
    str s26, [x8, #0]
    str s27, [x7, #0]
    str s28, [x6, #0]
    str s29, [x5, #0]
    str s30, [x4, #0]
    str s31, [x3, #0]
KAI_ASM_LABEL(label_238)  // Height 8: Partial direct writeback: Done
    b label_240
KAI_ASM_LABEL(label_239)  // Height 8: Full writeback
    str q24, [x26, #0]
    add x26, x26, #0x10
    str q25, [x9, #0]
    str q26, [x8, #0]
    str q27, [x7, #0]
    str q28, [x6, #0]
    str q29, [x5, #0]
    str q30, [x4, #0]
    str q31, [x3, #0]
KAI_ASM_LABEL(label_240)  // Height 8: Writeback done
    subs x25, x25, #0x4
    bgt label_212
    add x30, x30, #0x8
    cmp x30, x29
    blt label_1
KAI_ASM_LABEL(label_241)  // Exit
    add SP, SP, #0x10
    ldp x21, x22, [sp, 16]
    ldp x23, x24, [sp, 32]
    ldp x25, x26, [sp, 48]
    ldp x27, x28, [sp, 64]
    ldp x29, x30, [sp, 80]
    ldp d8, d9, [sp, 96]
    ldp d10, d11, [sp, 112]
    ldr d12, [sp, 128]
    ldp x19, x20, [sp], 144
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_hybrid_fp32_mla_8x4_a55)

    KAI_ASM_END
