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

    KAI_ASM_CODE(a64_interleaved_u8u32_dot_8x12_x1)
    KAI_ASM_ALIGN

    KAI_ASM_GLOBAL(kai_ops_a64_interleaved_u8u32_dot_8x12_x1)

KAI_ASM_FUNCTION_TYPE(kai_ops_a64_interleaved_u8u32_dot_8x12_x1)
KAI_ASM_FUNCTION_LABEL(kai_ops_a64_interleaved_u8u32_dot_8x12_x1)
    stp d8, d9, [sp, -64]!
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]
    ldr x8, [x0, #0]
    ldr x7, [x0, #0x20]
    ldr x6, [x0, #0x68]
    cbz x8, label_8
    ldr x1, [x0, #0x60]
    cmp x1, #0
    cset x5, NE
KAI_ASM_LABEL(label_1)  // Height loop
    ldr x4, [x0, #0x8]
    ldr x3, [x0, #0x30]
    mov x2, x7
KAI_ASM_LABEL(label_2)  // Width loop
    ldr q2, [x3, #0]
    ldr q3, [x3, #0x10]
    mov x7, x2
    ldr q4, [x3, #0x20]
    ldr x1, [x0, #0x10]
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    ldr q0, [x7, #0]
    ldr q1, [x7, #0x10]
    movi v11.4s, #0
    add x1, x1, #0x3
    movi v12.4s, #0
    movi v13.4s, #0
    lsr x1, x1, #0x2
    movi v14.4s, #0
    movi v15.4s, #0
    prfm pldl1keep, [x7, #0]
    movi v16.4s, #0
    movi v17.4s, #0
    prfm pldl1keep, [x3, #0]
    movi v18.4s, #0
    movi v19.4s, #0
    sub x1, x1, #0x1
    prfm pldl1keep, [x3, #0x40]
    movi v20.4s, #0
    cmp x1, #0x2
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    prfm pldl1keep, [x7, #0x40]
    movi v25.4s, #0
    movi v26.4s, #0
    prfm pldl1keep, [x3, #0x80]
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0
    blt label_4
KAI_ASM_LABEL(label_3)  // main loop head
    KAI_ASM_INST(0x6f80e048)  // udot v8.4s, v2.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e04b)  // udot v11.4s, v2.16b, v0.4b[1]
    sub x1, x1, #0x2
    KAI_ASM_INST(0x6f80e84e)  // udot v14.4s, v2.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e851)  // udot v17.4s, v2.16b, v0.4b[3]
    cmp x1, #0x2
    KAI_ASM_INST(0x6f81e054)  // udot v20.4s, v2.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e057)  // udot v23.4s, v2.16b, v1.4b[1]
    prfm pldl1keep, [x7, #0x80]
    KAI_ASM_INST(0x6f81e85a)  // udot v26.4s, v2.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e85d)  // udot v29.4s, v2.16b, v1.4b[3]
    ldr q2, [x3, #0x30]
    KAI_ASM_INST(0x6f80e069)  // udot v9.4s, v3.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e06c)  // udot v12.4s, v3.16b, v0.4b[1]
    prfm pldl1keep, [x3, #0x100]
    KAI_ASM_INST(0x6f80e86f)  // udot v15.4s, v3.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e872)  // udot v18.4s, v3.16b, v0.4b[3]
    prfm pldl1keep, [x3, #0x140]
    KAI_ASM_INST(0x6f81e075)  // udot v21.4s, v3.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e078)  // udot v24.4s, v3.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e87b)  // udot v27.4s, v3.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e87e)  // udot v30.4s, v3.16b, v1.4b[3]
    ldr q3, [x3, #0x40]
    KAI_ASM_INST(0x6f80e08a)  // udot v10.4s, v4.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e08d)  // udot v13.4s, v4.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e890)  // udot v16.4s, v4.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e893)  // udot v19.4s, v4.16b, v0.4b[3]
    ldr q0, [x7, #0x20]
    KAI_ASM_INST(0x6f81e096)  // udot v22.4s, v4.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e099)  // udot v25.4s, v4.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e89c)  // udot v28.4s, v4.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e89f)  // udot v31.4s, v4.16b, v1.4b[3]
    ldr q1, [x7, #0x30]
    ldr q4, [x3, #0x50]
    add x7, x7, #0x40
    add x3, x3, #0x60
    KAI_ASM_INST(0x6f80e048)  // udot v8.4s, v2.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e04b)  // udot v11.4s, v2.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e84e)  // udot v14.4s, v2.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e851)  // udot v17.4s, v2.16b, v0.4b[3]
    KAI_ASM_INST(0x6f81e054)  // udot v20.4s, v2.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e057)  // udot v23.4s, v2.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e85a)  // udot v26.4s, v2.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e85d)  // udot v29.4s, v2.16b, v1.4b[3]
    ldr q2, [x3, #0]
    KAI_ASM_INST(0x6f80e069)  // udot v9.4s, v3.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e06c)  // udot v12.4s, v3.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e86f)  // udot v15.4s, v3.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e872)  // udot v18.4s, v3.16b, v0.4b[3]
    KAI_ASM_INST(0x6f81e075)  // udot v21.4s, v3.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e078)  // udot v24.4s, v3.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e87b)  // udot v27.4s, v3.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e87e)  // udot v30.4s, v3.16b, v1.4b[3]
    ldr q3, [x3, #0x10]
    KAI_ASM_INST(0x6f80e08a)  // udot v10.4s, v4.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e08d)  // udot v13.4s, v4.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e890)  // udot v16.4s, v4.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e893)  // udot v19.4s, v4.16b, v0.4b[3]
    ldr q0, [x7, #0]
    KAI_ASM_INST(0x6f81e096)  // udot v22.4s, v4.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e099)  // udot v25.4s, v4.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e89c)  // udot v28.4s, v4.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e89f)  // udot v31.4s, v4.16b, v1.4b[3]
    ldr q1, [x7, #0x10]
    ldr q4, [x3, #0x20]
    bge label_3
KAI_ASM_LABEL(label_4)  // main loop skip
    add x7, x7, #0x20
    add x3, x3, #0x30
    KAI_ASM_INST(0x6f80e048)  // udot v8.4s, v2.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e04b)  // udot v11.4s, v2.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e84e)  // udot v14.4s, v2.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e851)  // udot v17.4s, v2.16b, v0.4b[3]
    KAI_ASM_INST(0x6f81e054)  // udot v20.4s, v2.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e057)  // udot v23.4s, v2.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e85a)  // udot v26.4s, v2.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e85d)  // udot v29.4s, v2.16b, v1.4b[3]
    KAI_ASM_INST(0x6f80e069)  // udot v9.4s, v3.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e06c)  // udot v12.4s, v3.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e86f)  // udot v15.4s, v3.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e872)  // udot v18.4s, v3.16b, v0.4b[3]
    KAI_ASM_INST(0x6f81e075)  // udot v21.4s, v3.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e078)  // udot v24.4s, v3.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e87b)  // udot v27.4s, v3.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e87e)  // udot v30.4s, v3.16b, v1.4b[3]
    KAI_ASM_INST(0x6f80e08a)  // udot v10.4s, v4.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e08d)  // udot v13.4s, v4.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e890)  // udot v16.4s, v4.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e893)  // udot v19.4s, v4.16b, v0.4b[3]
    KAI_ASM_INST(0x6f81e096)  // udot v22.4s, v4.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e099)  // udot v25.4s, v4.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e89c)  // udot v28.4s, v4.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e89f)  // udot v31.4s, v4.16b, v1.4b[3]
    cbz x1, label_5
    ldr q0, [x7, #0]
    ldr q1, [x7, #0x10]
    add x7, x7, #0x20
    ldr q5, [x3, #0]
    ldr q6, [x3, #0x10]
    ldr q7, [x3, #0x20]
    add x3, x3, #0x30
    KAI_ASM_INST(0x6f80e0a8)  // udot v8.4s, v5.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e0ab)  // udot v11.4s, v5.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e8ae)  // udot v14.4s, v5.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e8b1)  // udot v17.4s, v5.16b, v0.4b[3]
    KAI_ASM_INST(0x6f81e0b4)  // udot v20.4s, v5.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e0b7)  // udot v23.4s, v5.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e8ba)  // udot v26.4s, v5.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e8bd)  // udot v29.4s, v5.16b, v1.4b[3]
    KAI_ASM_INST(0x6f80e0c9)  // udot v9.4s, v6.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e0cc)  // udot v12.4s, v6.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e8cf)  // udot v15.4s, v6.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e8d2)  // udot v18.4s, v6.16b, v0.4b[3]
    KAI_ASM_INST(0x6f81e0d5)  // udot v21.4s, v6.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e0d8)  // udot v24.4s, v6.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e8db)  // udot v27.4s, v6.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e8de)  // udot v30.4s, v6.16b, v1.4b[3]
    KAI_ASM_INST(0x6f80e0ea)  // udot v10.4s, v7.16b, v0.4b[0]
    KAI_ASM_INST(0x6fa0e0ed)  // udot v13.4s, v7.16b, v0.4b[1]
    KAI_ASM_INST(0x6f80e8f0)  // udot v16.4s, v7.16b, v0.4b[2]
    KAI_ASM_INST(0x6fa0e8f3)  // udot v19.4s, v7.16b, v0.4b[3]
    KAI_ASM_INST(0x6f81e0f6)  // udot v22.4s, v7.16b, v1.4b[0]
    KAI_ASM_INST(0x6fa1e0f9)  // udot v25.4s, v7.16b, v1.4b[1]
    KAI_ASM_INST(0x6f81e8fc)  // udot v28.4s, v7.16b, v1.4b[2]
    KAI_ASM_INST(0x6fa1e8ff)  // udot v31.4s, v7.16b, v1.4b[3]
KAI_ASM_LABEL(label_5)  // multiply loop done
    tbz x5, #0, label_6
    ldr q7, [x6, #0]
    ldr q3, [x6, #0x10]
    ldr q2, [x6, #0x20]
    ldr q1, [x6, #0x30]
    ldr q4, [x6, #0x40]
    ldr q6, [x6, #0x50]
    ldr q0, [x6, #0x60]
    ldr q5, [x6, #0x70]
    add v8.4s, v8.4s, v7.4s
    ldr q7, [x6, #0x80]
    add v9.4s, v9.4s, v3.4s
    ldr q3, [x6, #0x90]
    add v10.4s, v10.4s, v2.4s
    ldr q2, [x6, #0xa0]
    add v11.4s, v11.4s, v1.4s
    ldr q1, [x6, #0xb0]
    str q8, [x6, #0]
    ldr q8, [x6, #0xc0]
    str q9, [x6, #0x10]
    ldr q9, [x6, #0xd0]
    add v12.4s, v12.4s, v4.4s
    ldr q4, [x6, #0xe0]
    str q10, [x6, #0x20]
    ldr q10, [x6, #0xf0]
    str q11, [x6, #0x30]
    ldr q11, [x6, #0x100]
    add v13.4s, v13.4s, v6.4s
    ldr q6, [x6, #0x110]
    str q12, [x6, #0x40]
    ldr q12, [x6, #0x120]
    add v14.4s, v14.4s, v0.4s
    ldr q0, [x6, #0x130]
    add v15.4s, v15.4s, v5.4s
    ldr q5, [x6, #0x140]
    str q13, [x6, #0x50]
    ldr q13, [x6, #0x150]
    add v16.4s, v16.4s, v7.4s
    ldr q7, [x6, #0x160]
    add v17.4s, v17.4s, v3.4s
    ldr q3, [x6, #0x170]
    str q14, [x6, #0x60]
    add v18.4s, v18.4s, v2.4s
    str q15, [x6, #0x70]
    add v19.4s, v19.4s, v1.4s
    add v20.4s, v20.4s, v8.4s
    str q16, [x6, #0x80]
    add v21.4s, v21.4s, v9.4s
    add v22.4s, v22.4s, v4.4s
    str q17, [x6, #0x90]
    add v23.4s, v23.4s, v10.4s
    add v24.4s, v24.4s, v11.4s
    str q18, [x6, #0xa0]
    add v25.4s, v25.4s, v6.4s
    add v26.4s, v26.4s, v12.4s
    str q19, [x6, #0xb0]
    add v27.4s, v27.4s, v0.4s
    add v28.4s, v28.4s, v5.4s
    str q20, [x6, #0xc0]
    add v29.4s, v29.4s, v13.4s
    add v30.4s, v30.4s, v7.4s
    str q21, [x6, #0xd0]
    add v31.4s, v31.4s, v3.4s
    str q22, [x6, #0xe0]
    str q23, [x6, #0xf0]
    str q24, [x6, #0x100]
    str q25, [x6, #0x110]
    str q26, [x6, #0x120]
    str q27, [x6, #0x130]
    str q28, [x6, #0x140]
    str q29, [x6, #0x150]
    str q30, [x6, #0x160]
    str q31, [x6, #0x170]
    add x6, x6, #0x180
    b label_7
KAI_ASM_LABEL(label_6)  // No accumulation
    str q8, [x6, #0]
    str q9, [x6, #0x10]
    str q10, [x6, #0x20]
    str q11, [x6, #0x30]
    str q12, [x6, #0x40]
    str q13, [x6, #0x50]
    str q14, [x6, #0x60]
    str q15, [x6, #0x70]
    str q16, [x6, #0x80]
    str q17, [x6, #0x90]
    str q18, [x6, #0xa0]
    str q19, [x6, #0xb0]
    str q20, [x6, #0xc0]
    str q21, [x6, #0xd0]
    str q22, [x6, #0xe0]
    str q23, [x6, #0xf0]
    str q24, [x6, #0x100]
    str q25, [x6, #0x110]
    str q26, [x6, #0x120]
    str q27, [x6, #0x130]
    str q28, [x6, #0x140]
    str q29, [x6, #0x150]
    str q30, [x6, #0x160]
    str q31, [x6, #0x170]
    add x6, x6, #0x180
KAI_ASM_LABEL(label_7)  // Store done
    subs x4, x4, #0xc
    bgt label_2
    subs x8, x8, #0x8
    bgt label_1
KAI_ASM_LABEL(label_8)  // Exit
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    ldp d8, d9, [sp], 64
    ret
    KAI_ASM_FUNCTION_END(kai_ops_a64_interleaved_u8u32_dot_8x12_x1)

    KAI_ASM_END
