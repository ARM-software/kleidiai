<!--
    SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>

    SPDX-License-Identifier: Apache-2.0
-->

# The micro-kernel naming scheme

This document describes the KleidiAI micro-kernel naming scheme.

## Naming Structure

The high level view of micro-kernel naming is generated from the documented
grammar rules:

- Micro-kernel source files use names beginning with `kai_`.
- Matmul micro-kernels use the `matmul_ukernel_name` grammar.
- Depthwise convolution micro-kernels describe the operation, buffers, filter, stride, output block, SIMD engine, and optional instruction through the `dwconv_ukernel_name` grammar.
- Softmax micro-kernels use the `softmax_ukernel_name` grammar.
- Micro-kernel directories use the `directory_name` grammar.

### Common Name Shapes

- Matmul LHS packing micro-kernels are named `kai_matmul_pack_lhs[_<orientation>]_<output>_<input>_<description>`. The optional orientation is `mxk` or `kxm`.
- Matmul RHS packing micro-kernels are named `kai_matmul_pack_rhs_<orientation>_<output>_<inputs>_<description>`. The orientation is `kxn` or `nxk`.
- Indirect matmul packing micro-kernels use `kai_imatmul_pack_` with the same operand and layout suffixes.
- Matmul compute micro-kernels are named `kai_<operation>_<output>_<LHS input>_<RHS input>_<description>`.
- Depthwise convolution micro-kernels are named with the depthwise operation, buffers, filter, stride, output block, SIMD engine, and optional instruction.
- Depthwise RHS packing micro-kernels are named `kai_dwconv_pack_rhs_<orientation>_<output>_<inputs>_<engine>`.
- Softmax micro-kernels are named `kai_<operation>_<output>_<input>_<dimensions>_<description>`.

For matmul-family compute micro-kernels, buffer descriptors appear in the order
destination, LHS input, then RHS input. The output descriptors of LHS and RHS
packing micro-kernels match the corresponding packed input descriptors of the
matmul micro-kernel.

### Packed Buffer Layouts

Packed buffers use a `p` suffix. The suffix can include a
`<width>x<height>` layout. A bare `p` indicates a packed representation whose
precise layout is documented by the micro-kernel API. For example, an auxiliary
lookup-table buffer can use a bare `p` when its interpreted data type is packed
using a micro-kernel-specific layout. For matmul-family names, the LHS packed
width is normally the row blocking dimension (`MR`), and the RHS packed width is
normally the column blocking dimension (`NR`). The packed height is the block
depth (`BD`), which is derived from the `KR` and `SR` values used by the
micro-kernel as `KR / SR`.

Packed buffers can also encode data order, packed scale type, and packed bias
type. Scale values are encoded as `s<type>` and bias values as `b<type>`.
Legacy `scalef*` and `biasf*` spellings are not valid in the grammar.

### How to Read the Grammar

- **`rule_name`**: Reference to another grammar rule.
- **`"text"`**: Literal text that appears in the name.
- **`a b`**: Sequence: `a` followed by `b`.
- **`a | b`**: Choice: either `a` or `b`.
- **`[a]`**: Optional expression.
- **`a+`**: One or more repetitions of `a`.
- **`(a b)`**: Grouped expression.
- **`@natural_int`**: Positive integer literal.
- **`@pow2_int`**: Power-of-two integer literal.
- **`@operand_type`**: Data type descriptor.

## Naming Rules

The documented naming rules are listed below.

### Micro-kernel directory name

Describes every micro-kernel directory name accepted by the naming rules.

**`directory_name`** = `"pack" | simplified_op`

### Simplified operation descriptor

Describes a compute operation and its abbreviated buffer descriptors in a micro-kernel directory name.

**`simplified_op`** = `operator_family ["_" fused_op] "_" simplified_buffer ("_" simplified_buffer)+`

### Micro-kernel name

Describes every micro-kernel name accepted by the naming rules.

**`kernel_name`** = `"kai_" operator_ukernel_name ["_" engine_suffix] ["_" uarch]`

where:

- **`["_" engine_suffix]`**: SIMD engine
- **`["_" uarch]`**: Target micro-architecture

### Operator-specific micro-kernel name

**`operator_ukernel_name`** = `matmul_ukernel_name | dwconv_ukernel_name | softmax_ukernel_name`

where:

- **`matmul_ukernel_name`**: Describes matmul micro-kernels
- **`dwconv_ukernel_name`**: Describes Depthwise convolution micro-kernels
- **`softmax_ukernel_name`**: Describes Softmax micro-kernels

### Matmul micro-kernel name

Uses `matmul` for direct matmul and `imatmul` for indirect matmul.

**`matmul_ukernel_name`** = `["i"] "matmul" ("_" matmul_compute_name | "_" matmul_pack_name)`

### Matmul packing micro-kernel description

**`matmul_pack_name`** = `(pack_lhs_op | pack_rhs_op) ("_" buffer) ("_" buffer)+`

where:

- **`pack_lhs_op | pack_rhs_op`**: Packing operation
- **`"_" buffer`**: Packed destination buffer
- **`("_" buffer)+`**: Input buffer(s)

### Matmul compute micro-kernel description

**`matmul_compute_name`** = `[fused_op "_"] buffer ("_" buffer)+ ("_" tile_size)`

where:

- **`[fused_op "_"]`**: Fused operation
- **`buffer`**: Destination buffer
- **`("_" buffer)+`**: Input buffer(s)
- **`"_" tile_size`**: Tile size

### Depthwise micro-kernel name

Describes names for depthwise micro-kernels.

**`dwconv_ukernel_name`** = `"dwconv" ("_" dwconv_compute_name | "_" dwconv_pack_rhs_name)`

### Depthwise RHS packing micro-kernel description

**`dwconv_pack_rhs_name`** = `"pack_rhs" ("_" buffer) ("_" buffer)+`

where:

- **`"pack_rhs"`**: RHS packing operation
- **`"_" buffer`**: Packed destination buffer
- **`("_" buffer)+`**: Input buffer(s)

### Depthwise compute micro-kernel description

**`dwconv_compute_name`** = `fused_op ("_" buffer) ("_" buffer)+ ("_" filter_size) ("_" dw_stride) ("_" dwconv_output_block_size)`

where:

- **`fused_op`**: Fused operation
- **`"_" buffer`**: Destination buffer
- **`("_" buffer)+`**: Input buffer(s)
- **`"_" filter_size`**: Filter size
- **`"_" dw_stride`**: Convolution stride
- **`"_" dwconv_output_block_size`**: Output block size

### Softmax micro-kernel name

Describes names for softmax micro-kernels.

**`softmax_ukernel_name`** = `"softmax" ("_" buffer) ("_" buffer) ("_" dims)`

where:

- **`"_" buffer`**: Destination buffer
- **`"_" buffer`**: Source buffer
- **`"_" dims`**: Number of softmax dimensions

### Softmax dimensions

Describes the number of dimensions over which softmax is performed.

**`dims`** = `@natural_int "d"`

### Target microarchitecture

Describes a target microarchitecture for which a micro-kernel is optimized.

**`uarch`** = `"cortexa55"`

### SIMD engine suffix

Specifies the SIMD engine and optional primary instruction or feature.

**`engine_suffix`** = `engine ["_" tech]`

### SIMD engine

Describes the SIMD engine targeted by the implementation.

**`engine`** = `"neon" | "sve" | "sve2" | "sve2p1" | "sme" | "sme2" | "sme2p1"`

### Primary instruction or feature

Describes the primary instruction or feature that most distinguishes the implementation from other implementations targeting the same SIMD engine.

**`tech`** = `"dot" | "dotprod" | "fexpa" | "i8mm" | "mla" | "mmla" | "mopa" | "mop4" | "mop4_mopa"`

where:

- **`"dot"`**: Dot product instruction family for SVE and SME
- **`"dotprod"`**: 8-bit integer dot product feature for Advanced SIMD
- **`"fexpa"`**: FEXPA instruction
- **`"i8mm"`**: 8-bit integer matrix multiplication feature for Advanced SIMD and SVE
- **`"mla"`**: Multiply-accumulate instruction family
- **`"mmla"`**: Matrix multiply-accumulate instruction family
- **`"mopa"`**: Matrix outer product and accumulate instruction family
- **`"mop4"`**: Quarter-tile outer product and accumulate using mop4 feature
- **`"mop4_mopa"`**: Quarter-tile outer product and accumulate feature, using both `mop4a` and `mopa` instructions

### Convolution stride

Describes the stride used by a depthwise convolution micro-kernel.

**`dw_stride`** = `"s" @natural_int`

### Convolution filter size

Describes the height-by-width filter shape used by a depthwise convolution micro-kernel.

**`filter_size`** = `@natural_int "x" @natural_int`

### LHS packing operation

Packs the left-hand operand. `mxk` refers to row-major storage and `kxm` refers to column-major storage.

**`pack_lhs_op`** = `"pack_lhs" ["_mxk" | "_kxm"]`

where:

- **`["_mxk" | "_kxm"]`**: Operand orientation

### RHS packing operation

Packs the right-hand operand. `kxn` refers to row major matrix, and `nxk` is column major.

**`pack_rhs_op`** = `"pack_rhs" ("_kxn" | "_nxk")`

where:

- **`"_kxn" | "_nxk"`**: operand orientation

### Fused operation

Describes an operation fused into a compute micro-kernel.

**`fused_op`** = `"clamp"`

where:

- **`"clamp"`**: Clamps the output values

### Directory buffer descriptor

Describes an input or output buffer in a micro-kernel directory name. Directory names use abbreviated descriptors and omit concrete packed layout details.

**`simplified_buffer`** = `[quantization] @operand_type [quantization_axis] ["p"]`

### Buffer descriptor

Describes an input or output buffer in a full micro-kernel name. Packed buffers include their concrete packed layout.

**`buffer`** = `[quantization] @operand_type [quantization_axis] [pack_description | superblock_description]`

where:

- **`[quantization]`**: Quantization indication
- **`@operand_type`**: The main data-type stored in buffer
- **`[quantization_axis]`**: If quantized, indicates quantization granularity
- **`[pack_description | superblock_description]`**: Buffer can either be packed, superblocked, or neither

### Packed buffer layout description

Describes the packed-buffer suffix of a full buffer descriptor.

**`pack_description`** = `packing_layout [pack_order] [scale_type] [bias_type]`

### Packed bias type

Describes the operand type used for bias values stored in a packed buffer.

**`bias_type`** = `"b" @operand_type`

### Superblock description

Describes superblocks.

**`superblock_description`** = `"k" @natural_int [scale_type] [pack_order]`

where:

- **`@natural_int`**: Number of values in each K-dimension superblock

### Packed scale type

Describes the operand type used for scale values stored in a packed buffer.

**`scale_type`** = `"s" @operand_type`

### Packing layout

Describes a packed buffer and its optional layout dimensions.

**`packing_layout`** = `"p" [size "x" size]`

where:

- **`[size "x" size]`**: Width and height of packed buffer layout

### Packed data order

Describes the ordering of values inside a packed buffer.

**`pack_order`** = `"s0s1" | "s1s0" | "s4s0" | "s16s0" | "s32s0"`

where:

- **`"s0s1"`**: Sequential values are stored high nibble first
- **`"s1s0"`**: Packing order of data is sequential
- **`"s4s0"`**: Packing order of data is interleaved with nibble distance of 4
- **`"s16s0"`**: Packing order of data is interleaved
- **`"s32s0"`**: Packing order of data is interleaved with nibble distance of 32

### Depthwise output block size

Describes the output block shape produced by a depthwise convolution micro-kernel. The `c` column size means all channels.

**`dwconv_output_block_size`** = `@natural_int "x" (@natural_int | "c")`

### Primary tile size

Describes the primary row-by-column tile computed by a micro-kernel.

**`tile_size`** = `size "x" size`

### Dimension size

Describes a dimension size, which can be a positive integer, a vector-length multiple using `vl`, a vector-scale multiple using `vs`, or a parametric `mr` or `nr` value.

**`size`** = `@natural_int | @natural_int "vl" | @natural_int "vs" | "mr" | "nr"`

where:

- **`@natural_int`**: Constant value
- **`@natural_int "vl"`**: Accumulator vector length multiple. Assuming 32-bit accumulation on a 512-bit configuration, `4vl` means 64 elements
- **`@natural_int "vs"`**: Vector scale multiplier, assuming a vector length of 128 bits. For a 512-bit configuration, `4vs` means 16 elements
- **`"mr"`**: Parametric size, given as argument to micro-kernel
- **`"nr"`**: Parametric size, given as argument to micro-kernel

### Quantization axis or block shape

Describes how quantization parameters are associated with data dimensions or blocks.

**`quantization_axis`** = `"cx" | "dx" | "d32" | "c32"`

where:

- **`"cx"`**: Per channel quantized
- **`"dx"`**: Per dimension quantized
- **`"d32"`**: Per-dimension block quantization, with block length multiple of 32
- **`"c32"`**: Per block quantization, with block length multiple of 32

### Quantization mode

Describes whether quantized data uses symmetric or asymmetric quantization.

**`quantization`** = `"qa" | "qs"`

where:

- **`"qa"`**: Asymmetrical quantization
- **`"qs"`**: Symmetrical quantization

### Operator family

Describes the operator family implemented by a micro-kernel.

**`operator_family`** = `"matmul" | "imatmul" | "dwconv" | "softmax"`

where:

- **`"matmul"`**: Direct matrix multiplication
- **`"imatmul"`**: Indirect matrix multiplication
- **`"dwconv"`**: Depthwise convolution
- **`"softmax"`**: Softmax

## Rule Enforcement

The naming scheme is implemented in `tools/naming/rules.py`. Micro-kernel and
directory names are checked by `tools/check_microkernel_names.py`, and CI uses
the same checker to enforce the rules.

This document is generated from the naming rules. Regenerate it with
`tools/check_microkernel_names.py --generate-documentation` after updating the
naming scheme.

## Known naming issues

Some legacy micro-kernel and directory names do not match the current grammar,
but are retained to preserve the existing API. The known exceptions are listed
in `tools/naming/issues.py`. To include them in checker output, run
`tools/check_microkernel_names.py --report-known-issues`.

## Full naming grammar

The grammar below is generated from the naming rules.

```text
directory_name = "pack" | simplified_op
simplified_op = operator_family ["_" fused_op] "_" simplified_buffer ("_" simplified_buffer)+
kernel_name = "kai_" operator_ukernel_name ["_" engine_suffix] ["_" uarch]
operator_ukernel_name = matmul_ukernel_name | dwconv_ukernel_name | softmax_ukernel_name
matmul_ukernel_name = ["i"] "matmul" ("_" matmul_compute_name | "_" matmul_pack_name)
matmul_pack_name = (pack_lhs_op | pack_rhs_op) ("_" buffer) ("_" buffer)+
matmul_compute_name = [fused_op "_"] buffer ("_" buffer)+ ("_" tile_size)
dwconv_ukernel_name = "dwconv" ("_" dwconv_compute_name | "_" dwconv_pack_rhs_name)
dwconv_pack_rhs_name = "pack_rhs" ("_" buffer) ("_" buffer)+
dwconv_compute_name = fused_op ("_" buffer) ("_" buffer)+ ("_" filter_size) ("_" dw_stride) ("_" dwconv_output_block_size)
softmax_ukernel_name = "softmax" ("_" buffer) ("_" buffer) ("_" dims)
dims = @natural_int "d"
uarch = "cortexa55"
engine_suffix = engine ["_" tech]
engine = "neon" | "sve" | "sve2" | "sve2p1" | "sme" | "sme2" | "sme2p1"
tech = "dot" | "dotprod" | "fexpa" | "i8mm" | "mla" | "mmla" | "mopa" | "mop4" | "mop4_mopa"
dw_stride = "s" @natural_int
filter_size = @natural_int "x" @natural_int
pack_lhs_op = "pack_lhs" ["_mxk" | "_kxm"]
pack_rhs_op = "pack_rhs" ("_kxn" | "_nxk")
fused_op = "clamp"
simplified_buffer = [quantization] @operand_type [quantization_axis] ["p"]
buffer = [quantization] @operand_type [quantization_axis] [pack_description | superblock_description]
pack_description = packing_layout [pack_order] [scale_type] [bias_type]
bias_type = "b" @operand_type
superblock_description = "k" @natural_int [scale_type] [pack_order]
scale_type = "s" @operand_type
packing_layout = "p" [size "x" size]
pack_order = "s0s1" | "s1s0" | "s4s0" | "s16s0" | "s32s0"
dwconv_output_block_size = @natural_int "x" (@natural_int | "c")
tile_size = size "x" size
size = @natural_int | @natural_int "vl" | @natural_int "vs" | "mr" | "nr"
quantization_axis = "cx" | "dx" | "d32" | "c32"
quantization = "qa" | "qs"
operator_family = "matmul" | "imatmul" | "dwconv" | "softmax"
```
