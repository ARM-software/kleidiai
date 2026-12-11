#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
#
# SPDX-License-Identifier: Apache-2.0
"""
Describe the naming rules for micro-kernels
"""
from naming.grammar import Doc
from naming.grammar import Expr
from naming.grammar import Grammar
from naming.grammar import NaturalInt
from naming.grammar import OneOf
from naming.grammar import OneOrMore
from naming.grammar import OperandType
from naming.grammar import Optional
from naming.grammar import ParseResult
from naming.grammar import Seq


grammar = Grammar()


@grammar.rule(
    title="Operator family",
    description="Describes the operator family implemented by a micro-kernel.",
)
def operator_family() -> Expr:
    return OneOf(
        Doc("matmul", description="Direct matrix multiplication"),
        Doc("imatmul", description="Indirect matrix multiplication"),
        Doc("dwconv", description="Depthwise convolution"),
        Doc("softmax", description="Softmax"),
    )


@grammar.rule(
    title="Quantization mode",
    description="Describes whether quantized data uses symmetric or asymmetric quantization.",
)
def quantization() -> Expr:
    return OneOf(
        Doc("qa", description="Asymmetrical quantization"),
        Doc("qs", description="Symmetrical quantization"),
    )


@grammar.rule(
    title="Quantization axis or block shape",
    description="Describes how quantization parameters are associated with data dimensions or blocks.",
)
def quantization_axis() -> Expr:
    return OneOf(
        Doc("cx", description="Per channel quantized"),
        Doc("dx", description="Per dimension quantized"),
        Doc(
            "d32",
            description="Per-dimension block quantization, with block length multiple of 32",
        ),
        Doc(
            "c32",
            description="Per block quantization, with block length multiple of 32",
        ),
    )


@grammar.rule(
    title="Dimension size",
    description=(
        "Describes a dimension size, which can be a positive integer, a "
        "vector-length multiple using `vl`, a vector-scale multiple using "
        "`vs`, or a parametric `mr` or `nr` value."
    ),
)
def size() -> Expr:
    return OneOf(
        Doc(NaturalInt(), description="Constant value"),
        Doc(
            Seq(NaturalInt(), "vl"),
            description=(
                "Accumulator vector length multiple. Assuming 32-bit accumulation "
                "on a 512-bit configuration, `4vl` means 64 elements"
            ),
        ),
        Doc(
            Seq(NaturalInt(), "vs"),
            description=(
                "Vector scale multiplier, assuming a vector length of 128 bits. "
                "For a 512-bit configuration, `4vs` means 16 elements"
            ),
        ),
        Doc("mr", description="Parametric size, given as argument to micro-kernel"),
        Doc("nr", description="Parametric size, given as argument to micro-kernel"),
    )


@grammar.rule(
    title="Primary tile size",
    description="Describes the primary row-by-column tile computed by a micro-kernel.",
)
def tile_size() -> Expr:
    return Seq(size, "x", size)


@grammar.rule(
    title="Depthwise output block size",
    description=(
        "Describes the output block shape produced by a depthwise convolution "
        "micro-kernel. The `c` column size means all channels."
    ),
)
def dwconv_output_block_size() -> Expr:
    # `c` refers to full channel output
    return Seq(NaturalInt(), "x", OneOf(NaturalInt(), "c"))


@grammar.rule(
    title="Packed data order",
    description="Describes the ordering of values inside a packed buffer.",
)
def pack_order() -> Expr:
    return OneOf(
        Doc("s0s1", description="Sequential values are stored high nibble first"),
        Doc("s1s0", description="Packing order of data is sequential"),
        Doc(
            "s4s0",
            description="Packing order of data is interleaved with nibble distance of 4",
        ),
        Doc("s16s0", description="Packing order of data is interleaved"),
        Doc(
            "s32s0",
            description="Packing order of data is interleaved with nibble distance of 32",
        ),
    )


@grammar.rule(
    title="Packing layout",
    description="Describes a packed buffer and its optional layout dimensions.",
)
def packing_layout() -> Expr:
    return Seq(
        "p",
        Doc(
            Optional(Seq(size, "x", size)),
            description="Width and height of packed buffer layout",
        ),
    )


@grammar.rule(
    title="Packed scale type",
    description="Describes the operand type used for scale values stored in a packed buffer.",
)
def scale_type() -> Expr:
    return Seq("s", OperandType())


@grammar.rule(
    title="Superblock description",
    description="Describes superblocks.",
)
def superblock_description() -> Expr:
    return Seq(
        "k",
        Doc(
            NaturalInt(),
            description="Number of values in each K-dimension superblock",
        ),
        Optional(scale_type),
        Optional(pack_order),
    )


@grammar.rule(
    title="Packed bias type",
    description="Describes the operand type used for bias values stored in a packed buffer.",
)
def bias_type() -> Expr:
    return Seq("b", OperandType())


@grammar.rule(
    title="Packed buffer layout description",
    description="Describes the packed-buffer suffix of a full buffer descriptor.",
)
def pack_description() -> Expr:
    return Seq(
        packing_layout,
        Optional(pack_order),
        Optional(scale_type),
        Optional(bias_type),
    )


@grammar.rule(
    title="Buffer descriptor",
    description=(
        "Describes an input or output buffer in a full micro-kernel name. "
        "Packed buffers include their concrete packed layout."
    ),
)
def buffer() -> Expr:
    return Seq(
        Doc(Optional(quantization), description="Quantization indication"),
        Doc(OperandType(), description="The main data-type stored in buffer"),
        Doc(
            Optional(quantization_axis),
            description="If quantized, indicates quantization granularity",
        ),
        Doc(
            Optional(
                OneOf(
                    pack_description,
                    superblock_description,
                )
            ),
            description="Buffer can either be packed, superblocked, or neither",
        ),
    )


@grammar.rule(
    title="Directory buffer descriptor",
    description=(
        "Describes an input or output buffer in a micro-kernel directory name. "
        "Directory names use abbreviated descriptors and omit concrete packed "
        "layout details."
    ),
)
def simplified_buffer() -> Expr:
    return Seq(
        Optional(quantization),
        OperandType(),
        Optional(quantization_axis),
        Optional("p"),
    )


@grammar.rule(
    title="Fused operation",
    description="Describes an operation fused into a compute micro-kernel.",
)
def fused_op() -> Expr:
    return OneOf(Doc("clamp", description="Clamps the output values"))


@grammar.rule(
    title="RHS packing operation",
    description=(
        "Packs the right-hand operand. `kxn` refers to row major matrix, "
        "and `nxk` is column major."
    ),
)
def pack_rhs_op() -> Expr:
    return Seq(
        "pack_rhs",
        Doc(OneOf("_kxn", "_nxk"), description="operand orientation"),
    )


@grammar.rule(
    title="LHS packing operation",
    description=(
        "Packs the left-hand operand. `mxk` refers to row-major storage "
        "and `kxm` refers to column-major storage."
    ),
)
def pack_lhs_op() -> Expr:
    return Seq(
        "pack_lhs",
        Doc(Optional(OneOf("_mxk", "_kxm")), description="Operand orientation"),
    )


@grammar.rule(
    title="Convolution filter size",
    description="Describes the height-by-width filter shape used by a depthwise convolution micro-kernel.",
)
def filter_size() -> Expr:
    return Seq(NaturalInt(), "x", NaturalInt())


@grammar.rule(
    title="Convolution stride",
    description="Describes the stride used by a depthwise convolution micro-kernel.",
)
def dw_stride() -> Expr:
    return Seq("s", NaturalInt())


@grammar.rule(
    title="Primary instruction or feature",
    description=(
        "Describes the primary instruction or feature that most distinguishes the "
        "implementation from other implementations targeting the same SIMD engine."
    ),
)
def tech() -> Expr:
    return OneOf(
        Doc("dot", description="Dot product instruction family for SVE and SME"),
        Doc(
            "dotprod", description="8-bit integer dot product feature for Advanced SIMD"
        ),
        Doc("fexpa", description="FEXPA instruction"),
        Doc(
            "i8mm",
            description="8-bit integer matrix multiplication feature for Advanced SIMD and SVE",
        ),
        Doc("mla", description="Multiply-accumulate instruction family"),
        Doc("mmla", description="Matrix multiply-accumulate instruction family"),
        Doc(
            "mopa", description="Matrix outer product and accumulate instruction family"
        ),
        Doc(
            "mop4",
            description="Quarter-tile outer product and accumulate using mop4 feature",
        ),
        Doc(
            "mop4_mopa",
            description="Quarter-tile outer product and accumulate feature, using both `mop4a` and `mopa` instructions",
        ),
    )


@grammar.rule(
    title="SIMD engine",
    description="Describes the SIMD engine targeted by the implementation.",
)
def engine() -> Expr:
    return OneOf("neon", "sve", "sve2", "sve2p1", "sme", "sme2", "sme2p1")


@grammar.rule(
    title="SIMD engine suffix",
    description="Specifies the SIMD engine and optional primary instruction or feature.",
)
def engine_suffix() -> Expr:
    return Seq(engine, Optional(Seq("_", tech)))


@grammar.rule(
    title="Target microarchitecture",
    description="Describes a target microarchitecture for which a micro-kernel is optimized.",
)
def uarch() -> Expr:
    return OneOf("cortexa55")


@grammar.rule(
    title="Softmax dimensions",
    description="Describes the number of dimensions over which softmax is performed.",
)
def dims() -> Expr:
    return Seq(NaturalInt(), "d")


@grammar.rule(
    title="Softmax micro-kernel name",
    description="Describes names for softmax micro-kernels.",
)
def softmax_ukernel_name() -> Expr:
    return Seq(
        "softmax",
        Doc(Seq("_", buffer), description="Destination buffer"),
        Doc(Seq("_", buffer), description="Source buffer"),
        Doc(Seq("_", dims), description="Number of softmax dimensions"),
    )


@grammar.rule(title="Depthwise compute micro-kernel description")
def dwconv_compute_name() -> Expr:
    return Seq(
        Doc(fused_op, description="Fused operation"),
        Doc(Seq("_", buffer), description="Destination buffer"),
        Doc(OneOrMore(Seq("_", buffer)), description="Input buffer(s)"),
        Doc(Seq("_", filter_size), description="Filter size"),
        Doc(Seq("_", dw_stride), description="Convolution stride"),
        Doc(Seq("_", dwconv_output_block_size), description="Output block size"),
    )


@grammar.rule(title="Depthwise RHS packing micro-kernel description")
def dwconv_pack_rhs_name() -> Expr:
    return Seq(
        Doc("pack_rhs", description="RHS packing operation"),
        Doc(Seq("_", buffer), description="Packed destination buffer"),
        Doc(OneOrMore(Seq("_", buffer)), description="Input buffer(s)"),
    )


@grammar.rule(
    title="Depthwise micro-kernel name",
    description="Describes names for depthwise micro-kernels.",
)
def dwconv_ukernel_name() -> Expr:
    return Seq(
        "dwconv",
        OneOf(
            Seq("_", dwconv_compute_name),
            Seq("_", dwconv_pack_rhs_name),
        ),
    )


@grammar.rule(title="Matmul compute micro-kernel description")
def matmul_compute_name() -> Expr:
    return Seq(
        Doc(Optional(Seq(fused_op, "_")), description="Fused operation"),
        Doc(buffer, description="Destination buffer"),
        Doc(OneOrMore(Seq("_", buffer)), description="Input buffer(s)"),
        Doc(Seq("_", tile_size), description="Tile size"),
    )


@grammar.rule(title="Matmul packing micro-kernel description")
def matmul_pack_name() -> Expr:
    return Seq(
        Doc(OneOf(pack_lhs_op, pack_rhs_op), description="Packing operation"),
        Doc(Seq("_", buffer), description="Packed destination buffer"),
        Doc(OneOrMore(Seq("_", buffer)), description="Input buffer(s)"),
    )


@grammar.rule(
    title="Matmul micro-kernel name",
    description="Uses `matmul` for direct matmul and `imatmul` for indirect matmul.",
)
def matmul_ukernel_name() -> Expr:
    return Seq(
        Optional("i"),
        "matmul",
        OneOf(
            Seq("_", matmul_compute_name),
            Seq("_", matmul_pack_name),
        ),
    )


@grammar.rule(
    title="Operator-specific micro-kernel name",
)
def operator_ukernel_name() -> Expr:
    return OneOf(
        Doc(matmul_ukernel_name, description="Describes matmul micro-kernels"),
        Doc(
            dwconv_ukernel_name,
            description="Describes Depthwise convolution micro-kernels",
        ),
        Doc(softmax_ukernel_name, description="Describes Softmax micro-kernels"),
    )


@grammar.rule(
    title="Micro-kernel name",
    description="Describes every micro-kernel name accepted by the naming rules.",
)
def kernel_name() -> Expr:
    return Seq(
        "kai_",
        operator_ukernel_name,
        Doc(Optional(Seq("_", engine_suffix)), description="SIMD engine"),
        Doc(Optional(Seq("_", uarch)), description="Target micro-architecture"),
    )


@grammar.rule(
    title="Simplified operation descriptor",
    description=(
        "Describes a compute operation and its abbreviated buffer descriptors in a "
        "micro-kernel directory name."
    ),
)
def simplified_op() -> Expr:
    return Seq(
        operator_family,
        Optional(Seq("_", fused_op)),
        "_",
        simplified_buffer,
        OneOrMore(Seq("_", simplified_buffer)),
    )


@grammar.rule(
    title="Micro-kernel directory name",
    description="Describes every micro-kernel directory name accepted by the naming rules.",
)
def directory_name() -> Expr:
    return OneOf("pack", simplified_op)


def parse_kernel_name(name: str) -> ParseResult:
    """Parse the kernel name against the naming rules."""
    return kernel_name.parse_full(name)


def parse_directory_name(name: str) -> ParseResult:
    """Parse the directory name against the naming rules."""
    return directory_name.parse_full(name)
