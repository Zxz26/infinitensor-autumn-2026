"""Elementwise BF16 recipes: broadcast/residual Add, Gelu (none), SiluAndMul."""

import ninetoothed.language as ntl

BLOCK: int = 1024
LAST: int = 1023


def broadcast_add_layout(lhs, rhs, num_cols, out):
    return lhs.tile((1, BLOCK)), rhs.tile((1, BLOCK)), num_cols, out.tile((1, BLOCK))


# [rows, width] + [width] -> out[row, col] = lhs[row, col] + rhs[col].
def broadcast_add_app(lhs, rhs, num_cols, out):
    pid = ntl.program_id(0)
    tiles_per_row = (num_cols + LAST) // BLOCK
    row = pid // tiles_per_row
    col = (pid % tiles_per_row) * BLOCK + ntl.arange(0, BLOCK)
    safe_col = ntl.minimum(col, num_cols - 1)
    lhs_val = ntl.load(lhs.source.data_ptr() + row * num_cols + safe_col)
    rhs_val = ntl.load(rhs.source.data_ptr() + safe_col)
    out = (lhs_val + rhs_val)[None, :]


def residual_add_layout(lhs, rhs, out):
    return lhs.tile((BLOCK,)), rhs.tile((BLOCK,)), out.tile((BLOCK,))


# Contiguous flat residual add: out = lhs + rhs.
def residual_add_app(lhs, rhs, out):
    out = lhs + rhs


def silu_and_mul_layout(src, half_width, out):
    return src.tile((1, BLOCK)), half_width, out.tile((1, BLOCK))


# Contiguous [rows, 2 * width]: out = silu(gate) * up.
def silu_and_mul_app(src, half_width, out):
    pid = ntl.program_id(0)
    tiles_per_row = (half_width + LAST) // BLOCK
    row = pid // tiles_per_row
    col = (pid % tiles_per_row) * BLOCK + ntl.arange(0, BLOCK)
    safe_col = ntl.minimum(col, half_width - 1)
    row_base = src.source.data_ptr() + row * (2 * half_width)
    gate = ntl.load(row_base + safe_col).to(ntl.float32)
    up = ntl.load(row_base + half_width + safe_col).to(ntl.float32)
    out = ((gate / (1.0 + ntl.exp(-gate))) * up)[None, :]


def gelu_none_layout(src, out):
    return src.tile((BLOCK,)), out.tile((BLOCK,))


# Contiguous flat exact GELU via erf.
def gelu_none_app(src, out):
    val = src.to(ntl.float32)
    out = (val * 0.5) * (1.0 + ntl.erf(val * 0.7071067811865475))


def flat_tiles(lhs, rhs, out):
    return tuple(tensor.flatten().tile((BLOCK,)) for tensor in (lhs, rhs, out))
