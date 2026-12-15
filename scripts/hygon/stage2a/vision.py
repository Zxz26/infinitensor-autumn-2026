"""Goldmine 1 (Patch Conv) and Goldmine 2 (SigLIP Vision Dense FA) sweeps."""

import itertools
from functools import partial

import torch
import torch.nn.functional as functional
from bench import Case, bind, ceil_div, native, rand, recipe

CONV_TILES = ((64, 64, 16), (64, 64, 32), (128, 64, 32), (64, 128, 32))
ATTN_TILES = ((64, 64), (128, 64), (128, 32))


def _sweep(case, tiles, code_for, grid_for, args, fixed, out, tolerance):
    for tile in tiles:
        code = code_for(tile)
        grid = grid_for(*tile)
        for warps, stages in itertools.product((4, 8), (1, 2, 3)):
            tag = "x".join(map(str, tile)) + f"_w{warps}_s{stages}"
            factory = partial(bind, code, args, grid, warps, stages, fixed=fixed)
            case.trial(tag, factory, out, tolerance)
    return case.finish()


def convolution(batch, height, width, channels):
    image = rand(batch, 3, height, width)
    weight = rand(channels, 3, 14, 14)
    bias = rand(channels)
    pytorch = partial(functional.conv2d, image, weight, bias, stride=14)
    reference = functional.conv2d(image.float(), weight.float(), bias.float(), stride=14)
    out = torch.empty_like(reference, dtype=image.dtype)
    slot0 = native("conv", image, weight, bias, out)
    loops = 1 if batch * height * width >= 10 * 448 * 448 else 5
    case = Case("conv", [*image.shape, channels], reference, pytorch, slot0, out, loops)

    patches = image.unfold(2, 14, 14).unfold(3, 14, 14).permute(0, 2, 3, 1, 4, 5)
    rows = out.numel() // channels
    args = [
        patches,
        weight.flatten(1).T,
        bias[:, None].expand(channels, rows),
        channels,
        out.permute(0, 2, 3, 1),
    ]
    fixed = {
        (0, "strides", 5): 1,
        (1, "strides", 0): 1,
        (2, "strides", 0): 1,
        (2, "strides", 1): 0,
        (4, "strides", 2): 1,
    }
    code_for = partial(
        recipe,
        "convolution",
        "conv",
        "patch_layout",
        "patch_conv_bias",
        (6, 2, 2, 0, 4),
    )

    def grid_for(block_m, block_n, _block_k):
        return ceil_div(channels, block_m) * ceil_div(rows, block_n)

    return _sweep(case, CONV_TILES, code_for, grid_for, args, fixed, out, 0.05)


def _unfused_siglip(inputs, out):
    batch, length, heads, width = out.shape
    copies = [
        torch.empty_like(src, memory_format=torch.contiguous_format) for src in inputs
    ]
    query, key, value = [tensor.flatten(0, 1) for tensor in copies]
    scores = query.new_empty((batch * heads, length, length))
    context = torch.empty_like(query)
    calls = [native("copy", src, dst) for src, dst in zip(inputs, copies)]
    calls.extend(
        [
            native("qk", query, key.transpose(1, 2), scores),
            native("softmax", scores),
            native("gemm", scores, value, context),
            native("copy", context.view(batch, heads, length, width).transpose(1, 2), out),
        ]
    )

    def run():
        for call in calls:
            call()

    return run


def attention(batch, length):
    packed = rand(batch, length, 3, 16, 72)
    query, key, value = packed.unbind(2)
    inputs = [tensor.transpose(1, 2) for tensor in (query, key, value)]
    out = torch.empty_like(query, memory_format=torch.contiguous_format)

    def pytorch():
        return functional.scaled_dot_product_attention(*inputs).transpose(1, 2)

    reference = functional.scaled_dot_product_attention(
        *(tensor.float() for tensor in inputs)
    ).transpose(1, 2)
    loops = 1 if batch >= 10 else 5
    case = Case(
        "vision", list(out.shape), reference, pytorch, _unfused_siglip(inputs, out), out, loops
    )
    try:
        native("dense_support", query, key, value, out)()
        case.row["slot16_dense_descriptor"] = True
    except (RuntimeError, ValueError) as exc:
        case.row["slot16_dense_descriptor"] = str(exc)

    args = [tensor.as_strided(tensor.shape, (0,) * 4) for tensor in inputs]
    args.extend([length, query.stride(0), out.transpose(1, 2)])
    fixed = {(index, "strides", axis): 0 for index in range(3) for axis in range(4)}
    fixed.update({(5, "strides", axis): step for axis, step in enumerate((72, 1152, 1), 1)})
    code_for = partial(
        recipe,
        "attention",
        "vision",
        "vision_layout",
        "vision_dense_attn",
        (4, 4, 4, 0, 0, 4),
    )

    def grid_for(block_m, _block_n):
        return batch * 16 * ceil_div(length, block_m)

    return _sweep(case, ATTN_TILES, code_for, grid_for, args, fixed, out, 0.002)
