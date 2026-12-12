"""BF16 pointwise, normalization and packed QKV probes, with 50 launches per event pair."""

from functools import partial

import torch
import torch.nn.functional as functional
from bench import Case, bind, ceil_div, native, rand, recipe


def direct_pointer(tensor, shape):
    return tensor.as_strided(shape, (0,) * len(shape))


def strides(args, specialize_heads=False):
    """Specialize broadcast and unit strides. Keep token pitch dynamic for packed QKV."""
    fixed = {}
    for index, arg in enumerate(args):
        if isinstance(arg, int):
            continue
        for axis, step in enumerate(arg.stride()):
            if step in (0, 1) or (specialize_heads and axis == 1):
                fixed[index, "strides", axis] = step
    return fixed


def elementwise(name, rows, width):
    out = rand(rows, width)
    lhs = rand(rows, width * (2 if name == "silu" else 1))
    plans = []
    if name in ("broadcast", "residual"):
        rhs = rand(width) if name == "broadcast" else rand(rows, width)
        pytorch = partial(torch.add, lhs, rhs)
        slot0 = native("add", lhs, rhs, out)
        reference = pytorch()
        if name == "broadcast":
            plans.append(("flat", "flat_tiles", "residual_add_app", [lhs, rhs.expand_as(lhs), out]))
            plans.append(
                (
                    "row",
                    "broadcast_add_layout",
                    "broadcast_add_app",
                    [direct_pointer(t, out.shape) for t in (lhs, rhs)] + [width, out],
                )
            )
        else:
            plans.append(
                (
                    "flat",
                    "residual_add_layout",
                    "residual_add_app",
                    [t.flatten() for t in (lhs, rhs, out)],
                )
            )
    elif name == "gelu":
        pytorch = partial(functional.gelu, lhs, approximate="none")
        reference = functional.gelu(lhs.float()).bfloat16()
        slot0 = native("gelu", lhs, out)
        plans.append(("flat", "gelu_none_layout", "gelu_none_app", [lhs.flatten(), out.flatten()]))
    elif name == "silu":
        gate, up = lhs.chunk(2, -1)

        def pytorch():
            return functional.silu(gate) * up

        reference = (functional.silu(gate.float()) * up.float()).bfloat16()
        slot0 = native("silu", lhs[None], out[None])
        plans.append(
            (
                "row",
                "silu_and_mul_layout",
                "silu_and_mul_app",
                [direct_pointer(lhs, out.shape), width, out],
            )
        )

    case = Case(name, [rows, width], reference, pytorch, slot0, out, 50)
    tolerance = 1e-9 if name in ("broadcast", "residual") else 0.004
    for kind, layout, app, args in plans:
        ranks = tuple(0 if isinstance(arg, int) else arg.ndim for arg in args)
        aligned = [(index, "shape", rank - 1) for index, rank in enumerate(ranks) if rank]
        for block in (1024, 2048, 4096):
            code = recipe("elementwise", name + kind, layout, app, ranks, (block,))
            grid = rows * ceil_div(width, block) if kind == "row" else ceil_div(out.numel(), block)
            for warps in (4, 8):
                factory = partial(
                    bind, code, args, grid, warps, block=block, fixed=strides(args), div16=aligned
                )
                case.trial(f"{kind}_{block}_w{warps}", factory, out, tolerance)
    return case.finish()


def normalization(case, args, out, reset=None, check=None):
    name = case.row["op"]
    rows, width = case.row["shape"]
    block = 1 << (width - 1).bit_length()
    ranks = tuple(0 if isinstance(arg, int) else 2 for arg in args)
    code = recipe("normalization", name, name + "_layout", name + "_app", ranks, (block,))
    for warps in (1, 2, 4, 8):
        factory = partial(bind, code, args, rows, warps, block=block, fixed=strides(args))
        case.trial(f"{block}_w{warps}", factory, out, 0.016, reset, check)
    return case.finish()


def layer(rows, width):
    src, weight, bias = rand(rows, width), rand(width), rand(width)
    out = torch.empty_like(src)
    pytorch = partial(functional.layer_norm, src, (width,), weight, bias, 1e-5)
    reference = functional.layer_norm(src.float(), (width,), weight.float(), bias.float(), 1e-5)
    slot0 = native("layer", src, weight, bias, out)
    case = Case("layer", list(src.shape), reference.bfloat16(), pytorch, slot0, out, 50)
    return normalization(case, [src, weight.expand_as(src), bias.expand_as(src), width, out], out)


def exact(tensor, expected, field):
    if not torch.equal(tensor.view(torch.int16), expected.view(torch.int16)):
        raise ValueError(field)
    return {field: 0.0}


def rms(rows, width):
    src, skip, weight = rand(rows, width), rand(rows, width), rand(width)
    out, residual = torch.empty_like(src), torch.empty_like(skip)
    summed = src + skip
    reference = functional.rms_norm(summed.float(), (width,), weight.float(), 1e-6).bfloat16()

    def pytorch():
        return functional.rms_norm(src + skip, (width,), weight, 1e-6)

    def reset():
        out.copy_(src)
        residual.copy_(skip)

    def check():
        return exact(residual, summed, "residual_max_abs")

    slot0 = native("rms", out[None], residual[None], weight)
    case = Case("rms", list(src.shape), reference, pytorch, slot0, out, 50, reset)
    reset()
    slot0()
    case.row["native"].update(check())
    args = [out, residual, weight.expand_as(src), width, out, residual]
    return normalization(case, args, out, reset, check)


def rope(batch, heads):
    packed = rand(batch, 36, 128)
    work = torch.empty_like(packed)
    positions = torch.randperm(batch + 11, device="cuda")[:batch]
    angles = rand(batch + 11, 64).float()
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
    first, second = packed[:, :32].chunk(2, -1)

    def pytorch():
        cosine, sine = cache[positions, None].float().chunk(2, -1)
        return torch.cat(
            (first * cosine - second * sine, second * cosine + first * sine), dim=-1
        ).bfloat16()

    def reset():
        work.copy_(packed)

    def check():
        return exact(work[:, 32:], packed[:, 32:], "v_max_abs")

    out = work[:, :32]
    slot0 = native("rope", positions, work[:, :heads], work[:, 28:32], cache)
    case = Case("rope", [batch, heads, 128], pytorch(), pytorch, slot0, out, 50, reset)
    reset()
    slot0()
    case.row["native"].update(check())
    case.row.update(token_stride=out.stride(0), mode="28+4" if heads == 28 else "32")
    left, right = out.chunk(2, -1)
    args = [
        left,
        right,
        direct_pointer(cache, left.shape),
        direct_pointer(positions, left.shape),
        32,
        left,
        right,
    ]
    code = recipe("rotary", "rope", "rope_layout", "rope_app", (3, 3, 3, -3, 0, 3, 3), ())
    for warps in (1, 2, 4):
        factory = partial(
            bind,
            code,
            args,
            batch * 32,
            warps,
            block=64,
            fixed=strides(args, specialize_heads=True),
        )
        case.trial(f"64_w{warps}", factory, out, 0.008, reset, check)
    return case.finish()
