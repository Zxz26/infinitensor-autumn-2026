"""Shared in-process NineToothed 0.26.0 mtgpu shim, MUSA AOT launcher, and Event timer.
Does NOT modify any file in src/NineToothed, src/InfiniOps, src/InfiniLM, or libinfiniops.so.
"""
import ast
import importlib.util
import os
import statistics
import struct
from pathlib import Path

import torch
import torch_musa  # noqa: F401
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import AttrsDescriptor
import ninetoothed as nt
from ninetoothed.compiler import lower

import mt_native

OUT = Path("build/2a")
OUT.mkdir(parents=True, exist_ok=True)

_SHIM_APPLIED = False


def apply_nt_mtgpu_shim():
    """In-memory compatibility shim for NineToothed 0.26.0 under mtgpu Triton 3.2.0."""
    global _SHIM_APPLIED
    if _SHIM_APPLIED:
        return
    import ninetoothed.backends.emitters.triton as nt_triton
    import ninetoothed.backends.emitters.ssa as nt_ssa
    import ninetoothed.frontend.python as nt_py
    import ninetoothed.ir.operations as nt_ops
    import ninetoothed.ir.ssa as ssa_mod

    # 1. Fix _EXP_INPUT `or` on tl.constexpr dtype in Triton 3.2.0
    nt_triton._EXP_INPUT = nt_triton._EXP_INPUT.replace(
        "if tensor_value.dtype == tl.float16 or tensor_value.dtype == tl.bfloat16:\n"
        "        return tensor_value.to(tl.float32)",
        "if tensor_value.dtype == tl.float16:\n"
        "        return tensor_value.to(tl.float32)\n"
        "    elif tensor_value.dtype == tl.bfloat16:\n"
        "        return tensor_value.to(tl.float32)",
    )

    # 2. Scalar splat without broadcast_to(()) + arange/program_id in TritonTarget
    orig_splat = nt_triton.TritonTarget.vector_splat

    def patched_splat(self, shape, value, dtype):
        if shape == "()":
            common = nt_triton.common
            dtype_expr = (
                dtype
                if isinstance(dtype, str) and (dtype.startswith("tl.") or dtype.endswith(".dtype"))
                else f"tl.{common.normalize_dtype(dtype)}"
            )
            return f"tl.cast({value}, {dtype_expr})"
        return orig_splat(self, shape, value, dtype)

    nt_triton.TritonTarget.vector_splat = patched_splat

    orig_loop_init = nt_triton.TritonTarget.loop_initializer

    def patched_loop_init(self, shape, value, dtype):
        if shape == "()":
            common = nt_triton.common
            dtype_expr = (
                dtype
                if isinstance(dtype, str) and (dtype.startswith("tl.") or dtype.endswith(".dtype"))
                else f"tl.{common.normalize_dtype(dtype)}"
            )
            return f"tl.cast({value}, {dtype_expr})"
        return orig_loop_init(self, shape, value, dtype)

    nt_triton.TritonTarget.loop_initializer = patched_loop_init

    orig_call = nt_triton.TritonTarget.call

    def patched_call(self, name, args):
        if name == "arange":
            return f"tl.arange({', '.join(args)})"
        if name == "program_id":
            return f"tl.program_id({', '.join(args)})"
        return orig_call(self, name, args)

    nt_triton.TritonTarget.call = patched_call

    # 3. Preserve literal endpoints for arange/program_id in ssa emitter
    orig_render = nt_ssa._render_unchecked_scalar_expr

    def patched_render(op, args, ctx):
        opcode = op.opcode
        target = ctx.target
        if opcode.startswith(("math.", "call.")):
            name = opcode.split(".", 1)[1]
            if name in {"arange", "program_id"}:
                args = tuple(
                    target.literal(producer.attrs["value"])
                    if (producer := ctx.operations.get(operand)) is not None
                    and producer.opcode == "arith.constant"
                    else arg
                    for operand, arg in zip(op.operands, args)
                )
        return orig_render(op, args, ctx)

    nt_ssa._render_unchecked_scalar_expr = patched_render

    # 4. Support ntl.arange(a, b) & ntl.program_id(axis) in frontend & verifier
    orig_lower_call = nt_py._ApplicationSSABuilder._lower_call

    def patched_lower_call(self, node, operations, env):
        name = nt_py._call_leaf_name(node.func)
        if name == "arange" and len(node.args) == 2 and all(
            isinstance(arg, ast.Constant) and type(arg.value) is int for arg in node.args
        ):
            operands = tuple(self._lower_expr(arg, operations, env).name for arg in node.args)
            extent = node.args[1].value - node.args[0].value
            return self._emit(
                operations,
                "call.arange",
                operands=operands,
                attrs={"callee": nt_py._unparse(node.func), "extent": extent},
                result_type=ssa_mod.Type(kind="tensor", shape=(str(extent),), dtype="int32"),
            )
        if name == "program_id" and len(node.args) == 1:
            axis = self._lower_expr(node.args[0], operations, env)
            return self._emit(
                operations,
                "call.program_id",
                operands=(axis.name,),
                attrs={"callee": nt_py._unparse(node.func)},
                result_type=ssa_mod.Type(kind="scalar", dtype="int32"),
            )
        return orig_lower_call(self, node, operations, env)

    nt_py._ApplicationSSABuilder._lower_call = patched_lower_call

    orig_verify = nt_ops.verify_operation_types

    def patched_verify(operation, value_types, *args, **kwargs):
        if operation.opcode in ("call.arange", "call.program_id"):
            return
        return orig_verify(operation, value_types, *args, **kwargs)

    nt_ops.verify_operation_types = patched_verify
    _SHIM_APPLIED = True


def _dtype_to_triton(dt_str):
    return {
        "bfloat16": "bf16",
        "float16": "fp16",
        "float32": "fp32",
        "int32": "i32",
        "int64": "i64",
        "uint8": "u8",
        "bf16": "bf16",
        "fp16": "fp16",
        "fp32": "fp32",
        "i32": "i32",
        "i64": "i64",
    }[dt_str]


def compile_and_bind(
    arrangement,
    application,
    specs,
    runtime_args,
    grid,
    name,
    *,
    block=256,
    num_warps=2,
    num_stages=1,
    en_wmma=False,
    const_strides=None,
    constexpr_params=None,
    aligned_inputs=(),
    divisible_by=None,
):
    """Lower with NineToothed, compile to .mubin via mtgpu Triton 3.2 AOT, and bind via MUSA Driver."""
    apply_nt_mtgpu_shim()
    os.environ.pop("CC", None)

    art = lower(
        arrangement,
        application,
        tuple(specs),
        backend="triton",
        kernel_name=name,
        max_num_configs=1,
    )
    src_path = OUT / f"{name}.triton.py"
    src_path.write_text(art.primary_source)
    spec = importlib.util.spec_from_file_location(f"nt_mod_{name}", src_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, f"{name}_kernel")

    meta = art.metadata["ssa"]["inputs"]
    declared = dict(const_strides or {})
    fixed = dict(constexpr_params or {})
    multiples = dict(divisible_by or {})
    aligned = set(aligned_inputs)

    constants = {}
    attributes = []
    bindings = {}  # arg_name -> (triton_sig_type, kind, uint64_val)
    owners = []

    for i, (inp, rt) in enumerate(zip(meta, runtime_args)):
        attrs = inp["type"]["attrs"]
        dt = _dtype_to_triton(attrs["source_dtype"])
        if attrs["source_ndim"]:
            # Tensor or (ptr, sizes, strides, owner)
            if isinstance(rt, torch.Tensor):
                ptr = int(rt.data_ptr())
                sizes = [int(s) for s in rt.shape]
                strides = [int(s) for s in rt.stride()]
                owners.append(rt)
            else:
                ptr, sizes, strides, owner = rt
                ptr = int(ptr)
                if owner is not None:
                    owners.append(owner)
            if i in aligned:
                if ptr % 16 != 0:
                    raise ValueError(f"unaligned input {i}: {hex(ptr)}")
                attributes.append(fn.arg_names.index(inp["name"]))
            bindings[inp["name"]] = ("*" + dt, "ptr", ptr)
            for axis, sym in enumerate(attrs["source_shape"]):
                val = sizes[axis]
                if (i, "sizes", axis) in fixed:
                    exp = fixed[(i, "sizes", axis)]
                    assert val == exp, (i, axis, val, exp)
                    if sym in fn.arg_names:
                        constants[sym] = exp
                if (i, "sizes", axis) in multiples:
                    assert val % 16 == 0, (i, axis, val)
                    if sym in fn.arg_names:
                        attributes.append(fn.arg_names.index(sym))
                bindings[sym] = ("i64", "i64", val & 0xFFFFFFFFFFFFFFFF)
            for axis, sym in enumerate(attrs["source_strides"]):
                val = strides[axis]
                if (i, "strides", axis) in fixed:
                    exp = fixed[(i, "strides", axis)]
                    assert val == exp, (i, axis, val, exp)
                    if sym in fn.arg_names:
                        constants[sym] = exp
                if (i, axis) in declared:
                    exp = declared[(i, axis)]
                    assert val == exp, (i, axis, val, exp)
                    if sym in fn.arg_names:
                        constants[sym] = exp
                if (i, "strides", axis) in multiples:
                    assert val % 16 == 0, (i, axis, val)
                    if sym in fn.arg_names:
                        attributes.append(fn.arg_names.index(sym))
                bindings[sym] = ("i64", "i64", val & 0xFFFFFFFFFFFFFFFF)
        else:
            # 0-D scalar
            if dt == "fp32":
                bits = struct.unpack("<I", struct.pack("<f", float(rt)))[0]
                bindings[inp["name"]] = ("fp32", "f32", bits)
            elif dt == "i32":
                bindings[inp["name"]] = ("i32", "i32", int(rt) & 0xFFFFFFFF)
            else:
                bindings[inp["name"]] = ("i64", "i64", int(rt) & 0xFFFFFFFFFFFFFFFF)

    if "BLOCK" in fn.arg_names:
        constants["BLOCK"] = block

    sig = {a: bindings[a][0] for a in fn.arg_names if a not in constants}
    desc = AttrsDescriptor()
    desc.property_values["tt.divisibility"] = 16
    desc.arg_properties["tt.divisibility"] = sorted(set(attributes))
    desc._init_slots()

    res = triton.compile(
        ASTSource(fn, sig, constants=constants, attrs=desc),
        options={"num_warps": num_warps, "num_stages": num_stages, "en_wmma": en_wmma},
    )
    mubin = res.asm["mubin"]
    info = res.metadata
    kinds = [bindings[a][1] for a in fn.arg_names if a not in constants]
    vals = [bindings[a][2] for a in fn.arg_names if a not in constants]
    stream = torch.musa.current_stream().musa_stream
    threads = info.num_warps * info.target.warp_size
    launcher = mt_native.bind_mubin(
        mubin, info.name, int(grid), int(threads), int(info.shared), stream, owners, kinds, vals
    )
    meta_out = dict(
        entry=info.name,
        mubin_bytes=len(mubin),
        shared=int(info.shared),
        num_warps=int(info.num_warps),
        warp_size=int(info.target.warp_size),
        threads=int(threads),
        num_stages=int(num_stages),
        en_wmma=bool(en_wmma),
        grid=int(grid),
    )
    return launcher, meta_out


def native(op, args, slot=-1, bias=False, mode=""):
    stream = torch.musa.current_stream().musa_stream
    return mt_native.bind(op, args, slot, stream, bias, mode, False)


def native_rtti(op, args, slot=-1, bias=False, mode=""):
    stream = torch.musa.current_stream().musa_stream
    return mt_native.bind(op, args, slot, stream, bias, mode, True)()


def timing(fn, reset=lambda: None, warmup=3, repeats=9):
    for _ in range(warmup):
        reset()
        fn()
    torch.musa.synchronize()
    samples = []
    for _ in range(repeats):
        reset()
        a = torch.musa.Event(enable_timing=True)
        b = torch.musa.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b))
    return dict(ms=statistics.median(samples), samples_ms=samples)
