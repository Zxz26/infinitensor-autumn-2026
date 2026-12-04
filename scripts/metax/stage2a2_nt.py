"""Standalone NineToothed expressions and a MACA loader for the emitted launcher."""
import ctypes
import json
import os
from pathlib import Path
import subprocess

import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.compiler import lower
import torch


def add_layout(x, y, out):
    return tuple(t.tile((1, 256)) for t in (x, y, out))


def add(x, y, out):
    out = x + y


def norm_layout(x, residual, weight, out, summed):
    return tuple(t.tile((1, 4096)) for t in (x, residual, weight, out, summed))


def norm(x, residual, weight, out, summed):
    rounded = (x.to(ntl.float32) + residual.to(ntl.float32)).to(ntl.bfloat16)
    val = rounded.to(ntl.float32)
    inv = ntl.rsqrt(ntl.sum(val * val, axis=1) / 3584.0 + 1e-6)
    out = (val * inv[:, None] * weight.to(ntl.float32)).to(ntl.bfloat16)
    summed = rounded


def gemm_layout(lhs, rhs, bias, out):
    tile = out.tile((32, 32))
    a = lhs.tile((32, 32)).tile((1, -1)).expand((-1, tile.shape[1]))
    a.dtype = a.dtype.squeeze(0)
    b = rhs.tile((32, 32)).tile((-1, 1)).expand((tile.shape[0], -1))
    b.dtype = b.dtype.squeeze(1)
    return a, b, bias.tile((32, 32)), tile


def gemm(lhs, rhs, bias, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(lhs.shape[0]):
        acc += ntl.dot(lhs[k], rhs[k])
    out = (acc + bias.to(ntl.float32)).to(ntl.bfloat16)


def bind(layout, application, tensors, backend, build):
    specs = tuple(nt.Tensor(t.ndim, dtype=nt.bfloat16, other=0) for t in tensors)
    name = "stage2_" + application.__name__
    directory = build / backend / name
    directory.mkdir(exist_ok=True, parents=True)
    options = dict(backend=backend, kernel_name=name, output_dir=directory, max_num_configs=1)
    if backend == "triton":
        kernel = nt.make(layout, application, specs, **options)
        return lambda: kernel(*tensors)

    if application is gemm:
        # MACA 3.8 cu-bridge does not expose the emitted NVIDIA WMMA API.
        from ninetoothed.targets import PlatformProfile, default_platform_registry
        profile = PlatformProfile(name="c500-probe", compute_arch="xcore1000",
                                  backend_modes={"cuda": frozenset({"jit"})},
                                  metadata={"cuda": {"arch": "native", "wmma": False}})
        default_platform_registry().register(profile)
        options["platform"] = profile.name
    lower(layout, application, specs, write=True, **options)
    meta = json.loads((directory / (name + ".cuda.json")).read_text())
    maca = Path(os.environ["MACA_PATH"])
    prelude = directory / "compat.hpp"
    prelude.write_text("namespace mxmaca {}\n")
    library = directory / (name + ".so")
    subprocess.run(["mxcc", "-x", "maca", "--offload-arch=xcore1000", "-O3", "-fPIC", "-shared",
                    "-I" + str(maca / "tools/cu-bridge/include"), "-include", str(prelude),
                    str(directory / (name + ".cu")), "-L" + str(maca / "lib"),
                    "-lmcruntime", "-lruntime_cu", "-o", str(library)], check=True)
    params = {}
    arguments = {}
    for spec, tensor in zip(meta["ssa"]["inputs"], tensors, strict=True):
        arguments[spec["name"]] = tensor
        attrs = spec["type"]["attrs"]
        params.update(zip(attrs["source_shape"], tensor.shape, strict=True))
        params.update(zip(attrs["source_strides"], tensor.stride(), strict=True))
    call = getattr(ctypes.CDLL(str(library)), "launch_" + name)
    ptrs = [arguments[key].data_ptr() for key in meta["variables"] + meta["outputs"]]
    values = [params[key] for key in meta["shape_params"]]
    call.argtypes = [ctypes.c_void_p]*len(ptrs) + [ctypes.c_int64]*len(values) + [ctypes.c_void_p]
    stream = torch.cuda.current_stream().cuda_stream

    def launch():
        status = call(*ptrs, *values, stream)
        if status:
            raise RuntimeError(f"{name} returned {status}")
    return launch


def prepare(op, backend, build, *tensors):
    if op == "add":
        x, y, out = tensors
        width = x.size(-1)
        views = [t.reshape(-1,width) for t in (x,y,out)]
        views[1] = views[1].expand_as(views[0])
        return bind(add_layout, add, views, backend, build)
    if op == "norm":
        x, r, weight, out, summed = (a.view(-1,3584) for a in tensors)
        return bind(norm_layout, norm, (x,r,weight.expand_as(x),out,summed), backend, build)

    x, w, bias, out = tensors
    # Non-overlapping 14x14 patches. Packing and restoring contiguous NCHW
    # are GPU copies inside the timed callable; matrix multiply and bias are NT.
    patch_view = x.view(10,3,32,14,32,14).permute(0,2,4,1,3,5)
    patches = torch.empty((10240,588), dtype=x.dtype, device=x.device)
    product = torch.empty((10240,1152), dtype=x.dtype, device=x.device)
    execute = bind(gemm_layout, gemm,
                   (patches,w.view(1152,588).T,bias.expand_as(product),product), backend, build)
    def run():
        patches.view_as(patch_view).copy_(patch_view)
        execute()
        out.copy_(product.view(10,32,32,1152).permute(0,3,1,2))
    return run
