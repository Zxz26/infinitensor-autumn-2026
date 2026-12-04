"""C500 Add tile sweep and implicit patch GEMM; all layout views share storage."""
import argparse
from functools import partial
import json
from pathlib import Path
import runpy

import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.targets import PlatformProfile, default_platform_registry
import torch
import torch.nn.functional as F

from stage2a2_nt import add, gemm


def flat_tiles(x, y, out, block):
    return tuple(t.flatten().tile((block,)) for t in (x,y,out))


def vector_tiles(x,y,out,block):
    return tuple(t.tile((block,)) for t in (x,y,out))


def patch_layout(x, w, bias, out, m, n, k, transposed=False):
    lhs = x.flatten(end_dim=3).flatten(start_dim=1)
    rhs = w
    result = out.flatten(end_dim=3)
    if transposed:
        # Reverse dot operands and both matrix axes, preserving NCHW storage.
        result=result.permute((1,0))
        left=rhs.permute((1,0))
        right=lhs.permute((1,0))
        bias=bias.permute((1,0))
    else:
        left,right=lhs,rhs
    result=result.tile((m,n))
    a = left.tile((m,k)).tile((1,-1)).expand((-1,result.shape[1]))
    a.dtype = a.dtype.squeeze(0)
    b = right.tile((k,n)).tile((-1,1)).expand((result.shape[0],-1))
    b.dtype = b.dtype.squeeze(1)
    return (b,a,bias.tile((m,n)),result) if transposed else (a,b,bias.tile((m,n)),result)


def reversed_gemm(rhs,lhs,bias,out):
    acc = ntl.zeros(out.shape,dtype=ntl.float32)
    for j in range(lhs.shape[0]):
        acc += ntl.dot(lhs[j],rhs[j])
    out = (acc + bias.to(ntl.float32)).to(ntl.bfloat16)


def make(layout, application, tensors, name, **kw):
    specs = tuple(nt.Tensor(shape=tuple(t.shape), dtype=nt.bfloat16, other=0) for t in tensors)
    return nt.make(layout, application, specs, backend="triton", kernel_name=name,
                   max_num_configs=1, **kw)


def record(rows, directory, row, extra):
    rows.append(row)
    (directory/("ops-transpose.json" if extra=="transpose" else "ops-extra.json" if extra else "ops.json")).write_text(json.dumps(rows, indent=2, allow_nan=False))
    print(row["case"], row.get("tile"), row.get("median_ms"), row.get("error"), flush=True)


def main(d, helpers, extra):
    torch.manual_seed(421)
    rand, compare, measure = (helpers[k] for k in ("rand","compare","measure"))
    rows = []
    for width in (() if extra=="transpose" else (1152,) if extra else (4304,1152)):
        x = rand(10*1026,width)
        y = rand(width).expand_as(x) if width == 4304 else rand(*x.shape)
        out = torch.empty_like(x)
        expected = x+y
        for tile in ((512,1024,2048,4096,8192) if extra else (1024,2048,4096)):
            profile = PlatformProfile(name=f"c500-add-{tile}", device_types=("cuda",),
                                      backend_modes={"triton":frozenset({"jit"})},
                                      metadata={"triton_block_size":tile})
            default_platform_registry().register(profile, replace=True)
            row = dict(case="add-bias" if width==4304 else "add-residual",tile=tile,
                       grid=(x.numel()+tile-1)//tile,shape=[10,1026,width])
            try:
                args=(x.flatten(),y.flatten(),out.flatten()) if extra else (x,y,out)
                layout=vector_tiles if extra else flat_tiles
                row["layout"]="flat-1d" if extra else "flatten-2d"
                op = make(partial(layout,block=tile),add,args,f"b1_add_{width}_{tile}",
                          platform=profile.name)
                def run():
                    op(*args)
                out.fill_(float("nan"))
                run()
                row["accuracy"] = compare(out,expected,0,0)
                if not row["accuracy"]["mismatches"]:
                    row.update(measure(run,lambda:None))
            except Exception as exc:
                row["error"] = repr(exc)
            record(rows,d,row,extra)
    x,w,bias = rand(10,3,448,448),rand(1152,3,14,14)*0.04,rand(1152)*0.04
    out = torch.empty((10,1152,32,32),dtype=x.dtype,device=x.device)
    expected = F.conv2d(x,w,bias,stride=14)
    tensors=(x.view(10,3,32,14,32,14).permute(0,2,4,1,3,5),w.view(1152,588).T,
             bias.expand(10240,-1),out.permute(0,2,3,1))
    tiles=([(64,32,32),(128,32,32),(32,64,32),(64,64,16),(128,64,32)] if extra else
           [(32,32,32),(64,64,32),(64,64,64),(64,128,32)])
    if extra=="transpose":
        tiles=[(32,64,32),(64,32,32),(64,64,32),(128,64,32),(32,128,32),(64,128,32)]
    transpose=extra=="transpose"
    for m,n,k in tiles:
        row = dict(case="conv",tile=[m,n,k],input_stride=list(tensors[0].stride()),
                   output_stride=list(tensors[-1].stride()),external_copies=0,transposed_dot=transpose)
        try:
            op = make(partial(patch_layout,m=m,n=n,k=k,transposed=transpose),
                      reversed_gemm if transpose else gemm,tensors,f"b1_conv_{int(transpose)}_{m}_{n}_{k}")
            def run():
                op(*tensors)
            out.fill_(float("nan"))
            run()
            row["accuracy"] = compare(out,expected,0.016,0.012)
            if not row["accuracy"]["mismatches"]:
                row.update(measure(run,lambda:None))
        except Exception as exc:
            row["error"] = repr(exc)
        record(rows,d,row,extra)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--extra",action="store_true")
    p.add_argument("--transpose",action="store_true")
    args=p.parse_args()
    import stage2a2_nt
    helpers=runpy.run_path(str(Path(stage2a2_nt.__file__).with_name("bench-stage2a2.py")))
    with torch.inference_mode():
        main(args.directory,helpers,"transpose" if args.transpose else args.extra)
