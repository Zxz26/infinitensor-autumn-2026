from functools import partial
import json
from pathlib import Path
from statistics import median
import torch
import ninetoothed as nt
import iv_native
import stage2_recipes as recipes
from stage2_inputs import eager,inputs

# Triton 3.2 fails to compile Python "or" on two constexpr dtype comparisons.
# Preserve helper semantics, in this isolated prototype process only.
from ninetoothed.backends.emitters import triton as emitter
emitter._EXP_INPUT = emitter._EXP_INPUT.replace(
    "if tensor_value.dtype == tl.float16 or tensor_value.dtype == tl.bfloat16:",
    "if tensor_value.dtype == tl.float16:\n        return tensor_value.to(tl.float32)\n    elif tensor_value.dtype == tl.bfloat16:")

OUT=Path("build/2a")
def native(op,args,mode=""):
    return iv_native.bind(op,args,0,torch.cuda.current_stream().cuda_stream,True,mode,False)

def bind(layout,fn,args,name):
    specs=tuple(nt.Tensor(shape=tuple(x.shape),dtype=str(x.dtype).split(".")[-1],other=0) for x in args)
    op=nt.make(layout,fn,specs,kernel_name=name+"_iv32",backend="triton",max_num_configs=1)
    return lambda:op(*args)

def timing(fn,reset=lambda:None):
    for _ in range(3):
        reset()
        fn()
    samples=[]
    for _ in range(9):
        reset()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b))
    return dict(ms=median(samples),samples_ms=samples)

def measure(fn,outs,refs,reset=lambda:None):
    reset()
    fn()
    errors=[(out.float()-ref.float()).abs().max().item() for out,ref in zip(outs,refs,strict=True)]
    return dict(max_abs=errors,**timing(fn,reset))

def bench(case,shape):
    args,outs,refs=inputs(case,shape,torch.bfloat16)
    saved=[v.clone() for v in outs] if case in ("rms","rope") else []
    def reset():
        for v,s in zip(outs,saved):v.copy_(s)
    row=dict(op=case,shape=shape,native=measure(native(case,args,"none"),outs,refs,reset))
    reset()
    row["pytorch"]=timing(lambda:eager(case,args))
    candidates=[]
    if case=="conv":
        x,w,b,out=args
        n,c,h,z=x.shape
        oh,ow=h//14,z//14
        views=(x.view(n,c,oh,14,ow,14).permute(0,2,4,1,3,5),w.view(1152,588).T,b.view(-1,1).expand(-1,n*oh*ow),out.permute(0,2,3,1))
        for m,n,k in ((64,64,32),(64,64,16),(32,64,32)):
            candidates.append((recipes.reversed_gemm,partial(recipes.patch_layout,m=m,n=n,k=k),views,f"tile_{m}_{n}_{k}"))
    elif case=="rope":
        pos,q,k,cache=args
        launches=[]
        for inp in (q,k):
            a,b=inp[0].chunk(2,-1)
            offsets=torch.arange(64,device="cuda",dtype=torch.int32).expand_as(a)
            views=(a,b,cache.as_strided(a.shape,(0,0)),pos.int().expand_as(a),offsets,a,b)
            launches.append(bind(partial(recipes.tiles,shape=(1,64)),recipes.rope,views,f"iv_rope_{a.shape[0]}"))
        def run():
            for launch in launches:launch()
        row["nt"]={"two_launches":measure(run,outs,refs,reset)}
        return row
    else:
        m,n=shape[:2]
        if case=="rms":
            x,r,w=args
            x,r=x.view(m,n),r.view(m,n)
            fn,views,tile=recipes.norm,(x,r,w.expand_as(x),x,r),(1,4096)
        elif case=="layer":
            x,w,b,out=args
            valid=torch.ones(1,n,device="cuda",dtype=torch.int32).expand_as(x)
            fn,views,tile=recipes.layer,(x,w.expand_as(x),b.expand_as(x),valid,out),(1,1<<(n-1).bit_length())
        elif case=="silu":
            x,out=args
            a,b=x.view(m,2*n).chunk(2,-1)
            fn,views,tile=recipes.silu,(a,b,out.view(m,n)),(1,1024)
        elif case=="gelu":
            fn,views,tile=recipes.gelu,tuple(x.flatten() for x in args),(1024,)
        else:
            x,y,out=args
            fn,views,tile=recipes.add,(x,y.expand_as(x),out),(1,2048)
            if not shape[2]:views,tile=tuple(v.flatten() for v in views),(1024,)
        candidates.append((fn,partial(recipes.tiles,shape=tile),views,"tile_"+"_".join(map(str,tile))))
    row["nt"]={}
    for fn,layout,views,label in candidates:
        try:
            op=bind(layout,fn,views,"iv_"+case+"_"+label)
            if not saved:
                for target in outs:target.fill_(float("nan"))
            row["nt"][label]=measure(op,outs,refs,reset)
        except Exception as exc:
            row["nt"][label]={"error":str(exc)[-2000:]}
    return row

if __name__=="__main__":
    torch.manual_seed(421)
    cases={"conv":[(10,14,14364,1152,14,14,True),(10,448,448,1152,14,14,True)],
           "add":[(10260,4304,True),(10260,1152,False)],"rms":[(m,3584) for m in (1,4,702)],
           "silu":[(m,18944) for m in (1,4,702)],"gelu":[(10260,4304,"none")],
           "layer":[(10260,1152),(64,3584)],"rope":[(1,28)]}
    rows=[]
    for name,shapes in cases.items():
        for shape in shapes:
            try:row=bench(name,shape)
            except Exception as exc:row=dict(op=name,shape=shape,error=repr(exc))
            rows.append(row)
            print(name,shape,str(row.get("error",row.get("nt")))[:200],flush=True)
            (OUT/"ops.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
