"""Tiled online attention applications for Corex. All page lookups happen on device."""
from functools import partial
import torch
import torch.nn.functional as F
import ninetoothed.language as ntl
from stage2_bench import bind,native,measure,timing,OUT
import json

def layout(q,k,v,o,m,n):
    def row(t):
        a=t.tile((1,1,m,128))
        a.dtype=a.dtype.squeeze((0,1))
        return a
    qa=row(q)
    def blocks(t):
        a=t.tile((1,1,n,128)).tile((1,1,-1,-1)).expand((-1,-1,qa.shape[-2],-1))
        a.dtype=a.dtype.squeeze((0,1,3))
        a.dtype.dtype=a.dtype.dtype.squeeze((0,1))
        return a
    return qa,blocks(k),blocks(v),row(o)

def dense(q,k,v,o):
    acc=ntl.zeros(q.shape,dtype=ntl.float32)
    den=ntl.full((q.shape[0],),0.,dtype=ntl.float32)
    peak=ntl.full((q.shape[0],),-1e20,dtype=ntl.float32)
    for i in range(k.shape[0]):
        score=ntl.dot(q,ntl.trans(k[i]))*0.11785113019775792
        score=ntl.where(k[i].offsets(-2)[None,:]<1026,score,-1e20)
        maximum=ntl.maximum(peak,ntl.max(score,1))
        prob=ntl.exp2((score-maximum[:,None])*1.44269504089)
        alpha=ntl.exp2((peak-maximum)*1.44269504089)
        acc=acc*alpha[:,None]+ntl.dot(prob.to(ntl.bfloat16),v[i])
        den=den*alpha+ntl.sum(prob,1)
        peak=maximum
    o=acc/den[:,None]

def vision():
    x=torch.randn((10,1026,3,16,72),device="cuda",dtype=torch.bfloat16)*0.25
    q,k,v=(a.transpose(1,2) for a in x.unbind(2))
    assert q.transpose(1,2).stride()==(3545856,3456,72,1)
    out=torch.empty_like(q)
    views=(q,k,v,out)
    # Chunk the independent batch axis for the full CPU FP32 reference.
    ref=torch.cat([F.scaled_dot_product_attention(a.cpu().float(),b.cpu().float(),c.cpu().float())
                   for a,b,c in zip(q.split(1),k.split(1),v.split(1))]).cuda()
    qt,kt,vt=[a.contiguous().view(160,1026,72) for a in (q,k,v)]
    logits=torch.empty((160,1026,1026),device="cuda",dtype=q.dtype)
    result=torch.empty_like(qt)
    f=native("gemm",[qt,kt.transpose(-1,-2),logits],"scaled")
    s=native("softmax",[logits])
    g=native("gemm",[logits,vt,result])
    native_out=torch.empty_like(out)
    def unfused():
        for src,dst in ((q,qt),(k,kt),(v,vt)):dst.view_as(src).copy_(src)
        f()
        s()
        g()
        native_out.copy_(result.view_as(q))
    sdpa=lambda:F.scaled_dot_product_attention(q,k,v)
    row=dict(case="vision",native=measure(unfused,[native_out],[ref]),
             pytorch=dict(max_abs=[(sdpa().float()-ref).abs().max().item()],**timing(sdpa)))
    gpu_ref=sdpa()
    row["native"]["max_abs_vs_sdpa"]=(native_out.float()-gpu_ref.float()).abs().max().item()
    row["tiles"]={}
    for m,n in [(32,32),(64,64),(32,64),(64,32)]:
        try:
            op=bind(partial(layout,m=m,n=n),dense,views,f"iv_vision_{m}_{n}")
            out.fill_(float("nan"))
            row["tiles"][f"{m}x{n}"]=measure(op,[out],[ref])
            row["tiles"][f"{m}x{n}"]["max_abs_vs_sdpa"]=(out.float()-gpu_ref.float()).abs().max().item()
        except Exception as exc:
            row["tiles"][f"{m}x{n}"]={"error":str(exc)[-500:]}
    correct=[r for r in row["tiles"].values() if r.get("max_abs",[1])[0] < 0.001]
    if not correct:raise ValueError(row["tiles"])
    row["nt"]=min(correct,key=lambda r:r["ms"])
    return row

if __name__=="__main__":
    torch.manual_seed(421)
    (OUT/"vision.json").write_text(json.dumps(vision(),indent=2,allow_nan=False))
