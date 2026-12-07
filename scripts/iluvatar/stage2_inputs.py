import torch
import torch.nn.functional as F



def inputs(case, shape, dtype):
    def rand(*sizes):
        return torch.randn(sizes,device="cuda",dtype=dtype)*0.25
    def empty(*sizes):
        return torch.full(sizes,float("nan"),device="cuda",dtype=dtype)
    if case=="conv":
        n,h,w,oc,kh,kw,bias=shape
        x, filt=rand(n,3,h,w),rand(oc,3,kh,kw)
        args=[x,filt]
        b=rand(oc) if bias else None
        if bias: args.append(b)
        out=empty(n,oc,h//kh,w//kw)
        return args+[out],[out],[F.conv2d(x,filt,b,stride=(kh,kw))]
    if case=="add":
        m,n,bias=shape
        x,y=rand(m,n),rand(n) if bias else rand(m,n)
        out=empty(m,n)
        return [x,y,out],[out],[x+y]
    m,n=shape[:2]
    if case=="silu":
        x,out=rand(m,2*n),empty(m,n)
        a,b=x.float().chunk(2,-1)
        return [x,out],[out],[(F.silu(a)*b).to(dtype)]
    if case=="gelu":
        x,out=rand(m,n),empty(m,n)
        return [x,out],[out],[F.gelu(x.float(),approximate=shape[2]).to(dtype)]
    if case=="rms":
        x,r,w=rand(m,n),rand(m,n),rand(n)
        summed=x+r
        return [x,r,w],[x,r],[(F.rms_norm(summed.float(),(n,),w.float(),1e-6)).to(dtype),summed]
    if case=="layer":
        x,w,b,out=rand(m,n),rand(n),rand(n),empty(m,n)
        return [x,w,b,out],[out],[F.layer_norm(x.float(),(n,),w.float(),b.float(),1e-5).to(dtype)]
    pos=torch.randperm(m+11,device="cuda")[:m].contiguous()
    q,k,cache=rand(m,n,128),rand(m,4,128),rand(m+11,128)
    c,s=cache[pos].float().unsqueeze(1).chunk(2,-1)
    def rotate(t):
        x,y=t.float().chunk(2,-1)
        return torch.cat([x*c-y*s,y*c+x*s],-1).to(dtype)
    return [pos,q,k,cache],[q,k],[rotate(q),rotate(k)]

def eager(case, args):
    """Same BF16 operands, FP32 intermediate arithmetic for activation and norm references."""
    x=args[0]
    if case=="conv":return F.conv2d(x,args[1],args[2],stride=14)
    if case=="add":return x+args[1]
    if case=="silu":
        a,b=x.float().chunk(2,-1)
        return (F.silu(a)*b).to(x.dtype)
    if case=="gelu":return F.gelu(x.float(),approximate="none").to(x.dtype)
    if case=="rms":
        summed=x+args[1]
        return F.rms_norm(summed.float(),(x.shape[-1],),args[2].float(),1e-6).to(x.dtype),summed
    if case=="layer":return F.layer_norm(x.float(),(x.shape[-1],),args[1].float(),args[2].float(),1e-5).to(x.dtype)
    pos,q,k,cache=args
    c,s=cache[pos].float().unsqueeze(1).chunk(2,-1)
    def rotate(t):
        a,b=t.float().chunk(2,-1)
        return torch.cat((a*c-b*s,b*c+a*s),dim=-1).to(t.dtype)
    return rotate(q),rotate(k)
