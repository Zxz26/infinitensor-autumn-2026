import ninetoothed.language as ntl

def patch_layout(x,w,bias,out,m,n,k):
    result=out.flatten(end_dim=3).permute((1,0)).tile((m,n))
    patches=x.flatten(end_dim=3).flatten(start_dim=1).permute((1,0))
    weights=w.permute((1,0))
    a=weights.tile((m,k)).tile((1,-1)).expand((-1,result.shape[1]))
    a.dtype=a.dtype.squeeze(0)
    b=patches.tile((k,n)).tile((-1,1)).expand((result.shape[0],-1))
    b.dtype=b.dtype.squeeze(1)
    return b,a,bias.tile((m,n)),result


def reversed_gemm(rhs,lhs,bias,out):
    acc = ntl.zeros(out.shape,dtype=ntl.float32)
    for j in range(lhs.shape[0]):
        acc += ntl.dot(lhs[j],rhs[j])
    out = (acc + ntl.load(bias.source.data_ptr() + ntl.minimum(bias.offsets(0),1151)).to(ntl.float32)[:,None]).to(ntl.bfloat16)




def tiles(*args, shape):
    return tuple(t.tile(shape) if t.ndim else t for t in args)




def add(x, y, out):
    out = x + y


def silu(x, gate, out):
    a = x.to(ntl.float32)
    out = (a / (1.0 + ntl.exp(-a))) * gate.to(ntl.float32)


def gelu(x, out):
    a = x.to(ntl.float32)
    out = (a * 0.5) * (1.0 + ntl.erf(a * 0.7071067811865475))


def norm(x, residual, weight, out, summed):
    rounded = (x.to(ntl.float32) + residual.to(ntl.float32)).to(ntl.bfloat16)
    val = rounded.to(ntl.float32)
    inv = ntl.rsqrt(ntl.sum(val * val, axis=1) / 3584.0 + 1e-6)
    out = (val * inv[:, None] * weight.to(ntl.float32)).to(ntl.bfloat16)
    summed = rounded



def layer(x,w,b,valid,out):
    a=x.to(ntl.float32)
    width=ntl.sum(valid,axis=1)
    avg=ntl.sum(a,axis=1)/width
    delta=a-avg[:,None]
    var=ntl.sum(ntl.where(valid>0,delta*delta,0.),axis=1)/width
    out=delta*ntl.rsqrt(var+1e-5)[:,None]*w.to(ntl.float32)+b.to(ntl.float32)

def rope(a,b,cache,pos,offset,out1,out2):
    c=ntl.load(cache.source.data_ptr()+pos*128+offset).to(ntl.float32)
    s=ntl.load(cache.source.data_ptr()+pos*128+offset+64).to(ntl.float32)
    x=a.to(ntl.float32)
    y=b.to(ntl.float32)
    out1=x*c-y*s
    out2=y*c+x*s
