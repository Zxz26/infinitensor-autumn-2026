"""Stable paged Split-KV with four asynchronous NineToothed Triton launches."""
from functools import partial
import ninetoothed as nt
import ninetoothed.language as ntl
import torch


def row_layout(*args, width, outputs):
    arranged=[]
    for i,t in enumerate(args):
        n=1 if i>=len(args)-outputs else width
        outer=(1,)*(t.ndim-2)
        a=t.tile((*outer,1,n))
        if outer:
            a.dtype=a.dtype.squeeze(tuple(range(len(outer))))
        arranged.append(a)
    return tuple(arranged)


def scores(q,k,page,offset,out):
    key=ntl.load(k.source.data_ptr()+(page*131072+offset))
    dot=ntl.sum(q.to(ntl.float32)*key.to(ntl.float32),axis=1)
    out=(dot*0.08838834764831845)[:,None]


def softmax_page(score,pos,length,prob,peak,den):
    valid=pos<length
    masked=ntl.where(valid,score,-1.0e20)
    maximum=ntl.max(masked,axis=1)
    p=ntl.where(valid,ntl.exp(masked-maximum[:,None]),0.0)
    prob=p
    peak=maximum[:,None]+ntl.zeros(score.shape,dtype=ntl.float32)
    den=ntl.sum(p,axis=1)[:,None]+ntl.zeros(score.shape,dtype=ntl.float32)


def numerator(prob,v,page,offset,out):
    value=ntl.load(v.source.data_ptr()+(page*131072+offset))
    out=ntl.sum(prob*value.to(ntl.float32),axis=1)[:,None]


def combine(part,peak,den,out):
    factor=ntl.exp(peak-ntl.max(peak,axis=1)[:,None])
    num=ntl.sum(part*factor,axis=1)
    norm=ntl.sum(den*factor,axis=1)
    out=(num/norm)[:,None].to(ntl.bfloat16)


def bind(fn,tensors,width,outputs,tag):
    specs=tuple(nt.Tensor(shape=tuple(t.shape),dtype=str(t.dtype).split(".")[-1],other=0)
                for t in tensors)
    op=nt.make(partial(row_layout,width=width,outputs=outputs),fn,specs,backend="triton",
               kernel_name=f"b1_{fn.__name__}_{tag}",max_num_configs=1)
    return lambda:op(*tensors)


def prepare(q,k,v,length,table,out):
    b,p=table.shape
    shape=(b,28,p,256,128)
    tag=f"{b}_{p}"
    def ids(n):
        return torch.arange(n,device=q.device,dtype=torch.int32)
    def scratch(shape):
        return torch.empty(shape,device=q.device,dtype=torch.float32)
    # Static within-page offsets. Page IDs and valid lengths stay on device
    # and are read afresh on every launch. Seven Q heads share each KV head.
    addr=((ids(28)//7).view(1,28,1,1,1)*128+
          ids(256).view(1,1,1,256,1)*512+ids(128)).expand(shape)
    page=table.view(b,1,p,1,1).expand(shape)
    qv=q.view(b,28,1,1,128).expand(shape)
    score=scratch(shape[:-1])
    ks=k.as_strided(shape,(0,)*5)
    one=bind(scores,(qv,ks,page,addr,score.unsqueeze(-1)),128,1,tag)
    pos=ids(p*256).view(1,1,p,256).expand_as(score)
    prob=scratch(score.shape)
    peak=scratch(score.shape)
    den=scratch(peak.shape)
    two=bind(softmax_page,(score,pos,length.view(b,1,1,1).expand_as(score),prob,peak,den),
             256,0,tag)
    pv=prob.unsqueeze(-1).expand(shape).transpose(-1,-2)
    vs=v.as_strided(pv.shape,(0,)*5)
    part=scratch((b,28,p,128))
    three=bind(numerator,(pv,vs,page.transpose(-1,-2),addr.transpose(-1,-2),part.unsqueeze(-1)),
               256,1,tag)
    merge_args=(part.transpose(-1,-2),peak[...,:1].expand_as(part).transpose(-1,-2),
                den[...,:1].expand_as(part).transpose(-1,-2),out.view(b,28,128,1))
    four=bind(combine,merge_args,1<<(p-1).bit_length(),1,tag)
    def run():
        one()
        two()
        three()
        four()
    return run

def matrix_tile(t,rows,cols):
    a=t.tile((1,1,1,1,rows,cols))
    a.dtype=a.dtype.squeeze((0,1,2,3))
    return a


def flash_layout(q,k,v,page_t,addr_t,page,addr,pos,length,weighted,peak,den,chunk):
    return (matrix_tile(q,16,128),matrix_tile(k,128,chunk),matrix_tile(v,chunk,128),
            matrix_tile(page_t,128,chunk),matrix_tile(addr_t,128,chunk),
            matrix_tile(page,chunk,128),matrix_tile(addr,chunk,128),matrix_tile(pos,16,chunk),
            matrix_tile(length,16,chunk),matrix_tile(weighted,16,128),
            matrix_tile(peak,16,128),matrix_tile(den,16,128))


def flash_partial(q,k,v,page_t,addr_t,page,addr,pos,length,weighted,peak,den):
    offsets=page*131072+addr
    key_t=ntl.load(k.source.data_ptr()+(page_t*131072+addr_t))
    value=ntl.load(v.source.data_ptr()+offsets)
    logits=ntl.dot(q,key_t)*0.08838834764831845
    masked=ntl.where(pos<length,logits,-1.0e20)
    maximum=ntl.max(masked,axis=1)
    probs=ntl.where(pos<length,ntl.exp(masked-maximum[:,None]),0.0)
    weighted=ntl.dot(probs.to(ntl.bfloat16),value)
    peak=maximum[:,None]+ntl.zeros(weighted.shape,dtype=ntl.float32)
    den=ntl.sum(probs,axis=1)[:,None]+ntl.zeros(weighted.shape,dtype=ntl.float32)


def prepare_flash(q,k,v,length,table,out):
    b,p=table.shape
    chunk=32
    groups=256//chunk
    def ids(n):
        return torch.arange(n,device=q.device,dtype=torch.int32)
    qshape=(b,4,p,groups,7,128)
    kshape=(b,4,p,groups,chunk,128)
    maskshape=(b,4,p,groups,7,chunk)
    qv=q.view(b,4,1,1,7,128).expand(qshape)
    base=(ids(4).view(1,4,1,1,1,1)*128+ids(256).view(1,1,1,groups,chunk,1)*512+ids(128))
    addr=base.expand(kshape)
    pages=table.view(b,1,p,1,1,1).expand(kshape)
    pos=ids(p*256).view(1,1,p,groups,1,chunk).expand(maskshape)
    lengths=length.view(b,1,1,1,1,1).expand(maskshape)
    # Store head/channel-major partials so split reduction consumes simple views.
    scratch=[torch.empty((b,4,7,128,p,groups),device=q.device,dtype=torch.float32) for _ in range(3)]
    writes=[t.permute(0,1,4,5,2,3) for t in scratch]
    args=(qv,k.as_strided(addr.transpose(-1,-2).shape,(0,)*6),v.as_strided(kshape,(0,)*6),
          pages.transpose(-1,-2),addr.transpose(-1,-2),pages,addr,pos,lengths,*writes)
    specs=tuple(nt.Tensor(shape=tuple(t.shape),dtype=str(t.dtype).split(".")[-1],other=0) for t in args)
    op=nt.make(partial(flash_layout,chunk=chunk),flash_partial,specs,backend="triton",
               kernel_name=f"b1_flash_{b}_{p}",max_num_configs=1)
    splits=p*groups
    merge_args=tuple(t.view(b,28,128,splits) for t in scratch)+(out.view(b,28,128,1),)
    final=bind(combine,merge_args,1<<(splits-1).bit_length(),1,f"flash_{b}_{p}")
    def run():
        op(*args)
        final()
    return run
