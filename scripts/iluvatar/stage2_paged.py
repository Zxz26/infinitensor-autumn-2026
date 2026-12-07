"""NineToothed online GQA with physical page lookup and one LSE per split and head."""
from functools import partial
import importlib.util
import json
import traceback
import torch
import torch.nn.functional as F
import ninetoothed.language as ntl
from stage2_bench import OUT,bind,native,measure,timing

def tile_program(*tensors,compact=False,short_output=False):
    arranged=[]
    for i,t in enumerate(tensors):
        tile=t.tile((1,16,128)) if (compact or short_output) and i==len(tensors)-1 else t.tile((1,-1,-1))
        tile.dtype=tile.dtype.squeeze(0)
        arranged.append(tile)
    return tuple(arranged)

def app_template(q,k,v,table,length,batch,query_offset,key_offset,pos0,token,kt_offset,pt,maskpos,out,lse):
    query=ntl.load(q.source.data_ptr()+query_offset)
    valid_len=ntl.load(length.source.data_ptr()+batch)
    acc=ntl.zeros((16,128),dtype=ntl.float32)
    peak=ntl.full((16,),-1e20,dtype=ntl.float32)
    den=ntl.full((16,),0.,dtype=ntl.float32)
    for i in range(ITERATIONS):
        pos=pos0+i*32
        page=ntl.load(table.source.data_ptr()+batch*PAGES+pos//256)
        address=page*131072+(pos%256)*512+key_offset
        pt_i=pt+i*32
        page_t=ntl.load(table.source.data_ptr()+batch*PAGES+pt_i//256)
        key=ntl.load(k.source.data_ptr()+page_t*131072+(pt_i%256)*512+kt_offset)
        value=ntl.load(v.source.data_ptr()+address)
        score=ntl.dot(query,key)*0.08838834764831845
        score=ntl.where(VALID,score,-1e20)
        maximum=ntl.maximum(peak,ntl.max(score,axis=1))
        prob=ntl.where(VALID,ntl.exp2((score-maximum[:,None])*1.44269504089),0.)
        alpha=ntl.exp2((peak-maximum)*1.44269504089)
        acc=acc*alpha[:,None]+ntl.dot(prob.to(ntl.bfloat16),value)
        den=den*alpha+ntl.sum(prob,axis=1)
        peak=maximum
    out=acc/ntl.maximum(den,1e-20)[:,None]
    lse=(peak+ntl.log2(ntl.maximum(den,1e-20))*0.6931471805599453)[:,None]

def merge(part,stats,out):
    p=ntl.exp2((stats-ntl.max(stats,axis=1)[:,None])*1.44269504089)
    out=(ntl.sum(part*p,axis=1)/ntl.sum(p,axis=1))[:,None]


def prepare(q,k,v,table,length,prefill,split):
    import inspect,re
    b=table.shape[0]
    pages=table.shape[1]
    qlen=q.numel()//(b*28*128)
    chunks=(qlen+15)//16
    heads=28 if prefill else 4
    parts=pages if split else 1
    per_batch=heads*chunks*parts
    programs=b*per_batch
    # Physical addresses are computed by the NT application; views only define the program grid.
    def pointer(t):return t.as_strided((programs,1,1),(0,0,0))
    variables=dict(PAGES=pages, ITERATIONS=8 if split else pages*8,
                   VALID="((maskpos+i*32)<valid_len) & ((maskpos+i*32)<=token)" if prefill else "(maskpos+i*32)<valid_len")
    name=f"paged_{b}_{qlen}_{pages}_{parts}"
    source=inspect.getsource(app_template)
    if split:source=source.rstrip()+"+ntl.zeros((16,128),dtype=ntl.float32)\n"
    if not split:source=source.split("    lse=")[0].replace("out,lse):","out):")
    for key,value in variables.items():source=re.sub(r"\b"+key+r"\b",str(value),source)
    file=OUT/(name+".py")
    file.write_text("import ninetoothed.language as ntl\n"+source)
    spec=importlib.util.spec_from_file_location(name,file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ids=torch.arange(programs,device="cuda",dtype=torch.int32).view(-1,1,1)
    buf=torch.full((programs,16 if split or prefill else 7,128),float("nan"),device="cuda",dtype=torch.float32 if split else torch.bfloat16)
    lse=torch.empty((programs,16,1),device="cuda",dtype=torch.float32)
    batch=ids//per_batch
    head=(ids//parts)%heads
    channel=torch.arange(128,device="cuda",dtype=torch.int32).view(1,1,-1)
    row=torch.arange(16,device="cuda",dtype=torch.int32).view(1,-1,1)
    token=((ids//heads)%chunks*16+row).clamp_max(qlen-1) if prefill else torch.zeros_like(ids+row)
    qhead=head if prefill else head*7+row.clamp_max(6)
    qoff=((batch*qlen+token)*28+qhead)*128+channel
    koff=((head//7 if prefill else head)*128+channel).expand(-1,32,-1)
    pos0=(ids%parts)*(pages*256//parts)+torch.arange(32,device="cuda",dtype=torch.int32).view(1,-1,1)
    args=tuple(pointer(t) for t in (q,k,v,table,length))+(batch,qoff,koff,pos0,token,koff.transpose(1,2),pos0.transpose(1,2),pos0.transpose(1,2),buf,lse)
    if not split:args=args[:-1]
    first=bind(partial(tile_program,compact=split,short_output=not split and not prefill),mod.app_template,args,name)
    if prefill:
        view=buf.view(b,chunks,28,16,128).permute(0,1,3,2,4)
        return first,lambda:view.reshape(b,-1,28,128)[:,:qlen].reshape_as(q).contiguous()
    if not split:
        return first,lambda:buf.view_as(q)
    out=torch.full((b*4,7,128,1),float("nan"),device="cuda",dtype=torch.bfloat16)
    def reduce_layout(a,s,o):
        def tiled(t):
            z=t.tile((1,1,1,4))
            z.dtype=z.dtype.squeeze((0,1))
            return z
        z=o.tile((1,1,1,1))
        z.dtype=z.dtype.squeeze((0,1))
        return tiled(a),tiled(s),z
    ordered=buf.view(b*4,parts,16,128).permute(0,2,3,1)
    scalar=lse.view(b*4,parts,16,1).permute(0,2,3,1).expand_as(ordered)
    # Four page entries cover all requested decode cases, including inactive pages.
    if parts!=4:raise ValueError("split prototype requires four physical table entries")
    last=bind(reduce_layout,merge,(ordered[:,:7],scalar[:,:7],out),name+"_merge")
    def run():
        first()
        last()
    return run,lambda:out.view_as(q)

def case(b,n,prefill):
    pages=3 if prefill else 4
    q=torch.randn((b,n if prefill else 1,28,128),device="cuda",dtype=torch.bfloat16)*0.25
    k,v=(torch.randn((b*pages,256,4,128),device="cuda",dtype=q.dtype)*0.25 for _ in range(2))
    tab=torch.randperm(b*pages,device="cuda",dtype=torch.int32).view(b,pages).flip((1,)).contiguous()
    length=torch.full((b,),n,device="cuda",dtype=torch.int32)
    if prefill:q=q[0]
    cu=torch.tensor([0,n],device="cuda",dtype=torch.int32)
    out=torch.empty_like(q)
    nf=native("prefill" if prefill else "decode",[q,k,v,cu if prefill else length,tab,out])
    def ref():
        items=[]
        for i in range(b):
            z=int(length[i])
            key,value=[x[tab[i].long()].reshape(-1,4,128)[:z].repeat_interleave(7,1).transpose(0,1).cpu().float() for x in (k,v)]
            query=(q if prefill else q[i]).transpose(0,1).cpu().float()
            items.append(F.scaled_dot_product_attention(query,key,value,is_causal=prefill).transpose(0,1))
        return torch.stack(items).reshape_as(q).cuda()
    reference=ref()
    record=dict(batch=b,length=n,prefill=prefill,table=tab.tolist(),native=measure(nf,[out],[reference]),nt={})
    def sdpa():
        # Timed eager reference includes physical page gathering and GQA expansion.
        keys,values=(a[tab.long()].reshape(b,-1,4,128)[:,:n].repeat_interleave(7,2).transpose(1,2) for a in (k,v))
        return F.scaled_dot_product_attention(q.reshape(b,-1,28,128).transpose(1,2),keys,values,is_causal=prefill).transpose(1,2).reshape_as(q)
    record["pytorch"]=dict(max_abs=[(sdpa().float()-reference).abs().max().item()],**timing(sdpa))
    gpu_ref=sdpa()
    record["native"]["max_abs_vs_sdpa"]=(out.float()-gpu_ref.float()).abs().max().item()
    for split in ([False] if prefill else [False,True]):
        try:
            fn,read=prepare(q,k,v,tab,length,prefill,split)
            fn()
            err=(read().float()-reference).abs().max().item()
            def complete():
                fn()
                return read()
            data=dict(max_abs=err,max_abs_vs_sdpa=(read().float()-gpu_ref.float()).abs().max().item(),kernels_only=timing(fn),**timing(complete))
            if not prefill:
                old=length.clone()
                length.sub_(73+torch.arange(b,device="cuda",dtype=torch.int32))
                try:
                    fn()
                    changed=ref()
                    data["changed_length_max_abs"]=(read().float()-changed).abs().max().item()
                    nf()
                    data["native_changed_length_max_abs"]=(out.float()-changed).abs().max().item()
                finally:length.copy_(old)
            record["nt"]["split" if split else "single"]=data
        except Exception as e:
            traceback.print_exc()
            record["nt"]["split" if split else "single"]=dict(error=str(e)[-550:])
    return record

if __name__=="__main__":
    torch.manual_seed(421)
    results=[]
    for b,n,prefill in [(1,702,True)]+[(b,n,False) for b in (1,4) for n in (702,1024)]:
        results.append(case(b,n,prefill))
        (OUT/"paged.json").write_text(json.dumps(results,indent=2,allow_nan=False))
        print(b,n,prefill,results[-1]["nt"],flush=True)
