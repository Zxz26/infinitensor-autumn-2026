"""Compare the native split policy and asynchronous NineToothed paged decode."""
import argparse
import ctypes
import importlib.util
import json
from pathlib import Path
import runpy
import traceback
import torch
import metax_paged_probe
import stage2a2_nt


def reference(q,k,v,lengths,table):
    outputs=[]
    for i, length in enumerate(lengths.tolist()):
        kk=k[table[i].long()].reshape(-1,4,128)[:length].float()
        vv=v[table[i].long()].reshape(-1,4,128)[:length].float()
        grouped=q[i,0].float().reshape(4,7,128)
        logits=torch.einsum("hgd,shd->hgs",grouped,kk)*128**-0.5
        outputs.append(torch.einsum("hgs,shd->hgd",logits.softmax(-1),vv).reshape(1,28,128))
    return torch.stack(outputs)


def probe(d,mode):
    helpers=runpy.run_path(str(Path(stage2a2_nt.__file__).with_name("bench-stage2a2.py")))
    spec=importlib.util.spec_from_file_location("paged_nt_proto",Path(__file__).with_name("paged-nt-proto.py"))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    region=ctypes.CDLL(None).metax_probe_region
    rows=[]
    stream_kind="default" if torch.cuda.current_stream().cuda_stream==0 else "worker"
    region(1)
    torch.cuda.current_stream().synchronize()
    positive=region(0)
    if positive<1:
        raise RuntimeError("preload positive control missed explicit stream synchronize")
    torch.backends.cuda.matmul.allow_tf32=False
    for b in (1,4):
        for n in (702,1024):
            torch.manual_seed(421+b+n)
            p=(n+255)//256
            q,k,v=(helpers["rand"](*shape) for shape in ((b,1,28,128),(b*p,256,4,128),(b*p,256,4,128)))
            table=torch.randperm(b*p,device="cuda",dtype=torch.int32).view(b,p)
            lengths=torch.full((b,),n,device="cuda",dtype=torch.int32)
            out=torch.empty_like(q)
            expected=reference(q,k,v,lengths,table)
            for variant in (["slot16-0","slot16-1"] if mode=="native" else [mode]):
                row=dict(batch=b,seq_len=n,case=variant,stream=stream_kind,hook_positive_control=positive)
                try:
                    run=(metax_paged_probe.prepare([q,k,v,lengths,table,out],torch.cuda.current_stream().cuda_stream,
                                                   int(variant[-1])) if mode=="native" else
                         (mod.prepare_flash if mode=="nt-flash" else mod.prepare)(q,k,v,lengths,table,out))
                    out.fill_(float("nan"))
                    run()
                    row["accuracy"]=helpers["compare"](out,expected,0.003,0.02)
                    if not row["accuracy"]["mismatches"]:
                        counts=[]
                        for _ in range(3):
                            torch.cuda.synchronize()
                            region(1)
                            try:
                                run()
                            finally:
                                counts.append(region(0))
                        row["mcStreamSynchronize"]=counts
                        row.update(helpers["measure"](run,lambda:None))
                        row["equivalent_28_ms"]=28*row["median_ms"]
                        # Reuse the binding with changed device-side metadata.
                        table.copy_(table.flip([1]))
                        lengths.copy_(torch.tensor([n-17-j*79 for j in range(b)],device="cuda",dtype=torch.int32))
                        run()
                        row["changed_metadata_accuracy"]=helpers["compare"](
                            out,reference(q,k,v,lengths,table),0.003,0.02)
                        table.copy_(table.flip([1]))
                        lengths.fill_(n)
                except Exception as exc:
                    traceback.print_exc()
                    row["error"]=repr(exc)
                rows.append(row)
                (d/f"paged-{mode}-{stream_kind}.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
                print(b,n,variant,row.get("median_ms"),row.get("accuracy"),row.get("mcStreamSynchronize"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("mode",choices=["native","nt","nt-flash"])
    p.add_argument("--worker-stream",action="store_true")
    args=p.parse_args()
    stream=torch.cuda.Stream() if args.worker_stream else torch.cuda.default_stream()
    with torch.inference_mode(),torch.cuda.stream(stream):
        probe(args.directory,args.mode)
