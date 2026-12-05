import json
from pathlib import Path
from collections import Counter
import sys

def summarize(source):
    events=[x for x in json.loads(source.read_text())["traceEvents"] if x.get("ph")=="X"]
    devices=[x for x in events if x["pid"] in (2,3)]
    counts=Counter(x["name"] for x in devices if "nt_metax_" in x["name"])
    steps=[]
    for x in sorted((x for x in events if x["name"].startswith("stage1-step-") and x["pid"]==5),key=lambda x:x["ts"]):
        rows=[r for r in events if x["ts"]<=r["ts"]<x["ts"]+x["dur"]]
        names=Counter(r["name"] for r in rows if r["pid"] in (2,3))
        steps.append(dict(step=x["name"],wall_ms=x["dur"]/1e6,
                          device_kernel_calls=sum(v for k,v in names.items() if not k.startswith("memcpy ")),
                          nt=dict((k,v) for k,v in names.items() if "nt_metax_" in k),
                          flash_calls=sum(v for k,v in names.items() if "flash_fwd" in k),
                          stream_sync=sum(r["pid"]==1 and r["name"]=="mcStreamSynchronize" for r in rows)))
    if len(steps)!=8 or not all(x["device_kernel_calls"] for x in steps):
        raise ValueError("missing step markers or device events")
    return {"source_sha256":__import__("hashlib").sha256(source.read_bytes()).hexdigest(),
            "nt_all_device_activity":dict(counts),"steps":steps}

if __name__=="__main__":
    root=Path(sys.argv[1])
    file,=root.glob("tracer_out-*.json")
    Path(sys.argv[2]).write_text(json.dumps(summarize(file),indent=2)+"\n")
