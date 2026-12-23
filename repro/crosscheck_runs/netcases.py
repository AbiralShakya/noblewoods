# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import json
from vlsr import rack
d=json.load(open("data/rack/a100_nccl_check.json")); C=[]
lat=936.25
for r in d["rows"]:
    if r["bytes"]<1024: continue
    k=r["collective"]
    k={"alltoall":"all_to_all"}.get(k,k)
    lv=rack.levels("nv4_a100",r["gpus"])[0]
    o=rack.flat(k,r["bytes"],r["gpus"],lv)["seconds"]
    C.append(dict(system="A100 x4, NV4",collective=k,gpus=r["gpus"],bytes=r["bytes"],measured_s=r["measured_s"],ours_s=o,held_out=r["held_out"],topology="Switch",gbytes_per_s=100.0*(r["gpus"]-1),link_latency_ns=lat))
g=json.load(open("data/rack/gb200_allreduce.json"))
print(g["all_reduce_us"].keys())
for n,v in g["all_reduce_us"]["ring"].items():
    for b,t in zip(g["bytes"],v):
        if b<1024: continue
        lv=rack.levels("nvl72",int(n))[0]
        C.append(dict(system="GB200 NVL72",collective="all_reduce",gpus=int(n),bytes=b,measured_s=t*1e-6,measured_best_s=min(x[n][g["bytes"].index(b)] for x in g["all_reduce_us"].values() if n in x and len(x[n])==len(g["bytes"]))*1e-6,
           ours_s=rack.flat("all_reduce",b,int(n),lv)["seconds"],ours_best_s=min(rack.flat("all_reduce",b,int(n),lv,a)["seconds"] for a in ("ring","tree","switch")),held_out=True,topology="Switch",gbytes_per_s=900.0,link_latency_ns=lat))
print(len(C)); json.dump(C,open("/tmp/c2t-check/work/netcases.json","w"))
