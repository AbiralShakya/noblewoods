# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import sys,yaml,json,csv
sys.path.insert(0,"/tmp/c2t-check/work"); import tpu_ours as O
from concurrent.futures import ProcessPoolExecutor
V={"as shipped":{}, "folds not pipelined":{"fold":"none"}, "1.1 us kernel floor":{"floor":1.1}, "both":{"fold":"none","floor":1.1}}
def go(a):
    name,j=a
    import workloads.hf as H
    v=V[name]; g=j[0]; d=yaml.safe_load(open(f"/tmp/c2t-check/work/tpu_{g[3:]}.yaml"))
    for c in d["compute"]:
        if v.get("fold") and c["name"]=="mxu": c["fold_pipelining"]=v["fold"]
        if v.get("floor"): c["min_kernel_us"]=v["floor"]
    import os,tempfile; p=f"/tmp/c2t-check/work/var_{abs(hash(name))%9999}_{g}.yaml"; yaml.safe_dump(d,open(p,"w"),sort_keys=False)
    import vlsr.spec as S; o=S.load_hardware; S.load_hardware=lambda *_a,**k:o(p)
    r=O.one(j); S.load_hardware=o; r["variant"]=name; return r
if __name__=="__main__":
    J=[(n,(g,r)) for n in V if n!="as shipped" for g in O.CH for r in csv.DictReader(open(O.T%g)) if r["model"] in O.M and r["status"]=="ok" and r["device_ms"]]
    with ProcessPoolExecutor(2) as ex: R=list(ex.map(go,J))
    json.dump(R,open("/tmp/c2t-check/work/tpu_var.json","w"),default=str)
    for n in V:
        for g in O.CH:
            X=[r for r in R if r["variant"]==n and r["gen"]==g and "ours_ms" in r]
            if X: e=[r["ours_ms"]/float(r["device_ms"])-1 for r in X]; print(n,g,len(X),"MAPE %.1f%% bias %+.1f%% worst %+.0f%%"%(100*sum(map(abs,e))/len(e),100*sorted(e)[len(e)//2],100*max(e,key=abs)))
    print([r["error"] for r in R if "error" in r][:2])
