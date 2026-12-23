# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import csv,json,sys,time,dataclasses,warnings,collections
warnings.simplefilter("ignore")
from concurrent.futures import ProcessPoolExecutor
T="/tmp/c2t-check/src/scalesim3/scalesim/latency_model/calibration/e2e_device_truth_%s.csv"
M={"qwen2.5-0.5b":"/tmp/c2t-check/work/qwen2p5","smollm2-135m":"data/models/smollm2_135m"}
CH={"tpuv4":"google_tpu_v4","tpuv6e":"google_tpu_v6e"}
def one(j):
    g,r=j
    import workloads.hf as H, workloads.builders as B
    from vlsr.ir import Scenario,Precision
    from vlsr.spec import load_hardware
    from vlsr.evaluate import evaluate
    import vlsr,pathlib
    t=time.time(); base={**r,"gen":g}
    try:
        hw=load_hardware("/tmp/c2t-check/work/tpu_"+g[3:]+".yaml")
        wl=B.build_workload(H.load_config(M[r["model"]]),Scenario("prefill",int(r["batch"]),int(r["seq"]),precision=Precision(weights="bf16",activations="bf16",compute="bf16",kv_cache="bf16")),B.BuildOptions(prefill_logits="all",attention_impl="dense_masked"))
        drop=[o.name for o in wl.ops if o.kind=="gather" or "sampl" in o.name or o.name.startswith(("logits.","next"))]
        i=max(k for k,o in enumerate(wl.ops) if o.name.startswith("lm_head"))
        tail=[o.name for o in wl.ops[i+1:]]
        ops=[o for k,o in enumerate(wl.ops) if o.name not in drop and k<=i]
        wl=dataclasses.replace(wl,ops=ops)
        e=evaluate(hw,wl)
        kinds=collections.Counter(); 
        for o in e.ops: kinds[o.kind if hasattr(o,"kind") else "?"]+=o.time_s or 0
        bound=collections.Counter()
        for o in e.ops: bound[str(getattr(o,"bound_by",None))]+=o.time_s or 0
        return {**base,"ours_ms":e.step_time_s*1e3,"dropped":drop+tail,"by_kind_ms":{k:v*1e3 for k,v in kinds.items()},"by_bound_ms":{k:v*1e3 for k,v in bound.most_common(5)},"flops":sum(o.flops for o in ops),"wall":time.time()-t}
    except Exception as x: return {**base,"error":f"{type(x).__name__}: {str(x)[:600]}"}
if __name__=="__main__":
    J=[(g,r) for g in CH for r in csv.DictReader(open(T%g)) if r["model"] in M and r["status"]=="ok" and r["device_ms"]]
    if len(sys.argv)>1: J=J[:int(sys.argv[1])]
    with ProcessPoolExecutor(2) as ex: R=list(ex.map(one,J))
    json.dump(R,open("/tmp/c2t-check/work/tpu_ours.json","w"),indent=1,default=str)
    for r in R: print(r["gen"],r["model"],r["seq"],r["batch"],r["device_ms"],r.get("error") or (round(r["ours_ms"],3),r["by_kind_ms"],r["by_bound_ms"],r["flops"]/1e9),r.get("wall"))
    print(R[0].get("dropped"))
