# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
"""ASTRA-sim 2.0 (analytical, congestion-unaware and -aware) on given cases. usage: astra.py CASES.json OUT.json"""
import json,sys,os,subprocess,tempfile,re
R="/tmp/c2t-check/src/astra-sim"; sys.path.insert(0,R)
from extern.graph_frontend.chakra.schema.protobuf import et_def_pb2 as P
from extern.graph_frontend.chakra.src.third_party.utils.protolib import encodeMessage as enc
KIND={"all_reduce":P.ALL_REDUCE,"all_gather":P.ALL_GATHER,"reduce_scatter":P.REDUCE_SCATTER,"all_to_all":P.ALL_TO_ALL}
def run(c,backend="Unaware"):
    p=c["gpus"]; n=c["bytes"]; k=c["collective"]; n=max(p,round(n/p)*p)
    size=n//p if k=="all_gather" else n
    d=tempfile.mkdtemp(dir="/tmp/c2t-check/work"); 
    for i in range(p):
        with open(f"{d}/w.{i}.et","wb") as f:
            enc(f,P.GlobalMetadata(version="0.0.4")); x=P.Node(); x.id=i; x.name=k; x.type=P.COMM_COLL_NODE
            x.attr.append(P.AttributeProto(name="is_cpu_op",bool_val=False)); x.attr.append(P.AttributeProto(name="comm_type",int64_val=KIND[k])); x.attr.append(P.AttributeProto(name="comm_size",int64_val=int(size))); enc(f,x)
    # 1 tick = 1 ps, so nothing is truncated to a whole ns
    bw=c["gbytes_per_s"]*1e9/1e12*1e9/2**30   # bytes per ps, in ASTRA-sim's GiB per 1e9 ticks
    open(d+"/n.yml","w").write(f"topology: [ {c['topology']} ]\nnpus_count: [ {p} ]\nbandwidth: [ {bw:.12g} ]\nlatency: [ {c['link_latency_ns']*1000:.6g} ]\n")
    a2a="direct"; alg="ring" if c["topology"]!="FullyConnected" else "direct"
    json.dump({"scheduling-policy":"LIFO","endpoint-delay":1,"active-chunks-per-dimension":1,"preferred-dataset-splits":1,"all-reduce-implementation":[c.get("algorithm",alg)],"all-gather-implementation":[alg],"reduce-scatter-implementation":[alg],"all-to-all-implementation":[a2a],"collective-optimization":"localBWAware","boost-mode":0,"local-mem-bw":1e9},open(d+"/s.json","w"))
    json.dump({"memory-type":"NO_MEMORY_EXPANSION"},open(d+"/m.json","w"))
    o=subprocess.run([f"{R}/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_{backend}",f"--workload-configuration={d}/w",f"--system-configuration={d}/s.json",f"--remote-memory-configuration={d}/m.json",f"--network-configuration={d}/n.yml",f"--logging-folder={d}/log"],capture_output=True,text=True)
    t=[int(x) for x in re.findall(r"finished, (\d+) cycles",o.stdout)]
    subprocess.run(["rm","-r",d])
    if len(t)<p: return None,(o.stdout+o.stderr)[-400:]
    return max(t)*1e-12,None
if __name__=="__main__":
    out=[]
    for c in json.load(open(sys.argv[1])):
        r,e=run(c); a,e2=run(c,"Aware"); out.append({**c,"astrasim_unaware_s":r,"astrasim_aware_s":a,**({"error":e} if e else {}),**({"error_aware":e2} if e2 else {})})
    json.dump(out,open(sys.argv[2],"w"),indent=1)
