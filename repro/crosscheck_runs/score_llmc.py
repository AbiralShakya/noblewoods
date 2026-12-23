# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import csv,json,math,os,sys
from pathlib import Path
S=Path(os.environ["LLMCOMPASS"]+"/src/ae/figure5"); FIT=json.load(open(os.environ["LLMCOMPASS"]+"/fit/fit.json"))
def mm(p): return {int(r[0]): float(r[3].strip().rstrip("ms"))*1e-3 for r in csv.reader(open(p)) if r}
def thr(p,two):
    o={}
    for r in csv.reader(open(p)):
        if r:
            r=[float(x) for x in r]; o[int(r[1] if two else r[0])]=(r[0]*r[1]/(r[2]*1e9)) if two else r[0]/(r[1]*1e9)
    return o
src={"matmul":("ab",None),"softmax":("cf",True),"layernorm":("de",True),"gelu":("g",False)}
key={"matmul":"M","softmax":"N","layernorm":"N","gelu":"M"}
g=lambda e: math.exp(sum(e)/len(e))
def load(d,k,f): 
    s,t=src[k]; p=S/s/f
    return mm(p) if k=="matmul" else thr(p,t)
names=["qkv","q_mul_k","a_mul_v","h_matmul0","h1_matmul1","h2_matmul2","softmax","layernorm","layernorm","gelu","allreduce","allreduce"]
for f in sys.argv[1:]:
    N=json.load(open(f)); print(f)
    for k in src:
        m=load(None,k,f"real_hardware/{k}_A100.csv"); l=load(None,k,f"{k}_A100_sim.csv"); n={r[key[k]]:r.get("time_s") for r in N[k]}
        ho=FIT["split"][k]["held_out"]
        for lab,pts in (("held",ho),("all",sorted(set(m)&set(n)))):
            print(" ",k,lab,len(pts),"LLMC x%.2f"%g([abs(math.log(m[x]/l[x])) for x in pts]),"ours x%.2f"%g([abs(math.log(m[x]/n[x])) for x in pts]), "" if k!="matmul" else "wo8192 ours x%.2f"%g([abs(math.log(m[x]/n[x])) for x in pts if x!=8192]))
    for ph,fn in (("prefill","transformer"),("decode","transformerAR")):
        m=[float(x) for x in open(S/f"ijkl/real_hardware/{fn}_A100.csv").read().replace(","," ").split()]; l=[float(x) for x in (S/f"ijkl/{fn}_A100_sim.csv").read_text().split(",")]
        n=[N[f"gpt3_{ph}"][x]["time_s"] for x in names]
        i=[j for j in range(12) if j not in(8,11)]
        print(" ",ph,"tot meas %.3f LLMC %.3f ours %.3f ms"%(sum(m)*1e3,sum(l)*1e3,sum(n)*1e3),"gm LLMC x%.2f ours x%.2f"%(g([abs(math.log(m[j]/l[j])) for j in i]),g([abs(math.log(m[j]/n[j])) for j in i])))
        print("   ",[(names[j],round(m[j]*1e6,1),round(l[j]*1e6,1),round(n[j]*1e6,1)) for j in i])
