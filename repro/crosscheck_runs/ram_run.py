# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
"""One channel, one pattern, Ramulator 2.1. usage: ram_run.py OUT.json"""
import json,random,sys,os,tempfile
from concurrent.futures import ProcessPoolExecutor
import ramulator as R
def trace(pattern,n,tx,cap,seed=1):
    r=random.Random(seed); out=[]
    k=pattern["kind"]
    if k=="stream":
        out=[("LD",i*tx) for i in range(n)]
    elif k=="rw":                      # two sequential streams in separate halves, page-sized direction runs (as a drained write queue sees them)
        rf=pattern["rf"]; a=b=0; acc=0.0
        for i in range(n):
            acc+=rf
            if acc>=1: acc-=1; out.append(("LD",a)); a+=tx
            else: out.append(("ST",cap//2+b)); b+=tx
    elif k=="block":                   # contiguous blocks at random aligned places
        B=pattern["bytes"]; per=max(1,B//tx)
        while len(out)<n:
            base=r.randrange(cap//max(B,tx))*max(B,tx)
            out+= [("LD",base+i*tx) for i in range(per)]
        out=out[:n]
    return out
def one(job):
    d=job["dram"]; dram=getattr(R.dram,d["cls"])(org_preset=d["org"],timing_preset=d["timing"],**d.get("over",{}))
    tx=32; cap=d["cap"]
    if job["pattern"]["kind"]=="block" and job["pattern"]["bytes"]<32: raise SystemExit
    t=trace(job["pattern"],job["n"],tx,cap)
    f=tempfile.NamedTemporaryFile("w",suffix=".trace",delete=False); f.write("\n".join(f"{a} {b}" for a,b in t)+"\n"); f.close()
    rm=getattr(R.refresh_manager,job["refresh"])()
    ctrl=getattr(R.controller,job["ctrl"])(dram=dram,scheduler=R.scheduler.FRFCFS(),row_policy=R.row_policy.Open(),
        addr_mapper=getattr(R.addr_mapper,job["mapper"])(),refresh_manager=rm,read_buffer_size=job["buf"],write_buffer_size=job["buf"])
    fe=R.frontend.LoadStoreTrace(clock_ratio=4,path=f.name)
    mem=R.memory_system.GenericDRAM(clock_ratio=1,controllers=[ctrl],channel_mapper=R.channel_mapper.CacheLineInterleave())
    s=R.Simulation(fe,mem); s.run(); os.unlink(f.name)
    st=s.stats; c=st["memory_system"]["controller"]
    c=c[0] if isinstance(c,list) else c
    return {**{k:job[k] for k in("name","pattern","refresh","mapper","buf","n")},"cycles":c["cycles"],"stats":{k:v for k,v in c.items() if isinstance(v,(int,float))}}
if __name__=="__main__":
    jobs=json.load(open(sys.argv[1])); 
    with ProcessPoolExecutor(2) as ex: res=list(ex.map(one,jobs))
    json.dump(res,open(sys.argv[2],"w"),indent=1)
