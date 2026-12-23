# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import random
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
