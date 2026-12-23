# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import json,sys
sys.path.insert(0,"/tmp/c2t-check/work")
from ds3_run import run
from concurrent.futures import ProcessPoolExecutor
T=dict(CL=14,CWL=4,tRCDRD=14,tRCDWR=14,tRP=14,tRAS=34,tWR=16,tRRD_S=4,tRRD_L=6,tWTR_S=6,tWTR_L=8,tFAW=30,tCCD_S=2,tCCD_L=4,tRTP_S=6,tRTP_L=6,tRFC=260,tREFI=3900)
P=[{"kind":"stream"},{"kind":"rw","rf":.75},{"kind":"rw","rf":.5}]+[{"kind":"block","bytes":b} for b in (32,64,128,256,512,1024,2048,4096,8192,16384)]
M=["rochracobabg","rorabgbachco","rochrababgco","rochrabacobg","rorachbabgco"]
jobs=[(p,m) for p in P for m in ("rochracobabg","rochrabacobg","rochrababgco")]
def f(j): return run(j[0],j[1],T)
if __name__=="__main__":
    with ProcessPoolExecutor(2) as ex: r=list(ex.map(f,jobs))
    json.dump({"timing":T,"rows":r},open("/tmp/c2t-check/work/ds3.json","w"),indent=1)
    for x in r: print(x["pattern"],x["mapping"],round(x["fraction"],3),x["acts"],x["cols"],x["refs"])
