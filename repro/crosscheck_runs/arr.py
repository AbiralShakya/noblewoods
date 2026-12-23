# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import sys,json,csv,subprocess,os,glob
sys.path.insert(0,"."); sys.path.insert(0,"tests")
import test_mapper_timeloop as T
from vlsr.mappers.builtin import AnalyticMapper
from vlsr.mappers.accelforge import AccelForgeMapper
G=[(64,64,64),(1,512,512),(16,512,512),(128,128,128),(128,768,768),(512,512,512),(1024,256,256),(200,300,500),(2048,128,256)]
DF={"ws":"weight_stationary","os":"output_stationary","is":"input_stationary"}
out=[]
S="/tmp/c2t-check/src/scalesim3"
for R in (64,128):
    for d,df in DF.items():
        D=f"/tmp/c2t-check/work/arr_{R}_{d}"; os.makedirs(D,exist_ok=True)
        open(D+"/t.csv","w").write("Layer, M, N, K,\n"+"".join(f"g{m}_{n}_{k}, {m}, {n}, {k},\n" for m,n,k in G))
        c=open(S+"/configs/scale.cfg").read().replace("ArrayHeight:    32",f"ArrayHeight: {R}").replace("ArrayWidth:     32",f"ArrayWidth: {R}").replace("Dataflow : ws",f"Dataflow : {d}").replace("SzkB:   64","SzkB:   16384").replace("SzkB:  64","SzkB:  16384").replace("scale_example_run_32x32_ws","r")
        open(D+"/c.cfg","w").write(c)
        subprocess.run(["/tmp/c2t-check/venv/bin/python","-m","scalesim.scale","-c",D+"/c.cfg","-t",D+"/t.csv","-p",D,"-i","gemm","-s","N"],cwd=S,stdout=open(D+"/log","w"),stderr=subprocess.STDOUT,env={k:v for k,v in os.environ.items() if k!="PYTHONPATH"})
        rep=list(csv.DictReader(open(D+"/r/COMPUTE_REPORT.csv"))); rep=[{k.strip():v for k,v in x.items() if k} for x in rep]
        for (m,n,k),x in zip(G,rep):
            row=dict(array=R,dataflow=df,m=m,n=n,k=k,scalesim=float(x["Total Cycles"]),stall=float(x["Stall Cycles"]))
            for fp in ("none","pipelined"):
                hw=T.systolic_hw(R,R,dataflow=df,fold_pipelining=fp); hw=T.with_unit(hw,output_drain_rows_per_cycle=1); op=T.gemm(m,n,k); u=hw.compute[0]
                row["analytic_"+fp]=AnalyticMapper().map(op,u,hw,T.homes(hw,op)).cycles
                try: row["accelforge_"+fp]=AccelForgeMapper().map(op,u,hw,T.homes(hw,op)).cycles
                except Exception as e: row["accelforge_"+fp]=None; row["note"]=f"{type(e).__name__}: {str(e)[:120]}"
            out.append(row); print(row)
json.dump(out,open("/tmp/c2t-check/work/arr.json","w"),indent=1)
