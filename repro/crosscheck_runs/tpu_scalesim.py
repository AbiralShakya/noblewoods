# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import csv,glob,json,os,subprocess,sys
R="/tmp/c2t-check/src/scalesim3"; C=R+"/scalesim/latency_model/calibration"; out=[]
for g,cfg in (("tpuv4","tpuv4.cfg"),("tpuv6e","tpuv6e.cfg")):
    t={(r["model"],r["seq"]):float(r["device_ms"]) for r in csv.DictReader(open(f"{C}/e2e_device_truth_{g}.csv")) if r["status"]=="ok" and r["batch"]=="1" and r["device_ms"]}
    for (m,s),v in t.items():
        ml=f"{C}/calib_mlir/s{s}/{m}.stablehlo.mlir"
        if not os.path.exists(ml): continue
        d=f"/tmp/c2t-check/work/ss/{g}_{m}_{s}"; subprocess.run([sys.executable,"scalesim/scale.py","-b","-c","configs/"+cfg,"-t",ml,"-p",d,"-i","gemm"],cwd=R,env=dict(os.environ,PYTHONPATH=R,JAX_PLATFORMS="cpu"),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        f=glob.glob(d+"/*/TIME_REPORT.csv")
        tot=[r for r in csv.DictReader(open(f[0])) if r["OpID"].strip()=="TOTAL"][0] if f else {}
        out.append(dict(gen=g,model=m,seq=int(s),batch=1,measured_ms=v,total_row=tot)); print(out[-1])
json.dump(out,open("/tmp/c2t-check/work/tpu_scalesim.json","w"),indent=1)
