# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import json,sys,dataclasses
from vlsr.chipspec import compile_chip
from vlsr.chipspec.runner import hardware_spec
from vlsr.dram_timing import dram_bandwidth, derive_dram_timing
from vlsr.hbm_scheduling import service_bound
hw=hardware_spec(compile_chip("examples/chips/nw7.yaml"),"data/models/qwen3_8b",1,4096)
base=[l for l in hw.memory if getattr(l,"dram_timing",None)][0]
def level(tech,bw,ov,interleave=1024,ctl=False,**kw):
    r=derive_dram_timing(tech,bw,instances=1,overrides=ov,**kw)
    return dataclasses.replace(base,bandwidth_bytes_per_s=bw,dram_timing=r,channel_interleave_bytes=interleave,controller_pipeline=base.controller_pipeline if ctl else None)
P=[{"kind":"stream"},{"kind":"rw","rf":.75},{"kind":"rw","rf":.5}]+[{"kind":"block","bytes":b} for b in (32,64,128,256,512,1024,2048,4096,8192,16384)]
def sweep(name,l):
    out=[]
    for p in P:
        if p["kind"]=="block": d=dram_bandwidth(l,"random",row_bytes=p["bytes"])
        else: d=dram_bandwidth(l,"stream",read_fraction=p.get("rf",1.0))
        s=d.get("simulator_scheduler",{})
        out.append({"pattern":p,"fraction":d["fraction_of_rated"],"binding":d["binding"],"uses_ramulator_cap":s.get("qualification")!="unresolved" or "pin_bandwidth_fraction" in s})
    print(name,json.dumps(l.dram_timing["timings_ns"]),l.dram_timing["organization"],l.dram_timing["refresh_mode"])
    for o in out: print("  ",o["pattern"],round(o["fraction"],3),o["binding"],o["uses_ramulator_cap"])
    return {"timings_ns":l.dram_timing["timings_ns"],"rows":out}
T=dict(tCL=14,tCWL=4,tRCD_read=14,tRCD_write=14,tRP=14,tRAS=34,tWR=16,tRTP=6,tWTR_S=6,tWTR_L=8,tRRD_S=4,tRRD_L=6,tFAW=30,tCCD_S=2,tCCD_L=4,tCCD_write_S=2,tCCD_write_L=4,tRFC_all=260,tREFI=3900)
res={}
res["hbm2_dramsim3_timing"]=sweep("hbm2",level("hbm2",256e9,{"timings_ns":{k:float(v) for k,v in T.items()},"refresh_mode":"all_bank"}))
res["hbm4_engine_default"]=sweep("hbm4 default, no controller",level("hbm4",2.048e12,{}))
J=dict(tCL=10,tCWL=5,tRAS=28.5,tRP=16.5,tRCD_read=19.5,tRCD_write=9.5,tRRD_L=3.5,tRRD_S=2.5,tFAW=15,tRTP=6,tWR=21,tWTR_L=6.5,tWTR_S=4.5,tCCD_S=1,tCCD_L=2.5,tCCD_write_S=1,tCCD_write_L=2.5)
res["hbm4_ramulator_timing"]=sweep("hbm4 with Ramulator's JEDEC timing",level("hbm4",2.048e12,{"timings_ns":J}))
I=dict(J,tRCD_read=16,tRP=16,tRAS=29,tCL=16,tFAW=16,tRRD_S=2,tRRD_L=2,tCCD_L=2,tCCD_write_L=2)
res["hbm4_isca25_timing"]=sweep("hbm4 isca25",level("hbm4",2.048e12,{"timings_ns":I}))
res["hbm4_ramulator_timing_with_controller"]=sweep("hbm4 ram timing + our controller",level("hbm4",2.048e12,{"timings_ns":J},ctl=True))
H=dict(tCL=12.5,)
res["hbm3_6400_engine_default"]=sweep("hbm3 6.4 default",level("hbm3",819.2e9,{}))
json.dump(res,open("/tmp/c2t-check/work/dram_ours.json","w"),indent=1)
from vlsr.dram_timing import DirectionBytes
ex=[]
hb=level("hbm2",256e9,{"timings_ns":{k:float(v) for k,v in T.items()},"refresh_mode":"all_bank"})
import math
for per_pc in (4096,8192,16384,65536):
    size=per_pc*16
    d=dram_bandwidth(hb,"stream",stream_allocations=tuple(DirectionBytes(float(size),0.0) for _ in range(64)))
    ex.append(dict(block_per_pseudochannel=per_pc,blocks=64,fraction=d["fraction_of_rated"],binding=d["binding"])); print("expert",ex[-1])
res["hbm2_expert_blocks"]=ex
A=level("hbm2e",2039e9/5,{},interleave=256); 
g={}
for b in (32,64,128,256,512): g[b]=dram_bandwidth(dataclasses.replace(A,channel_interleave_bytes=b),"random",row_bytes=256)["fraction_of_rated"]
g["stream"]=dram_bandwidth(A)["fraction_of_rated"]; print("a100 random 256B by stripe",g,A.dram_timing["timings_ns"]["tFAW"],A.dram_timing["timings_ns"]["tRRD_S"]); res["a100_hbm2e"]={str(k):v for k,v in g.items()}
json.dump(res,open("/tmp/c2t-check/work/dram_ours.json","w"),indent=1)
