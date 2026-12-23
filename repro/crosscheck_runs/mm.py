# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import sys,json,math,dataclasses,warnings; warnings.simplefilter("ignore")
sys.path.insert(0,"/tmp/c2t-check/src/scalesim3/scalesim/latency_model/linear_model")
import importlib.util
sp=importlib.util.spec_from_file_location("tpu","/tmp/c2t-check/src/scalesim3/scalesim/latency_model/linear_model/tpu.py"); tpu=importlib.util.module_from_spec(sp); sp.loader.exec_module(tpu)
from vlsr.ir import Op,Tensor,Access,Workload
from vlsr.spec import load_hardware
from vlsr.evaluate import evaluate
def mm(m,n,k,F="bf16"):
    a=Tensor("A","activation",m*k*2,F,shared_across_batch=False); b=Tensor("B","weight",k*n*2,F,shared_across_batch=True); c=Tensor("C","activation",m*n*2,F,shared_across_batch=False)
    return Op("mm","matmul","prefill",2.0*m*n*k,F,(Access(a,a.bytes),Access(b,b.bytes),Access(c,write_bytes=c.bytes)),m=m,n=n,k=k,count=1)
out=[]
for g,f in (("v4",tpu.tpuv4_linear_model),("v6e",tpu.tpuv6e_linear_model)):
    hw=load_hardware(f"/tmp/c2t-check/work/tpu_{g}.yaml")
    for m,n,k in ((1024,1024,1024),(1024,4096,1024),(2048,2048,2048),(4096,1024,4096),(4096,4096,1024),(8192,2048,2048),(8192,8192,1024),(128,2304,768),(512,4864,896),(1024,896,4864)):
        cyc=(2*128+128+m-2)*math.ceil(n/128)*math.ceil(k/128)
        t=f(cyc,M=m,N=n,K=k); r=evaluate(hw,Workload("mm","prefill",1,1,1,[mm(m,n,k)])); o=r.step_time_s*1e6
        out.append(dict(gen="tpu"+g,m=m,n=n,k=k,measured_fit_us=t,ours_us=o,scalesim_ideal_us=cyc/ (8*1.05e3 if g=="v4" else 16*1.750946e3),bound=r.ops[0].bound_by)); print(g,m,n,k,"fit",round(t,1),"ours",round(o,1),"%+.0f%%"%(100*(o/t-1)),"scalesim-cycles",round(out[-1]["scalesim_ideal_us"],1),r.ops[0].bound_by)
json.dump(out,open("/tmp/c2t-check/work/mm.json","w"),indent=1)
