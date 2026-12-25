"""Ratios of time after over before by RULES.md, for VLSR and the plain roofline. Written before the answers were opened."""
import json,re,os
from pathlib import Path
H=Path(__file__).resolve().parent
t=json.loads((H/"steps.json").read_text())
call=lambda k,g: g*t[k]+t[k+"p"]
V={"d01":call("d01a",2048)/call("d01b",2048)/32,"d02":call("d02a",128)/call("d02b",128),"d03":call("d03a",128)/call("d03b",128),"d04":t["d04a"]/t["d04b"],"d05":t["d05a"]/t["d05b"],"d06":t["d06a"]/t["d06b"],
"d07":call("d07a",256)/call("d07b",256)/32,"d09":call("d09a",1024)/call("d09b",1024),"d10":call("d10a",200)/call("d10b",200),"d11":call("d11a",200)/call("d11b",200),"d12":call("d12a",32)/call("d12b",32),
"d20":(8*(2*t["d20af"]+t["d20ab"])+t["d20ao"])/(8*(2*t["d20bf"]+t["d20bb"])+t["d20bo"]),"d22":t["d22a"]/t["d22b"],
"d23":sum(t["d23a"+x] for x in "fbo")/sum(t["d23b"+x] for x in "fbo"),"d24":(2*(t["d24af"]+t["d24ab"])+t["d24ao"])/(2*(t["d24bf"]+t["d24bb"])+t["d24bo"]),
"d29":(t["d29af"]+t["d29ab"]+t["d29ao"]/8)/(t["d29bf"]+t["d29bb"]+t["d29bo"]/8),"d30":(8*(t["d30af"]+t["d30ab"])+t["d30ao"])/(8*(t["d30bf"]+t["d30bb"])+t["d30bo"])}
def cfg(n): return json.loads((H/"cfg"/f"{n}.json").read_text())
def roof(n,phase,b,s,gpus=1,peak=312e12,wb=2,cb=2,bw=2.039e12):
    """The rival of the first test: the larger of operations at peak and bytes of weights and cache at the memory's rate."""
    c=cfg(n); L,h,A,K,f,v=(c[k] for k in ("num_hidden_layers","hidden_size","num_attention_heads","num_key_value_heads","intermediate_size","vocab_size")); d=h//A
    W=L*(2*h*A*d+2*h*K*d+3*h*f)+h*v; kv=2*L*K*d*s*b
    ops,by=(2*W*b+4*L*A*d*s*b,W*wb+kv*cb) if phase=="decode" else (2*W*b*s+2*L*A*d*s*s*b,W*wb)
    if phase=="train": ops,by=3*ops,3*by
    return max(ops/peak,by/bw)/gpus
C=lambda n,b,p,g,**k: roof(n,"prefill",b,p,**k)+g*roof(n,"decode",b,p+g/2,**k)
muon=lambda n: sum(5*(4*max(m)*min(m)**2+2*min(m)**3) for m in [(3*384,384),(384,384),(1536,384),(1536,384)]*cfg(n)["num_hidden_layers"])/312e12
fb=2*roof("small","train",8,256)
P={"d01":C("llama7",32,128,2048)/C("llama7",1,128,2048)/32,"d02":C("llama7",16,2048,128)/C("llama7",16,128,128),"d03":C("llama13",32,128,128)/C("llama7",32,128,128),"d04":roof("gptj","prefill",1,2048)/roof("gptj","prefill",1,128),
"d05":roof("mistral7","prefill",1,2048)/roof("llama7","prefill",1,2048),"d06":roof("qwen7","prefill",1,8192)/roof("qwen7","prefill",1,1024),"d07":C("qwen7",32,512,256)/C("qwen7",1,512,256)/32,
"d09":C("llama70",1,256,1024,wb=0.5)/C("llama70",1,256,1024,wb=1,peak=624e12),"d10":1/4,"d11":1/8,"d12":C("gpt175b",16,512,32)/C("gpt89b",16,512,32),"d20":roof("qwen18","train",1,8192)/roof("qwen18","train",1,2048),
"d22":roof("llama13","prefill",16,512)/roof("llama13","prefill",1,512),"d23":19.5/312,"d24":(fb+muon("small"))/fb,"d29":roof("gpt2m","train",64,1024)/roof("gpt2","train",64,1024),"d30":1.0}
(H/"predictions.json").write_text(json.dumps({"vlsr":V,"roofline":P},indent=1)+"\n")
if __name__=="__main__":
    for k in P: print(k,"VLSR",round(V[k],4),"roofline",round(P[k],4))
