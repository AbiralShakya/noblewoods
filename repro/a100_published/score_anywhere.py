"""Predicted ratios (after / before, as time) by the rules in RULES.md, for VLSR and for a plain two-limit roofline. Written before the answers were opened.
The same arithmetic as score.py, which is kept byte for byte as it was sealed and reads a folder of the machine it ran on. This one reads steps.json beside it."""
import json
from pathlib import Path
B=Path(__file__).resolve().parent
STEPS=json.loads((B/"steps.json").read_text())      # seconds of each step, as VLSR gave them before the answers were opened
def ms(k): return STEPS.get(k)
def S(*p):                                   # sum of (weight, job)
    v=[(w,ms(k)) for w,k in p]; return None if any(x is None for _,x in v) else sum(w*x for w,x in v)
def pair(a,b): return None if a is None or b is None else a/b
gen=lambda c,n,pre=True: S((n,c),*([(1,c+"p")] if pre else []))
V={
"c01":pair(gen("c01a",100),gen("c01b",100)), "c03":pair(ms("c03a"),ms("c03b")), "c04":pair(gen("c04a",2048),S((2048,"c04b"))),
"c05":pair(S((4,"c05afwd"),(2,"c05abwd"),(1/8,"c05o")),S((4,"c05bfwd"),(2,"c05bbwd"),(1/8,"c05o"))), "c06":pair(ms("c06a"),ms("c06b")),
"c07":pair(S((16,"c07afwd"),(8,"c07abwd"),(1/8,"c07o")),S((16,"c07bfwd"),(8,"c07bbwd"),(1/8,"c07o"))),
"c08":pair(S((6,"c08afwd"),(6,"c08abwd"),(1/8,"c08ao")),S((4,"c08bfwd"),(4,"c08bbwd"),(1/8,"c08bo"))),
"c09":pair(ms("c09a"),ms("c09b")),"c10":pair(ms("c10a"),ms("c03a")),"c11":pair(ms("c11a"),ms("c11b")),
"c12":pair(S((1,"c12afwd"),(1,"c12abwd")),S((1,"c12bfwd"),(1,"c12bbwd"))),"c15":pair(ms("c15a"),ms("c15b")),"c16":pair(ms("c16a"),ms("c16b")),"c19":pair(ms("c19a"),ms("c19b")),
"c20":pair(gen("c20a",2048),gen("c20b",2048)),"c22":pair(ms("c22a"),ms("c22b")),"c26":pair(ms("c26a"),ms("c19b")),"c27":pair(gen("c27a",100),gen("c27b",100)),"c28":pair(ms("c28a"),ms("c28b"))}
# per generated or trained token
if V["c01"]: V["c01"]/=128
if V["c08"]: V["c08"]/=1.5
def cfg(n): return json.load(open(B/"cfg"/f"{n}.json"))
def roof(n,phase,b,s,gpus=1,peak=312e12,wb=2,cb=2,new=1):
    """The larger of operations at peak and bytes at 2.039 TB/s. ``wb``, ``cb``: bytes of a weight, of a cached number."""
    c=cfg(n); L,h,H,K,f,v=(c[k] for k in ("num_hidden_layers","hidden_size","num_attention_heads","num_key_value_heads","intermediate_size","vocab_size")); d=128 if h//H>=128 else h//H
    attn=2*h*H*d+2*h*K*d; ff=3*h*f; used=ff; kept=ff
    if c["model_type"]=="mixtral": used,kept=2*ff,8*ff
    if c["model_type"]=="qwen2_moe": e=3*h*c["moe_intermediate_size"]; used,kept=ff+4*e,ff+60*e
    read=min(kept,(used if c["model_type"]=="llama" else (used*b if c["model_type"]=="mixtral" else ff+4*b*3*h*c.get("moe_intermediate_size",0))))
    W=L*(attn+used)+h*v; R=L*(attn+read)+h*v; kv=2*L*K*d*s*b
    if phase=="decode": ops=2*W*b+4*L*H*d*s*b; by=R*wb+kv*cb
    else: ops=2*W*b*s+2*L*H*d*s*s*b; by=R*wb
    if phase=="train": ops*=3; by*=3
    return max(ops/peak,by/2.039e12)/gpus
r=roof
def call(n,b,p,g,**k): return r(n,"prefill",b,p,**k)+g*r(n,"decode",b,p+g/2,**k)
P={"c01":call("bloom",128,10,100,gpus=8)/call("bloom",1,10,100,gpus=8)/128,"c03":r("gpt2_12","decode",128,1000,peak=19.5e12,wb=4,cb=4)/r("gpt2_12","decode",1,1000,peak=19.5e12,wb=4,cb=4),
"c04":call("qwen7",1,30720,2048)/call("qwen7",1,1,2048),"c05":r("mpt7","train",1,65536)/r("mpt7","train",64,1024),"c06":r("llama3g","prefill",1,100000)/r("llama3g","prefill",1,10000),
"c07":r("llama7","train",1,32768)/r("llama7","train",1,8192),"c08":r("mpt3","train",3,8192)/r("mpt1","train",3,8192),"c09":r("yi34","decode",1,288)/r("yi6","decode",1,288),
"c10":r("gpt2_3","decode",128,1000,peak=19.5e12,wb=4,cb=4)/r("gpt2_12","decode",128,1000,peak=19.5e12,wb=4,cb=4),"c11":r("gpt2_1","decode",128,1000,peak=19.5e12,wb=4,cb=4)/r("gpt2_12","decode",128,1000,peak=19.5e12,wb=4,cb=4),
"c12":r("llama7g","train",1,131072)/r("llama7","train",1,131072),"c15":r("mixtral","decode",1,105)/r("llama70","decode",1,105),"c16":r("q15moe","decode",1,288)/r("q15","decode",1,288),
"c19":r("llama7","decode",1,105,wb=1)/r("llama7","decode",1,105),"c20":call("qwen14",1,6144,2048,wb=1)/call("qwen14",1,6144,2048),"c22":r("opt30","prefill",4,512,peak=624e12,wb=1)/r("opt30","prefill",4,512),
"c26":1/8,"c27":1/2,"c28":1/4}
if __name__=="__main__":
    for k in P: print(k,"VLSR",None if V[k] is None else round(V[k],4),"roofline",round(P[k],4))
    stored=json.loads((B/"predictions.json").read_text())
    assert all(abs(stored[w][k]/v-1)<1e-6 for w,x in (("vlsr",V),("roofline",P)) for k,v in x.items() if v is not None), "not the predictions that were committed"
    print("as committed")
