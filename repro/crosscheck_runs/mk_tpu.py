# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import yaml
from vlsr.spec import load_yaml
for g,eff in (("v4",None),("v6e",None)):
    d=load_yaml(f"vlsr/presets/hw/real/google_tpu_{g}.yaml")
    d["name"]=f"tpu_{g}_filled"; un=d.pop("unpublished",None); print(g,list(d),[m["name"] for m in d["memory"]],[ (m["name"],m.get("bandwidth"),m.get("stream_efficiency"),m.get("capacity")) for m in d["memory"]], list(un or {})[:20], list((d.get("asserted") or {}))[:10])
    for m in d["memory"]:
        if m["name"]=="vmem": m.update(bandwidth="60000GB/s",stream_efficiency=1.0); m.pop("bandwidth_bytes_per_s",None)
        if m["name"]=="hbm" and m.get("stream_efficiency") is None: m["stream_efficiency"]=0.819
    def fill(o):
        for k in list(o):
            if o[k] is None and any(t in k for t in ("pj","energy","leakage","static_power","latency_us","idle_w")): o[k]=0.0   # time only: energies are not compared
    for grp in (d["compute"],d["memory"]):
        for o in grp:
            fill(o); o.setdefault("energy_pj_per_bit",0.0) if o in d["memory"] else None
    fill(d["package"]); d["system"]={"chips":1}
    yaml.safe_dump(d,open(f"/tmp/c2t-check/work/tpu_{g}.yaml","w"),sort_keys=False)
