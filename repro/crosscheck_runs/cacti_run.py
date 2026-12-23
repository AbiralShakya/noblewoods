# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import subprocess,re,json
C="/tmp/c2t-check/src/cacti"; t=open(C+"/cache.cfg").read(); out=[]
def sub(s,pat,new):
    return re.sub(r"(?m)^\s*(//)?"+pat+".*$",lambda m:"" ,s)+"\n"+new+"\n"
for cap,w in ((8192,64),(2048,64),(4096,64),(16384,64),(1024,32),(4096,32)):
    s=t
    for pat,new in ((r"-size \(bytes\)",f"-size (bytes) {cap}"),(r"-block size \(bytes\)",f"-block size (bytes) {w//8}"),(r"-associativity","-associativity 1"),(r"-read-write port","-read-write port 1"),(r"-exclusive read port","-exclusive read port 0"),(r"-exclusive write port","-exclusive write port 0"),(r"-UCA bank count","-UCA bank count 1"),(r"-technology \(u\)","-technology (u) 0.045"),(r"-output/input bus width",f"-output/input bus width {w}"),(r"-cache type",'-cache type "ram"'),(r"-operating temperature \(K\)","-operating temperature (K) 300")): s=sub(s,pat,new)
    open("/tmp/c2t-check/work/c.cfg","w").write(s)
    o=subprocess.run(["./cacti","-infile","/tmp/c2t-check/work/c.cfg"],cwd=C,capture_output=True,text=True).stdout
    g=lambda p: (lambda m: float(m[1]) if m else None)(re.search(p+r"[^:\n]*:\s*([-\d.e+]+)",o))
    out.append(dict(bytes=cap,word_bits=w,access_ns=g("Access time"),read_nj=g(r"Total dynamic read energy per access"),write_nj=g("Total dynamic write energy per access"),leak_mw=g("Total leakage power of a bank"),dims=re.findall(r"Cache height x width \(mm\): ([\d.]+) x ([\d.]+)",o))); print(out[-1], o[-300:] if out[-1]["access_ns"] is None else "")
json.dump(out,open("/tmp/c2t-check/work/cacti.json","w"),indent=1)
