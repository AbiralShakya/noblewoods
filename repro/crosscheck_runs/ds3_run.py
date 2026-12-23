# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import json,random,subprocess,sys,os,tempfile,configparser
sys.path.insert(0,"/tmp/c2t-check/work")
from ram_trace import trace
B="/tmp/c2t-check/src/dramsim3"
def ini(path,mapping,over,buf,refresh):
    c=configparser.ConfigParser(); c.optionxform=str; c.read(f"{B}/configs/HBM2_8Gb_x128.ini")
    c["dram_structure"].update(device_width="64",columns="128")
    c["timing"].update({k:str(v) for k,v in over.items()})
    c["system"].update(channel_size="512",channels="1",bus_width="64",address_mapping=mapping,trans_queue_size=str(buf),refresh_policy=refresh,write_buf_size=str(buf))
    c.write(open(path,"w"))
def run(p,mapping,over,buf=128,refresh="RANK_LEVEL_STAGGERED",cycles=100000):
    d=tempfile.mkdtemp(); ini(d+"/c.ini",mapping,over,buf,refresh)
    t=trace(p,cycles//2+2000,32,2**29)
    open(d+"/t","w").write("\n".join(f"{hex(a)} {'READ' if o=='LD' else 'WRITE'} 0" for o,a in t)+"\n")
    subprocess.run([f"{B}/build/dramsim3main",d+"/c.ini","-c",str(cycles),"-o",d,"-t",d+"/t"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    s=json.load(open(d+"/dramsim3.json"))["0"]
    n=s["num_read_cmds"]+s["num_write_cmds"]
    return {"pattern":p,"mapping":mapping,"buf":buf,"refresh":refresh,"fraction":n*2/cycles,"acts":s["num_act_cmds"],"cols":n,"refs":s.get("num_ref_cmds")}
