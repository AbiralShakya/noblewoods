# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import json
P=[{"kind":"stream"},{"kind":"rw","rf":.75},{"kind":"rw","rf":.5}]+[{"kind":"block","bytes":b} for b in (32,64,128,256,512,1024,2048,4096,8192,16384)]
over=dict(nCL=14,nCWL=4,nRCDRD=14,nRCDWR=14,nRP=14,nRAS=34,nWR=16,nRTPL=6,nWTRS=6,nWTRL=8,nRRDS=4,nRRDL=6,nFAW=30,nCCDS=2,nCCDL=4,nRFC=260,nREFI=3900)
J=[]
def add(name,dram,ctrl,refresh,maps,n=60000):
    for p in P:
        for m in maps: J.append(dict(name=name,dram=dram,pattern=p,refresh=refresh,ctrl=ctrl,mapper=m,buf=128,n=n))
MM=("MOP4CLXOR","RoBaRaCoCh")
add("hbm2_dramsim3_timing",{"cls":"HBM2","org":"HBM2_4Gb","timing":"HBM2_2000Mbps","cap":2**30,"over":over},"HBM12","AllBank",MM)
add("hbm3_6400",{"cls":"HBM3","org":"HBM3_16Gb_8hi","timing":"HBM3_6400Mbps","cap":2**30},"HBM34","HBM34PerBankRefresh",MM)
add("hbm4_8000",{"cls":"HBM4","org":"HBM4_32Gb_8Hi","timing":"HBM4_8000Mbps","cap":2**30},"HBM34","HBM34PerBankRefresh",MM)
add("hbm4_8000_isca25",{"cls":"HBM4","org":"HBM4_32Gb_8Hi","timing":"HBM4_8000Mbps_folded_banks_baseline","cap":2**30},"HBM34","HBM34PerBankRefresh",MM)
json.dump(J,open("jobs_ram.json","w")); print(len(J))
