# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
import sys,yaml,json
from vlsr.chipspec import compile_chip
from vlsr.chipspec import runner
from vlsr.dram_timing import dram_bandwidth
out=[]
for name,ed in (("shipped",{}),("jedec column spacing",{"column_spacing":"jedec_hbm3"}),("jedec + 2x controller port",{"column_spacing":"jedec_hbm3","controller_slice":"2x_burst"})):
    s=yaml.safe_load(open(f"examples/chips/{sys.argv[1]}.yaml")); s["thermal"]={"mode":"fixed","junction_c":25}; s["memory"]["hbm"].update(ed)
    f=f"/tmp/c2t-check/work/k.yaml"; yaml.safe_dump(s,open(f,"w"),sort_keys=False); c=compile_chip(f)
    r=runner.evaluate(c,"data/models/qwen3_8b",int(sys.argv[2]),4096,"decode")
    hw=runner.hardware_spec(c,"data/models/qwen3_8b",int(sys.argv[2]),4096); l=[l for l in hw.memory if getattr(l,"dram_timing",None)][0]
    b=dram_bandwidth(l)
    out.append(dict(chip=sys.argv[1],batch=int(sys.argv[2]),setting=name,tokens_per_s=r["tokens_per_s"],j_per_token=r["energy_j_per_token"],hbm_stream_fraction=b["fraction_of_rated"],binding=b["binding"],bus_tb_s=hw.links["logic_controller_to_bank"].bandwidth_bytes_per_s/1e12)); print(out[-1])
json.dump(out,open(f"/tmp/c2t-check/work/knob_{sys.argv[1]}_{sys.argv[2]}.json","w"),indent=1)
