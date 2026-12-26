# bash gls.sh NAME mesh|foot|lane PARAMS...   gate-level run with SDF of the routed block, then OpenSTA power (active, idle)
set -e; cd "$(dirname "$0")"; n=$1; k=$2; shift 2; O=out/$n; top=format_mesh; [ $k = foot ] && top=block_foot; [ $k = lane ] && top=lane_cell
python3 - $O $top $k "$@" <<'PY'
import re,sys
O,top,k=sys.argv[1:4]; p=dict(a.split('=') for a in sys.argv[4:])
s=open(f'{O}/routed.v').read(); i=s.index('module '+top); head=s[i:s.index(');',i)]
ports=[x.strip() for x in head[head.index('(')+1:].split(',')]
con=[]; w={}
for q in ports:
    m=re.match(r'\\?(\w+)\[(\d+)\]',q)
    if m: con.append(f'.\\{m[1]}[{m[2]}] ({m[1]}[{m[2]}])'); w[m[1]]=max(w.get(m[1],0),int(m[2]))
    else: con.append(f'.{q}({q})'); w[q]=0
outs={'q','dq','ctlq','aq','y'}
# keep ports the router dropped (tied outputs) out of the wrapper's connections but in its interface
f,W,g=int(p.get('FMT',0)),int(p.get('W',32)),int(p.get('GEM',0)); AB=4 if f==2 else 8; WB=4 if f in(1,2) else 8; DW=W if g else WB
full={'clk':1,'a':4*AB,'b':4*W,'d':4*DW,'ctl':32,'q':4*W,'dq':4*DW,'ctlq':32,'aq':4*AB} if k=='mesh' else {'clk':1,'x':96,'y':32} if k=='lane' else {'clk':1,'s':int(p.get('S',14)),'xs':8,'ws':8,'r':32,'y':32}
open(f'{O}/wrap.v','w').write(f'module {top}_wrap('+', '.join(('output' if n in outs else 'input')+f' [{b-1}:0] {n}' if b>1 else f'input {n}' for n,b in full.items())+f');\n {top} u('+',\n '.join(c+' ' for c in con)+');\nendmodule\n')
def ps(m): return f"({round(float(m[1])*1000)}:{round(float(m[1])*1000)}:{round(float(m[2])*1000)})"
t=open(f'{O}/routed.sdf').read().replace('(TIMESCALE 1ns)','(TIMESCALE 1ps)')
t='\n'.join(l for l in t.split('\n') if 'INTERCONNECT' not in l)
open(f'{O}/ps.sdf','w').write('\n'.join(re.sub(r'\((-?[0-9.]+)::(-?[0-9.]+)\)',ps,l) if 'IOPATH' in l else l for l in t.split('\n')))
PY
P=""; for a in "$@"; do P="$P -P tb.$a"; done
iverilog -g2012 -gspecify -DGLS -s tb $P -o $O/gls.vvp tb_$k.v $O/wrap.v $O/routed.v cells.v 2> $O/iv.log || { head -3 $O/iv.log; exit 1; }
vvp -n $O/gls.vvp +dir=vec/$n +sdf=$O/ps.sdf +vcd=$O/act.vcd > $O/gls_act.log 2>&1 & vvp -n $O/gls.vvp +dir=vec/$n +sdf=$O/ps.sdf +vcd=$O/idle.vcd +idle > $O/gls_idle.log 2>&1 & wait
echo "$n $(grep checked $O/gls_act.log)"
docker run --rm -e OUT=/w/$O -v $PWD:/w ${ORFS:-openroad/orfs:latest} /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit /w/power.tcl > $O/power.log 2>&1
grep -E "POWER|^Total|^Clock|nnotated" $O/power.log
