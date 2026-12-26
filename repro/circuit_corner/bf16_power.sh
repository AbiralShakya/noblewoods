# bash bf16_power.sh NAME STAGES   in the work folder: gate-level run of a routed BF16 block with typical delays and without, then power (typical, 12 ns clock)
cd "$(dirname "$0")"; n=$1; s=$2; O=w/$n; mkdir -p $O/g $O/z; ln -sfn ../../out/$n $O/src
python3 - $n $O <<'PY'
import re, sys
n, O = sys.argv[1:]; s = open(f'out/{n}/routed.v').read(); i = s.index('module bf16_mesh'); con = []
for q in [x.strip() for x in s[i:s.index(');', i)].split('(', 1)[1].split(',')]:
    m = re.match(r'\\?(\w+)\[(\d+)\]', q); con.append(f'.\\{m[1]}[{m[2]}] ({m[1]}[{m[2]}])' if m else f'.{q}({q})')
full = {'clk': 1, 'a': 32, 'b': 64, 'd': 64, 'ctl': 16, 'q': 64, 'dq': 64, 'ctlq': 16, 'aq': 32}; outs = {'q', 'dq', 'ctlq', 'aq'}
open(O + '/wrap.v', 'w').write('module bf16_mesh_wrap(' + ', '.join(('output' if k in outs else 'input') + (f' [{b-1}:0] {k}' if b > 1 else f' {k}') for k, b in full.items()) + ');\n bf16_mesh u(' + ',\n '.join(c + ' ' for c in con) + ');\nendmodule\n')
ps = lambda m: f"({round(float(m[1])*1000)}:{round(float(m[1])*1000)}:{round(float(m[2])*1000)})"
t = open(f'out/{n}/routed.sdf').read().replace('(TIMESCALE 1ns)', '(TIMESCALE 1ps)')
open(O + '/ps.sdf', 'w').write('\n'.join(re.sub(r'\((-?[0-9.]+)::(-?[0-9.]+)\)', ps, l) if 'IOPATH' in l else l for l in t.split('\n') if 'INTERCONNECT' not in l))
PY
iverilog -g2012 -gspecify -DGLS -P tb.STAGES=$s -s tb -o $O/gls.vvp tb_bf16.v $O/wrap.v out/$n/routed.v cells.v || exit 1
vvp -n $O/gls.vvp +dir=vec/bf$s +vcd=$O/z/act.vcd | grep checked & vvp -n $O/gls.vvp +dir=vec/bf$s +idle +vcd=$O/z/idle.vcd > /dev/null & wait
vvp -n $O/gls.vvp +dir=vec/bf$s +sdf=$O/ps.sdf +vcd=$O/g/act.vcd | grep checked; cp $O/z/idle.vcd $O/g/
docker run --rm -v $PWD:/w ${ORFS:-openroad/orfs} bash -c "for m in z g; do OUT=/w/out/$n V=/w/$O/\$m /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit /w/bf16_power.tcl; done" 2>&1 | grep -E "POWER|^Total|^Sequential|^Clock|^Comb" > $O/power.txt
python3 - $O <<'PY'
import re, sys
t = [l.split() for l in open(sys.argv[1] + '/power.txt')]; r = {}; k = None
for l in t:
    if l[0] == 'POWER': k = l[1]
    elif l[0] == 'Total': r[k] = (float(l[4]) - float(l[3])) * 12e-9 / 4 * 1e12; r[k + '_leak'] = float(l[3]) / 4
a, g, i = r['z/act'], r['g/act'], r['z/idle']
print(f"{sys.argv[1]}: {a - i:.2f} pJ a multiply-add without glitches, {g - i:.2f} with, idle clock {i:.2f} pJ a cycle, leakage {r['z/idle_leak'] * 1e6:.0f} uW, per cell")
PY
