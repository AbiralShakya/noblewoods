# bash one.sh "NAME|mesh or foot|synth parameters|testbench parameters": RTL check, route, gate-level power
cd "$(dirname "$0")"; IFS='|' read n k p q <<< "$1"; top=format_mesh; [ $k = foot ] && top=block_foot
P=""; for a in $q; do P="$P -P tb.$a"; done
mkdir -p vec/$n; iverilog -g2012 -s tb $P -o vec/$n/rtl.vvp tb_$k.v $top.v; r=$(vvp -n vec/$n/rtl.vvp +dir=vec/$n | grep checked)
[ -f out/$n/routed.v ] && [ -z "$FORCE" ] || docker run --rm --cpus 1.3 --memory 2g -v $PWD:/w openroad/orfs:latest bash -c "bash /w/synth.sh '$n' $top '$p'; chown -R $(id -u) /w/out/$n" > out_$n.txt 2>&1
bash gls.sh $n $k $q > gls_$n.txt 2>&1; echo "$n rtl: $r; $(tail -1 out_$n.txt); gate: $(grep checked gls_$n.txt)" >> done.log
