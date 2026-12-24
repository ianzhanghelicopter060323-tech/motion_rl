set -eu
L=runs/g1_mud/m3_d71ea9
for v in 100 50 25; do
 case $v in
 100) dt=.0001;;
 50) dt=.00005;;
 25) dt=.000025;;
 esac
 bash lets_go.sh -- bash script/eval_g1_mud.sh --mode mud --checkpoint runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt --physics-dt "$dt" --duration .4 --output-dir "$L/grid$v" > "$L/grid$v.log" 2>&1
 echo "$v ok"
done
