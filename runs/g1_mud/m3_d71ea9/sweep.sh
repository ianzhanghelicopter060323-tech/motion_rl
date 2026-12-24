set -e
L=runs/g1_mud/m3_d71ea9
for dt in .00015625 .000078125 .0000390625; do
bash lets_go.sh -- bash script/probe_g1_mud.sh --root-z-touch 0.721321 --stage b --b-subtask diag --dt $dt --device cuda:0 --output-dir "$L/cal" --subtask-out "$L/cal/dt$dt.json" > "$L/cal/$dt.log" 2>&1 || { tail "$L/cal/$dt.log";exit 1; }
test -s "$L/cal/dt$dt.json" || { tail "$L/cal/$dt.log";exit 1; }
grep -E 'peak_F|max_depth_m"|impulse_F' "$L/cal/dt$dt.json" | head -6
done
echo done
