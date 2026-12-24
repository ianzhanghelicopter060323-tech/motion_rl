import json,csv
import numpy as np
from pathlib import Path
records=[]
for path in [*Path('b2/subtasks').glob('b_diag*.json'),*Path('fine').glob('*.json')]:
 for key,r in json.loads(path.read_text())['runs'].items():
  data=np.load(path.parent/Path(r['series_npz']).name)
  t,F,d,z=[data[k] for k in ['time_s','F_mud_z_total_N','max_sinkage_m','pelvis_z_rel_m']]
  h=float(data['dt_s'])
  assert np.isfinite([t,F,d,z]).all() and d[0]==F[0]==0
  assert np.allclose(t,h*np.arange(1,len(t)+1),atol=5.1e-7) and abs(h*len(t)-.4)<1e-6
  assert abs(F.sum()*h-r['impulse_F_mud_z_total_Ns'])<1e-6 and abs(F.max()-r['peak_F_mud_z_total_N'])<1e-4 and abs(d.max()-r['max_sinkage_m'])<1e-6
  records.append([r['viscous_mode'],h*1000,len(t),F.min(),F.max(),F.sum()*h,d.max()*1000,z[-1],F[len(t)//2:].std(),max(abs(np.diff(F)))])
assert len(records)==10
with open('dt_summary.csv','w') as file:
 w=csv.writer(file)
 w.writerow('mode,dt_ms,substeps,min_N,peak_N,impulse_Ns,max_depth_mm,final_pelvis_z_m,last_0.2s_std_N,max_jump_N'.split(','))
 for row in sorted(records,reverse=True):
  w.writerow(row)
  print(row[0],np.round(row[1:],4))
