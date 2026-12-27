from pathlib import Path
import numpy as np, csv
D=Path(__file__).resolve().parent.parent/'m3_d71ea9'
def get(n):
 with np.load(D/n/'control_steps.npz') as c, np.load(D/n/'substeps.npz') as s:
  for key in ("foot_force_w","foot_torque_w","foot_max_sinkage_m","orig_sensor_foot_force_w"):
   assert not s[key][s["time_s"]<=.020000001].any()
  print(n,"first force ms",np.flatnonzero(s["foot_force_w"].reshape(len(s["time_s"]),-1).any(1))[0]*s["dt_s"][0]*1000)
  ix=np.arange(1,21)*round(.02/s['dt_s'][0])-1
  assert np.allclose(s['time_s'][ix],np.arange(1,21)*.02)
  return c['action'][:,0],s['foot_link_pos_w'][ix,0,:,2]*1000
with open(Path(__file__).with_suffix('.csv'),'w') as fp:
 w=csv.writer(fp);w.writerow(['coarse','fine','start_ms','max_action_delta','end_ms','left_z_diff_mm','right_z_diff_mm'])
 for i,j in [('short2/mud','dyn39'),('grid100','grid25')]:
  a,p=get(i);b,q=get(j)
  for k in range(20):
   r=[i,j,k*20,abs(a[k]-b[k]).max(),(k+1)*20,*(p[k]-q[k])]
   w.writerow(r)
   if k in (0,1,2,4,9,19): print(*r)
