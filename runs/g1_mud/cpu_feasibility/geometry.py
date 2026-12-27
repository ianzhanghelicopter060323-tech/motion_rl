import numpy as np, torch, csv
from pathlib import Path
from mud_GPU_env.params import G1SoleGeometry
from mud_GPU_env.batched_foot import quat_wxyz_to_rotmat
D=Path(__file__).resolve().parent.parent/'m3_d71ea9'
s=G1SoleGeometry()
x=np.linspace(s.x_min,s.x_max,5); y=np.linspace(-s.y_half,s.y_half,3)
pts=np.array([[u,v,s.z_sole] for u in (x[1:]+x[:-1])/2 for v in (y[1:]+y[:-1])/2])
runs={}
for folder in ['mud2','short2/mud','dyn78','dyn39','dyn19','grid100','grid50','grid25']:
 with np.load(D/folder/'substeps.npz') as a:
  dt=a['dt_s'][0];assert np.isclose(a['time_s'][-1],.4)
  q=torch.from_numpy(a['foot_link_quat_wxyz'])
  z=a['foot_link_pos_w'][...,2]
  rel=quat_wxyz_to_rotmat(q).numpy()[...,2,:]@pts.T
  depth=np.maximum(0,-z-rel.min(-1))
  err=np.max(abs(depth[:-1]-a['foot_max_sinkage_m'][1:]))*1000
  assert err<.001
  i=depth[-1,0].argmax();assert i==0
  runs[round(dt*1000,10)]=np.array([-z[-1,0,i],-rel[-1,0,i].min(),depth[-1,0,i]])*1000
  print(folder,'error_mm',round(err,7))
with open(Path(__file__).with_suffix('.csv'),'w') as fp:
 w=csv.writer(fp);w.writerow(['coarse_ms','fine_ms','link_height_contribution_mm','orientation_contribution_mm','same_time_depth_diff_mm'])
 for h in (.3125,.15625,.078125,.1):
  for scale in [2,4]:
   diff=runs[h/scale]-runs[h]
   assert np.isclose(diff[0]+diff[1],diff[2])
   w.writerow([h,h/scale,*diff]);print(h,h/scale,*diff.round(5))
