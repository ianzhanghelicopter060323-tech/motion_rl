from pathlib import Path
import numpy as np
d=Path(__file__).parent
for folder in ['long_rigid','legacy5','mud_final']:
 c=dict(np.load(d/folder/'control_steps.npz'))
 z=dict(np.load(d/folder/'substeps.npz'))
 if folder=='long_rigid':base=c
 for k in ['init_root_pos_w','init_root_quat_wxyz','init_joint_pos','init_joint_vel','action','obs_policy','obs_history','command']:
  assert np.array_equal(c[k],base[k]) if k.startswith('init') else np.array_equal(c[k][0],base[k][0]), k
 assert np.allclose(c['command'][:,0,:3],[1,0,0])
 n=z['first_episode_valid'][:,0].sum()
 w,x,y,b=z['root_quat_wxyz'][:n,0].T
 w,x,y,b=np.column_stack((c["init_root_quat_wxyz"][0],np.vstack([w,x,y,b])))
 yaw=np.unwrap(np.arctan2(2*(w*b+x*y),1-2*(y*y+b*b)))
 for j in [np.searchsorted(z['time_s'],1.96-1e-8)+1,n]:
  v=z['root_lin_vel_b'][:j,0,0]
  q=z['root_pos_w'][:j,0,:2]-c['init_root_pos_w'][0,:2]
  print(folder,round(z['time_s'][j-1],4),np.round([np.degrees(yaw[j]-yaw[0]),np.mean((v-1)**2)**.5,abs(q@[-np.sin(yaw[0]),np.cos(yaw[0])]).max()],6))
