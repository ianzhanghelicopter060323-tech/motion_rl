from pathlib import Path
import numpy as np, json,sys,hashlib
for arg in sys.argv[1:]:
 d=Path(arg)
 for p in d.rglob('eval_*.json'):
  j=json.loads(p.read_text())
  if 'ground_mode' not in j:continue
  m=j['metrics']; h=j['actual_physics_dt_s']; r=j['decimation']
  assert j['ok'] and m['finite'] and abs(h*r-.02)<1e-9 and j['seed']==42
  assert j['checkpoint_sha256']=='059fd60cb5aec9ad51f8690175df09723a552b844edd9ca3bd4e572016b79dc5'
  s=dict(np.load(p.parent/'substeps.npz'));c=dict(np.load(p.parent/'control_steps.npz'))
  v=s['first_episode_valid'][:,0]; n=int(v.sum()); t=s['time_s']
  if j['ground_mode']=='rigid':
   assert np.isnan(s.pop('foot_torque_w')).all() and not m['foot_torque_measured']
  assert all(np.isfinite(x).all() for z in (c,s) for x in z.values() if x.dtype.kind=='f')
  assert v[:n].all() and n>0 and not np.any(s['post_fall_tail'][:,0]&v)
  assert np.allclose(t,h*np.arange(1,len(t)+1),atol=1e-8,rtol=0)
  assert np.allclose(c['command'][:,0,:3],[1,0,0]) and np.all(s['substep_idx']==np.arange(len(t))%r)
  assert n==m['valid_substeps_per_env'][0] and (m['fallen_envs'] or n==round(j['duration_s']/h))
  vx=s['root_lin_vel_b'][:n,0,0]
  rmse=np.mean((vx-1)**2)**.5;assert abs(rmse-m['vx_rmse_body_mps'])<1e-6
  f=s['foot_mud_fz_N'][:n,0];z=s['foot_max_sinkage_m'][:n,0]*1000
  support=s['foot_positive_support'][:n,0];slip=s['foot_slip_speed_mps'][:n,0][support]
  out=dict(mode=j['ground_mode'],dt_ms=h*1e3,valid=n,elapsed=n*h,tail=len(t)-n,rmse=rmse,fall=m['fall_reasons'],peak=f.sum(1).max(),slip=slip.mean() if slip.size else 0,wall=j['wall_time_s'])
  if j['ground_mode']=='mud':
   assert abs(z.max()-m['max_deepest_patch_sinkage_mm'])<.0001
   neg=h*np.minimum(f,0).sum()
   assert abs(neg-m['total_negative_impulse_Ns'])<1e-4
   out.update(depth=z.max(),neg=neg,torque=np.linalg.norm(s['foot_torque_w'][:n,0],axis=-1).max())
   for key in s:
    if ('raw' in key or 'sensor' in key or 'physx' in key) and 'force' in key:out[key]=abs(s[key][:n]).max()
  w,x,y,z=c['init_root_quat_wxyz'][0]
  yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
  dp=s['root_pos_w'][:n,0,:2]-c['init_root_pos_w'][0,:2]
  lateral=np.max(abs(dp@[-np.sin(yaw),np.cos(yaw)]))
  out.update(lateral=lateral,reported=m['max_lateral_drift_m'])
  print(p,json.dumps(out,ensure_ascii=False))
