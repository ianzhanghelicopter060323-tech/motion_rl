from pathlib import Path
import numpy as np, csv,json
d=Path(__file__).parent
rows=[]
for name in ('mud2','short2/mud','dyn78','dyn39','dyn19','grid100','grid50','grid25'):
 p=d/name
 if not (p/'eval_mud.json').exists():continue
 j=json.loads((p/'eval_mud.json').read_text())
 h=j['actual_physics_dt_s']
 z=dict(np.load(p/'substeps.npz'))
 c=dict(np.load(p/'control_steps.npz'))
 if not rows:base=c
 for k in ('init_root_pos_w','init_root_quat_wxyz','init_joint_pos','init_joint_vel','command','action','obs_policy','obs_history'):
  assert (np.array_equal(c[k],base[k]) if k.startswith('init') or k=='command' else np.array_equal(c[k][0],base[k][0])),k
 assert z['first_episode_valid'].all() and abs(z['time_s'][-1]-.4)<1e-8
 f=z['foot_mud_fz_N'][:,0].sum(1)
 row=[h*1e3,z['foot_max_sinkage_m'].max()*1000,h*f.sum(),f.max(),z['root_pos_w'][-1,0,2]*1e3,j['metrics']['vx_rmse_body_mps'],np.linalg.norm(z['foot_torque_w'],axis=-1).max(),np.abs(z['orig_sensor_foot_force_w']).max(),f[len(f)//2:].std()]
 rows.append(row)
 print(name,*np.round(row,5))
with (d/'dynamic.csv').open('w') as fp:
 w=csv.writer(fp)
 w.writerow(['ms','deepest_mm','impulse_Ns','peak_N','end_base_mm','vx_rmse_mps','peak_torque_Nm','max_contact_sensor_N','std_N'])
 w.writerows(rows)
