from pathlib import Path
import csv,numpy as np, json
D=Path(__file__).parent
runs={}
for name in ('mud2','short2/mud','dyn78','dyn39','dyn19','grid100','grid50','grid25'):
 p=D/name
 m=json.loads((p/'eval_mud.json').read_text())
 assert m['ok'] and m['water_content_pct']==25 and m['viscous_mode']=='raw_d4a' and m['duration_s']==.4 and m['seed']==42
 dt=m['actual_physics_dt_s'];c=dict(np.load(p/'control_steps.npz'));z=dict(np.load(p/'substeps.npz'))
 assert abs(dt*m['decimation']-.02)<1e-9 and np.allclose(z['time_s'],np.arange(1,round(.4/dt)+1)*dt)
 assert z['first_episode_valid'].all() and not z['auto_reset_occurred'].any() if 'auto_reset_occurred' in z else z['first_episode_valid'].all()
 assert np.allclose(c['command'],[1,0,0])
 assert np.isfinite(z['foot_mud_fz_N']).all()
 f=z['foot_mud_fz_N'][:,0].sum(1)
 runs[round(dt*1e3,10)]=(np.array([z['foot_max_sinkage_m'].max()*1e3,f.sum()*dt,f.max(),z['root_pos_w'][-1,0,2]*1e3,f[len(f)//2:].std()]),z,c)
def angle(q,b):
 return np.rad2deg(2*np.arccos(np.clip(abs(np.sum(q*b,axis=-1)/np.linalg.norm(q,axis=-1)/np.linalg.norm(b,axis=-1)),0,1)))
results=[]
for h in (.3125,.15625,.078125,.1):
 a,s,c=runs[h]
 for ratio in [2,4]:
  b,t,d=runs[h/ratio]
  for k in ['init_root_pos_w','init_root_quat_wxyz','init_joint_pos','init_joint_vel','command','obs_policy','obs_history','action']:
   assert np.array_equal(c[k],d[k]) if k.startswith('init') or k=='command' else np.array_equal(c[k][0],d[k][0])
  delta=abs(a-b)
  k='foot_link_quat_wxyz'
  r=dict(candidate_ms=h,reference_ms=h/ratio,depth_diff_mm=delta[0],impulse_diff_pct=100*delta[1]/b[1],peak_diff_pct=100*delta[2]/b[2],end_base_diff_mm=delta[3],max_std_N=max(a[4],b[4]),left_foot_end_angle_deg=angle(s[k][-1,0,0],t[k][-1,0,0]),max_action_diff=abs(c['action']-d['action']).max(),passed=bool(np.all(delta[:4]<=[1,.02*b[1],.05*b[2],2]) and max(a[4],b[4])<=40))
  results.append(r)
with open(D/'dynamic_gates.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(results)
print('Two-reference passes', [h for h in sorted({x['candidate_ms'] for x in results}) if all(x['passed'] for x in results if x['candidate_ms']==h)])
