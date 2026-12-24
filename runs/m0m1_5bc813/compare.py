import json, numpy as np
from pathlib import Path
base=Path(__file__).parent
ref=Path('runs/muddy_model_CPU_results/E1_E5/E3a_server_loads')
out={}
for exp in ('exp09_m699','exp10_m399'):
 for v in ('0.5','1','2'):
  key=f'{exp}/steady_{v}'
  a,b=[np.load(x/(key+'.npz')) for x in (ref,base)]
  m,n=[json.loads((x/(key+'_meta.json')).read_text()) for x in (ref,base)]
  assert all(m[k]==n[k] for k in ['seed','checkpoint_sha256','physics_dt_s','step_dt_s','num_envs','robot_body_names','speed_cmd_mps','duration_s'])
  assert set(a.files)==set(b.files) and b['valid'].shape==(1600,4)
  assert json.loads((base/(key+'_validation.json')).read_text())['passed']
  metrics={}
  for k in a.files:
   assert a[k].shape==b[k].shape
   err=np.abs(a[k].astype(float)-b[k].astype(float))
   assert np.isfinite(err).all()
   metrics[k]=dict(max_abs=float(err.max()),rmse=float(np.mean(err**2)**.5),first_step_max=float(err[0].max()),changed_steps=int(np.any(err.reshape(len(err),-1)>0,1).sum()))
  out[key]=dict(metrics=metrics,valid=int(b['valid'].sum()),equal=sum(p['max_abs']==0 for p in metrics.values()),total=len(metrics))
  print(key,out[key]['valid'],out[key]['equal'],metrics['action'],metrics['foot_pos_w']['rmse'])
(base/'comparison.json').write_text(json.dumps(out,indent=2))
