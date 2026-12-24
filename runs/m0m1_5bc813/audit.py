"""Independent E4 vs tensor replay probe. Run from repository root."""
import sys, types, pathlib, torch, numpy as np, json
sys.path[:0]=['src','src/muddy_model_CPU_test/e4_mujoco']
# No simulator calls. Import only frozen standalone wrench calculation.
sys.modules.setdefault('mujoco',types.ModuleType('mujoco'))
import mud_coupling as ref
from load_extractor import quat_wxyz_to_rotmat
from mud_GPU_env.batched_foot import BatchedDualFootMudModel
from mud_GPU_env.params import BatchedMudFootConfig, TABLE_S1_VERTICAL
root=pathlib.Path(__file__).parent
d=np.load(sys.argv[1])
pos,quat,v,w=[d[k][:400,:2].astype(float) for k in ('foot_pos_w','foot_quat_wxyz','foot_lin_vel_w','foot_ang_vel_w')]
pos[...,2]-=.019
R=quat_wxyz_to_rotmat(quat)
arm=R@np.array([.021,-.004,-.014])
com=pos+arm
vc=v+np.cross(w,arm)
device=sys.argv[2]
results={}
for W in (25,35,45):
 cpu=[[ref.ZonedMudFoot(ref.MudFootConfig(ref.TABLE_S1_VERTICAL[W])) for _ in range(2)] for _ in range(2)]
 out=[]
 for i in range(len(pos)):
  if i==173: cpu[1]=[ref.ZonedMudFoot(ref.MudFootConfig(ref.TABLE_S1_VERTICAL[W])) for _ in range(2)]
  row=[]
  for e in range(2):
   for f in range(2):
    t=i,e,f
    x=cpu[e][f].compute_wrench(pos[t],R[t],com[t],vc[t],w[t],.005)
    row.append(np.r_[x['F_total_w'],x['tau_total_w'],x['F_suction_z'],x['submerged_area_m2']])
  out.append(row)
 truth=np.array(out)
 for dt in (torch.float64,torch.float32):
  model=BatchedDualFootMudModel(2,BatchedMudFootConfig(TABLE_S1_VERTICAL[W]),device=device,dtype=dt)
  inp=[torch.as_tensor(a,device=device,dtype=dt) for a in (pos,quat,vc,w,com)]
  ys=[]
  for i in range(len(pos)):
   if i==173:model.reset([1])
   p,q,l,a,c=[b[i] for b in inp]
   r=model.step(p,q,l,a,.005,c)
   ys.append(torch.cat([r.F_total_w,r.tau_total_w,r.F_suction_z[...,None],r.submerged_area_m2[...,None]],-1))
  err=torch.stack(ys).cpu().numpy().reshape(truth.shape)-truth
  assert np.isfinite(err).all()
  m=abs(err).max((0,1))
  key=str(W)+'_'+str(dt)
  results[key]=dict(F=float(max(m[:3])),T=float(max(m[3:6])),suction=float(m[6]),mismatch=int((abs(err[:,:,7])>1e-6).sum()),impulse=float(abs(err[:,:,:3].sum(0)*.005).max()))
  print(key,results[key],flush=True)
(root/('audit_'+device+'.json')).write_text(json.dumps(results,indent=2))
