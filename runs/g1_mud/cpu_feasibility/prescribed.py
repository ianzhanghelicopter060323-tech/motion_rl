import numpy as np, torch, csv
from pathlib import Path
from mud_GPU_env.batched_foot import BatchedDualFootMudModel
from mud_GPU_env.params import TABLE_S1_VERTICAL, BatchedMudFootConfig, G1SoleGeometry
torch.set_num_threads(1)
cfg=BatchedMudFootConfig(params=TABLE_S1_VERTICAL[25],use_viscous_implicit_06kg=False)
out=[]
with torch.inference_mode():
 for h in (.005,.0025,.00125,.000625,.0003125,.00015625,.000078125):
  m=BatchedDualFootMudModel(1,cfg,dtype=torch.float64)
  # One 400 ms down/up cycle, from 5 mm clearance to 35 mm nominal penetration.
  # Left foot stays level. Right foot pitches 0 to 8 degrees and back about the link origin.
  t=np.arange(round(.4/h)+1)*h
  w=2*np.pi/.4; g=(1-np.cos(w*t))/2; dg=w*np.sin(w*t)/2
  p=np.zeros((len(t),1,2,3));v=p.copy();a=p.copy()
  p[...,2]=(-G1SoleGeometry().z_sole+.005-.040*g)[:,None,None]
  v[...,2]=(-.040*dg)[:,None,None]
  a[:,0,1,1]=np.deg2rad(8)*dg
  q=np.zeros((len(t),1,2,4));q[...,0]=1
  q[:,0,1,0]=np.cos(np.deg2rad(4)*g);q[:,0,1,2]=np.sin(np.deg2rad(4)*g)
  F=np.stack([m.step(*x,h).F_mud_z[0].numpy() for x in zip(*map(torch.from_numpy,(p,q,v,a)))])
  assert np.isfinite(F).all() and (F[0]==0).all() and (F[-1]==0).all()
  for j,name in enumerate(['flat','pitch']):
   f=F[:,j]
   out.append([name,h*1000,max(f),min(f),sum(f[:-1])*h,sum(np.minimum(f[:-1],0))*h])
   print(name,*np.round(out[-1][1:],5),flush=True)
with open(Path(__file__).with_suffix('.csv'),'w') as fp:
 wr=csv.writer(fp);wr.writerow(['motion','ms','peak_N','min_N','impulse_Ns','negative_Ns']);wr.writerows(out)
