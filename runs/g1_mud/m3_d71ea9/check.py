from pathlib import Path
import numpy as np
from itertools import chain
import csv
D=Path(__file__).parent
m=Path('runs/m2_ad2917')
a={}
for path in chain(*(p.glob('diag_raw*.npz') for p in [m/'b2/subtasks',m/'fine',D/'cal'])):
 with np.load(path) as z:
  h=float(z['dt_s'])
  t,f,d,p=[z[k] for k in ['time_s','F_mud_z_total_N','max_sinkage_m','pelvis_z_rel_m']]
  n=round(.4/h)
  assert all(v.shape==(n,) and np.isfinite(v).all() for v in (t,f,d,p))
  assert abs(t-np.arange(1,n+1)*h).max()<=5.01e-7 and f[0]==d[0]==0
  a[h]=np.array([d.max()*1000,h*f.sum(),f.max(),p[-1]*1000,f[n//2:].std(),np.mean(np.diff(p)==0)*100])
with open(D/'review.csv','w') as out:
 w=csv.writer(out)
 w.writerow(['dt_ms','depth_mm','impulse_Ns','peak_N','pelvis_mm','std_N','flat_z_pct','pass'])
 for h in sorted(a,reverse=True):
  r=a[h]
  ok=None
  if h/2 in a and h/4 in a:
   ok=all(np.all(abs(r[:4]-s[:4])<=[1,.02*abs(s[1]),.05*s[2],2]) and max(s[4],r[4])<=40 for s in (a[h/2],a[h/4]))
  print(h*1000,*r.round(4),ok)
  w.writerow([h*1000,*r,ok])
