import numpy as np,glob,pathlib
for p in sorted(glob.glob('runs/g1_mud/m39_8bb702/r01/local_cpu/**/*.npz',recursive=True)):
 with np.load(p) as a:
  t=a['t_start_s'];d=a['dt_s'] if 'dt_s' in a else a['t_end_s']-t
  f=a['F_mud_z_total_N']; h=a['root_pos_w'][:,2];s=a['foot_max_sinkage_m']
  assert np.allclose(np.diff(t),d[:-1],atol=1e-10) and np.isfinite(f).all()
  i=np.flatnonzero(h<.35); k=i[0] if i.size else len(t)
  print(*pathlib.Path(p).parts[-3:],len(t),*[round(x,6) for x in (d.sum(),f.max(),f@d,s.max()*1000,h[-1],d[:k].sum(),f[:k].max(),f[:k]@d[:k],f[k:].max() if i.size else 0)])
