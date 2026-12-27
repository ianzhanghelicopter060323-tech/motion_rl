from pathlib import Path
import numpy as np, hashlib,json,sys
base=None
for p in sorted(Path(sys.argv[1]).glob('r05/isaac_cl_0p4s/mud*/substeps.npz')) + sorted(Path(sys.argv[1]).glob('r06/isaac_cl_0p4s/rig*/substeps.npz')):
 j=json.loads(p.with_name('summary.json').read_text())
 assert hashlib.sha256(p.read_bytes()).hexdigest()==j['npz_sha256']
 with np.load(p) as a:
  key=['init_root_pos_w','init_root_quat_wxyz','init_joint_pos','init_joint_vel','first_obs_policy','first_action','first_command']
  if base is None:base={k:a[k] for k in key}
  diff={k:float(abs(base[k]-a[k]).max()) for k in key if not np.array_equal(a[k],base[k])}
  d=a['dt_s'];t=a['time_s'];f=a['foot_force_w'][:,:,2].astype(float).sum(1); s=a['foot_max_sinkage_m'];z=a['root_pos_w'][:,2]
  assert np.allclose(np.diff(t),d[:-1]) and np.isclose(d.sum(),.4) and len(t)==j['decimation']*20
  met=[f.max(),f@d,s.max()*1000,z[-1],a['pc_nonconv'].sum()]
  assert np.allclose(met,[j['metrics'][k] for k in ['peak_force_z_N','net_impulse_z_Ns','max_sinkage_mm','final_pelvis_z_m','pc_nonconverged_steps']],rtol=1e-5)
  print(p.parent.name,len(d),*[round(float(v),6) for v in met],j['fall_detected'],round(j['timing_and_throughput']['wall_total_s'],3),diff)

