import numpy as np,json,pathlib,sys
folder=pathlib.Path(sys.argv[1])
s=json.loads((folder/'probe_b_g1_adapter.json').read_text())
assert s['interface_passed']
r=s['physics_diagnostics']['runs']
assert len(r)==6
for tag,x in r.items():
 f=np.load(folder/'subtasks'/pathlib.Path(x['series_npz']).name)
 t=f['time_s']; h=float(f['dt_s']); F=f['F_mud_z_total_N']; d=f['max_sinkage_m'];z=f['pelvis_z_rel_m']
 assert abs(h-x['requested_dt_s'])<1e-8 and abs(x['decimation']*h-.02)<1e-8
 assert np.allclose(t,h*np.arange(1,len(t)+1)) and abs(len(t)*h-.4)<1e-7 and np.isfinite([F,d,z]).all()
 assert abs(F.sum()*h-x['impulse_F_mud_z_total_Ns'])<1e-6 and abs(F.max()-x['peak_F_mud_z_total_N'])<1e-4 and abs(d.max()-x['max_sinkage_m'])<1e-6
 print(tag,len(F),'Fmin,peak,J,dmax(mm),F0,d0(mm),late std 0.2s,max jump',np.round([F.min(),F.max(),F.sum()*h,d.max()*1000,F[0],d[0]*1000,F[t>.2].std(),abs(np.diff(F)).max()],4))
