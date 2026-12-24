import sys, pathlib
import mud_GPU_env.eval_g1_mud as e
base=e.NonFootFallDetector.evaluate
def audit(self,*a,**kw):
 d=base(self,*a,**kw)
 if d.non_foot_below_mud[0].item():
  f=sys._getframe(1).f_locals
  ids=f["non_foot_body_ids"]
  body=f["robot"].body_names
  z=f["nf_pos_rel"][0,:,2].tolist()
  print("CROSSING",f['state']['sim_time_s'],sorted(zip(z,[body[i] for i in ids]))[:3],flush=True)
 return d
e.NonFootFallDetector.evaluate=audit
sys.exit(e.main())
